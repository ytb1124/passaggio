"""음악 맥락 정리기 (직캠 → 스튜디오 데모 단계). 전사 MIDI를 원본 분리 스템과 대조해 검증하고,
박·조·코드 맥락으로 애매한 부분을 정리하거나 코드 기반으로 다시 생성한다. 기존 모드와 완전히 독립.

입력: 전사 MIDI(dettato, 악기별 트랙 + 드럼), 드럼 MIDI(ADTOF), 분리 스템(bass/other/drums), 비트 JSON.
단계:
 1. 맥락: 16분 격자(비트 추적), 조(Krumhansl), 비트별 코드(maj/min/7/maj7/m7, 베이스 근음 가중, 전환 벌점 DP).
 2. 노트 검증: 해당 스템 CQT에서 노트 피치의 두드러짐(salience, 프레임 최대 대비 dB)과 이웃 반음 대비 피크 여부.
 3. 정리: 베이스 단성·음역, 건반·기타 동시발음 상한·악기 간 중복 제거, 근거 약한 조 밖 음 제거, 소프트 퀀타이즈.
 4. 애매한 마디 재생성: 남은 노트의 크로마가 그 마디 오디오 크로마와 맞지 않거나 노트가 거의 없는데 화성 에너지가
    있으면, 그 마디의 코드로 베이스(근음, 스템 온셋 리듬)와 건반(보이스 리딩한 코드)을 생성한다.
 5. 드럼: 킥과 같은 순간의 톰은 두 번째 모델(dettato)도 톰이라 할 때만 남긴다.
출력: 정리된 MIDI 두 개 + report JSON(마지막 줄).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import pretty_midi

SR = 22050
HOP = 256
CQT_MIN = 24  # C1
CQT_BINS = 84  # C1..B7
NAMES = "C C# D D# E F F# G G# A A# B".split()
QUALITIES = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "m7": [0, 3, 7, 10]}
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

RANGES = {"bass": (23, 67), "piano": (21, 108), "guitar": (38, 88), "other": (0, 127)}  # 실제 악기 음역(5현 B0~, 88건반)
POLY_CAP = {"piano": 6, "guitar": 5, "other": 8}


def role(inst: pretty_midi.Instrument) -> str | None:
    if inst.is_drum:
        return None
    if 32 <= inst.program < 40:
        return "bass"
    if 24 <= inst.program < 32:
        return "guitar"
    if inst.program < 8:
        return "piano"
    return "other"  # 관악·현악·신스 등: 음역 규칙 없이 그대로 둔다


# ----------------------------------------------------------------------------- 맥락

class Context:
    def __init__(self, beats: np.ndarray, downbeats: np.ndarray, harm: np.ndarray, bass: np.ndarray):
        self.beats = beats
        self.downbeats = downbeats
        period = float(np.median(np.diff(beats)))
        # 앞뒤로 격자를 늘려 곡 전체를 덮는다
        pre = np.arange(beats[0] - period, -period, -period)[::-1]
        post = np.arange(beats[-1] + period, beats[-1] + 8 * period, period)
        self.grid_beats = np.concatenate([pre, beats, post])
        self.sixteenths = np.concatenate([np.linspace(a, b, 5)[:-1] for a, b in zip(self.grid_beats[:-1], self.grid_beats[1:])])
        self.period = period
        hop_t = HOP / SR
        ch = librosa.feature.chroma_cqt(y=harm, sr=SR, hop_length=HOP)
        cb = librosa.feature.chroma_cqt(y=bass, sr=SR, hop_length=HOP)
        self.chroma_t = np.arange(ch.shape[1]) * hop_t
        self.chroma = ch
        prof = ch.mean(1)
        scores = [(np.corrcoef(np.roll(MAJ, k), prof)[0, 1], k, "maj") for k in range(12)]
        scores += [(np.corrcoef(np.roll(MIN, k), prof)[0, 1], k, "min") for k in range(12)]
        _, self.key_root, self.key_mode = max(scores)
        steps = [0, 2, 4, 5, 7, 9, 11] if self.key_mode == "maj" else [0, 2, 3, 5, 7, 8, 10]
        self.scale = {(self.key_root + s) % 12 for s in steps}
        self.chords = self._chords(ch, cb)

    def _beat_mean(self, c, a, b):
        m = (self.chroma_t >= a) & (self.chroma_t < b)
        return c[:, m].mean(1) if m.any() else np.zeros(12)

    def _chords(self, ch, cb):
        labels, tmpl = [], []
        for r in range(12):
            for q, iv in QUALITIES.items():
                v = np.zeros(12)
                v[[(r + i) % 12 for i in iv]] = 1
                v[r] += 0.5  # 근음 강조
                tmpl.append(v / np.linalg.norm(v))
                labels.append((r, q))
        tmpl = np.array(tmpl)
        gb = self.grid_beats
        obs = []
        for a, b in zip(gb[:-1], gb[1:]):
            h = self._beat_mean(ch, a, b)
            bs = self._beat_mean(cb, a, b)
            s = tmpl @ (h / (np.linalg.norm(h) + 1e-9))
            if bs.sum() > 0:  # 베이스 스템의 가장 강한 음과 근음이 같으면 가점
                s = s + 0.15 * np.array([bs[r] / (bs.max() + 1e-9) for r, _ in labels])
            s = s + 0.04 * np.array([r in self.scale for r, _ in labels])  # 다이아토닉 근음 약한 사전
            obs.append(s)
        obs = np.array(obs)
        # 전환 벌점 DP(비터비): 코드는 보통 1~2마디 지속
        pen = 0.12
        n, k = obs.shape
        dp = obs[0].copy()
        back = np.zeros((n, k), int)
        for i in range(1, n):
            stay = dp
            best = dp.max() - pen
            back[i] = np.where(stay >= best, np.arange(k), dp.argmax())
            dp = np.maximum(stay, best) + obs[i]
        path = [int(dp.argmax())]
        for i in range(n - 1, 0, -1):
            path.append(back[i][path[-1]])
        path = path[::-1]
        self.chord_labels = labels
        return [labels[p] for p in path]

    def chord_at(self, t: float):
        i = int(np.clip(np.searchsorted(self.grid_beats, t, "right") - 1, 0, len(self.chords) - 1))
        return self.chords[i]

    def chord_tones(self, t: float) -> set[int]:
        r, q = self.chord_at(t)
        return {(r + i) % 12 for i in QUALITIES[q]}

    def snap(self, t: float, strength: float, max_ms: float) -> float:
        g = self.sixteenths[np.argmin(np.abs(self.sixteenths - t))]
        d = g - t
        return t + strength * d if abs(d) * 1000 <= max_ms else t

    def name(self, ch) -> str:
        return NAMES[ch[0]] + ch[1]


# ----------------------------------------------------------------------------- 스템 근거

class Evidence:
    def __init__(self, y: np.ndarray):
        C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(CQT_MIN), n_bins=CQT_BINS))
        self.db = librosa.amplitude_to_db(C, ref=np.max)
        self.frame_max = self.db.max(0)
        rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
        self.active = librosa.amplitude_to_db(rms, ref=np.max) > -40

    def salience(self, pitch: int, start: float, end: float) -> tuple[float, bool]:
        b = pitch - CQT_MIN
        if not 0 <= b < CQT_BINS:
            return -80.0, False
        f0 = int(start * SR / HOP)
        f1 = max(f0 + 2, int(min(end, start + 0.25) * SR / HOP))
        f1 = min(f1, self.db.shape[1])
        if f0 >= f1:
            return -80.0, False
        seg = self.db[:, f0:f1]
        sal = float(np.median(seg[b] - self.frame_max[f0:f1]))
        nb = [x for x in (b - 1, b + 1) if 0 <= x < CQT_BINS]
        peak = bool(np.median(seg[b]) >= max(np.median(seg[x]) for x in nb) - 1.0)
        return sal, peak


# ----------------------------------------------------------------------------- 정리

def score_note(n, r, ctx: Context, ev: Evidence) -> dict:
    sal, peak = ev.salience(n.pitch, n.start, n.end)
    pc = n.pitch % 12
    in_chord = pc in ctx.chord_tones(n.start)
    in_scale = pc in ctx.scale
    lo, hi = RANGES[r]
    conf = 0.0
    conf += np.clip((sal + 30) / 25, 0, 1) * 0.55  # -30 dB → 0, -5 dB → 1
    conf += 0.15 if peak else 0
    conf += 0.2 if in_chord else (0.1 if in_scale else -0.15)
    conf += 0.1 if lo <= n.pitch <= hi else -0.3
    conf += -0.1 if n.end - n.start < 0.08 else 0
    return {"sal": sal, "peak": peak, "in_chord": in_chord, "in_scale": in_scale, "conf": float(conf)}


def clean_bass(notes, ctx, ev, stats):
    kept = []
    for n in notes:
        s = score_note(n, "bass", ctx, ev)
        lo, hi = RANGES["bass"]
        if not lo <= n.pitch <= hi:  # 악기가 낼 수 없는 음만 접는다(검증: 강제 접기는 정확한 음높이를 깎았다)
            n.pitch = lo + (n.pitch - lo) % 12 if n.pitch < lo else hi - (hi - n.pitch) % 12
            stats["bass_octave_fold"] += 1
        if s["conf"] < 0.35:
            stats["bass_removed_weak"] += 1
            continue
        n._conf = s["conf"]
        kept.append(n)
    # 단성: 같은 시점(40 ms 안) 겹치면 근거 강한 하나만, 이전 노트는 다음 노트 시작에서 끊는다
    kept.sort(key=lambda n: n.start)
    mono = []
    for n in kept:
        if mono and n.start - mono[-1].start < 0.04:
            if n._conf > mono[-1]._conf:
                mono[-1] = n
            stats["bass_removed_poly"] += 1
            continue
        if mono and mono[-1].end > n.start:
            mono[-1].end = max(mono[-1].start + 0.05, n.start - 0.01)
        mono.append(n)
    return mono


def clean_poly(notes, r, ctx, ev, stats, full: bool = False):
    """light(기본): 음역 밖 음만 제거. full: 조 밖·근거 약한 음 제거, 동시발음 상한, 서스테인 정리.
    Slakh 20곡 검증에서 full은 General F1 −0.014 [−0.020, −0.009]로 진짜 음까지 지웠다 → 기본 꺼짐."""
    kept = []
    for n in notes:
        s = score_note(n, r, ctx, ev)
        lo, hi = RANGES[r]
        if not lo - 5 <= n.pitch <= hi + 5:
            stats[f"{r}_removed_range"] += 1
            continue
        n._conf = s["conf"]
        if not full:
            kept.append(n)
            continue
        if not s["in_scale"] and s["conf"] < 0.55:
            stats[f"{r}_removed_outkey"] += 1
            continue
        if s["conf"] < 0.3:
            stats[f"{r}_removed_weak"] += 1
            continue
        kept.append(n)
    if not full:
        return kept
    # 동시발음 상한: 같은 온셋 묶음(30 ms) 안에서 근거 높은 순으로
    kept.sort(key=lambda n: n.start)
    out, i = [], 0
    while i < len(kept):
        j = i
        while j < len(kept) and kept[j].start - kept[i].start < 0.03:
            j += 1
        group = sorted(kept[i:j], key=lambda n: -n._conf)
        cap = POLY_CAP[r]
        stats[f"{r}_removed_polycap"] += max(0, len(group) - cap)
        t0 = min(n.start for n in group[:cap])
        for n in group[:cap]:
            n.start = t0  # 코드 묶음 시작 정렬
            out.append(n)
        i = j
    # 울리는 음이 너무 많으면(서스테인 겹침) 오래된 음부터 끊는다
    out.sort(key=lambda n: n.start)
    active: list = []
    for n in out:
        active = [a for a in active if a.end > n.start]
        if len(active) >= POLY_CAP[r] + 2:
            for a in sorted(active, key=lambda a: a.start)[: len(active) - POLY_CAP[r] - 1]:
                a.end = max(a.start + 0.05, n.start)
                stats[f"{r}_sustain_cut"] += 1
            active = [a for a in active if a.end > n.start]
        active.append(n)
    return out


def dedupe_across(tracks: dict, stats):
    """같은 음·같은 순간(40 ms)이 건반과 기타에 둘 다 있으면 근거 높은 쪽만 남긴다."""
    if "piano" not in tracks or "guitar" not in tracks:
        return
    g = tracks["guitar"]
    keep_g = []
    for n in g:
        twin = [p for p in tracks["piano"] if p.pitch == n.pitch and abs(p.start - n.start) < 0.04]
        if twin and twin[0]._conf >= n._conf:
            stats["dup_removed"] += 1
            continue
        if twin:
            tracks["piano"].remove(twin[0])
            stats["dup_removed"] += 1
        keep_g.append(n)
    tracks["guitar"] = keep_g


def quantize(notes, ctx, strength=0.6, max_ms=70):
    for n in notes:
        d = n.end - n.start
        n.start = max(0.0, ctx.snap(n.start, strength, max_ms))
        n.end = n.start + d


# ----------------------------------------------------------------------------- 애매한 마디 재생성

def voicing(root: int, quality: str, prev: list[int] | None, lo=55, hi=76) -> list[int]:
    pcs = [(root + i) % 12 for i in QUALITIES[quality]]
    cands = []
    for base in range(lo, hi):
        if base % 12 not in pcs:
            continue
        v, p = [], base
        for pc in pcs[pcs.index(base % 12):] + pcs[: pcs.index(base % 12)]:
            while p % 12 != pc:
                p += 1
            v.append(p)
        if v[-1] <= hi + 4:
            cands.append(v)
    if not prev:
        return min(cands, key=lambda v: abs(np.mean(v) - 64))
    return min(cands, key=lambda v: sum(min(abs(a - b) for b in prev) for a in v))


def stem_onsets(y: np.ndarray) -> np.ndarray:
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    return librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, units="time", backtrack=False)


def regenerate(tracks, ctx: Context, harm_ev: Evidence, bass_ev: Evidence, bass_on, harm_on, stats, report,
               keys: bool = False, bass: bool = True):
    bars = list(ctx.downbeats) + [ctx.downbeats[-1] + 4 * ctx.period]
    prev_voicing = None
    for a, b in zip(bars[:-1], bars[1:]):
        in_bar = lambda ns: [n for n in ns if a <= n.start < b]  # noqa: E731
        audio = ctx._beat_mean(ctx.chroma, a, b)
        f0, f1 = int(a * SR / HOP), int(b * SR / HOP)
        harm_active = harm_ev.active[f0:f1].mean() if f1 > f0 else 0
        bass_active = bass_ev.active[f0:f1].mean() if f1 > f0 else 0
        # 건반: 남은 건반·기타 노트의 크로마가 오디오와 맞는가
        hn = in_bar(tracks.get("piano", [])) + in_bar(tracks.get("guitar", []))
        nc = np.zeros(12)
        for n in hn:
            nc[n.pitch % 12] += min(n.end, b) - n.start
        sim = float(nc @ audio / (np.linalg.norm(nc) * np.linalg.norm(audio) + 1e-9))
        regen_keys = keys and harm_active > 0.5 and (len(hn) < 2 or sim < 0.55)
        # 베이스: 화성 에너지가 있는데 베이스 노트가 비었는가
        bn = in_bar(tracks.get("bass", []))
        regen_bass = bass and bass_active > 0.5 and len(bn) == 0
        if regen_keys:
            for n in hn:
                for r in ("piano", "guitar"):
                    if n in tracks.get(r, []):
                        tracks[r].remove(n)
            # 코드가 바뀌는 비트마다(또는 마디 처음) 보이싱을 잡고, 스템 온셋에 맞춰 컴핑
            beat_ts = [t for t in ctx.grid_beats if a - 1e-3 <= t < b]
            changes = [t for i, t in enumerate(beat_ts) if i == 0 or ctx.chord_at(t) != ctx.chord_at(beat_ts[i - 1])]
            hits = [t for t in harm_on if a <= t < b] or changes
            for i, t in enumerate(hits):
                t = ctx.snap(t, 1.0, 120)
                nxt = hits[i + 1] if i + 1 < len(hits) else b
                r, q = ctx.chord_at(t + 0.01)
                prev_voicing = voicing(r, q, prev_voicing)
                for p in prev_voicing:
                    tracks.setdefault("piano", []).append(pretty_midi.Note(72, p, t, max(t + 0.1, nxt - 0.03)))
                    stats["keys_generated"] += 1
            report["regen_keys_bars"].append(round(a, 2))
        if regen_bass:
            hits = [t for t in bass_on if a <= t < b] or [t for t in ctx.grid_beats if a - 1e-3 <= t < b][::2]
            for i, t in enumerate(hits):
                t = ctx.snap(t, 1.0, 120)
                nxt = hits[i + 1] if i + 1 < len(hits) else b
                root = ctx.chord_at(t + 0.01)[0]
                ref = np.median([n.pitch for n in tracks.get("bass", [])]) if tracks.get("bass") else 40
                p = min((root + 12 * o for o in range(1, 6)), key=lambda q: abs(q - ref))  # 곡의 베이스 음역 근처 근음
                tracks.setdefault("bass", []).append(pretty_midi.Note(84, p, t, max(t + 0.1, nxt - 0.03)))
                stats["bass_generated"] += 1
            report["regen_bass_bars"].append(round(a, 2))


# ----------------------------------------------------------------------------- 드럼

def clean_drums(adtof: list, second: list, stats) -> list:
    kicks = [n.start for n in adtof if n.pitch in (35, 36)]
    second_toms = [n.start for n in second if n.pitch in (41, 43, 45, 47, 48, 50)]
    out = []
    for n in adtof:
        if n.pitch in (41, 43, 45, 47, 48, 50):
            with_kick = any(abs(k - n.start) < 0.03 for k in kicks)
            agreed = any(abs(s - n.start) < 0.05 for s in second_toms)
            if with_kick and not agreed:
                stats["tom_removed_kick_dup"] += 1
                continue
        out.append(n)
    return out


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pitched", required=True)
    ap.add_argument("--drums", required=True)
    ap.add_argument("--stems", required=True, help="htdemucs 출력 폴더(bass.wav, other.wav)")
    ap.add_argument("--beats", required=True, help="beat_track.py 출력 JSON")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quantize", type=float, default=0.6)
    ap.add_argument("--no-regen", action="store_true", help="베이스 재생성도 끈다")
    ap.add_argument("--keys-cleanup", choices=["light", "full"], default="light")
    ap.add_argument("--regen-keys", action="store_true", help="건반 재생성(실험, F1로는 손해 — 소리 판단용)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stems = Path(a.stems)
    bj = json.loads(Path(a.beats).read_text())
    beats, downbeats = np.array(bj["beats"]), np.array(bj["downbeats"])

    yb = librosa.load(stems / "bass.wav", sr=SR, mono=True)[0]
    yo = librosa.load(stems / "other.wav", sr=SR, mono=True)[0]
    ctx = Context(beats, downbeats, yo + 0.5 * yb, yb)
    bass_ev, harm_ev = Evidence(yb), Evidence(yo)
    stats: Counter = Counter()
    report = {"key": NAMES[ctx.key_root] + " " + ctx.key_mode, "bpm": round(60 / ctx.period, 1),
              "regen_keys_bars": [], "regen_bass_bars": []}

    pm = pretty_midi.PrettyMIDI(a.pitched)
    tracks: dict[str, list] = {}
    prog_votes: dict[str, Counter] = {}
    for inst in pm.instruments:
        r = role(inst)
        if r:
            tracks.setdefault(r, []).extend(inst.notes)
            prog_votes.setdefault(r, Counter())[int(inst.program)] += len(inst.notes)  # 전사기가 판정한 악기(GM) 보존
    before = {r: len(v) for r, v in tracks.items()}
    if "bass" in tracks:
        tracks["bass"] = clean_bass(tracks["bass"], ctx, bass_ev, stats)
    for r in ("piano", "guitar", "other"):
        if r in tracks:
            tracks[r] = clean_poly(tracks[r], r, ctx, harm_ev, stats, full=a.keys_cleanup == "full")
    dedupe_across(tracks, stats)
    for r in tracks:
        quantize(tracks[r], ctx, a.quantize)
    if not a.no_regen:
        regenerate(tracks, ctx, harm_ev, bass_ev, stem_onsets(yb), stem_onsets(yo), stats, report, keys=a.regen_keys)

    default_prog = {"bass": 33, "piano": 0, "guitar": 26, "other": 48}
    new = pretty_midi.PrettyMIDI(initial_tempo=60 / ctx.period)
    for r, ns in tracks.items():
        prog = prog_votes[r].most_common(1)[0][0] if r in prog_votes else default_prog[r]
        inst = pretty_midi.Instrument(prog, name=r)
        inst.notes = sorted((n for n in ns if n.end - n.start > 0.03), key=lambda n: (n.start, n.pitch))
        new.instruments.append(inst)
    new.write(str(out / "pitched_clean.mid"))

    dm = pretty_midi.PrettyMIDI(a.drums)
    second = [n for i in pm.instruments if i.is_drum for n in i.notes]
    dnotes = clean_drums([n for i in dm.instruments if i.is_drum for n in i.notes], second, stats)
    quantize(dnotes, ctx, a.quantize, 50)
    dnew = pretty_midi.PrettyMIDI(initial_tempo=60 / ctx.period)
    di = pretty_midi.Instrument(0, is_drum=True, name="drums")
    di.notes = dnotes
    dnew.instruments.append(di)
    dnew.write(str(out / "drums_clean.mid"))

    report["notes_before"] = before
    report["notes_after"] = {r: len(v) for r, v in tracks.items()}
    report["stats"] = dict(stats)
    beat_ts = ctx.grid_beats
    report["chords_first_16_beats"] = [ctx.name(ctx.chord_at(t + 0.01)) for t in beats[:16]]
    (out / "context_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps({k: report[k] for k in ("key", "bpm", "notes_before", "notes_after")} |
                     {"stats": report["stats"], "regen_keys_bars": len(report["regen_keys_bars"]),
                      "regen_bass_bars": len(report["regen_bass_bars"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
