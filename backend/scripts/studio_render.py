"""직캠 → 스튜디오 반주 렌더러 (데모 단계). 전사된 MIDI를 로컬 샘플 악기로 다시 연주하고,
분리한 원래 보컬을 얹어 믹스한다. 기존 모드(piano/bass/general/drums)와 완전히 독립.

샘플은 두 종류다.
  - 스튜디오 샘플(아래 목록, 약 2.6 GB, 따로 내려받음): --studio-samples 폴더에 있으면 쓴다.
  - 앱 기본 샘플(public/samples, 편집기 재생용 27 MB): 스튜디오 샘플이 없을 때 쓴다(--light-samples).
    기본 샘플에는 기타가 없어서 기타는 Karplus-Strong 합성으로 낸다.

샘플 악기 (data/raw/samples_src, 라이선스는 SOURCES.txt):
  piano  Salamander Grand Piano V3 (CC BY 3.0)           — SFZ
  bass   Karoryfer fashionbass_clean (CC0)               — SFZ
  drums  Virtuosity Drums mid 마이크 (CC0)               — 폴더 직접 매핑(원본 SFZ는 CC 기반 마이크 믹서라 생략)
  guitar Karoryfer Emilyguitar emily_clean (CC0)          — SFZ + 클린 앰프 톤(EQ·새추레이션·코러스). 없으면 KS 합성

사용법:
  python studio_render.py --pitched notes.mid --drums drums.mid --vocals vocals.wav --ref mix.wav --ref-accomp accomp.wav \
      --out out_dir [--stems sep_dir] [--studio-samples dir] [--light-samples public/samples]
출력: out_dir/{piano,guitar,bass,drums,vocals}.wav, accomp.wav, studio_mix.wav. 마지막 줄 JSON.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
from scipy import signal

SR = 44100
ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "data" / "raw" / "samples_src"
NOTE_NAMES = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}


# ----------------------------------------------------------------------------- 오디오 유틸

@lru_cache(maxsize=4096)
def load(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if sr != SR:
        x = signal.resample_poly(x, SR, sr, axis=0).astype(np.float32)
    return x


def repitch(x: np.ndarray, semitones: float) -> np.ndarray:
    """샘플을 재생 속도로 피치 이동(샘플러 방식). 선형 보간."""
    if abs(semitones) < 1e-3:
        return x
    ratio = 2.0 ** (semitones / 12.0)
    n = int(len(x) / ratio)
    idx = np.arange(n) * ratio
    i0 = idx.astype(np.int64)
    frac = (idx - i0)[:, None].astype(np.float32)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    return x[i0] * (1 - frac) + x[i1] * frac


def place(buf: np.ndarray, x: np.ndarray, start_s: float, length_s: float | None, release_s: float, gain: float):
    """버퍼에 노트를 얹는다. length_s가 있으면 note-off 뒤 release로 페이드."""
    s = int(round(start_s * SR))
    if s >= len(buf):
        return
    if length_s is not None:
        hold = int(length_s * SR)
        rel = max(1, int(release_s * SR))
        x = x[: hold + rel].copy()
        if len(x) > hold:
            fade = np.linspace(1.0, 0.0, len(x) - hold, dtype=np.float32) ** 2
            x[hold:] *= fade[:, None]
    att = min(len(x), 64)
    x = x.copy()
    x[:att] *= np.linspace(0, 1, att, dtype=np.float32)[:, None]
    e = min(len(buf), s + len(x))
    buf[s:e] += x[: e - s] * gain


# ----------------------------------------------------------------------------- 최소 SFZ 파서

def _key(v: str) -> int:
    v = v.strip().lower()
    if v.lstrip("-").isdigit():
        return int(v)
    m = re.match(r"([a-g])(#|b)?(-?\d+)", v)
    k = NOTE_NAMES[m.group(1)] + {"#": 1, "b": -1, None: 0}[m.group(2)]
    return k + (int(m.group(3)) + 1) * 12


class Sfz:
    """region/group/global 상속, #define, #include, default_path, 벨로시티 레이어, 랜덤 RR만 지원."""

    def __init__(self, path: Path):
        self.base = path.parent
        self.defines: dict[str, str] = {}
        self.default_path = ""
        self.regions: list[dict] = []
        text = self._expand(path)
        scopes = {"global": {}, "master": {}, "group": {}}
        cur, cur_name = None, None
        for tok in re.finditer(r"<(\w+)>|(\w+)=(.*?)(?=\s+\w+=|\s*<|\s*$)", text, re.S | re.M):
            if tok.group(1):
                if cur_name == "region":
                    self._add(scopes, cur)
                cur_name, cur = tok.group(1), {}
                if cur_name in scopes:
                    scopes[cur_name] = cur
                    for lower in {"global": ("master", "group"), "master": ("group",)}.get(cur_name, ()):
                        scopes[lower] = {}
                continue
            k, v = tok.group(2), tok.group(3).strip()
            if cur_name == "control" and k == "default_path":
                self.default_path = v.replace("\\", "/")
            elif cur is not None:
                cur[k] = v
        if cur_name == "region":
            self._add(scopes, cur)

    def _expand(self, path: Path) -> str:
        out = []
        for line in path.read_text(errors="ignore").splitlines():
            line = re.sub(r"//.*", "", line)
            m = re.match(r"\s*#define\s+(\$\w+)\s+(\S+)", line)
            if m:
                self.defines[m.group(1)] = m.group(2)
                continue
            m = re.match(r'\s*#include\s+"(.+)"', line)
            if m:
                inc = self.base / m.group(1)
                if inc.exists():
                    out.append(self._expand(inc))
                continue
            for k in sorted(self.defines, key=len, reverse=True):
                line = line.replace(k, self.defines[k])
            out.append(line)
        return "\n".join(out)

    def _add(self, scopes, region):
        r = {**scopes["global"], **scopes["master"], **scopes["group"], **region}
        if "sample" not in r or r.get("trigger", "attack") != "attack":
            return
        if any(k.startswith(("sw_", "locc", "hicc", "on_locc")) for k in r):
            return
        if "key" in r:
            r.setdefault("lokey", r["key"]); r.setdefault("hikey", r["key"]); r.setdefault("pitch_keycenter", r["key"])
        p = (self.base / (self.default_path + r["sample"].replace("\\", "/"))).resolve()
        if not p.exists():
            return
        self.regions.append({
            "path": str(p),
            "lokey": _key(r.get("lokey", "0")), "hikey": _key(r.get("hikey", "127")),
            "center": _key(r.get("pitch_keycenter", r.get("lokey", "60"))),
            "lovel": int(r.get("lovel", 1)), "hivel": int(r.get("hivel", 127)),
            "lorand": float(r.get("lorand", 0)), "hirand": float(r.get("hirand", 1)),
            "tune": float(r.get("tune", 0)) / 100 + float(r.get("transpose", 0)),
            "volume": float(r.get("volume", 0)),
            "veltrack": float(r.get("amp_veltrack", 100)) / 100,
            "release": float(r.get("ampeg_release", 0.3)),
        })

    def pick(self, key: int, vel: int, rnd: float) -> dict | None:
        keyed = [r for r in self.regions if r["lokey"] <= key <= r["hikey"]]
        if not keyed:  # 범위 밖 노트는 가장 가까운 키의 샘플을 늘려 쓴다
            near = min(self.regions, key=lambda r: min(abs(key - r["lokey"]), abs(key - r["hikey"])))
            keyed = [r for r in self.regions if r["lokey"] == near["lokey"]]
        c = [r for r in keyed if r["lovel"] <= vel <= r["hivel"]]
        if not c:  # 일부 벨로시티 레이어만 있는 라이브러리: 가장 가까운 레이어를 쓴다
            dist = lambda r: 0 if r["lovel"] <= vel <= r["hivel"] else min(abs(vel - r["lovel"]), abs(vel - r["hivel"]))  # noqa: E731
            best = min(dist(r) for r in keyed)
            c = [r for r in keyed if dist(r) == best]
        rr = [r for r in c if r["lorand"] <= rnd < r["hirand"]]
        return (rr or c)[0]


def render_sfz(inst: Sfz, notes, n_samples: int, max_len_s: float = 8.0) -> np.ndarray:
    buf = np.zeros((n_samples, 2), np.float32)
    rng = random.Random(0)
    for n in notes:
        r = inst.pick(n.pitch, n.velocity, rng.random())
        if r is None:
            continue
        off = int(r.get("offset", 0.0) * SR)
        x = load(r["path"])[off: off + int(max_len_s * SR)]
        x = repitch(x, n.pitch - r["center"] + r["tune"])
        v = n.velocity / 127
        g = (1 - r["veltrack"] + r["veltrack"] * v * v) * 10 ** (r["volume"] / 20)
        place(buf, x, n.start, max(0.03, n.end - n.start), r["release"], g)
    return buf


# ----------------------------------------------------------------------------- 앱 기본 샘플(가벼운 세트)

def lead_in_seconds(path: str) -> float:
    """mp3 앞의 무음(인코더 지연 등)을 건너뛸 시작점. 편집기 sampler.ts의 leadInSeconds와 같은 규칙."""
    x = np.abs(load(path)[:, 0])
    peak = float(x.max()) if len(x) else 0.0
    if peak == 0:
        return 0.0
    idx = int(np.argmax(x >= peak * 0.1))
    return max(0.0, idx / SR - 0.005)


class LightInstrument(Sfz):
    """public/samples/manifest.json의 악기 하나를 Sfz와 같은 region 목록으로 읽는다."""

    def __init__(self, root: Path, name: str):
        man = json.loads((root / "manifest.json").read_text())[name]
        folder = root / man["dir"].split("/", 1)[1]
        self.regions = []
        lovel = 1
        for layer in man["layers"]:
            keys = sorted(int(k) for k in layer["notes"])
            for i, k in enumerate(keys):
                lo = 0 if i == 0 else (keys[i - 1] + k) // 2 + 1
                hi = 127 if i == len(keys) - 1 else (k + keys[i + 1]) // 2
                path = str(folder / layer["notes"][str(k)])
                self.regions.append({
                    "path": path, "offset": lead_in_seconds(path),
                    "lokey": lo, "hikey": hi, "center": k,
                    "lovel": lovel, "hivel": int(layer["maxVel"]), "lorand": 0.0, "hirand": 1.0,
                    "tune": 0.0, "volume": 0.0, "veltrack": 0.6, "release": float(man.get("release", 0.3)),
                })
            lovel = int(layer["maxVel"]) + 1
        if self.regions:
            self.regions[-1]["hivel"] = 127
            top = [r for r in self.regions if r["lovel"] == self.regions[-1]["lovel"]]
            for r in top:
                r["hivel"] = 127


def render_light_drums(root: Path, notes, n_samples: int) -> np.ndarray:
    man = json.loads((root / "manifest.json").read_text())["drums"]
    folder = root / man["dir"].split("/", 1)[1]
    layers = man["layers"]
    buf = np.zeros((n_samples, 2), np.float32)
    for n in notes:
        layer = next((lay for lay in layers if n.velocity <= lay["maxVel"]), layers[-1])
        name = layer["notes"].get(str(n.pitch))
        if name is None:
            continue
        path = str(folder / name)
        off = int(lead_in_seconds(path) * SR)
        place(buf, load(path)[off: off + 4 * SR], n.start, None, 0, 0.35 + 0.65 * n.velocity / 127)
    return buf


def set_studio_dir(path: Path) -> None:
    """스튜디오 샘플 폴더를 바꾼다(데스크톱 앱에서는 사용자가 내려받은 위치)."""
    global SAMPLES, DRUM_DIR, GUITAR_SFZ
    SAMPLES = path
    DRUM_DIR = SAMPLES / "virtuosity_drums" / "Samples" / "mid"
    GUITAR_SFZ = SAMPLES / "karoryfer.emilyguitar" / "emily_clean.sfz"


def studio_available() -> bool:
    return (SAMPLES / KEYS_CANDIDATES["grand"]).exists() and DRUM_DIR.exists()


# ----------------------------------------------------------------------------- 드럼

DRUM_DIR = SAMPLES / "virtuosity_drums" / "Samples" / "mid"
# GM → (폴더, 파일 접두어). ADTOF 출력: kick36 snare38 hihat42 tom45 crash49
DRUM_MAP = {
    35: ("kick", "mid_kick_snon"), 36: ("kick", "mid_kick_snon"),
    37: ("snare", "mid_snare_crossstick"), 38: ("snare", "mid_snare_center"), 40: ("snare", "mid_snare_rimshot"),
    42: ("hh", "mid_hh_closed"), 44: ("hh", "mid_hh_pedal"), 46: ("hh", "mid_hh_open"),
    41: ("ltom", "mid_ltom_center"), 43: ("ltom", "mid_ltom_center"), 45: ("ltom", "mid_ltom_center"),
    47: ("htom", "mid_htom_center"), 48: ("htom", "mid_htom_center"), 50: ("htom", "mid_htom_center"),
    49: ("crash", "mid_crash_crash"), 57: ("crash", "mid_crash_crash"),
    51: ("ride", "mid_ride_ride"), 53: ("ride", "mid_ride_bell"), 59: ("ride", "mid_ride_ride"),
}


def _drum_layers(folder: str, prefix: str) -> list[list[str]]:
    files = sorted((DRUM_DIR / folder).glob(prefix + "_vl*.flac"))
    layers: dict[int, list[str]] = {}
    for f in files:
        m = re.search(r"_vl(\d+)", f.name)
        layers.setdefault(int(m.group(1)), []).append(str(f))
    return [layers[k] for k in sorted(layers)]


def render_drums(notes, n_samples: int) -> np.ndarray:
    buf = np.zeros((n_samples, 2), np.float32)
    cache, rr = {}, {}
    for n in notes:
        if n.pitch not in DRUM_MAP:
            continue
        key = DRUM_MAP[n.pitch]
        if key not in cache:
            cache[key] = _drum_layers(*key)
        layers = cache[key]
        if not layers:
            continue
        li = min(len(layers) - 1, int(n.velocity / 128 * len(layers)))
        rr[key] = rr.get(key, -1) + 1
        f = layers[li][rr[key] % len(layers[li])]
        place(buf, load(f)[: 4 * SR], n.start, None, 0, 0.35 + 0.65 * n.velocity / 127)
    return buf


# ----------------------------------------------------------------------------- 기타 (임시 합성)

def ks_note(freq: float, dur: float, vel: float, seed: int) -> np.ndarray:
    n = int((dur + 0.25) * SR)
    period = max(2, int(SR / freq))
    rng = np.random.default_rng(seed)
    excite = np.zeros(n, np.float64)
    excite[:period] = rng.uniform(-1, 1, period)
    # Karplus-Strong을 IIR로: y[n] = x[n] + 0.5·d·(y[n-P] + y[n-P-1])
    decay = 0.996
    a = np.zeros(period + 2)
    a[0], a[period], a[period + 1] = 1.0, -0.5 * decay, -0.5 * decay
    out = signal.lfilter([1.0], a, excite)
    b, a = signal.butter(2, min(0.99, (2500 + 3000 * vel) / (SR / 2)))
    out = signal.lfilter(b, a, out)
    out = np.tanh(out * 1.8) / 1.8  # 약한 앰프 새추레이션
    return np.stack([out, out], 1).astype(np.float32) * vel


GUITAR_SFZ = SAMPLES / "karoryfer.emilyguitar" / "emily_clean.sfz"


def amp_tone(x: np.ndarray) -> np.ndarray:
    """DI 기타 → 클린 앰프 느낌: 하이패스, 저중역 정리, 프레즌스, 약한 새추레이션, 코러스."""
    x = highpass(x, 90)
    # 300 Hz 근처 탁함 조금 줄이고 2.5 kHz 프레즌스 살짝 올림 (피킹 EQ 근사: 대역 성분 가감)
    sos_mud = signal.butter(2, [220 / (SR / 2), 420 / (SR / 2)], "band", output="sos")
    sos_pre = signal.butter(2, [1800 / (SR / 2), 3500 / (SR / 2)], "band", output="sos")
    x = x - 0.25 * signal.sosfilt(sos_mud, x, axis=0) + 0.35 * signal.sosfilt(sos_pre, x, axis=0)
    # 약한 새추레이션(레벨 정규화 후 tanh, 원래 레벨로 복원)
    g = 0.25 / rms(x)
    x = np.tanh(x * g * 1.6) / (g * 1.6)
    # 캐비닛 고역 롤오프
    x = signal.sosfilt(signal.butter(2, 6500 / (SR / 2), output="sos"), x, axis=0)
    # 코러스: 좌우 다른 위상의 7~11 ms 모듈레이션 딜레이를 섞는다
    n = len(x)
    t = np.arange(n) / SR
    out = x.copy()
    for ch, ph in ((0, 0.0), (1, np.pi / 2)):
        d = (0.009 + 0.002 * np.sin(2 * np.pi * 0.8 * t + ph)) * SR
        idx = np.clip(np.arange(n) - d, 0, n - 1)
        i0 = idx.astype(np.int64)
        fr = (idx - i0).astype(np.float32)
        delayed = x[i0, ch] * (1 - fr) + x[np.minimum(i0 + 1, n - 1), ch] * fr
        out[:, ch] = 0.8 * x[:, ch] + 0.35 * delayed
    return out.astype(np.float32)


def render_guitar(notes, n_samples: int) -> np.ndarray:
    """Karoryfer Emilyguitar(CC0) 샘플. 로컬에 없으면 Karplus-Strong 합성으로 폴백."""
    if GUITAR_SFZ.exists():
        inst = Sfz(GUITAR_SFZ)
        inst.regions = [r for r in inst.regions if "/notes/" in r["path"]]  # 잡음·뮤트 샘플 제외
        if inst.regions:
            return amp_tone(render_sfz(inst, notes, n_samples))
    buf = np.zeros((n_samples, 2), np.float32)
    for i, n in enumerate(notes):
        dur = min(4.0, max(0.05, n.end - n.start))
        x = ks_note(pretty_midi.note_number_to_hz(n.pitch), dur, n.velocity / 127, i)
        place(buf, x, n.start, dur, 0.08, 0.5)
    return buf


# ----------------------------------------------------------------------------- 믹스

def reverb_ir(seconds=1.6, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    env = np.exp(-t * 6.9 / seconds)
    ir = rng.standard_normal((n, 2)).astype(np.float32) * env[:, None]
    b, a = signal.butter(1, 6000 / (SR / 2))
    ir = signal.lfilter(b, a, ir, axis=0)
    ir[: int(0.012 * SR)] = 0  # 프리딜레이
    return (ir / np.sqrt((ir ** 2).sum(0))).astype(np.float32)


def add_reverb(x: np.ndarray, wet: float, ir) -> np.ndarray:
    w = signal.fftconvolve(x, ir, axes=0)[: len(x)].astype(np.float32)
    return x + wet * w


def pan(x: np.ndarray, p: float) -> np.ndarray:
    th = (p + 1) * np.pi / 4
    return x * np.array([np.cos(th), np.sin(th)], np.float32) * np.sqrt(2)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-9)


def highpass(x, hz):
    sos = signal.butter(2, hz / (SR / 2), "high", output="sos")
    return signal.sosfilt(sos, x, axis=0).astype(np.float32)


# ----------------------------------------------------------------------------- 음색 맞추기

KEYS_CANDIDATES = {
    "grand": "salamander_v3/extracted/SalamanderGrandPianoV3_44.1khz16bit/SalamanderGrandPianoV3.sfz",
    "wurlitzer": "gregsullivan_epianos/Wurlitzer EP200/Wurlitzer EP200.sfz",
    "cp80": "gregsullivan_epianos/CP80/CP80.sfz",
    "pianet": "gregsullivan_epianos/Pianet T/Pianet T.sfz",
}
BASS_CANDIDATES = {
    "fashionbass_clean": "karoryfer.fashionbass/fashionbass_clean.sfz",
    "fashionbass": "karoryfer.fashionbass/fashionbass.sfz",
    "double_bass_pizz": "dsmolken.double-bass/d_smolken_rubner_bass_pizz.sfz",
}
# 음색 후보는 전사기가 판정한 GM 악기 계열 안에서만 고른다(소리 유사도만 보면 직캠의 둔탁한 일렉 베이스에
# 업라이트가 골라지는 일이 생긴다 — 2026-11-20 데모에서 실제로 발생).
def keys_family(prog: int) -> list[str]:
    if prog == 2:
        return ["cp80", "grand"]          # Electric Grand
    if prog in (4, 5):
        return ["wurlitzer", "pianet", "cp80"]  # Electric Piano 1/2 (Rhodes 샘플은 없음)
    return ["grand"]                    # Acoustic Grand/Bright/Honky-tonk, 하프시코드·클라비 폴백


def bass_family(prog: int) -> list[str]:
    if prog == 32:
        return ["double_bass_pizz"]       # Acoustic Bass
    return ["fashionbass_clean", "fashionbass"]  # Finger/Pick/Fretless/Slap/Synth → 일렉


THIRD_OCT = 1000 * 2 ** (np.arange(-17, 14) / 3)


def _mono(x):
    return x.mean(1) if x.ndim > 1 else x


def ltas_db(x: np.ndarray) -> np.ndarray:
    f, P = signal.welch(_mono(x), SR, nperseg=8192)
    b = [P[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].mean() for c in THIRD_OCT]
    return 10 * np.log10(np.array(b) + 1e-20)


def eq_gains(x: np.ndarray, target: np.ndarray, strength: float, max_db: float, top_cut_db: float = 3.0):
    """x의 장기 평균 스펙트럼을 target 쪽으로 strength만큼 옮기는 1/3 옥타브 게인(dB).
    10 kHz 위는 최대 top_cut_db까지만 깎는다(폰·AAC 고역 손실은 따라가지 않는다)."""
    d = ltas_db(target) - ltas_db(x)
    d = d - np.average(d[(THIRD_OCT > 60) & (THIRD_OCT < 16000)])
    d = np.convolve(d, np.ones(3) / 3, mode="same")
    g = np.clip(d * strength, -max_db, max_db)
    return np.where(THIRD_OCT > 10000, np.maximum(g, -top_cut_db), g)


def match_eq(x: np.ndarray, target: np.ndarray, strength: float, max_db: float, top_cut_db: float = 3.0):
    g = eq_gains(x, target, strength, max_db, top_cut_db)
    return apply_eq(x, g), g


def apply_eq(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    """선형위상 FIR로 1/3 옥타브 게인 적용. 전체 레벨은 유지."""
    freqs = np.concatenate([[0], THIRD_OCT[THIRD_OCT < SR / 2], [SR / 2]])
    gg = np.concatenate([[g[0]], g[THIRD_OCT < SR / 2], [g[THIRD_OCT < SR / 2][-1]]])
    fir = signal.firwin2(4095, freqs / (SR / 2), 10 ** (gg / 20)).astype(np.float32)
    y = signal.fftconvolve(x, fir[:, None], axes=0)[len(fir) // 2: len(fir) // 2 + len(x)].astype(np.float32)
    return y * (rms(x) / rms(y))


def timbre_similarity(cand: np.ndarray, target: np.ndarray) -> float:
    """EQ로 맞춘 뒤에도 남는 음색 차이: 프레임별 로그 멜 스펙트럼 상관(대상이 울리는 프레임만)."""
    import librosa

    c, _ = match_eq(cand, target, 1.0, 12.0, 12.0)
    sr = 22050
    m = lambda x: np.log(librosa.feature.melspectrogram(y=signal.resample_poly(_mono(x), 1, 2), sr=sr, n_mels=64,  # noqa: E731
                                                          hop_length=512, fmin=40) + 1e-6)
    A, B = m(c), m(target)
    n = min(A.shape[1], B.shape[1])
    A, B = A[:, :n], B[:, :n]
    act = B.mean(0) > np.percentile(B.mean(0), 40)
    A = A - A.mean(0)
    B = B - B.mean(0)
    cos = (A * B).sum(0) / (np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0) + 1e-9)
    return float(cos[act].mean())


# Sounds a pitched track can be played with (names match the app's editor sample keys).
SOUNDS = ("piano", "electric_piano", "guitar", "electric_bass", "upright_bass", "strings", "pad")


def default_sound(program: int) -> str:
    """GM program -> sound. Nothing is dropped: families without their own samples go to keys or pad."""
    if program in (4, 5):
        return "electric_piano"
    if program < 8:
        return "piano"
    if program < 24:  # chromatic percussion, organ
        return "electric_piano"
    if program < 32:
        return "guitar"
    if program == 32:
        return "upright_bass"
    if program < 40:
        return "electric_bass"
    if program < 52:  # strings, ensembles
        return "strings"
    if program < 56 or 80 <= program < 104:  # voices, synth leads and pads
        return "pad"
    if program < 80:  # brass, reeds, pipes
        return "strings"
    return "piano"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pitched", required=True)
    ap.add_argument("--drums", required=True)
    ap.add_argument("--vocals", required=True)
    ap.add_argument("--ref", required=True, help="원본 믹스(보컬:반주 비율 기준)")
    ap.add_argument("--ref-accomp", required=True, help="원본 반주(분리 스템 합)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stems", help="원본 분리 스템 폴더(bass/other/drums.wav) — 주면 음색 맞추기")
    ap.add_argument("--tone-strength", type=float, default=0.6)
    ap.add_argument("--tone-max-db", type=float, default=6.0)
    ap.add_argument("--studio-samples", help="스튜디오 샘플 폴더. 빈 값이면 앱 기본 샘플만 쓴다(생략 시 data/raw/samples_src)")
    ap.add_argument("--light-samples", default=str(ROOT / "public" / "samples"), help="앱 기본 샘플 폴더(manifest.json)")
    ap.add_argument("--sounds", default="", help='트랙별 소리 지정 JSON {"<track index>": "piano"|...|"off"}')
    a = ap.parse_args()
    if a.studio_samples is not None:  # given (even empty): only that folder counts; empty = app samples only
        set_studio_dir(Path(a.studio_samples) if a.studio_samples else Path("/nonexistent"))
    light = None if studio_available() else Path(a.light_samples)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    vocals = load(a.vocals)
    n = len(vocals)
    pm = pretty_midi.PrettyMIDI(a.pitched)
    # Every pitched track gets a sound. The default comes from its GM program (the transcriber's guess,
    # often wrong: keys can come out as "guitar" or "voice"), and --sounds can override it per track.
    overrides = json.loads(a.sounds) if a.sounds else {}
    parts, progs, track_info = {}, {}, []
    for index, inst in enumerate(pm.instruments):
        if inst.is_drum:
            continue
        sound = overrides.get(str(index)) or default_sound(int(inst.program))
        track_info.append({"index": index, "name": inst.name, "program": int(inst.program),
                           "notes": len(inst.notes), "sound": sound})
        if sound == "off" or sound not in SOUNDS:
            continue
        parts.setdefault(sound, []).extend(inst.notes)
        if len(inst.notes) > len(progs.get(sound, (0, []))[1]):
            progs[sound] = (int(inst.program), inst.notes)
    progs = {r: v[0] for r, v in progs.items()}
    stems = Path(a.stems) if a.stems else None
    light_root = Path(a.light_samples)
    tone = {"tracks": track_info}
    tracks = {}
    other_target = load(str(stems / "other.wav"))[:n] if stems else None
    bass_target = load(str(stems / "bass.wav"))[:n] if stems else None

    def pick(candidates, names, notes, target):
        """Studio pack: the candidate that sounds closest to the original stem (or the first one)."""
        if target is None or len(names) == 1:
            return names[0], None
        scores = {k: timbre_similarity(render_sfz(Sfz(SAMPLES / candidates[k]), notes, n), target) for k in names}
        return max(scores, key=scores.get), {k: round(v, 4) for k, v in scores.items()}

    for sound, notes in parts.items():
        if sound == "guitar":
            tracks[sound] = render_guitar(notes, n)
        elif sound in ("strings", "pad"):  # only the app set has these
            tracks[sound] = render_sfz(LightInstrument(light_root, sound), notes, n)
            tone[sound] = {"choice": f"app:{sound}"}
        elif light is not None:
            tracks[sound] = render_sfz(LightInstrument(light, sound), notes, n)
            tone[sound] = {"choice": f"app:{sound}"}
        elif sound in ("piano", "electric_piano"):
            names = ["grand"] if sound == "piano" else ["wurlitzer", "pianet", "cp80"]
            best, scores = pick(KEYS_CANDIDATES, names, notes, other_target)
            tone[sound] = {"gm_program": progs[sound], "choice": best, "similarity": scores}
            tracks[sound] = render_sfz(Sfz(SAMPLES / KEYS_CANDIDATES[best]), notes, n)
        else:  # electric_bass / upright_bass
            names = ["double_bass_pizz"] if sound == "upright_bass" else ["fashionbass_clean", "fashionbass"]
            best, scores = pick(BASS_CANDIDATES, names, notes, bass_target)
            tone[sound] = {"gm_program": progs[sound], "choice": best, "similarity": scores}
            tracks[sound] = render_sfz(Sfz(SAMPLES / BASS_CANDIDATES[best]), notes, n)
    dm = pretty_midi.PrettyMIDI(a.drums)
    drum_notes = [x for i in dm.instruments if i.is_drum for x in i.notes]
    if overrides.get("drums_snare") == "rim":  # the transcriber's "snare" is a rim click in this song
        for note in drum_notes:
            if note.pitch in (38, 40):
                note.pitch = 37
    tone["drums_snare"] = overrides.get("drums_snare", "snare")
    tracks["drums"] = render_light_drums(light, drum_notes, n) if light is not None else render_drums(drum_notes, n)

    if stems:  # EQ로 소리 성격을 원본 스템 쪽으로(부분 적용)
        targets = {"electric_bass": "bass.wav", "upright_bass": "bass.wav", "drums": "drums.wav"}
        def gap(x, t):  # 장기 평균 스펙트럼 차이(dB, 60 Hz~10 kHz 평균 절댓값, 레벨 무관)
            d = ltas_db(t) - ltas_db(x)
            w = (THIRD_OCT > 60) & (THIRD_OCT < 10000)
            return round(float(np.abs(d[w] - d[w].mean()).mean()), 2)

        for r, f in targets.items():
            if r in tracks:
                tgt = load(str(stems / f))[:n]
                g0 = gap(tracks[r], tgt)
                tracks[r], g = match_eq(tracks[r], tgt, a.tone_strength, a.tone_max_db)
                tone.setdefault(r, {}).update(eq_db=np.round(g, 1).tolist(), spectral_gap_db=[g0, gap(tracks[r], tgt)])
        # 건반+기타는 같은 'other' 스템을 공유하므로 둘의 합으로 곡선 하나를 구해 둘 다에 적용
        keys_gtr = [r for r in ("piano", "electric_piano", "guitar", "strings", "pad") if r in tracks]
        if keys_gtr:
            tgt = load(str(stems / "other.wav"))[:n]
            summ = sum(tracks[r] for r in keys_gtr)
            g = eq_gains(summ, tgt, a.tone_strength, a.tone_max_db)
            g0 = gap(summ, tgt)
            for r in keys_gtr:
                tracks[r] = apply_eq(tracks[r], g)
            tone["keys_guitar"] = {"eq_db": np.round(g, 1).tolist(),
                                   "spectral_gap_db": [g0, gap(sum(tracks[r] for r in keys_gtr), tgt)]}
        (out / "tone_report.json").write_text(json.dumps(tone, indent=1))

    # 트랙 밸런스: 원본 스템이 아니라 고정 믹스 레벨(dBFS RMS 목표)로 맞춘다
    target_db = {"drums": -20, "electric_bass": -21, "upright_bass": -21, "piano": -24, "electric_piano": -24,
                 "guitar": -27, "strings": -27, "pad": -28}
    pans = {"drums": 0.0, "electric_bass": 0.0, "upright_bass": 0.0, "piano": -0.25, "electric_piano": -0.2,
            "guitar": 0.3, "strings": 0.2, "pad": -0.1}
    wets = {"drums": 0.12, "electric_bass": 0.0, "upright_bass": 0.05, "piano": 0.25, "electric_piano": 0.2,
            "guitar": 0.2, "strings": 0.3, "pad": 0.3}
    ir = reverb_ir()
    bus = np.zeros((n, 2), np.float32)
    for name, x in tracks.items():
        x = x * (10 ** (target_db[name] / 20) / rms(x))
        x = pan(x, pans[name])
        x = add_reverb(x, wets[name], ir)
        sf.write(out / f"{name}.wav", x, SR)
        bus += x

    # 보컬:반주 비율은 원본과 같게 유지
    ref_ratio = rms(load(a.vocals)) / rms(load(a.ref_accomp))
    v = highpass(vocals, 90)
    v = add_reverb(v, 0.15, ir)
    v = v * (ref_ratio * rms(bus) / rms(v))
    sf.write(out / "vocals.wav", v, SR)
    sf.write(out / "accomp.wav", bus, SR)

    mix = bus + v
    # 간단한 마스터: -14 dBFS RMS 근처로 맞추고 소프트 리미트
    mix = mix * (10 ** (-14 / 20) / rms(mix))
    mix = np.tanh(mix * 1.1) / 1.1
    mix = mix / max(1.0, float(np.abs(mix).max()) / 0.98)
    sf.write(out / "studio_mix.wav", mix, SR)
    (out / "tone_report.json").write_text(json.dumps(tone, indent=1))
    print(json.dumps({"tracks": list(tracks), "parts": track_info, "seconds": round(n / SR, 1),
                      "out": str(out / "studio_mix.wav"), "samples": "app" if light is not None else "studio"}))


if __name__ == "__main__":
    main()
