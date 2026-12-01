"""피아노 입력 비교(원본 믹스 vs 4스템 other vs 6스템 piano). 사전 등록: eval/PIANO_SOURCE_REPORT.md

사용법(.venv-backend, 무거우니 nice -n 15 / OMP_NUM_THREADS=2):
  python eval/heldout/piano_source.py prep    # data/piano_source/<곡>/{mix.wav, gt.json} + 정렬 점검
  python eval/heldout/piano_source.py run     # 분리(캐시) + 세 경로 피아노 모드 전사(캐시)
  python eval/heldout/piano_source.py score   # 곡별 F1 + 5초 블록 부트스트랩 micro F1 차이 CI
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import pretty_midi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))
import round4_general as r4  # noqa: E402
import run_heldout as rh  # noqa: E402
import score  # noqa: E402

SRC = r4.SRC
DATA = rh.DATA / "piano_source"
RUNS = rh.RUNS / "piano_source"
SEG = r4.SEG
SYSTEMS = ("A_mix", "B_other4", "C_piano6")


def songs() -> list[str]:
    return sorted(p.name for p in SRC.iterdir() if p.is_dir() and (p / "piano.mid").exists())


def gt_piano(song: str) -> list:
    out = []
    for inst in pretty_midi.PrettyMIDI(str(SRC / song / "piano.mid")).instruments:
        out += [(n.start, n.end, n.pitch) for n in inst.notes]
    return sorted(out)


def cmd_prep(a) -> int:
    rows = []
    for g in songs():
        d = DATA / g
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "mix.wav").exists():
            shutil.copy(SRC / g / "mix.wav", d / "mix.wav")
        ref = gt_piano(g)
        y, sr = librosa.load(d / "mix.wav", sr=22050)
        hop = 220
        env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        imp = np.zeros_like(env)
        for s, _, _ in ref:
            k = int(round(s * sr / hop))
            if k < len(imp):
                imp[k] = 1.0
        lags = range(-20, 21)
        sc = [float(np.dot(imp[max(0, -L):len(imp) - max(0, L)], env[max(0, L):len(env) - max(0, -L)])) for L in lags]
        lag = list(lags)[int(np.argmax(sc))] * hop / sr
        shift = lag if abs(lag) > 0.020 else 0.0
        gt = rh._dedupe_notes([(s + shift, e + shift, p) for s, e, p in ref if s + shift >= rh.IGNORE_HEAD])
        (d / "gt.json").write_text(json.dumps(gt))
        rows.append({"song": g, "duration": round(len(y) / sr, 2), "n_ref": len(gt),
                     "align_lag_s": round(lag, 3), "shift_applied_s": round(shift, 3)})
        print(rows[-1], flush=True)
    (DATA / "manifest.json").write_text(json.dumps(rows, indent=1))
    return 0


def _separate(mix: Path, model: str) -> Path:
    out = RUNS / "stems" / model / mix.parent.name
    if not any(out.glob("*.wav")):
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "backend/scripts/demucs_separate.py"), str(mix), str(out),
                        "--model", model, "--device", os.environ.get("DEMUCS_DEVICE", "mps")],
                       check=True, capture_output=True, text=True)
    return out


def est_path(system: str, g: str) -> Path:
    return RUNS / system / g / "piano_transkun_sustain.mid"


def cmd_run(a) -> int:
    from backend import pipeline

    for g in songs():
        mix = DATA / g / "mix.wav"
        for system in SYSTEMS:
            dest = est_path(system, g)
            if dest.exists():
                continue
            if system == "A_mix":
                audio = mix
            elif system == "B_other4":
                audio = _separate(mix, "htdemucs") / "other.wav"
            else:
                audio = _separate(mix, "htdemucs_6s") / "piano.wav"
            dest.parent.mkdir(parents=True, exist_ok=True)
            pipeline.run_piano_mode(audio, dest.parent)
            print(system, g, "ok", flush=True)
    return 0


def cmd_score(a) -> int:
    man = {r["song"]: r for r in json.loads((DATA / "manifest.json").read_text())}
    per = {s: {} for s in SYSTEMS}
    segs = {s: {} for s in SYSTEMS}
    for g in songs():
        ref = [tuple(x) for x in json.loads((DATA / g / "gt.json").read_text())]
        nseg = int(np.ceil(man[g]["duration"] / SEG))
        for s in SYSTEMS:
            est = [x for x in rh._notes(est_path(s, g)) if x[0] >= rh.IGNORE_HEAD]
            counts, ntp = r4._match_counts(ref, est)
            p, r, f1, _ = score.mir_eval_metrics(ref, est)
            tot = np.sum([v for v in counts.values()], axis=0)
            assert int(tot[0]) == ntp and abs(r4.f1_of(tot) - f1) < 1e-9, (g, s)
            per[s][g] = {"f1": f1, "precision": p, "recall": r, "n_ref": len(ref), "n_est": len(est)}
            for k in range(nseg + 1):
                segs[s][(g, k)] = counts.get(k, [0, 0, 0])
    keys = sorted(segs[SYSTEMS[0]])
    arr = {s: np.array([segs[s][k] for k in keys]) for s in SYSTEMS}
    keep = arr[SYSTEMS[0]][:, 0] + arr[SYSTEMS[0]][:, 2] > 0
    arr = {s: v[keep] for s, v in arr.items()}
    n = int(keep.sum())
    idx = np.random.default_rng(0).integers(0, n, size=(10000, n))
    micro = {s: r4.f1_of(arr[s].sum(0)) for s in SYSTEMS}
    boot = {s: np.array([r4.f1_of(arr[s][i].sum(0)) for i in idx]) for s in SYSTEMS}

    def diff(x, y):
        d = boot[x] - boot[y]
        return {"diff": micro[x] - micro[y], "ci": [float(v) for v in np.percentile(d, [2.5, 97.5])]}

    table = {s: {"micro_f1": micro[s], "ci": [float(v) for v in np.percentile(boot[s], [2.5, 97.5])],
                 "per_song": per[s]} for s in SYSTEMS}
    diffs = {"A-B": diff("A_mix", "B_other4"), "C-B": diff("C_piano6", "B_other4"), "A-C": diff("A_mix", "C_piano6")}
    verdict = "P1" if diffs["A-B"]["ci"][0] > 0 else "P2" if diffs["A-B"]["ci"][1] < 0 else "P3"
    out = {"n_segments": n, "table": table, "diffs": diffs, "verdict": verdict}
    (RUNS / "results.json").write_text(json.dumps(out, indent=1))
    print(f"구간 {n}개\n| 경로 | micro F1 [95% CI] | " + " | ".join(songs()) + " |")
    print("|---|---|" + "---|" * len(songs()))
    for s in SYSTEMS:
        t = table[s]
        print(f"| {s} | {t['micro_f1']:.4f} [{t['ci'][0]:.3f}, {t['ci'][1]:.3f}] | "
              + " | ".join(f"{t['per_song'][g]['f1']:.3f}" for g in songs()) + " |")
    for k, v in diffs.items():
        print(f"{k}: {v['diff']:+.4f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    print("verdict", verdict)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("prep", "run", "score"):
        sub.add_parser(c)
    a = ap.parse_args()
    return {"prep": cmd_prep, "run": cmd_run, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
