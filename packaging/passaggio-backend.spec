# Apple Silicon development sidecar for Passaggio.
# Build with:
#   .venv-backend/bin/python -m PyInstaller packaging/passaggio-backend.spec

from pathlib import Path

from PyInstaller.building.build_main import Analysis, COLLECT, EXE, PYZ
from PyInstaller.utils.hooks import collect_all, collect_submodules


ROOT = Path(SPECPATH).resolve().parent
BACKEND = ROOT / "backend"

datas = [
    (str(BACKEND / "scripts"), "backend/scripts"),
]
binaries = []
hiddenimports = [
    "backend.cli",
    "backend.pipeline",
    "transkun.transcribe",
    "demucs.separate",
    "basic_pitch.predict",
    "beat_this.inference",
]

# These packages use dynamic imports and/or ship native libraries and model data.
# collect_all keeps the spec resilient to small upstream package layout changes.
for package in (
    "torch",
    "torchaudio",
    "demucs",
    "transkun",
    "basic_pitch",
    "librosa",
    "scipy",
    "sklearn",
    "joblib",
    "soundfile",
    "soxr",
    "resampy",
    "pretty_midi",
    "mido",
    "numba",
    "llvmlite",
    "beat_this",
    "dettato",
    "rotary_embedding_torch",
    "einops",
    "pedalboard",  # VST3 instruments (GPL-3.0); Audio Units go through dist/passaggio-au-render
):
    package_datas, package_binaries, package_hiddenimports = collect_all(package)
    datas.extend(package_datas)
    binaries.extend(package_binaries)
    hiddenimports.extend(package_hiddenimports)

# A few optional backends are loaded by name at runtime.
for package in ("torch", "torchaudio", "demucs", "transkun", "basic_pitch"):
    hiddenimports.extend(collect_submodules(package))

# Beat This! checkpoint for the opt-in beat grid (offline). Downloaded once by beat_this into the
# torch hub cache; required so the desktop app never fetches it at runtime.
beat_this_ckpt = Path.home() / ".cache/torch/hub/checkpoints/beat_this-final0.ckpt"
if not beat_this_ckpt.exists():
    raise SystemExit(f"Beat This! checkpoint missing: {beat_this_ckpt}")
datas.append((str(beat_this_ckpt), "models"))

# dettato (Apache-2.0) runs inside this sidecar on its torch (2026-11-30: same notes as its own venv on
# 3/3 test clips), so it does not need a second torch. Its four weight repos are copied from the local
# Hugging Face cache under their real names (the cache stores symlinks to hashed blobs) and loaded via
# DETTATO_WEIGHTS (backend/scripts/dettato_transcribe.py). Needs `pip install --no-deps dettato==2.0.0`
# in .venv-backend.
import shutil

dettato_stage = ROOT / "build" / "dettato-weights"
for repo in ("dettato", "dettato-evidence", "dettato-grouper", "dettato-drums"):
    snapshots = sorted((Path.home() / ".cache/huggingface/hub" / f"models--kobimusic--{repo}" / "snapshots").glob("*"))
    if not snapshots:
        raise SystemExit(f"dettato weights missing from the Hugging Face cache: kobimusic/{repo}")
    (dettato_stage / repo).mkdir(parents=True, exist_ok=True)
    for file in snapshots[-1].iterdir():
        shutil.copyfile(file.resolve(), dettato_stage / repo / file.name)
    datas.append((str(dettato_stage / repo), f"models/dettato-weights/{repo}"))

# Demucs resolves HT-Demucs through the Hugging Face cache. Include the cache
# files as regular files so the sidecar can run offline without relying on a
# user's home-directory cache. The cache is optional during development; if it
# is absent, Demucs keeps its existing download behavior.
demucs_cache = Path.home() / ".cache/huggingface/hub/models--adefossez--HTDemucs"
demucs_snapshot = "cbc8a9b1a87023b7fd74e7b3412e6321c0eab003"
snapshot_dir = demucs_cache / "snapshots" / demucs_snapshot
required_demucs_files = [snapshot_dir / "htdemucs.yaml", snapshot_dir / "955717e8.safetensors"]
if not all(path.exists() for path in required_demucs_files):
    raise SystemExit(
        "Bundled HT-Demucs cache is incomplete. Build requires the local model "
        f"snapshot at {snapshot_dir}."
    )
for source in required_demucs_files:
    datas.append(
        (
            str(source),
            f"models/huggingface/hub/models--adefossez--HTDemucs/snapshots/{demucs_snapshot}",
        )
    )
refs_main = demucs_cache / "refs" / "main"
if refs_main.exists():
    datas.append(
        (
            str(refs_main),
            "models/huggingface/hub/models--adefossez--HTDemucs/refs",
        )
    )

# HT-Demucs 6-stem (guitar/piano/other split) for the studio version's extra-part step (2026-12-01).
demucs6_cache = Path.home() / ".cache/huggingface/hub/models--adefossez--HTDemucs-6s"
demucs6_snapshot = "3c5ee475be622df764938de97e4281a7b07ffa58"
demucs6_dir = demucs6_cache / "snapshots" / demucs6_snapshot
demucs6_files = [demucs6_dir / "htdemucs_6s.yaml", demucs6_dir / "5c90dfd2.safetensors"]
if not all(path.exists() for path in demucs6_files):
    raise SystemExit(f"Bundled HT-Demucs 6s cache is incomplete. Build requires {demucs6_dir}.")
for source in demucs6_files:
    datas.append((str(source), f"models/huggingface/hub/models--adefossez--HTDemucs-6s/snapshots/{demucs6_snapshot}"))
if (demucs6_cache / "refs" / "main").exists():
    datas.append((str(demucs6_cache / "refs" / "main"), "models/huggingface/hub/models--adefossez--HTDemucs-6s/refs"))

# Avoid duplicate entries introduced by collect_all + collect_submodules.
datas = list(dict.fromkeys(datas))
binaries = list(dict.fromkeys(binaries))
hiddenimports = sorted(set(hiddenimports))

analysis = Analysis(
    [str(BACKEND / "cli.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter"],
    noarchive=False,
)

pyz = PYZ(analysis.pure)
exe = EXE(
    pyz,
    analysis.scripts,
    [],
    name="passaggio-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    exclude_binaries=True,
)

COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="passaggio-backend",
)
