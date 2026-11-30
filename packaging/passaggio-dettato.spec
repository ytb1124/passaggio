# dettato transcription worker for the desktop app (2026-11-30).
# dettato's torch/numpy versions differ from the main sidecar, so it ships as its own PyInstaller
# onedir next to dist/passaggio-backend, like passaggio-adtof. The frozen pipeline calls it when
# .venv-dettato is not available. dettato code and weights are Apache-2.0 (github.com/kobimusic/dettato).
# The four weight repos are copied from the local Hugging Face cache, so the app never downloads them.
# Build with:
#   .venv-dettato/bin/python -m PyInstaller packaging/passaggio-dettato.spec --noconfirm --clean

import shutil
from pathlib import Path

from PyInstaller.building.build_main import Analysis, COLLECT, EXE, PYZ
from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve().parent
HUB = Path.home() / ".cache/huggingface/hub"

datas, binaries, hiddenimports = [], [], []
for package in ("dettato", "safetensors", "soundfile", "soxr", "mido", "pretty_midi", "scipy"):
    try:
        package_datas, package_binaries, package_hiddenimports = collect_all(package)
    except Exception:
        continue
    datas.extend(package_datas)
    binaries.extend(package_binaries)
    hiddenimports.extend(package_hiddenimports)

# The cache stores files as symlinks to hashed blobs; copy them under their real names first.
STAGE = ROOT / "build" / "dettato-weights"
for repo in ("dettato", "dettato-evidence", "dettato-grouper", "dettato-drums"):
    snapshots = sorted((HUB / f"models--kobimusic--{repo}" / "snapshots").glob("*"))
    if not snapshots:
        raise SystemExit(f"dettato weights missing from the Hugging Face cache: kobimusic/{repo}")
    (STAGE / repo).mkdir(parents=True, exist_ok=True)
    for file in snapshots[-1].iterdir():
        shutil.copyfile(file.resolve(), STAGE / repo / file.name)
    datas.append((str(STAGE / repo), f"models/dettato-weights/{repo}"))

a = Analysis(
    [str(ROOT / "backend" / "scripts" / "dettato_transcribe.py")],
    pathex=[str(ROOT / "backend" / "scripts")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tensorflow", "IPython", "jupyter", "matplotlib"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="passaggio-dettato", console=True, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="passaggio-dettato")
