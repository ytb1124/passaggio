"""Shared audio-to-MIDI pipelines for the web API and desktop CLI.

This module deliberately contains no FastAPI or HTTP-specific code.  Every
pipeline receives local paths and returns local paths so callers can decide
whether to expose those results over HTTP or through a desktop sidecar.
"""

from __future__ import annotations

import contextvars
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable


if getattr(sys, "frozen", False):
    # PyInstaller onedir places Python modules and bundled data under _MEIPASS.
    BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
else:
    BASE_DIR = Path(__file__).resolve().parent.parent
_VENV_BIN = BASE_DIR / ".venv-backend" / "bin"

ProgressCallback = Callable[[int, str], None]

SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "transkun_audio_sustain.py"
BASS_HYBRID_SCRIPT_PATH = (
    BASE_DIR / "backend" / "scripts" / "bass_basicpitch_audio_hybrid.py"
)
DEMUCS_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "demucs_separate.py"
DRUM_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "drum_audio_to_midi.py"
YOURMT3_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "yourmt3_transcribe.py"
ADTOF_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "adtof_transcribe.py"
DETTATO_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "dettato_transcribe.py"
DRUM_VELOCITY_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "drum_velocity.py"
BEAT_GRID_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "beat_grid.py"
MUSIC_CONTEXT_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "music_context.py"
STUDIO_RENDER_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "studio_render.py"
PLUGIN_HOST_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "plugin_host.py"
PITCH_BEND_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "bass_pitch_bend.py"
NOTE_VELOCITY_SCRIPT_PATH = BASE_DIR / "backend" / "scripts" / "note_velocity.py"
# 피치 벤드 f0 추출기(eval/heldout/pitchbend_eval.py 홀드아웃 결과로 선택). 환경변수로 바꿀 수 있다.
PITCH_BEND_METHOD = os.environ.get("PITCH_BEND_METHOD", "pyin")


def _py() -> str:
    """Return the project Python interpreter when the venv is available."""
    venv_py = _VENV_BIN / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def _venv_exe(name: str) -> str:
    """Resolve a console script without relying on the caller's PATH."""
    for candidate in (_VENV_BIN / name, Path(_py()).parent / name):
        if candidate.exists():
            return str(candidate)
    return shutil.which(name) or name


def _isolated_py(venv_name: str) -> str | None:
    """YourMT3/ADTOF처럼 의존성이 충돌하는 모델용 격리 venv 인터프리터."""
    candidate = BASE_DIR / venv_name / "bin" / "python"
    return str(candidate) if candidate.exists() else None


def _script_cmd(script: Path, *args: str) -> list[str]:
    """Run a pipeline helper through the current interpreter."""
    return [_py(), str(script), *args]


def _tool_cmd(name: str, *args: str) -> list[str]:
    """Run a console-script dependency in both venv and frozen modes."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--passaggio-tool", name, *args]
    return [_venv_exe(name), *args]


def _basic_pitch_cmd(*args: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--passaggio-tool", "basic_pitch", *args]
    exe = _venv_exe("basic-pitch")
    if Path(exe).exists() or shutil.which("basic-pitch"):
        return [exe, *args]
    return [_py(), "-m", "basic_pitch", *args]


class JobCancelled(Exception):
    """The user cancelled the job. Not a CalledProcessError/OSError, so no fallback engine runs."""


class CancelToken:
    """Running worker processes of one job; cancel() kills each one's whole process group."""

    def __init__(self) -> None:
        self.cancelled = False
        self._procs: set[subprocess.Popen] = set()
        self._lock = threading.Lock()

    def add(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.add(proc)
            cancelled = self.cancelled
        if cancelled:
            _kill_group(proc)

    def discard(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.discard(proc)

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
            procs = list(self._procs)
        for proc in procs:
            _kill_group(proc)


def _kill_group(proc: subprocess.Popen, grace: float = 3.0) -> None:
    """SIGTERM the worker's process group (it runs in its own session), SIGKILL after a grace period."""

    def send(sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    send(signal.SIGTERM)

    def finish() -> None:
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        send(signal.SIGKILL)  # also reaches grandchildren that outlived their parent

    threading.Thread(target=finish, daemon=True).start()


# The web API runs each job in its own thread and sets a token there; the CLI uses the process-wide one.
_CURRENT_TOKEN: contextvars.ContextVar[CancelToken | None] = contextvars.ContextVar("passaggio_job", default=None)
PROCESS_TOKEN = CancelToken()


def use_cancel_token(token: CancelToken) -> None:
    _CURRENT_TOKEN.set(token)


def current_cancel_token() -> CancelToken:
    return _CURRENT_TOKEN.get() or PROCESS_TOKEN


def check_cancelled() -> None:
    if current_cancel_token().cancelled:
        raise JobCancelled("Cancelled.")


def _emit(progress: ProgressCallback | None, value: int, status: str) -> None:
    check_cancelled()
    if progress is not None:
        progress(value, status)


def _run(command: list[str], timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    """Run a worker command and keep its normal logs off the JSON stdout.

    The worker gets its own session so a cancel can stop it with everything it started.
    """
    token = current_cancel_token()
    check_cancelled()
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    token.add(proc)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(proc, grace=1.0)
        proc.communicate()
        token.discard(proc)
        raise RuntimeError(f"Timed out after {timeout:.0f} s.") from None
    except BaseException:
        _kill_group(proc, grace=1.0)
        raise
    finally:
        token.discard(proc)
    if token.cancelled:
        raise JobCancelled("Cancelled.")
    completed = subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)
    if proc.returncode != 0:
        if stdout:
            print(stdout, file=sys.stderr, end="")
        if stderr:
            print(stderr, file=sys.stderr, end="")
        raise subprocess.CalledProcessError(proc.returncode, command, stdout, stderr)
    if completed.stdout:
        print(completed.stdout, file=sys.stderr, end="")
    if completed.stderr:
        print(completed.stderr, file=sys.stderr, end="")
    return completed


def _find_midi_in_dir(directory: Path) -> Path | None:
    midi_files = list(directory.glob("*.mid")) + list(directory.glob("*.midi"))
    if not midi_files:
        return None
    midi_files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return midi_files[0]


def _last_json_line(stdout: str) -> dict:
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    return {}


def run_piano_mode(
    input_audio: Path,
    output_dir: Path,
    progress: ProgressCallback | None = None,
) -> dict:
    raw_midi = output_dir / "piano_transkun_raw.mid"
    sustain_midi = output_dir / "piano_transkun_sustain.mid"

    _emit(progress, 10, "Uploaded audio.")
    _emit(progress, 25, "Running Transkun piano transcription...")
    _run(_tool_cmd("transkun", str(input_audio), str(raw_midi)))

    _emit(progress, 75, "Repairing sustain with original audio...")
    _run(_script_cmd(SCRIPT_PATH, str(input_audio), str(raw_midi), str(sustain_midi)))

    if not sustain_midi.exists():
        raise RuntimeError(f"Piano MIDI was not created: {sustain_midi}")

    return {
        "midiPath": str(sustain_midi.resolve()),
        "midiFileName": sustain_midi.name,
        "mode": "piano",
    }


def _try_yourmt3(
    input_audio: Path,
    output_dir: Path,
    progress: ProgressCallback | None,
    mode: str,
) -> dict | None:
    """YourMT3+로 전사한다. 격리 venv/모델이 없거나 실패하면 None(→ Basic Pitch 폴백)."""
    py = _isolated_py(".venv-yourmt3")
    if py is None or not YOURMT3_SCRIPT_PATH.exists():
        print("YourMT3+ venv not found; using Basic Pitch.", file=sys.stderr)
        return None
    final_midi = output_dir / f"{mode}_yourmt3.mid"
    instrument = "bass" if mode == "bass" else "all"
    _emit(progress, 25, "Running YourMT3+ transcription...")
    try:
        completed = _run(
            [py, str(YOURMT3_SCRIPT_PATH), str(input_audio), str(final_midi),
             "--instrument", instrument]
        )
    except (subprocess.CalledProcessError, OSError) as error:
        print(f"YourMT3+ failed ({error}); using Basic Pitch.", file=sys.stderr)
        return None
    if not final_midi.exists():
        return None
    info = _last_json_line(completed.stdout)
    # YourMT3+는 벨로시티를 상수로 낸다. 오디오 어택 에너지로 다시 매긴다(R6 홀드아웃: Slakh 정답 대비
    # Spearman ρ 0 → 0.268 [0.055, 0.466]). 실패해도 노트는 유효하므로 경고만 남긴다.
    try:
        _run(_script_cmd(NOTE_VELOCITY_SCRIPT_PATH, str(input_audio), str(final_midi)))
    except (subprocess.CalledProcessError, OSError) as error:
        print(f"Velocity mapping failed ({error}); keeping YourMT3+ velocities.", file=sys.stderr)
    return {
        "midiPath": str(final_midi.resolve()),
        "midiFileName": final_midi.name,
        "mode": mode,
        "backend": "yourmt3",
        "yourmt3": info,
    }


def _dettato_cmd() -> list[str] | None:
    """dettato command: the isolated venv from source; in the desktop app, the main sidecar itself
    (dettato and its weights are bundled by packaging/passaggio-backend.spec and run on the sidecar's
    torch — same notes as the venv on 3/3 test clips, 2026-11-30). None if neither is available."""
    py = _isolated_py(".venv-dettato")
    if py is not None and DETTATO_SCRIPT_PATH.exists():
        return [py, str(DETTATO_SCRIPT_PATH)]
    if getattr(sys, "frozen", False) and DETTATO_SCRIPT_PATH.exists():
        return [sys.executable, str(DETTATO_SCRIPT_PATH)]
    return None


def _try_dettato(
    input_audio: Path,
    output_dir: Path,
    progress: ProgressCallback | None,
) -> dict | None:
    """dettato(Apache-2.0)로 전곡을 악기별 트랙으로 전사한다(General 전용 선택 백엔드).
    격리 venv(.venv-dettato)가 없거나 실패하면 None(→ Basic Pitch 폴백).

    출력은 저자 to_midi() 그대로다: 악기별 트랙(GM program) + 드럼 트랙(is_drum). YourMT3+ general
    경로처럼 드럼 트랙을 남긴다. 벨로시티도 dettato가 직접 내므로 다시 매기지 않는다.
    장치는 cuda → mps → cpu 자동 선택(DETTATO_DEVICE로 고정 가능). Round 3: eval/ROUND3_REPORT.md."""
    base_cmd = _dettato_cmd()
    if base_cmd is None:
        print("dettato venv not found; using Basic Pitch.", file=sys.stderr)
        return None
    final_midi = output_dir / "general_dettato.mid"
    _emit(progress, 25, "Running dettato transcription...")
    command = [*base_cmd, str(input_audio), str(final_midi),
               "--device", os.environ.get("DETTATO_DEVICE", "auto")]
    try:
        completed = _run(command)
    except (subprocess.CalledProcessError, OSError) as error:
        print(f"dettato failed ({error}); using Basic Pitch.", file=sys.stderr)
        return None
    if not final_midi.exists():
        return None
    return {
        "midiPath": str(final_midi.resolve()),
        "midiFileName": final_midi.name,
        "mode": "general",
        "backend": "dettato",
        "dettato": _last_json_line(completed.stdout),
    }


def run_bass_mode(
    input_audio: Path,
    output_dir: Path,
    progress: ProgressCallback | None = None,
    backend: str = "basicpitch",
) -> dict:
    _emit(progress, 10, "Uploaded audio.")

    raw_midi: Path | None = None
    if backend in ("yourmt3", "yourmt3_hybrid"):
        result = _try_yourmt3(input_audio, output_dir, progress, "bass")
        if result is not None and backend == "yourmt3":
            return result
        if result is not None:
            raw_midi = Path(result["midiPath"])
        else:
            _emit(progress, 20, "YourMT3+ unavailable; falling back to Basic Pitch.")

    if raw_midi is None:
        basic_pitch_dir = output_dir / "basic_pitch_bass_raw"
        basic_pitch_dir.mkdir(exist_ok=True)

        _emit(progress, 25, "Running Basic Pitch for bass pitch candidates...")
        _run(_basic_pitch_cmd(str(basic_pitch_dir), str(input_audio)))

        raw_midi = _find_midi_in_dir(basic_pitch_dir)
        if raw_midi is None:
            raise RuntimeError("No MIDI file generated by Basic Pitch.")
        candidate_backend = "basicpitch"
    else:
        candidate_backend = "yourmt3_hybrid"

    final_midi = output_dir / "bass_hybrid.mid"
    _emit(progress, 70, "Matching bass pitch with original audio timing...")

    bass_command = _script_cmd(
        BASS_HYBRID_SCRIPT_PATH,
        str(input_audio),
        str(raw_midi),
        str(final_midi),
    )
    if os.environ.get("BASS_MTL") == "1":
        bass_command += ["--mtl-offset", "--mtl-octave-audit"]
    if candidate_backend == "yourmt3_hybrid":
        bass_command.append("--use-given-raw")
    _run(bass_command)

    if not final_midi.exists():
        raise RuntimeError(f"Bass MIDI was not created: {final_midi}")

    return {
        "midiPath": str(final_midi.resolve()),
        "midiFileName": final_midi.name,
        "mode": "bass",
        "backend": candidate_backend,
    }


def run_general_mode(
    input_audio: Path,
    output_dir: Path,
    progress: ProgressCallback | None = None,
    backend: str = "basicpitch",
) -> dict:
    _emit(progress, 10, "Uploaded audio.")
    if backend in ("yourmt3", "yourmt3_hybrid"):  # hybrid 후처리는 베이스 전용
        result = _try_yourmt3(input_audio, output_dir, progress, "general")
        if result is not None:
            return result
        _emit(progress, 20, "YourMT3+ unavailable; falling back to Basic Pitch.")
    elif backend == "dettato":
        result = _try_dettato(input_audio, output_dir, progress)
        if result is not None:
            return result
        _emit(progress, 20, "dettato unavailable; falling back to Basic Pitch.")
    _emit(progress, 25, "Running Basic Pitch general transcription...")
    _run(_basic_pitch_cmd(str(output_dir), str(input_audio)))

    _emit(progress, 85, "Finding generated MIDI...")
    midi_file = _find_midi_in_dir(output_dir)
    if midi_file is None:
        raise RuntimeError("No MIDI file generated by Basic Pitch.")

    final_midi = output_dir / "general_basic_pitch.mid"
    if midi_file.resolve() != final_midi.resolve():
        shutil.copyfile(midi_file, final_midi)

    return {
        "midiPath": str(final_midi.resolve()),
        "midiFileName": final_midi.name,
        "mode": "general",
    }


def _adtof_cmd() -> list[str] | None:
    """ADTOF 실행 명령. 소스 실행은 격리 venv, 데스크톱(frozen)은 함께 번들된 PyInstaller 워커
    (dist/passaggio-adtof, packaging/passaggio-adtof.spec). 둘 다 없으면 None(→ E-GMD 폴백)."""
    py = _isolated_py(".venv-adtof")
    if py is not None and ADTOF_SCRIPT_PATH.exists():
        return [py, str(ADTOF_SCRIPT_PATH)]
    if getattr(sys, "frozen", False):
        sidecar_dir = Path(sys.executable).resolve().parent
        worker = sidecar_dir.parent / "passaggio-adtof" / "passaggio-adtof"
        if worker.exists():
            return [str(worker)]
    return None


def _try_adtof(
    adt_input: Path,
    output_dir: Path,
    progress: ProgressCallback | None,
) -> dict | None:
    """ADTOF(Frame_RNN)로 드럼을 전사한다. 격리 venv가 없거나 실패하면 None(→ 기존 분류기)."""
    cmd = _adtof_cmd()
    if cmd is None:
        print("ADTOF venv/worker not found; using E-GMD classifier.", file=sys.stderr)
        return None
    drum_midi = output_dir / "drums_adtof.mid"
    _emit(progress, 65, "Transcribing drums with ADTOF...")
    try:
        completed = _run([*cmd, str(adt_input), str(drum_midi)])
    except (subprocess.CalledProcessError, OSError) as error:
        print(f"ADTOF failed ({error}); using E-GMD classifier.", file=sys.stderr)
        return None
    if not drum_midi.exists():
        return None
    # ADTOF는 velocity를 고정값으로 내므로 E-GMD 경로와 같은 어택 dB 매핑을 입힌다.
    # 실패해도 타격 결과는 유효하므로 경고만 남긴다.
    try:
        _run(_script_cmd(DRUM_VELOCITY_SCRIPT_PATH, str(adt_input), str(drum_midi)))
    except (subprocess.CalledProcessError, OSError) as error:
        print(f"Drum velocity mapping failed ({error}); keeping ADTOF velocities.", file=sys.stderr)
    return {
        "midiPath": str(drum_midi.resolve()),
        "midiFileName": drum_midi.name,
        "mode": "drums",
        "backend": "adtof",
        "counts": _last_json_line(completed.stdout).get("counts", {}),
    }


def run_drums_mode(
    input_audio: Path,
    output_dir: Path,
    progress: ProgressCallback | None = None,
    separate: bool = False,
    backend: str = "egmd",
) -> dict:
    _emit(progress, 10, "Uploaded audio.")
    adt_input = input_audio
    drums_stem_path: Path | None = None
    device = os.environ.get("DEMUCS_DEVICE", "cpu")

    if separate:
        _emit(progress, 25, "Separating drums stem with HT-Demucs...")
        completed = _run(
            _script_cmd(
                DEMUCS_SCRIPT_PATH,
                str(input_audio),
                str(output_dir),
                "--model",
                "htdemucs",
                "--device",
                device,
            )
        )
        stems_info = _last_json_line(completed.stdout)
        drums_name = stems_info.get("stems", {}).get("drums")
        if not drums_name:
            raise RuntimeError("Demucs output did not contain a drums stem.")
        drums_stem_path = output_dir / drums_name
        adt_input = drums_stem_path

    if backend == "adtof":
        result = _try_adtof(adt_input, output_dir, progress)
        if result is not None:
            if drums_stem_path is not None:
                result["drumsStemPath"] = str(drums_stem_path.resolve())
            return result
        _emit(progress, 60, "ADTOF unavailable; falling back to E-GMD classifier.")

    _emit(progress, 65, "Transcribing drums (kick/snare/hihat)...")
    drum_midi = output_dir / "drums.mid"
    audit_csv = output_dir / "drum_adt_audit.csv"
    completed = _run(
        _script_cmd(
            DRUM_SCRIPT_PATH,
            str(adt_input),
            str(drum_midi),
            "--audit",
            str(audit_csv),
        )
    )
    counts = _last_json_line(completed.stdout).get("counts", {})

    if not drum_midi.exists():
        raise RuntimeError(f"Drum MIDI was not created: {drum_midi}")

    result = {
        "midiPath": str(drum_midi.resolve()),
        "midiFileName": drum_midi.name,
        "mode": "drums",
        "backend": "egmd",
        "counts": counts,
    }
    if drums_stem_path is not None:
        result["drumsStemPath"] = str(drums_stem_path.resolve())
    return result


# 피아노 외 모드의 전사 백엔드 선택지. 기본값은 DEFAULT_BACKENDS이며 환경변수로 바꿀 수 있다.
# yourmt3_hybrid: YourMT3+ 원출력을 베이스 후처리(onset union/옥타브/fragment)의 후보로 사용(베이스 전용).
NOTE_BACKENDS = ("basicpitch", "yourmt3", "yourmt3_hybrid", "dettato")
# dettato: General 전용(베이스 모드에서는 받지 않는다 — Round 3: 스템 입력 기각).
# 2026-11-21 General 기본값으로 승격: Slakh +0.293, 실제 녹음 TRIOS +0.222 [+0.187, +0.257] (eval/ROUND4_REPORT.md).
# .venv-dettato가 없거나 실패하면 Basic Pitch로 폴백한다(result.backend="basicpitch"). 되돌리기: GENERAL_BACKEND=basicpitch.
NOTE_ONLY_GENERAL = ("dettato",)
DRUM_BACKENDS = ("egmd", "adtof")
# 드럼 기본값 adtof(연구용, 2026-10-24): 홀드아웃 실제 녹음(MDB Drums 23곡) 5클래스 F1
# 0.546 → 0.859(곡별 차이 95% CI +0.25~+0.38) — eval/heldout/RESULTS_HELDOUT.md.
# ADTOF는 CC BY-NC-SA(비상업)라 상업 배포 시 egmd로 되돌려야 한다. 격리 venv가 없으면 egmd로 폴백.
DEFAULT_BACKENDS = {"bass": "basicpitch", "general": "dettato", "drums": "adtof"}


def resolve_backend(mode: str, backend: str | None) -> str | None:
    """요청값 → 환경변수 → 기본값 순으로 모드별 백엔드를 정한다."""
    if mode in ("bass", "general"):
        choices, env = NOTE_BACKENDS, f"{mode.upper()}_BACKEND"
    elif mode == "drums":
        choices, env = DRUM_BACKENDS, "DRUMS_BACKEND"
    else:
        return None
    value = (backend or os.environ.get(env) or DEFAULT_BACKENDS[mode]).strip().lower()
    if value not in choices or (mode == "bass" and value in NOTE_ONLY_GENERAL):
        allowed = [c for c in choices if not (mode == "bass" and c in NOTE_ONLY_GENERAL)]
        raise ValueError(f"Unknown {mode} backend: {value} (choices: {', '.join(allowed)})")
    return value


def transcribe(
    mode: str,
    input_audio: Path,
    output_dir: Path,
    progress: ProgressCallback | None = None,
    backend: str | None = None,
    beat_grid: bool = False,
    quantize: float = 0.0,
    pitch_bend: bool = False,
) -> dict:
    """Run one of the four supported MIDI conversion modes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    input_audio = input_audio.resolve()
    if not input_audio.exists():
        raise FileNotFoundError(f"Input audio does not exist: {input_audio}")

    if input_audio.suffix.lower() in VIDEO_SUFFIXES:  # a video: transcribe its soundtrack
        _emit(progress, 5, "Reading the audio from the video...")
        soundtrack = output_dir / "source_audio.wav"
        _run([_ffmpeg(), "-v", "error", "-y", "-i", str(input_audio), "-vn", "-ac", "2", "-ar", "44100", str(soundtrack)])
        input_audio = soundtrack

    backend = resolve_backend(mode, backend)
    if mode == "piano":
        result = run_piano_mode(input_audio, output_dir, progress)
    elif mode == "bass":
        result = run_bass_mode(input_audio, output_dir, progress, backend=backend)
    elif mode == "drums":
        # /api/drums와 같이 기본으로 분리한다(2026-10-24). 믹스를 그대로 넣으면 E-GMD 분류기는
        # 홀드아웃 F1이 0.26으로 무너지고(eval/heldout/RESULTS_HELDOUT.md), 드럼 단독 오디오는
        # 분리해도 거의 그대로 통과한다(CLAUDE.md B-0). 데스크톱 앱이 이 경로를 쓴다.
        result = run_drums_mode(
            input_audio, output_dir, progress, separate=True, backend=backend
        )
    elif mode == "general":
        result = run_general_mode(input_audio, output_dir, progress, backend=backend)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    if backend is not None:
        # 새 백엔드 경로는 성공 시 직접 "backend"를 채운다. 비어 있으면 폴백 경로가 돈 것.
        result.setdefault("backend", NOTE_BACKENDS[0] if mode != "drums" else DRUM_BACKENDS[0])
        result["requestedBackend"] = backend

    result = apply_post_options(
        result, mode, input_audio, output_dir, progress,
        beat_grid=beat_grid, quantize=quantize, pitch_bend=pitch_bend,
    )
    _emit(progress, 100, "Done.")
    return result


def apply_post_options(
    result: dict,
    mode: str,
    input_audio: Path,
    output_dir: Path,
    progress: ProgressCallback | None = None,
    beat_grid: bool = False,
    quantize: float = 0.0,
    pitch_bend: bool = False,
) -> dict:
    """opt-in 후처리(2026-10-25). 모두 꺼져 있으면 result를 그대로 돌려준다(기존 출력과 바이트 단위 동일).

    - pitch_bend(bass 전용): 단성 베이스 MIDI에 오디오 f0 기반 피치 벤드(±2반음)를 기록한다.
    - beat_grid: 원본 오디오의 비트·다운비트로 MIDI에 템포 맵을 기록한다. quantize(0~1)는 노트 시작을
      16분 격자로 당기는 강도이며 기본 0(노트 시각 불변). 피아노 경로 코드는 건드리지 않고 그 출력에만 적용한다.
    실패해도 원래 MIDI는 유효하므로 경고만 남기고 원래 결과를 돌려준다.
    """
    midi_path = Path(result["midiPath"])
    if pitch_bend and mode == "bass":
        bent = midi_path.with_name(midi_path.stem + "_bend.mid")
        _emit(progress, 92, "Adding pitch bends from the audio pitch curve...")
        try:
            completed = _run(_script_cmd(PITCH_BEND_SCRIPT_PATH, str(input_audio), str(midi_path), str(bent),
                                         "--method", PITCH_BEND_METHOD))
            if bent.exists():
                midi_path = bent
                result["pitchBend"] = _last_json_line(completed.stdout)
        except (subprocess.CalledProcessError, OSError) as error:
            print(f"Pitch bend failed ({error}); keeping MIDI without bends.", file=sys.stderr)
    if beat_grid:
        gridded = midi_path.with_name(midi_path.stem + "_grid.mid")
        beats_json = output_dir / "beats.json"
        _emit(progress, 95, "Tracking beats and writing the tempo map...")
        try:
            completed = _run(_script_cmd(BEAT_GRID_SCRIPT_PATH, str(input_audio), str(midi_path), str(gridded),
                                         "--quantize", f"{max(0.0, min(1.0, float(quantize))):.3f}",
                                         "--save-beats", str(beats_json)))
            if gridded.exists():
                midi_path = gridded
                info = _last_json_line(completed.stdout)
                if beats_json.exists():
                    info.update(json.loads(beats_json.read_text()))
                result["beatGrid"] = info
        except (subprocess.CalledProcessError, OSError) as error:
            print(f"Beat grid failed ({error}); keeping MIDI without tempo map.", file=sys.stderr)
    if midi_path != Path(result["midiPath"]):
        result["midiPath"] = str(midi_path.resolve())
        result["midiFileName"] = midi_path.name
    return result


def separate(
    input_audio: Path,
    output_dir: Path,
    model: str = "htdemucs",
    progress: ProgressCallback | None = None,
) -> dict:
    """Run HT-Demucs separation and return local stem paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    input_audio = input_audio.resolve()
    if not input_audio.exists():
        raise FileNotFoundError(f"Input audio does not exist: {input_audio}")

    _emit(progress, 10, "Uploaded audio.")
    if input_audio.suffix.lower() in VIDEO_SUFFIXES:  # a video: separate its soundtrack
        _emit(progress, 15, "Reading the audio from the video...")
        soundtrack = output_dir / "source_audio.wav"
        _run([_ffmpeg(), "-v", "error", "-y", "-i", str(input_audio), "-vn", "-ac", "2", "-ar", "44100", str(soundtrack)])
        input_audio = soundtrack
    _emit(progress, 25, "Running HT-Demucs stem separation...")
    device = os.environ.get("DEMUCS_DEVICE", "cpu")
    completed = _run(
        _script_cmd(
            DEMUCS_SCRIPT_PATH,
            str(input_audio),
            str(output_dir),
            "--model",
            model,
            "--device",
            device,
        )
    )
    stems_info = _last_json_line(completed.stdout)
    stems = stems_info.get("stems", {})
    if not stems:
        raise RuntimeError("Demucs output did not contain any stems.")

    _emit(progress, 90, "Packaging stems...")
    result = {
        "stems": {
            stem_name: str((output_dir / file_name).resolve())
            for stem_name, file_name in stems.items()
        },
        "model": stems_info.get("model", model),
        "device": stems_info.get("device", device),
        "mode": "separate",
    }
    _emit(progress, 100, "Done.")
    return result


VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}


def _ffmpeg() -> str:
    return os.environ.get("PASSAGGIO_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"


def light_samples_dir() -> Path:
    """The editor's playback samples (public/samples). The desktop app ships them as a resource."""
    resource = os.environ.get("PASSAGGIO_RESOURCE_DIR")
    for candidate in ((Path(resource) / "_up_" / "public" / "samples") if resource else None,
                      BASE_DIR / "public" / "samples"):
        if candidate is not None and (candidate / "manifest.json").exists():
            return candidate
    raise FileNotFoundError("App samples (public/samples/manifest.json) not found.")


def studio_samples_dir() -> Path | None:
    """The optional studio sample pack, if the user downloaded it (or data/raw/samples_src in the repo)."""
    configured = os.environ.get("PASSAGGIO_STUDIO_SAMPLES")
    if configured is not None:  # set (even empty): use exactly this folder, no fallbacks
        candidates = [Path(configured).expanduser()] if configured else []
    else:
        candidates = [Path.home() / "Library" / "Application Support" / "Passaggio" / "studio-samples",
                      BASE_DIR / "data" / "raw" / "samples_src"]
    for candidate in candidates:
        if (candidate / "salamander_v3").exists():
            return candidate
    return None


def studio(
    input_media: Path,
    output_dir: Path,
    progress: ProgressCallback | None = None,
    stems_dir: Path | None = None,
    start: float = 0.0,
    duration: float | None = None,
    sounds: dict | None = None,
) -> dict:
    """Demo: fancam (video or audio) -> studio version. Separate, transcribe the band with dettato,
    drums with ADTOF, play it back with samples and put the original vocals on top.

    Uses the studio sample pack when it is installed, otherwise the app's own editor samples.
    Independent of the four transcription modes; it changes none of them.

    stems_dir: stems from an earlier separate() of the same file (vocals/bass/other/drums.wav),
    reused instead of separating again. start/duration: make only that part (a quick preview).
    Also writes the same part of the original (original.mp4 or mix.wav) so the two can be compared."""
    output_dir.mkdir(parents=True, exist_ok=True)
    input_media = input_media.resolve()
    if not input_media.exists():
        raise FileNotFoundError(f"Input does not exist: {input_media}")
    is_video = input_media.suffix.lower() in VIDEO_SUFFIXES

    import numpy as np
    import soundfile as sf

    start = max(0.0, float(start or 0.0))
    window = ["-ss", f"{start:.3f}"] + (["-t", f"{float(duration):.3f}"] if duration else [])
    _emit(progress, 3, "Reading the audio...")
    mix = output_dir / "mix.wav"
    _run([_ffmpeg(), "-v", "error", "-y", *window, "-i", str(input_media), "-vn", "-ac", "2", "-ar", "44100", str(mix)])

    sep_dir = output_dir / "sep"
    names = ("vocals", "bass", "other", "drums")
    if stems_dir is not None and all((Path(stems_dir) / f"{name}.wav").exists() for name in names):
        _emit(progress, 8, "Using the separated tracks...")
        sep_dir.mkdir(parents=True, exist_ok=True)
        stems = {}
        for name in names:
            info = sf.info(str(Path(stems_dir) / f"{name}.wav"))
            first = int(round(start * info.samplerate))
            frames = int(round(float(duration) * info.samplerate)) if duration else -1
            audio, rate = sf.read(str(Path(stems_dir) / f"{name}.wav"), start=first, frames=frames, dtype="float32", always_2d=True)
            stems[name] = str(sep_dir / f"{name}.wav")
            sf.write(stems[name], audio, rate)
    else:
        _emit(progress, 8, "Separating vocals and instruments...")
        stems = separate(mix, sep_dir, progress=None)["stems"]
    for needed in names:
        if needed not in stems:
            raise RuntimeError(f"Separation did not produce a {needed} stem.")

    parts = [sf.read(stems[name], dtype="float32", always_2d=True) for name in ("bass", "other", "drums")]
    length = min(len(x) for x, _ in parts)
    accomp = output_dir / "accomp.wav"
    sf.write(accomp, np.sum([x[:length] for x, _ in parts], axis=0), parts[0][1])

    _emit(progress, 35, "Transcribing the band (dettato)...")
    dettato = _dettato_cmd()
    if dettato is None:
        raise RuntimeError("The studio demo needs dettato, which is not installed.")
    pitched = output_dir / "band_dettato.mid"
    _run([*dettato, str(accomp), str(pitched), "--device", os.environ.get("DETTATO_DEVICE", "auto")])
    pitched = _add_missing_bass(pitched, Path(stems["bass"]), output_dir, progress)
    pitched = _add_extra_parts(pitched, mix, output_dir, progress)

    _emit(progress, 60, "Transcribing the drums...")
    adtof = _try_adtof(Path(stems["drums"]), output_dir, None)
    drums_midi = Path(adtof["midiPath"]) if adtof else pitched  # dettato's own drum track as fallback
    if adtof:
        # On some mixes (quiet drums under a crowd) ADTOF finds almost nothing while dettato hears the kit.
        import pretty_midi

        adtof_hits = sum(len(i.notes) for i in pretty_midi.PrettyMIDI(str(drums_midi)).instruments)
        dettato_hits = sum(len(i.notes) for i in pretty_midi.PrettyMIDI(str(pitched)).instruments if i.is_drum)
        if dettato_hits >= 20 and adtof_hits < 0.5 * dettato_hits:
            drums_midi = pitched

    _emit(progress, 70, "Tracking beats...")
    beats_json = output_dir / "beats.json"
    band_grid = output_dir / "band_dettato_grid.mid"
    _run(_script_cmd(BEAT_GRID_SCRIPT_PATH, str(mix), str(pitched), str(band_grid), "--save-beats", str(beats_json)))

    _emit(progress, 75, "Cleaning up the drums...")
    ctx_dir = output_dir / "ctx"
    _run(_script_cmd(MUSIC_CONTEXT_SCRIPT_PATH, "--pitched", str(pitched), "--drums", str(drums_midi),
                     "--stems", str(sep_dir), "--beats", str(beats_json), "--out", str(ctx_dir),
                     "--quantize", "0", "--no-regen"))
    drums_clean = ctx_dir / "drums_clean.mid"
    drums_final = _merge_dettato_drums(drums_clean if drums_clean.exists() else drums_midi, pitched, output_dir)
    if adtof:
        drums_final = _add_mix_snares(drums_final, mix, output_dir)

    if is_video:  # the same part of the original video, for the result and the A/B switch
        original = output_dir / "original.mp4"
        if start > 0 or duration:  # cut the same part, re-encoded so it starts exactly there
            _run([_ffmpeg(), "-v", "error", "-y", *window, "-i", str(input_media), "-c:v", "libx264", "-preset", "veryfast",
                  "-crf", "20", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(original)])
        else:
            _run([_ffmpeg(), "-v", "error", "-y", "-i", str(input_media), "-c", "copy", "-movflags", "+faststart", str(original)])
    (output_dir / "studio_job.json").write_text(json.dumps({
        "start": round(start, 3), "duration": round(float(duration), 3) if duration else None, "video": is_video,
        "drums": str(drums_final), "pitched": str(pitched),
        "default_sounds": _default_sounds(pitched, Path(stems["vocals"]))}))
    return _studio_render(output_dir, progress, sounds)


# Sounds ADTOF has no class for (rim click) or often misses on live phone recordings (snare, clap):
# GM pitch -> family. dettato's drum track hears them; they are added when ADTOF's output lacks them.
DETTATO_DRUM_FAMILIES = {37: "rim", 38: "snare", 40: "snare", 39: "clap"}


def _merge_dettato_drums(drums: Path, pitched: Path, output_dir: Path) -> Path:
    """Add dettato's rim clicks, and its snares/claps when ADTOF found far fewer, to the drum MIDI."""
    import pretty_midi

    kit = pretty_midi.PrettyMIDI(str(drums))
    if not kit.instruments:
        return drums
    have: dict[str, int] = {}
    for inst in kit.instruments:
        for n in inst.notes:
            family = DETTATO_DRUM_FAMILIES.get(n.pitch)
            if family:
                have[family] = have.get(family, 0) + 1
    extra: dict[str, list] = {}
    for inst in pretty_midi.PrettyMIDI(str(pitched)).instruments:
        if inst.is_drum:
            for n in inst.notes:
                family = DETTATO_DRUM_FAMILIES.get(n.pitch)
                if family:
                    extra.setdefault(family, []).append(n)
    added = 0
    target = next((i for i in kit.instruments if i.is_drum), kit.instruments[0])
    for family, notes in extra.items():
        if family == "rim" or have.get(family, 0) < 0.3 * len(notes):
            target.notes.extend(notes)
            added += len(notes)
    if not added:
        return drums
    merged = output_dir / "drums_merged.mid"
    kit.write(str(merged))
    return merged


def _add_mix_snares(drums: Path, mix: Path, output_dir: Path) -> Path:
    """On phone recordings the separated drum stem keeps little of the snare, so ADTOF on the stem
    finds few. ADTOF was trained on full mixes; on the mix it hears more of them. Add those snares
    where the kit has no snare, rim or clap yet (the stem pass stays the more exact one)."""
    import numpy as np
    import pretty_midi

    cmd = _adtof_cmd()
    if cmd is None:
        return drums
    mix_midi = output_dir / "drums_adtof_mix.mid"
    try:
        _run([*cmd, str(mix), str(mix_midi)])
    except (subprocess.CalledProcessError, OSError) as error:
        print(f"ADTOF on the mix failed ({error}); keeping the stem drums.", file=sys.stderr)
        return drums
    if not mix_midi.exists():
        return drums
    kit = pretty_midi.PrettyMIDI(str(drums))
    target = next((i for i in kit.instruments if i.is_drum), kit.instruments[0] if kit.instruments else None)
    if target is None:
        return drums
    have = np.array([n.start for i in kit.instruments for n in i.notes if n.pitch in DETTATO_DRUM_FAMILIES])
    velocities = [n.velocity for i in kit.instruments for n in i.notes if n.pitch in (38, 40)]
    velocity = int(np.median(velocities)) if velocities else 90
    added = 0
    for inst in pretty_midi.PrettyMIDI(str(mix_midi)).instruments:
        for n in inst.notes:
            if n.pitch == 38 and (len(have) == 0 or np.min(np.abs(have - n.start)) > 0.06):
                target.notes.append(pretty_midi.Note(velocity=velocity, pitch=38, start=n.start, end=n.start + 0.1))
                added += 1
    if not added:
        return drums
    out = output_dir / "drums_with_mix_snares.mid"
    kit.write(str(out))
    return out


def _default_sounds(pitched: Path, vocals_stem: Path) -> dict:
    """Tracks to mute by default. When the song has a singer, dettato's "voice" tracks are the
    singing leaking into the band mix; playing them would double the original vocals."""
    import numpy as np
    import pretty_midi
    import soundfile as sf

    audio, rate = sf.read(str(vocals_stem), dtype="float32", always_2d=True)
    mono = audio.mean(1)
    levels = [20 * np.log10(np.sqrt(np.mean(mono[i:i + rate // 2] ** 2)) + 1e-9) for i in range(0, len(mono) - rate // 2, rate // 2)]
    if not levels or np.mean(np.array(levels) > -40) < 0.3:
        return {}
    band = pretty_midi.PrettyMIDI(str(pitched))
    return {str(i): "off" for i, inst in enumerate(band.instruments) if not inst.is_drum and 52 <= inst.program <= 54}


def _stem_is_playing(path: Path, floor_db: float = -40.0, share: float = 0.3) -> bool:
    import numpy as np
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(1)
    hop = rate // 2
    levels = [20 * np.log10(np.sqrt(np.mean(mono[i:i + hop] ** 2)) + 1e-9) for i in range(0, len(mono) - hop, hop)]
    return bool(levels) and float(np.mean(np.array(levels) > floor_db)) >= share


def _add_extra_parts(pitched: Path, mix: Path, output_dir: Path, progress: ProgressCallback | None) -> Path:
    """Parts the 4-stem path misses: with 4 stems a second guitar, synth or keys sits in the same
    "other" stem as the main guitar and dettato keeps only one of them. HT-Demucs 6s splits
    guitar / piano / other; dettato on the 6s "other" and "piano" stems finds those parts. Notes
    already in the band (same pitch, start within 60 ms) are dropped so nothing plays twice; a part
    is added when 20+ new notes remain. (2026-12-01, chosen by listening on three live videos:
    a second guitar and a synth lead that were missing.)"""
    import numpy as np
    import pretty_midi

    dettato = _dettato_cmd()
    if dettato is None:
        return pitched
    sep6 = output_dir / "sep6"
    try:
        _emit(progress, 52, "Looking for more parts...")
        _run(_script_cmd(DEMUCS_SCRIPT_PATH, str(mix), str(sep6), "--model", "htdemucs_6s",
                         "--device", os.environ.get("DEMUCS_DEVICE", "cpu")))
        band = pretty_midi.PrettyMIDI(str(pitched))
        existing = [(np.array([n.start for n in i.notes]), np.array([n.pitch for n in i.notes]))
                    for i in band.instruments if not i.is_drum and i.notes]
        added = 0
        for stem in ("other", "piano"):
            path = sep6 / f"{stem}.wav"
            if not path.exists() or not _stem_is_playing(path, floor_db=-45.0, share=0.15):  # parts that come in later count
                continue
            out = output_dir / f"extra_{stem}.mid"
            _run([*dettato, str(path), str(out), "--device", os.environ.get("DETTATO_DEVICE", "auto")])
            for inst in pretty_midi.PrettyMIDI(str(out)).instruments:
                if inst.is_drum:
                    continue
                new = [n for n in inst.notes
                       if not any(np.any((np.abs(st - n.start) < 0.06) & (pc == n.pitch)) for st, pc in existing)]
                if len(new) < 20:
                    continue
                inst.notes = new
                inst.name = f"{inst.name} (extra part)"
                band.instruments.append(inst)
                existing.append((np.array([n.start for n in new]), np.array([n.pitch for n in new])))
                added += 1
        if not added:
            return pitched
        merged = output_dir / "band_extra.mid"
        band.write(str(merged))
        return merged
    except (subprocess.CalledProcessError, OSError, ValueError) as error:
        print(f"Extra parts failed ({error}); keeping the band as transcribed.", file=sys.stderr)
        return pitched


def _add_missing_bass(pitched: Path, bass_stem: Path, output_dir: Path, progress: ProgressCallback | None) -> Path:
    """dettato sometimes returns no bass track although the bass stem clearly plays (seen on live videos).
    Then the bass stem goes through Bass mode and is added as its own track (band.mid)."""
    import numpy as np
    import pretty_midi
    import soundfile as sf

    band = pretty_midi.PrettyMIDI(str(pitched))
    if any(32 <= inst.program < 40 for inst in band.instruments if not inst.is_drum):
        return pitched
    audio, rate = sf.read(str(bass_stem), dtype="float32", always_2d=True)
    mono = audio.mean(1)
    hop = rate // 2
    levels = [20 * np.log10(np.sqrt(np.mean(mono[i:i + hop] ** 2)) + 1e-9) for i in range(0, len(mono) - hop, hop)]
    if not levels or np.mean(np.array(levels) > -40) < 0.3:
        return pitched  # no real bass playing
    _emit(progress, 50, "Transcribing the bass...")
    try:
        (output_dir / "bass_track").mkdir(parents=True, exist_ok=True)
        bass = run_bass_mode(bass_stem, output_dir / "bass_track", None)
    except (subprocess.CalledProcessError, OSError, RuntimeError) as error:
        print(f"Bass fallback failed ({error}); keeping dettato's tracks.", file=sys.stderr)
        return pitched
    track = pretty_midi.Instrument(program=33, name="electric bass")
    for inst in pretty_midi.PrettyMIDI(bass["midiPath"]).instruments:
        if not inst.is_drum:
            track.notes.extend(inst.notes)
    if not track.notes:
        return pitched
    band.instruments.insert(0, track)
    merged = output_dir / "band.mid"
    band.write(str(merged))
    return merged


def studio_rerender(output_dir: Path, sounds: dict | None = None, progress: ProgressCallback | None = None) -> dict:
    """Play an earlier studio version again with other sounds per track. Reuses its transcription
    and stems, so it only takes the rendering time (seconds, not minutes)."""
    output_dir = Path(output_dir)
    if not (output_dir / "studio_job.json").exists():
        raise FileNotFoundError("That studio version is not available any more. Make it again.")
    return _studio_render(output_dir, progress, sounds)


def _studio_render(output_dir: Path, progress: ProgressCallback | None, sounds: dict | None) -> dict:
    job = json.loads((output_dir / "studio_job.json").read_text())
    sep_dir = output_dir / "sep"
    pitched = Path(job.get("pitched") or output_dir / "band_dettato.mid")
    band_grid = output_dir / "band_dettato_grid.mid"
    mix = output_dir / "mix.wav"
    _emit(progress, 82, "Playing it back with samples...")
    render_dir = output_dir / "render"
    command = [STUDIO_RENDER_SCRIPT_PATH, "--pitched", str(pitched), "--drums", job["drums"],
               "--vocals", str(sep_dir / "vocals.wav"), "--ref", str(mix), "--ref-accomp", str(output_dir / "accomp.wav"),
               "--stems", str(sep_dir), "--out", str(render_dir), "--light-samples", str(light_samples_dir())]
    studio_dir = studio_samples_dir()
    command += ["--studio-samples", str(studio_dir) if studio_dir is not None else ""]
    chosen = {**job.get("default_sounds", {}), **{str(k): v for k, v in (sounds or {}).items()}}
    if chosen:
        command += ["--sounds", json.dumps(chosen)]
    completed = _run(_script_cmd(*[str(c) for c in command]))
    info = _last_json_line(completed.stdout)
    audio = render_dir / "studio_mix.wav"

    result = {
        "mode": "studio",
        "jobDir": str(output_dir.resolve()),
        "audioPath": str(audio.resolve()),
        "audioFileName": "studio_mix.wav",
        "midiPath": str((band_grid if band_grid.exists() else pitched).resolve()),
        "midiFileName": (band_grid if band_grid.exists() else pitched).name,
        "samples": info.get("samples", "app"),
        "parts": info.get("parts", []),
        "demo": True,
        "start": job["start"],
        "duration": job["duration"],
        "originalAudioPath": str(mix.resolve()),
    }
    if job["video"]:
        _emit(progress, 93, "Putting the new sound on the video...")
        original = output_dir / "original.mp4"
        video = output_dir / "studio_version.mp4"
        _run([_ffmpeg(), "-v", "error", "-y", "-i", str(original), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
              "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", str(video)])
        result["videoPath"] = str(video.resolve())
        result["videoFileName"] = video.name
        result["originalVideoPath"] = str(original.resolve())
    _emit(progress, 100, "Done.")
    return result


STUDIO_SAMPLES_URL = "https://github.com/ytb1124/passaggio/releases/download/v0.4.0/passaggio-studio-samples-1.zip"


def studio_samples_install_dir() -> Path:
    configured = os.environ.get("PASSAGGIO_STUDIO_SAMPLES")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / "Library" / "Application Support" / "Passaggio" / "studio-samples"


def install_studio_samples(progress: ProgressCallback | None = None, url: str | None = None) -> dict:
    """Download and unpack the studio sample pack (about 1 GB) where studio_samples_dir() looks."""
    import urllib.request
    import zipfile

    url = url or os.environ.get("PASSAGGIO_STUDIO_SAMPLES_URL") or STUDIO_SAMPLES_URL
    dest = studio_samples_install_dir()
    dest.parent.mkdir(parents=True, exist_ok=True)
    archive = dest.parent / "studio-samples-download.zip"
    _emit(progress, 1, "Downloading the studio samples...")
    with urllib.request.urlopen(url) as response, archive.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                _emit(progress, min(85, int(done / total * 85)), "Downloading the studio samples...")
    _emit(progress, 88, "Unpacking...")
    staging = dest.parent / "studio-samples-unpacking"
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(archive) as pack:
        pack.extractall(staging)
    if not (staging / "salamander_v3").exists():
        raise RuntimeError("The downloaded sample pack is not complete.")
    if dest.exists():
        shutil.rmtree(dest)
    staging.rename(dest)
    archive.unlink(missing_ok=True)
    _emit(progress, 100, "Done.")
    return {"mode": "install-samples", "path": str(dest), "installed": True}


# ---------------------------------------------------------------- the user's own instruments (VST3 / AU)
# Audio Units go through the native helper passaggio-au-render (packaging/au_render): loading an AU
# through pedalboard took 45-80 s per plugin here, macOS loads one in ~0.02 s. VST3 instruments go
# through pedalboard (GPL-3.0) in backend/scripts/plugin_host.py. Every plugin runs in its own
# process with a timeout, so a plugin that crashes or hangs cannot take the app down.

INSTRUMENT_PROBE_TIMEOUT = 60.0
INSTRUMENT_RENDER_TIMEOUT = 300.0


def _au_render_cmd() -> list[str] | None:
    candidates = []
    if os.environ.get("PASSAGGIO_AU_RENDER"):
        candidates.append(Path(os.environ["PASSAGGIO_AU_RENDER"]))
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent.parent / "passaggio-au-render" / "passaggio-au-render")
    candidates.append(BASE_DIR / "dist" / "passaggio-au-render" / "passaggio-au-render")
    for path in candidates:
        if path.is_file():
            return [str(path)]
    return None


def _instrument_cache_path() -> Path:
    return Path.home() / "Library" / "Application Support" / "Passaggio" / "vst3-instruments.json"


def list_instruments(progress: ProgressCallback | None = None) -> dict:
    """Instruments installed on this Mac: {"instruments": [...], "failed": [...]}.

    Each instrument is {"format": "au"|"vst3", "id": ..., "name": ..., "manufacturer": ...};
    VST3 ones also carry "path". "failed" lists plugins that would not load, with the reason.
    """
    _emit(progress, 10, "Looking for Audio Unit instruments...")
    instruments: list[dict] = []
    failed: list[dict] = []
    au = _au_render_cmd()
    if au is not None:
        try:
            for item in json.loads(_run([*au, "list"], timeout=60).stdout.strip().splitlines()[-1]):
                instruments.append({"format": "au", **item})
        except (subprocess.CalledProcessError, RuntimeError, ValueError, IndexError) as error:
            failed.append({"name": "Audio Units", "error": str(error)[:200]})

    _emit(progress, 40, "Looking for VST3 instruments...")
    cache_path = _instrument_cache_path()
    try:
        cache = json.loads(cache_path.read_text())
    except (OSError, ValueError):
        cache = {}
    # The candidate list is a JSON array (not an object), so it is read from the last line directly.
    try:
        lines = _run(_script_cmd(PLUGIN_HOST_SCRIPT_PATH, "candidates"), timeout=60).stdout.strip().splitlines()
        candidates = json.loads(lines[-1]) if lines else []
    except (subprocess.CalledProcessError, RuntimeError, ValueError) as error:
        candidates = []
        failed.append({"name": "VST3", "error": str(error)[:200]})
    vst3 = [c for c in (candidates if isinstance(candidates, list) else []) if c.get("format") == "vst3"]
    for number, bundle in enumerate(vst3):
        path = bundle["path"]
        try:
            stamp = str(Path(path).stat().st_mtime)
        except OSError:
            continue
        entry = cache.get(path)
        if not entry or entry.get("stamp") != stamp:
            _emit(progress, 40 + int(55 * number / max(1, len(vst3))), f"Checking {Path(path).stem}...")
            try:
                probed = json.loads(_run(_script_cmd(PLUGIN_HOST_SCRIPT_PATH, "probe", path),
                                         timeout=INSTRUMENT_PROBE_TIMEOUT).stdout.strip().splitlines()[-1])
                entry = {"stamp": stamp, "plugins": probed}
            except (subprocess.CalledProcessError, RuntimeError, ValueError, IndexError) as error:
                entry = {"stamp": stamp, "plugins": [], "error": str(error).strip().splitlines()[-1][:200] if str(error).strip() else "Could not load."}
            cache[path] = entry
        if entry.get("error"):
            failed.append({"name": Path(path).stem, "error": entry["error"]})
        for plugin in entry.get("plugins", []):
            if plugin.get("isInstrument"):
                instruments.append({"format": "vst3", "id": f"vst3:{path}:{plugin['name']}", "path": path,
                                    "name": plugin["name"], "manufacturer": ""})
            elif plugin.get("error"):
                failed.append({"name": plugin["name"], "error": plugin["error"]})
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
    except OSError:
        pass
    _emit(progress, 100, "Done.")
    return {"instruments": instruments, "failed": failed}


def render_instruments(parts: list[dict], output_dir: Path, progress: ProgressCallback | None = None) -> dict:
    """Plays MIDI parts through the chosen instruments and mixes them into one WAV.

    parts: [{"midiPath": ..., "label": ..., "instrument": {"format": "au"|"vst3", "id": ..., "path"?, "name"?}}].
    A part whose instrument fails is reported and left out; the job fails only if every part fails.
    """
    import numpy as np
    import soundfile as sf

    output_dir.mkdir(parents=True, exist_ok=True)
    rendered, report = [], []
    for number, part in enumerate(parts):
        inst = part.get("instrument") or {}
        label = str(part.get("label") or f"Track {number + 1}")
        _emit(progress, 5 + int(85 * number / max(1, len(parts))), f"Playing {label} with {inst.get('name', 'the instrument')}...")
        wav = output_dir / f"part_{number + 1}.wav"
        try:
            if inst.get("format") == "au":
                cmd = _au_render_cmd()
                if cmd is None:
                    raise RuntimeError("The Audio Unit renderer is missing from this build.")
                _run([*cmd, "render", str(inst["id"]), str(part["midiPath"]), str(wav), "2.0"], timeout=INSTRUMENT_RENDER_TIMEOUT)
            elif inst.get("format") == "vst3":
                _run(_script_cmd(PLUGIN_HOST_SCRIPT_PATH, "render", str(inst["path"]), str(inst.get("name", "")),
                                 str(part["midiPath"]), str(wav)), timeout=INSTRUMENT_RENDER_TIMEOUT)
            else:
                raise RuntimeError("Unknown instrument format.")
            audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
            if audio.shape[1] == 1:
                audio = np.repeat(audio, 2, axis=1)
            # Some "instruments" are browsers or need a preset or licence first, and render silence.
            if not audio.size or float(np.max(np.abs(audio))) < 1e-5:
                raise RuntimeError("The instrument made no sound (it may need a preset, a licence or a sample library).")
            rendered.append((audio[:, :2], sr))
            report.append({"label": label, "instrument": inst.get("name"), "ok": True})
        except JobCancelled:
            raise
        except (subprocess.CalledProcessError, RuntimeError, OSError, KeyError) as error:
            detail = (getattr(error, "stderr", "") or str(error)).strip().splitlines()
            report.append({"label": label, "instrument": inst.get("name"), "ok": False,
                           "error": (detail[-1] if detail else "Failed.")[:200]})
    if not rendered:
        raise RuntimeError("No part could be played: " + "; ".join(r.get("error", "") for r in report))
    _emit(progress, 92, "Mixing...")
    sr = rendered[0][1]
    length = max(len(a) for a, rate in rendered if rate == sr)
    mix = np.zeros((length, 2), dtype=np.float32)
    for audio, rate in rendered:
        if rate == sr:
            mix[: len(audio)] += audio
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.98:  # keep the sum from clipping; quieter mixes are left as the instruments made them
        mix *= 0.98 / peak
    out = output_dir / "instrument_render.wav"
    sf.write(str(out), mix, sr, subtype="PCM_16")
    for audio_file in output_dir.glob("part_*.wav"):
        audio_file.unlink(missing_ok=True)
    _emit(progress, 100, "Done.")
    return {"audioPath": str(out.resolve()), "audioFileName": out.name, "parts": report, "mode": "instrument-render"}
