"""JSONL command-line entry point for Passaggio audio processing."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import runpy
import signal
from pathlib import Path
from typing import Any

try:
    from . import pipeline
except ImportError:  # Support: python backend/cli.py ...
    import pipeline  # type: ignore[no-redef]


def emit(payload: dict[str, Any]) -> None:
    """Write exactly one machine-readable event to stdout."""
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def progress_event(progress: int, status: str) -> None:
    emit({"type": "progress", "progress": progress, "status": status})


def _dispatch_frozen_worker() -> bool:
    """Run pipeline helper scripts inside the frozen executable.

    The normal CLI remains unchanged.  PyInstaller cannot spawn a separate
    Python interpreter, so pipeline subprocesses re-enter this executable and
    dispatch to the original script/module in the frozen bundle.
    """
    if not getattr(sys, "frozen", False):
        return False

    argv = sys.argv[1:]
    if argv and argv[0].endswith(".py"):
        script_path = argv[0]
        script_dir = str(Path(script_path).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        sys.argv = [script_path, *argv[1:]]
        runpy.run_path(script_path, run_name="__main__")
        return True

    if len(argv) >= 2 and argv[0] == "--passaggio-tool":
        tool = argv[1]
        sys.argv = [tool, *argv[2:]]
        if tool == "transkun":
            from transkun.transcribe import main as transkun_main

            transkun_main()
            return True
        if tool == "basic_pitch":
            from basic_pitch.predict import main as basic_pitch_main

            basic_pitch_main()
            return True

    if len(argv) >= 2 and argv[0] == "-m":
        module = argv[1]
        sys.argv = [module, *argv[2:]]
        if module == "demucs":
            from demucs.separate import main as demucs_main

            demucs_main()
            return True
        if module == "basic_pitch":
            from basic_pitch.predict import main as basic_pitch_main

            basic_pitch_main()
            return True

    return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Passaggio audio processing CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    transcribe_parser = subparsers.add_parser(
        "transcribe", help="Convert audio to MIDI"
    )
    transcribe_parser.add_argument(
        "--mode",
        choices=("piano", "bass", "drums", "general"),
        required=True,
    )
    transcribe_parser.add_argument("--input", required=True, type=Path)
    transcribe_parser.add_argument("--output-dir", required=True, type=Path)
    transcribe_parser.add_argument(
        "--backend",
        default=None,
        help="bass: basicpitch|yourmt3|yourmt3_hybrid, general: basicpitch|yourmt3|dettato, drums: adtof|egmd (기본값: pipeline.DEFAULT_BACKENDS, 환경변수로 변경)",
    )

    transcribe_parser.add_argument(
        "--beat-grid", action="store_true",
        help="원본 오디오의 비트로 MIDI에 템포 맵을 기록한다(opt-in)",
    )
    transcribe_parser.add_argument(
        "--quantize", type=float, default=0.0,
        help="--beat-grid와 함께: 노트 시작을 16분 격자로 당기는 강도 0~1(기본 0, 노트 시각 불변)",
    )
    transcribe_parser.add_argument(
        "--pitch-bend", action="store_true",
        help="bass 전용: 오디오 f0로 피치 벤드(±2반음)를 기록한다(opt-in)",
    )

    studio_parser = subparsers.add_parser(
        "studio", help="Demo: fancam video/audio -> studio version (separate, transcribe, re-play)"
    )
    studio_parser.add_argument("--input", required=True, type=Path)
    studio_parser.add_argument("--output-dir", required=True, type=Path)
    studio_parser.add_argument("--stems-dir", type=Path, help="stems from an earlier separate of the same file")
    studio_parser.add_argument("--start", type=float, default=0.0, help="start of the part to make (seconds)")
    studio_parser.add_argument("--duration", type=float, default=None, help="length of the part (seconds); all if omitted")

    rerender_parser = subparsers.add_parser(
        "studio-rerender", help="Play an earlier studio version again with other sounds per track"
    )
    rerender_parser.add_argument("--job-dir", required=True, type=Path)
    rerender_parser.add_argument("--sounds", default="{}", help='JSON {"<track index>": "piano"|...|"off"}')

    subparsers.add_parser("instruments", help="List the VST3 / Audio Unit instruments installed on this Mac")
    render_parser = subparsers.add_parser(
        "instrument-render", help="Play MIDI parts through the user's own instruments and mix them to WAV"
    )
    render_parser.add_argument("--parts", required=True, type=Path,
                               help='JSON [{"midiPath": ..., "label": ..., "instrument": {...}}]')
    render_parser.add_argument("--output-dir", required=True, type=Path)

    install_parser = subparsers.add_parser("install-samples", help="Download and unpack the studio sample pack")
    install_parser.add_argument("--url", default=None)

    separate_parser = subparsers.add_parser(
        "separate", help="Separate audio into Demucs stems"
    )
    separate_parser.add_argument("--input", required=True, type=Path)
    separate_parser.add_argument("--output-dir", required=True, type=Path)
    separate_parser.add_argument("--model", default="htdemucs")

    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "instruments":
        return pipeline.list_instruments(progress=progress_event)
    if args.command == "instrument-render":
        parts_file = args.parts.expanduser().resolve()
        parts = json.loads(parts_file.read_text())
        for part in parts:  # MIDI paths in the parts file are relative to it
            part["midiPath"] = str((parts_file.parent / part["midiPath"]).resolve())
        return pipeline.render_instruments(parts, args.output_dir.expanduser().resolve(), progress=progress_event)
    if args.command == "install-samples":
        return pipeline.install_studio_samples(progress=progress_event, url=args.url)
    if args.command == "studio-rerender":
        return pipeline.studio_rerender(args.job_dir.expanduser().resolve(), json.loads(args.sounds or "{}"),
                                        progress=progress_event)
    input_audio = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if args.command == "transcribe":
        return pipeline.transcribe(
            mode=args.mode,
            input_audio=input_audio,
            output_dir=output_dir,
            progress=progress_event,
            backend=args.backend,
            beat_grid=args.beat_grid,
            quantize=args.quantize,
            pitch_bend=args.pitch_bend,
        )

    if args.command == "studio":
        return pipeline.studio(input_media=input_audio, output_dir=output_dir, progress=progress_event,
                               stems_dir=args.stems_dir, start=args.start, duration=args.duration)

    return pipeline.separate(
        input_audio=input_audio,
        output_dir=output_dir,
        model=args.model,
        progress=progress_event,
    )


def _on_sigterm(signum, frame) -> None:
    """The desktop app's cancel: stop worker processes, then unwind to main()."""
    if pipeline.PROCESS_TOKEN.cancelled:
        return
    pipeline.PROCESS_TOKEN.cancel()
    raise pipeline.JobCancelled("Cancelled.")


def main() -> int:
    args = build_parser().parse_args()
    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        result = run(args)
        if args.command == "separate":
            emit(
                {
                    "type": "completed",
                    "mode": "separate",
                    "stems": result["stems"],
                    "inputPath": str(args.input.expanduser().resolve()),
                    "model": result.get("model"),
                    "device": result.get("device"),
                }
            )
        elif args.command in ("studio", "studio-rerender", "install-samples", "instruments", "instrument-render"):
            emit({"type": "completed", **result})
        else:
            completed = {
                "type": "completed",
                "mode": result["mode"],
                "midiPath": result["midiPath"],
                "midiFileName": result["midiFileName"],
            }
            if "backend" in result:
                completed["backend"] = result["backend"]
            if "counts" in result:
                completed["counts"] = result["counts"]
            if "drumsStemPath" in result:
                completed["drumsStemPath"] = result["drumsStemPath"]
            emit(completed)
        return 0
    except pipeline.JobCancelled:
        emit({"type": "cancelled"})
        return 130
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        emit({"type": "error", "error": "Interrupted"})
        return 130
    except Exception as error:
        print("Passaggio CLI failed:", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        emit({"type": "error", "error": str(error)})
        return 1


if __name__ == "__main__":
    # PyInstaller sidecars use the same executable for multiprocessing helper
    # processes spawned by librosa/numba/torch.
    from multiprocessing import freeze_support

    freeze_support()

    if getattr(sys, "frozen", False):
        # Keep bundled model caches offline when they are present.
        bundle_root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        bundled_hf_home = bundle_root / "models" / "huggingface"
        if bundled_hf_home.exists():
            os.environ["HF_HOME"] = str(bundled_hf_home)
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        resource_root = Path(
            os.environ.get("PASSAGGIO_RESOURCE_DIR", str(bundle_root))
        )
        ffmpeg_candidates = (
            resource_root / "ffmpeg" / "bin" / "ffmpeg",
            resource_root / "resources" / "ffmpeg" / "bin" / "ffmpeg",
            bundle_root / "ffmpeg" / "bin" / "ffmpeg",
        )
        for ffmpeg in ffmpeg_candidates:
            if ffmpeg.is_file():
                os.environ["PASSAGGIO_FFMPEG"] = str(ffmpeg)
                os.environ["IMAGEIO_FFMPEG_EXE"] = str(ffmpeg)
                os.environ["PATH"] = f"{ffmpeg.parent}:{os.environ.get('PATH', '')}"
                break

        if _dispatch_frozen_worker():
            raise SystemExit(0)

    raise SystemExit(main())
