"""FastAPI compatibility layer for the shared Passaggio pipelines.

The transformation implementation lives in :mod:`backend.pipeline`.  This
module keeps the existing web API available while the desktop CLI uses the
same functions directly.
"""

from pathlib import Path
from uuid import uuid4
import json
import os
import shutil
import subprocess
import threading

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import pipeline


BASE_DIR = Path(__file__).resolve().parent.parent
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")
DEFAULT_ALLOWED_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]


def _parse_allowed_origins(raw_origins: str | None) -> list[str]:
    """Parse comma-separated CORS origins without permitting wildcard access."""
    if not raw_origins:
        return DEFAULT_ALLOWED_ORIGINS.copy()

    origins = []
    for value in raw_origins.split(","):
        origin = value.strip()
        if origin and origin != "*" and origin not in origins:
            origins.append(origin)

    return origins or DEFAULT_ALLOWED_ORIGINS.copy()


ALLOWED_ORIGINS = _parse_allowed_origins(os.environ.get("ALLOWED_ORIGINS"))
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

JOBS: dict[str, dict] = {}
# One cancel token per job: POST /api/jobs/{id}/cancel stops its worker processes.
CANCEL_TOKENS: dict[str, pipeline.CancelToken] = {}


def start_job(job_id: str, target, *args) -> None:
    """Run a job function in a thread with its own cancel token; a cancelled job ends as
    status "Cancelled." with cancelled=True, and its upload and outputs are removed."""
    token = CANCEL_TOKENS[job_id] = pipeline.CancelToken()

    def work():
        pipeline.use_cancel_token(token)
        try:
            target(job_id, *args)
        except pipeline.JobCancelled:
            pass
        finally:
            CANCEL_TOKENS.pop(job_id, None)
            if token.cancelled:
                _mark_cancelled(job_id)
                shutil.rmtree(OUTPUT_DIR / job_id, ignore_errors=True)
                for upload in UPLOAD_DIR.glob(f"{job_id}.*"):
                    upload.unlink(missing_ok=True)

    threading.Thread(target=work, daemon=True).start()


def _mark_cancelled(job_id: str) -> None:
    job = JOBS.get(job_id)
    if job is not None:
        job.update({"status": "Cancelled.", "error": "Cancelled.", "result": None, "cancelled": True})


def output_url(job_id: str, file_name: str) -> str:
    return f"{PUBLIC_BASE_URL}/outputs/{job_id}/{file_name}"


async def save_upload(upload: UploadFile, dest: Path):
    def _write():
        with dest.open("wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)

    await run_in_threadpool(_write)


def update_job(job_id: str, progress=None, status=None, error=None, result=None):
    job = JOBS[job_id]
    if progress is not None:
        job["progress"] = progress
    if status is not None:
        job["status"] = status
    if error is not None:
        job["error"] = error
    if result is not None:
        job["result"] = result


def _progress_callback(job_id: str):
    def callback(progress: int, status: str):
        update_job(job_id, progress=progress, status=status)

    return callback


def _subprocess_error(error: subprocess.CalledProcessError) -> str:
    detail = (error.stderr or "").strip().splitlines()[-5:]
    return " | ".join(detail) or str(error)


def _web_midi_result(job_id: str, result: dict) -> dict:
    web_result = dict(result)
    midi_path = Path(web_result.pop("midiPath"))
    web_result["midiUrl"] = output_url(job_id, midi_path.name)
    return web_result


def _web_stem_result(job_id: str, result: dict) -> dict:
    web_result = dict(result)
    stem_paths = web_result.pop("stems")
    web_result["stems"] = {
        stem_name: output_url(job_id, Path(path).name)
        for stem_name, path in stem_paths.items()
    }
    return web_result


def _web_drum_result(job_id: str, result: dict) -> dict:
    web_result = _web_midi_result(job_id, result)
    drums_stem_path = web_result.pop("drumsStemPath", None)
    if drums_stem_path:
        web_result["drumsStemUrl"] = output_url(job_id, Path(drums_stem_path).name)
    return web_result


def _flag(value: str | None) -> bool:
    return str(value or "").strip().lower() in ("true", "1", "yes", "on")


def _strength(value: str | None) -> float:
    try:
        return min(1.0, max(0.0, float(value or 0.0)))
    except ValueError:
        return 0.0


def process_job(job_id: str, input_audio: Path, mode: str, backend: str | None = None, post: dict | None = None):
    job_output_dir = OUTPUT_DIR / job_id
    try:
        result = pipeline.transcribe(
            mode=mode,
            input_audio=input_audio,
            output_dir=job_output_dir,
            progress=_progress_callback(job_id),
            backend=backend,
            **(post or {}),
        )
        update_job(
            job_id,
            progress=100,
            status="Done.",
            # drums는 분리 스템 경로(로컬 절대경로)를 URL로 바꿔야 한다.
            result=(_web_drum_result if mode == "drums" else _web_midi_result)(job_id, result),
        )
    except subprocess.CalledProcessError as error:
        update_job(
            job_id,
            progress=100,
            status="Error.",
            error=_subprocess_error(error),
        )
    except Exception as error:
        update_job(job_id, progress=100, status="Error.", error=str(error))


def process_separate_job(job_id: str, input_audio: Path, model: str):
    job_output_dir = OUTPUT_DIR / job_id
    try:
        result = pipeline.separate(
            input_audio=input_audio,
            output_dir=job_output_dir,
            model=model,
            progress=_progress_callback(job_id),
        )
        update_job(
            job_id,
            progress=100,
            status="Done.",
            result=_web_stem_result(job_id, result),
        )
    except subprocess.CalledProcessError as error:
        update_job(
            job_id,
            progress=100,
            status="Error.",
            error="Demucs 실행 실패: " + _subprocess_error(error),
        )
    except Exception as error:
        update_job(job_id, progress=100, status="Error.", error=str(error))


def process_drums_job(
    job_id: str, input_audio: Path, separate: bool, backend: str | None = None, post: dict | None = None
):
    job_output_dir = OUTPUT_DIR / job_id
    try:
        result = pipeline.run_drums_mode(
            input_audio=input_audio,
            output_dir=job_output_dir,
            progress=_progress_callback(job_id),
            separate=separate,
            backend=pipeline.resolve_backend("drums", backend),
        )
        if post:
            result = pipeline.apply_post_options(
                result, "drums", input_audio, job_output_dir, _progress_callback(job_id), **post
            )
        update_job(
            job_id,
            progress=100,
            status="Done.",
            result=_web_drum_result(job_id, result),
        )
    except subprocess.CalledProcessError as error:
        update_job(
            job_id,
            progress=100,
            status="Error.",
            error="Drum ADT 실행 실패: " + _subprocess_error(error),
        )
    except Exception as error:
        update_job(job_id, progress=100, status="Error.", error=str(error))


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    mode: str = Form("piano"),
    backend: str | None = Form(None),
    beatGrid: str | None = Form(None),
    quantize: str | None = Form(None),
    pitchBend: str | None = Form(None),
):
    job_id = str(uuid4())
    original_suffix = Path(file.filename).suffix or ".mp3"
    input_audio = UPLOAD_DIR / f"{job_id}{original_suffix}"
    await save_upload(file, input_audio)

    JOBS[job_id] = {
        "jobId": job_id,
        "mode": mode,
        "progress": 0,
        "status": "Queued.",
        "error": None,
        "result": None,
    }
    start_job(job_id, process_job, input_audio, mode, backend or None,
              {"beat_grid": _flag(beatGrid), "quantize": _strength(quantize), "pitch_bend": _flag(pitchBend)})
    return {"jobId": job_id}


@app.post("/api/separate")
async def separate(
    file: UploadFile = File(...),
    model: str = Form("htdemucs"),
):
    job_id = str(uuid4())
    original_suffix = Path(file.filename).suffix or ".mp3"
    input_audio = UPLOAD_DIR / f"{job_id}{original_suffix}"
    await save_upload(file, input_audio)

    JOBS[job_id] = {
        "jobId": job_id,
        "mode": "separate",
        "progress": 0,
        "status": "Queued.",
        "error": None,
        "result": None,
    }
    start_job(job_id, process_separate_job, input_audio, model)
    return {"jobId": job_id}


@app.post("/api/drums")
async def drums(
    file: UploadFile = File(...),
    separate: str = Form("true"),
    backend: str | None = Form(None),
    beatGrid: str | None = Form(None),
    quantize: str | None = Form(None),
):
    job_id = str(uuid4())
    original_suffix = Path(file.filename).suffix or ".mp3"
    input_audio = UPLOAD_DIR / f"{job_id}{original_suffix}"
    await save_upload(file, input_audio)

    do_separate = str(separate).lower() not in ("false", "0", "no")
    JOBS[job_id] = {
        "jobId": job_id,
        "mode": "drums",
        "progress": 0,
        "status": "Queued.",
        "error": None,
        "result": None,
    }
    start_job(job_id, process_drums_job, input_audio, do_separate, backend or None,
              {"beat_grid": _flag(beatGrid), "quantize": _strength(quantize)})
    return {"jobId": job_id}


def _web_studio_result(result: dict) -> dict:
    """Local paths in a studio result become /outputs URLs; the job folder becomes its job id."""
    web_result = dict(result)
    job_dir = Path(web_result.pop("jobDir")).resolve()
    web_result["studioJobId"] = job_dir.name
    for key in ("audioPath", "videoPath", "midiPath", "originalAudioPath", "originalVideoPath"):
        path = web_result.pop(key, None)
        if path:
            relative = Path(path).resolve().relative_to(job_dir).as_posix()
            # Cache-buster: a re-render writes new sound into the same file names.
            web_result[key.replace("Path", "Url")] = f"{output_url(job_dir.name, relative)}?v={uuid4().hex[:8]}"
    return web_result


def process_studio_job(job_id: str, input_media: Path, stems_dir: Path | None = None,
                       start: float = 0.0, duration: float | None = None):
    """Studio version demo (pipeline.studio): local paths become /outputs URLs."""
    job_output_dir = OUTPUT_DIR / job_id
    try:
        result = pipeline.studio(input_media=input_media, output_dir=job_output_dir,
                                 progress=_progress_callback(job_id), stems_dir=stems_dir,
                                 start=start, duration=duration)
        update_job(job_id, progress=100, status="Done.", result=_web_studio_result(result))
    except subprocess.CalledProcessError as error:
        update_job(job_id, progress=100, status="Error.", error=_subprocess_error(error))
    except Exception as error:
        update_job(job_id, progress=100, status="Error.", error=str(error))


@app.post("/api/studio")
async def studio(
    file: UploadFile | None = File(None),
    separateJobId: str | None = Form(None),
    start: str | None = Form(None),
    duration: str | None = Form(None),
):
    """Demo: fancam video/audio -> studio version (opt-in endpoint; other endpoints unchanged).
    Either upload a file, or pass separateJobId to reuse an earlier /api/separate upload and its stems."""
    job_id = str(uuid4())
    stems_dir = None
    if separateJobId:
        source = JOBS.get(separateJobId)
        uploads = sorted(UPLOAD_DIR.glob(f"{separateJobId}.*"))
        if not source or source.get("mode") != "separate" or not source.get("result") or not uploads:
            return {"error": "That separation is not available any more. Upload the file again."}
        input_media, stems_dir = uploads[0], OUTPUT_DIR / separateJobId
    elif file is not None:
        input_media = UPLOAD_DIR / f"{job_id}{Path(file.filename or '').suffix or '.mp4'}"
        await save_upload(file, input_media)
    else:
        return {"error": "Upload a file or choose a separated song."}

    def seconds(value: str | None) -> float | None:
        try:
            return max(0.0, float(value)) if value not in (None, "") else None
        except ValueError:
            return None

    JOBS[job_id] = {"jobId": job_id, "mode": "studio", "progress": 0, "status": "Queued.", "error": None, "result": None}
    start_job(job_id, process_studio_job, input_media, stems_dir, seconds(start) or 0.0, seconds(duration))
    return {"jobId": job_id}


@app.post("/api/studio/{studio_job_id}/rerender")
async def studio_rerender(studio_job_id: str, sounds: str = Form("{}")):
    """Play an earlier studio version again with other sounds per track ({"<track index>": sound})."""
    source = JOBS.get(studio_job_id)
    if not source or source.get("mode") != "studio" or not source.get("result"):
        return {"error": "That studio version is not available any more. Make it again."}
    try:
        chosen = {str(k): str(v) for k, v in json.loads(sounds or "{}").items()}
    except (ValueError, AttributeError):
        return {"error": "Sounds must be a JSON object."}
    job_id = str(uuid4())
    JOBS[job_id] = {"jobId": job_id, "mode": "studio-rerender", "progress": 0, "status": "Queued.", "error": None, "result": None}

    def work(job_id: str):
        try:
            result = pipeline.studio_rerender(OUTPUT_DIR / studio_job_id, chosen, progress=_progress_callback(job_id))
            update_job(job_id, progress=100, status="Done.", result=_web_studio_result(result))
        except pipeline.JobCancelled:
            raise
        except Exception as error:
            update_job(job_id, progress=100, status="Error.", error=str(error))

    # A cancelled re-render keeps the studio job's folder: only this job's own (empty) folder is removed.
    start_job(job_id, work)
    return {"jobId": job_id}


@app.post("/api/studio-samples/install")
async def install_studio_samples():
    """Download and unpack the studio sample pack on this machine (a job; poll /api/jobs/{id})."""
    job_id = str(uuid4())
    JOBS[job_id] = {"jobId": job_id, "mode": "install-samples", "progress": 0, "status": "Queued.", "error": None, "result": None}

    def work(job_id: str):
        try:
            update_job(job_id, progress=100, status="Done.",
                       result=pipeline.install_studio_samples(progress=_progress_callback(job_id)))
        except pipeline.JobCancelled:
            raise
        except Exception as error:
            update_job(job_id, progress=100, status="Error.", error=str(error))

    start_job(job_id, work)
    return {"jobId": job_id}


@app.post("/api/instruments")
async def instruments():
    """List the VST3 / Audio Unit instruments on this machine (a job; poll /api/jobs/{id}).
    result = {instruments: [{format, id, name, manufacturer, path?}], failed: [{name, error}]}."""
    job_id = str(uuid4())
    JOBS[job_id] = {"jobId": job_id, "mode": "instruments", "progress": 0, "status": "Queued.", "error": None, "result": None}

    def work(job_id: str):
        try:
            update_job(job_id, progress=100, status="Done.", result=pipeline.list_instruments(progress=_progress_callback(job_id)))
        except pipeline.JobCancelled:
            raise
        except Exception as error:
            update_job(job_id, progress=100, status="Error.", error=str(error))

    start_job(job_id, work)
    return {"jobId": job_id}


@app.post("/api/instrument-render")
async def instrument_render(files: list[UploadFile] = File(...), parts: str = Form(...)):
    """Play MIDI parts through the user's own instruments and mix them (a job).
    files[i] is the MIDI of parts[i]; parts = JSON [{label, instrument: {format, id, path?, name}}].
    result = {audioUrl, audioFileName, parts: [{label, instrument, ok, error?}], mode: "instrument-render"}."""
    try:
        chosen = json.loads(parts or "[]")
        assert isinstance(chosen, list) and len(chosen) == len(files) and chosen
    except (ValueError, AssertionError):
        return {"error": "Send one MIDI file per part."}
    job_id = str(uuid4())
    for index, (upload, part) in enumerate(zip(files, chosen)):
        midi_path = UPLOAD_DIR / f"{job_id}.part{index + 1}.mid"
        await save_upload(upload, midi_path)
        part["midiPath"] = str(midi_path)
    JOBS[job_id] = {"jobId": job_id, "mode": "instrument-render", "progress": 0, "status": "Queued.", "error": None, "result": None}

    def work(job_id: str):
        try:
            result = pipeline.render_instruments(chosen, OUTPUT_DIR / job_id, progress=_progress_callback(job_id))
            audio = Path(result.pop("audioPath"))
            result["audioUrl"] = f"{output_url(job_id, audio.name)}?v={uuid4().hex[:8]}"
            update_job(job_id, progress=100, status="Done.", result=result)
        except pipeline.JobCancelled:
            raise
        except Exception as error:
            update_job(job_id, progress=100, status="Error.", error=str(error))

    start_job(job_id, work)
    return {"jobId": job_id}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    if job_id not in JOBS:
        return {"error": "Job not found"}
    return JOBS[job_id]


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Stop a running job: its worker processes are killed and its upload and outputs removed.
    The job then reads status "Cancelled.", error "Cancelled.", cancelled true."""
    job = JOBS.get(job_id)
    if job is None:
        return {"error": "Job not found"}
    token = CANCEL_TOKENS.get(job_id)
    if token is None or job.get("result") is not None:
        return {"jobId": job_id, "cancelled": bool(job.get("cancelled")), "status": job.get("status")}
    await run_in_threadpool(token.cancel)
    _mark_cancelled(job_id)
    return {"jobId": job_id, "cancelled": True, "status": "Cancelled."}
