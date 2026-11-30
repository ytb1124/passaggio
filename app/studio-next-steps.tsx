"use client";

// "Do more with this song": shown in the stem mixer after a song or video is separated.
// - Band MIDI: the whole song through Other/General mode (dettato), opened in the editor.
// - Studio version (demo): a 30-second preview from the playhead, or the whole song, made from
//   the stems that are already separated; original and studio sound can be compared in place.
// Desktop runs the jobs inside the app; the web uses the backend API.
import { useEffect, useRef, useState } from "react";
import {
  desktopAssetUrl,
  runDesktopInstallSamples,
  runDesktopStudioFromStems,
  runDesktopTranscription,
  type DesktopStudioResult,
} from "./lib/desktop-backend";

const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000").replace(/\/$/, "");
const PREVIEW_SECONDS = 30;

export type StudioSource =
  | { kind: "web"; separateJobId: string }
  | { kind: "desktop"; sourcePath: string; stemsDir: string };

type StudioView = {
  studioUrl: string;
  originalUrl: string;
  isVideo: boolean;
  audioUrl: string;
  audioFileName: string;
  videoFileName?: string;
  midiUrl: string;
  midiFileName: string;
  samples: "app" | "studio";
  start: number;
  duration: number | null;
};

const COPY = {
  en: {
    heading: "Do more with this song",
    bandTitle: "Band MIDI",
    bandHint: "One track per instrument",
    bandButton: "Make and open in editor",
    studioTitle: "Studio version",
    demo: "Demo",
    studioHint: "Played again with clean samples, original vocals on top. Works best with simple four-piece band songs.",
    preview: (from: string) => `30-second preview from ${from}`,
    full: "Whole song",
    about: (minutes: string) => `about ${minutes}`,
    keepUsing: "You can keep using the mixer while this runs.",
    original: "Original sound",
    studio: "Studio version",
    abHint: "Switches at the same spot",
    saveVideo: "Save video",
    saveAudio: "Save audio",
    saveMidi: "Save band MIDI",
    appSamples: "Made with the app's built-in sounds. The studio samples sound better.",
    studioSamples: "Made with the studio samples.",
    install: "Get studio samples (1 GB)",
    installing: "Getting studio samples...",
    installed: "Studio samples installed. Make it again to use them.",
    failed: "That didn't work.",
    previewLabel: (from: string, to: string) => `Preview ${from}–${to}`,
    fullLabel: "Whole song",
  },
  ko: {
    heading: "이 곡으로 더 하기",
    bandTitle: "밴드 전체 MIDI",
    bandHint: "악기마다 트랙을 따로 만들어요",
    bandButton: "만들고 편집기로 열기",
    studioTitle: "스튜디오 버전",
    demo: "데모",
    studioHint: "깨끗한 샘플로 다시 연주하고 원래 보컬을 얹어요. 간단한 4인조 밴드 곡을 권장합니다.",
    preview: (from: string) => `${from}부터 30초 미리보기`,
    full: "전곡 만들기",
    about: (minutes: string) => `약 ${minutes}`,
    keepUsing: "만드는 동안에도 믹서를 계속 쓸 수 있어요.",
    original: "원본 소리",
    studio: "스튜디오 버전",
    abHint: "같은 위치에서 바로 바꿔 들어요",
    saveVideo: "영상 저장",
    saveAudio: "오디오 저장",
    saveMidi: "밴드 MIDI 저장",
    appSamples: "앱 기본 소리로 만들었어요. 스튜디오 샘플을 받으면 더 좋은 소리로 만들 수 있어요.",
    studioSamples: "스튜디오 샘플로 만들었어요.",
    install: "스튜디오 샘플 받기 (1 GB)",
    installing: "스튜디오 샘플 받는 중...",
    installed: "설치했어요. 다시 만들면 스튜디오 샘플을 써요.",
    failed: "실패했어요.",
    previewLabel: (from: string, to: string) => `미리보기 ${from}–${to}`,
    fullLabel: "전곡",
  },
};

// Backend progress messages (backend/pipeline.py studio()) in Korean.
const STATUS_KO: Record<string, string> = {
  "Reading the audio...": "소리를 읽는 중...",
  "Using the separated tracks...": "나눠 둔 트랙을 쓰는 중...",
  "Separating vocals and instruments...": "보컬과 악기를 나누는 중...",
  "Transcribing the band (dettato)...": "밴드 연주를 MIDI로 옮기는 중...",
  "Transcribing the drums...": "드럼을 MIDI로 옮기는 중...",
  "Tracking beats...": "박을 찾는 중...",
  "Cleaning up the drums...": "드럼을 정리하는 중...",
  "Playing it back with samples...": "샘플로 다시 연주하는 중...",
  "Putting the new sound on the video...": "영상에 새 소리를 입히는 중...",
  "Queued.": "대기 중...",
  "Done.": "완료",
};

function clock(seconds: number) {
  const total = Math.max(0, Math.round(seconds));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

function minutesLabel(seconds: number, language: "en" | "ko") {
  if (seconds < 90) return language === "ko" ? "1분" : "1 min";
  const minutes = Math.round(seconds / 60);
  return language === "ko" ? `${minutes}분` : `${minutes} min`;
}

// Measured on this pipeline (2026-11-30): a fixed ~25 s for loading models plus ~1.2x the audio
// length for the studio version; band MIDI is about the audio length plus ~10 s.
const studioEstimate = (seconds: number) => 25 + 1.2 * seconds;
const bandEstimate = (seconds: number) => 10 + seconds;

async function runWebJob<T>(
  path: string,
  body: FormData | null,
  onProgress: (progress: number, status: string) => void
): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, { method: "POST", body: body ?? undefined });
  const started = await response.json();
  if (!response.ok || started.error || !started.jobId) throw new Error(started.error || `Request failed (${response.status}).`);
  for (;;) {
    await new Promise((resolve) => window.setTimeout(resolve, 1200));
    const job = await (await fetch(`${API_BASE_URL}/api/jobs/${started.jobId}`)).json();
    onProgress(job.progress ?? 0, job.status ?? "");
    if (job.error) throw new Error(String(job.error));
    if (job.result) return job.result as T;
  }
}

function fromDesktop(result: DesktopStudioResult): StudioView {
  const isVideo = Boolean(result.videoPath);
  return {
    studioUrl: desktopAssetUrl(result.videoPath ?? result.audioPath),
    originalUrl: desktopAssetUrl(result.originalVideoPath ?? result.originalAudioPath),
    isVideo,
    audioUrl: desktopAssetUrl(result.audioPath),
    audioFileName: result.audioFileName,
    videoFileName: result.videoFileName,
    midiUrl: desktopAssetUrl(result.midiPath),
    midiFileName: result.midiFileName,
    samples: result.samples,
    start: result.start,
    duration: result.duration,
  };
}

type WebStudioResult = {
  audioUrl: string;
  audioFileName: string;
  videoUrl?: string;
  videoFileName?: string;
  originalAudioUrl: string;
  originalVideoUrl?: string;
  midiUrl: string;
  midiFileName: string;
  samples: "app" | "studio";
  start: number;
  duration: number | null;
};

function fromWeb(result: WebStudioResult): StudioView {
  return {
    studioUrl: result.videoUrl ?? result.audioUrl,
    originalUrl: result.originalVideoUrl ?? result.originalAudioUrl,
    isVideo: Boolean(result.videoUrl),
    audioUrl: result.audioUrl,
    audioFileName: result.audioFileName,
    videoFileName: result.videoFileName,
    midiUrl: result.midiUrl,
    midiFileName: result.midiFileName,
    samples: result.samples,
    start: result.start,
    duration: result.duration,
  };
}

export function StudioNextSteps({
  language,
  source,
  sourceFile,
  songDuration,
  currentTime,
  onOpenMidi,
  onHasUnsavedResult,
}: {
  language: "en" | "ko";
  source: StudioSource | null;
  sourceFile: File | null;
  songDuration: number;
  currentTime: number;
  onOpenMidi: (url: string, fileName: string) => Promise<void>;
  onHasUnsavedResult?: (value: boolean) => void;
}) {
  const copy = COPY[language];
  const [band, setBand] = useState<{ busy: boolean; progress: number; error: string }>({ busy: false, progress: 0, error: "" });
  const [studio, setStudio] = useState<{ busy: boolean; progress: number; status: string; error: string }>({
    busy: false,
    progress: 0,
    status: "",
    error: "",
  });
  const [result, setResult] = useState<StudioView | null>(null);
  const [listening, setListening] = useState<"studio" | "original">("studio");
  const [install, setInstall] = useState<{ busy: boolean; progress: number; done: boolean; error: string }>({
    busy: false,
    progress: 0,
    done: false,
    error: "",
  });
  const mediaRef = useRef<HTMLVideoElement & HTMLAudioElement>(null);
  const resumeRef = useRef<{ time: number; play: boolean } | null>(null);

  useEffect(() => {
    onHasUnsavedResult?.(Boolean(result));
  }, [result, onHasUnsavedResult]);

  const previewStart = Math.max(0, Math.min(currentTime, Math.max(0, songDuration - PREVIEW_SECONDS)));

  async function makeBandMidi() {
    if (!sourceFile || band.busy) return;
    setBand({ busy: true, progress: 0, error: "" });
    try {
      const onProgress = (progress: number) => setBand((state) => ({ ...state, progress }));
      let url: string;
      let name: string;
      if (source?.kind === "desktop") {
        const done = await runDesktopTranscription(sourceFile, "general", onProgress);
        url = desktopAssetUrl(done.midiPath);
        name = done.midiFileName;
      } else {
        const form = new FormData();
        form.append("file", sourceFile);
        form.append("mode", "general");
        form.append("beatGrid", "true");
        const done = await runWebJob<{ midiUrl: string; midiFileName: string }>("/api/transcribe", form, onProgress);
        url = done.midiUrl;
        name = done.midiFileName;
      }
      setBand({ busy: false, progress: 100, error: "" });
      await onOpenMidi(url, name);
    } catch (reason) {
      setBand({ busy: false, progress: 0, error: reason instanceof Error ? reason.message : String(reason) });
    }
  }

  async function makeStudio(preview: boolean) {
    if (!source || studio.busy) return;
    setStudio({ busy: true, progress: 0, status: "", error: "" });
    const onProgress = (progress: number, status: string) => setStudio((state) => ({ ...state, progress, status }));
    const start = preview ? previewStart : 0;
    const duration = preview ? PREVIEW_SECONDS : undefined;
    try {
      let view: StudioView;
      if (source.kind === "desktop") {
        view = fromDesktop(
          await runDesktopStudioFromStems({ sourcePath: source.sourcePath, stemsDir: source.stemsDir, start, duration }, onProgress)
        );
      } else {
        const form = new FormData();
        form.append("separateJobId", source.separateJobId);
        form.append("start", String(start));
        if (duration) form.append("duration", String(duration));
        view = fromWeb(await runWebJob<WebStudioResult>("/api/studio", form, onProgress));
      }
      resumeRef.current = null;
      setListening("studio");
      setResult(view);
      setStudio({ busy: false, progress: 100, status: "", error: "" });
    } catch (reason) {
      setStudio({ busy: false, progress: 0, status: "", error: reason instanceof Error ? reason.message : String(reason) });
    }
  }

  function switchTo(next: "studio" | "original") {
    const media = mediaRef.current;
    if (media) resumeRef.current = { time: media.currentTime, play: !media.paused };
    setListening(next);
  }

  function resumeAfterSwitch() {
    const media = mediaRef.current;
    const resume = resumeRef.current;
    if (!media || !resume) return;
    media.currentTime = resume.time;
    if (resume.play) void media.play();
    resumeRef.current = null;
  }

  async function installSamples() {
    setInstall({ busy: true, progress: 0, done: false, error: "" });
    try {
      const onProgress = (progress: number) => setInstall((state) => ({ ...state, progress }));
      if (source?.kind === "desktop") await runDesktopInstallSamples(onProgress);
      else await runWebJob("/api/studio-samples/install", null, onProgress);
      setInstall({ busy: false, progress: 100, done: true, error: "" });
    } catch (reason) {
      setInstall({ busy: false, progress: 0, done: false, error: reason instanceof Error ? reason.message : String(reason) });
    }
  }

  const mediaSrc = result ? (listening === "studio" ? result.studioUrl : result.originalUrl) : "";

  return (
    <section className="next-steps" aria-label={copy.heading}>
      <h2>{copy.heading}</h2>
      <div className="next-steps-grid">
        <div className="next-step-card">
          <p className="next-step-title">{copy.bandTitle}</p>
          <p className="next-step-hint">
            {copy.bandHint} · {copy.about(minutesLabel(bandEstimate(songDuration), language))}
          </p>
          <button onClick={() => void makeBandMidi()} disabled={band.busy || !sourceFile}>
            {copy.bandButton}
          </button>
          {band.busy && (
            <div className="processing-track" aria-label={`${band.progress}%`}>
              <div style={{ width: `${band.progress}%` }} />
            </div>
          )}
          {band.error && <p className="next-step-error">{copy.failed} {band.error}</p>}
        </div>

        <div className="next-step-card">
          <p className="next-step-title">
            {copy.studioTitle} <span className="next-step-badge">{copy.demo}</span>
          </p>
          <p className="next-step-hint">{copy.studioHint}</p>
          <div className="next-step-actions">
            <button onClick={() => void makeStudio(true)} disabled={studio.busy || !source}>
              {copy.preview(clock(previewStart))}
              <small>{copy.about(minutesLabel(studioEstimate(PREVIEW_SECONDS), language))}</small>
            </button>
            <button onClick={() => void makeStudio(false)} disabled={studio.busy || !source}>
              {copy.full}
              <small>{copy.about(minutesLabel(studioEstimate(songDuration), language))}</small>
            </button>
          </div>
          {studio.busy && (
            <div className="next-step-progress" aria-live="polite">
              <p>{(language === "ko" && STATUS_KO[studio.status]) || studio.status}</p>
              <div className="processing-track" aria-label={`${studio.progress}%`}>
                <div style={{ width: `${studio.progress}%` }} />
              </div>
              <small>{copy.keepUsing}</small>
            </div>
          )}
          {studio.error && <p className="next-step-error">{copy.failed} {studio.error}</p>}
        </div>
      </div>

      {result && (
        <div className="next-step-result">
          <p className="next-step-title">
            {result.duration
              ? copy.previewLabel(clock(result.start), clock(result.start + result.duration))
              : copy.fullLabel}
          </p>
          {result.isVideo ? (
            <video ref={mediaRef} controls src={mediaSrc} onLoadedMetadata={resumeAfterSwitch} />
          ) : (
            <audio ref={mediaRef} controls src={mediaSrc} onLoadedMetadata={resumeAfterSwitch} />
          )}
          <div className="next-step-ab">
            <div role="group" aria-label={copy.abHint}>
              <button aria-pressed={listening === "original"} onClick={() => switchTo("original")}>
                {copy.original}
              </button>
              <button aria-pressed={listening === "studio"} onClick={() => switchTo("studio")}>
                {copy.studio}
              </button>
            </div>
            <small>{copy.abHint}</small>
          </div>
          <div className="next-step-links">
            {result.isVideo && (
              <a href={result.studioUrl} download={result.videoFileName}>
                {copy.saveVideo}
              </a>
            )}
            <a href={result.audioUrl} download={result.audioFileName}>
              {copy.saveAudio}
            </a>
            <a href={result.midiUrl} download={result.midiFileName}>
              {copy.saveMidi}
            </a>
          </div>
          {result.samples === "studio" ? (
            <p className="next-step-hint">{copy.studioSamples}</p>
          ) : (
            <div className="next-step-samples">
              <span>{install.done ? copy.installed : copy.appSamples}</span>
              {!install.done && (
                <button onClick={() => void installSamples()} disabled={install.busy}>
                  {install.busy ? `${copy.installing} ${install.progress}%` : copy.install}
                </button>
              )}
              {install.error && <p className="next-step-error">{copy.failed} {install.error}</p>}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
