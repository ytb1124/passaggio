"use client";

// Studio version demo: upload a fancam video (or audio), get the band re-played with samples
// and the original vocals on top. Desktop: the backend inside the app. Web: POST /api/studio.
import { useState } from "react";
import {
  desktopAssetUrl,
  isDesktopRuntime,
  runDesktopStudio,
  type DesktopStudioResult,
} from "./lib/desktop-backend";

const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000").replace(/\/$/, "");
const STUDIO_SAMPLES_URL = "https://github.com/ytb1124/passaggio/releases";
const STUDIO_SAMPLES_FOLDER = "~/Library/Application Support/Passaggio/studio-samples";

const COPY = {
  en: {
    title: "Studio version (demo)",
    description:
      "Upload a fancam video or a live recording. The band is transcribed, played again with clean samples, and the original vocals go on top.",
    notice:
      "This is a demo and results can be rough. Simple four-piece band songs (vocals, guitar, bass, drums, keys) work best. It takes a few minutes.",
    upload: "Upload video or audio",
    uploadHint: "MP4, MOV or an audio file",
    working: "Making the studio version...",
    done: "Studio version ready",
    saveVideo: "Save video",
    saveAudio: "Save audio",
    saveMidi: "Save band MIDI",
    appSamples: "Made with the app's built-in sounds.",
    studioSamples: "Made with the studio sample pack.",
    betterSound: "For better sound, download the studio sample pack (about 2.6 GB) and unzip it into",
    download: "Download page",
    credits:
      "Studio pack credits: Salamander Grand Piano V3 by Alexander Holm (CC BY 3.0), Greg Sullivan E-Pianos (CC BY 3.0), Karoryfer, Versilian Studios and D. Smolken samples (CC0).",
    failed: "The studio version could not be made.",
  },
  ko: {
    title: "스튜디오 버전 (데모)",
    description:
      "직캠 영상이나 라이브 녹음을 올리면 밴드 연주를 MIDI로 옮겨 깨끗한 샘플로 다시 연주하고, 원래 보컬을 얹어 줘요.",
    notice:
      "데모 버전이라 결과가 거칠 수 있어요. 보컬·기타·베이스·드럼(·건반) 정도의 간단한 4인조 밴드 곡을 권장합니다. 몇 분 걸려요.",
    upload: "영상 또는 오디오 올리기",
    uploadHint: "MP4, MOV 또는 오디오 파일",
    working: "스튜디오 버전을 만드는 중...",
    done: "스튜디오 버전 완성",
    saveVideo: "영상 저장",
    saveAudio: "오디오 저장",
    saveMidi: "밴드 MIDI 저장",
    appSamples: "앱 기본 소리로 만들었어요.",
    studioSamples: "스튜디오 샘플로 만들었어요.",
    betterSound: "더 좋은 소리를 원하면 스튜디오 샘플(약 2.6 GB)을 받아 다음 폴더에 압축을 풀어 주세요:",
    download: "다운로드 페이지",
    credits:
      "스튜디오 샘플 출처: Salamander Grand Piano V3 by Alexander Holm (CC BY 3.0), Greg Sullivan E-Pianos (CC BY 3.0), Karoryfer·Versilian Studios·D. Smolken 샘플 (CC0).",
    failed: "스튜디오 버전을 만들지 못했어요.",
  },
};

/** What the panel shows: playable URLs, whichever backend made them. */
type StudioView = {
  audioUrl: string;
  audioFileName: string;
  videoUrl?: string;
  videoFileName?: string;
  midiUrl: string;
  midiFileName: string;
  samples: "app" | "studio";
};

function fromDesktop(result: DesktopStudioResult): StudioView {
  return {
    audioUrl: desktopAssetUrl(result.audioPath),
    audioFileName: result.audioFileName,
    videoUrl: result.videoPath ? desktopAssetUrl(result.videoPath) : undefined,
    videoFileName: result.videoFileName,
    midiUrl: desktopAssetUrl(result.midiPath),
    midiFileName: result.midiFileName,
    samples: result.samples,
  };
}

async function runWebStudio(file: File, onProgress: (progress: number, status: string) => void): Promise<StudioView> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch(`${API_BASE_URL}/api/studio`, { method: "POST", body: formData });
  if (!response.ok) throw new Error(`Upload failed (${response.status}).`);
  const { jobId } = (await response.json()) as { jobId: string };
  for (;;) {
    await new Promise((resolve) => window.setTimeout(resolve, 1500));
    const job = await (await fetch(`${API_BASE_URL}/api/jobs/${jobId}`)).json();
    onProgress(job.progress ?? 0, job.status ?? "");
    if (job.error) throw new Error(String(job.error));
    if (job.result) return job.result as StudioView;
  }
}

export function StudioDemoPanel({ language }: { language: "en" | "ko" }) {
  const copy = COPY[language];
  const [isWorking, setIsWorking] = useState(false);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [result, setResult] = useState<StudioView | null>(null);

  async function handleFile(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    setIsWorking(true);
    setProgress(0);
    setStatus("");
    setError("");
    setResult(null);
    try {
      const onProgress = (value: number, text: string) => {
        setProgress(value);
        setStatus(text);
      };
      setResult(isDesktopRuntime() ? fromDesktop(await runDesktopStudio(file, onProgress)) : await runWebStudio(file, onProgress));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setIsWorking(false);
    }
  }

  return (
    <div className="individual-convert-panel studio-demo-panel">
      <div className="individual-convert-heading">
        <span>03</span>
        <div>
          <h2>{copy.title}</h2>
          <p>{copy.description}</p>
        </div>
      </div>
      <p className="studio-demo-notice">{copy.notice}</p>
      <input
            id="passaggio-studio-upload"
            className="stem-upload-input"
            type="file"
            accept="video/*,audio/*"
            onChange={handleFile}
            disabled={isWorking}
            aria-label={copy.upload}
          />
          <label
            className={`studio-demo-trigger${isWorking ? " is-disabled" : ""}`}
            htmlFor="passaggio-studio-upload"
          >
            <strong>{copy.upload}</strong>
            <small>{copy.uploadHint}</small>
          </label>
      {isWorking && (
        <div className="studio-demo-progress" aria-live="polite">
          <p>{status || copy.working}</p>
          <div className="processing-track" aria-label={`${progress}%`}>
            <div style={{ width: `${progress}%` }} />
          </div>
        </div>
      )}
      {error && (
        <p className="studio-demo-error" role="alert">
          {copy.failed} {error}
        </p>
      )}
      {result && (
        <div className="studio-demo-result">
          <p className="studio-demo-done">{copy.done}</p>
          {result.videoUrl ? <video controls src={result.videoUrl} /> : <audio controls src={result.audioUrl} />}
          <div className="studio-demo-links">
            {result.videoUrl && (
              <a href={result.videoUrl} download={result.videoFileName}>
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
          <p className="studio-demo-hint">{result.samples === "studio" ? copy.studioSamples : copy.appSamples}</p>
        </div>
      )}
      {(!result || result.samples === "app") && (
        <p className="studio-demo-hint">
          {copy.betterSound} <code>{STUDIO_SAMPLES_FOLDER}</code> ·{" "}
          <a href={STUDIO_SAMPLES_URL} target="_blank" rel="noreferrer">
            {copy.download}
          </a>
        </p>
      )}
      {result?.samples === "studio" && <p className="studio-demo-hint">{copy.credits}</p>}
    </div>
  );
}
