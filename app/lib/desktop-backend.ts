import { convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

export type DesktopMode = "piano" | "bass" | "drums" | "general";

type BackendEvent = {
  jobId: string;
  event: {
    type?: "progress" | "completed" | "error";
    progress?: number;
    status?: string;
    mode?: string;
    midiPath?: string;
    midiFileName?: string;
    stems?: Record<string, string>;
    model?: string;
    device?: string;
    error?: string;
  };
};

export type DesktopTranscriptionResult = {
  mode: DesktopMode;
  midiPath: string;
  midiFileName: string;
  drumsStemPath?: string;
  counts?: Record<string, number>;
};

export type DesktopSeparationResult = {
  stems: Record<string, string>;
  /** The uploaded file inside the job folder (reused by the studio version). */
  inputPath?: string;
  model?: string;
  device?: string;
  mode: "separate";
};

export type DesktopProgressHandler = (progress: number, status: string) => void;

/** True only inside a Tauri WebView. Browser development remains HTTP-based. */
export function isDesktopRuntime() {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function desktopAssetUrl(path: string) {
  return convertFileSrc(path);
}

export function runDesktopTranscription(
  file: File,
  mode: DesktopMode,
  onProgress?: DesktopProgressHandler
) {
  // Raw bytes like the other jobs; beat tracking on, as on the web.
  return runTrackedJob<DesktopTranscriptionResult>(async () => {
    const bytes = new Uint8Array(await file.arrayBuffer());
    return invoke<string>("start_raw_job", bytes, {
      headers: { "x-kind": "transcribe", "x-mode": mode, "x-beat-grid": "true", "x-file-ext": fileExtension(file) },
    });
  }, onProgress);
}

/**
 * Runs one backend job and settles with its own "completed" event. Events are matched by
 * job id (events that arrive before the id is known are held, then filtered), so several
 * jobs can run at once.
 */
async function runTrackedJob<T>(start: () => Promise<string>, onProgress?: DesktopProgressHandler): Promise<T> {
  type Payload = { job_id: string; event: BackendEvent["event"] };
  let jobId: string | undefined;
  let unlisten: UnlistenFn | undefined;
  const early: Payload[] = [];
  try {
    return await new Promise<T>(async (resolve, reject) => {
      const handle = ({ job_id, event }: Payload) => {
        if (job_id !== jobId || !event) return;
        if (event.type === "progress") onProgress?.(event.progress ?? 0, event.status ?? "");
        if (event.type === "error") reject(new Error(event.error || "Desktop backend failed."));
        if (event.type === "completed") resolve(event as unknown as T);
      };
      try {
        unlisten = await listen<Payload>("passaggio://backend-event", ({ payload }) => {
          if (jobId === undefined) early.push(payload);
          else handle(payload);
        });
        jobId = await start();
        early.splice(0).forEach(handle);
      } catch (error) {
        reject(error instanceof Error ? error : new Error(String(error)));
      }
    });
  } finally {
    unlisten?.();
  }
}

function fileExtension(file: File) {
  return (file.name.split(".").pop() ?? "").replace(/[^a-z0-9]/gi, "").slice(0, 8) || "bin";
}

/** Sends the file as raw bytes (fine for large videos) instead of a JSON number array. */
async function startRawJob(kind: "separate" | "studio", file: File) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  return invoke<string>("start_raw_job", bytes, {
    headers: { "x-kind": kind, "x-file-ext": fileExtension(file) },
  });
}

export function runDesktopSeparation(file: File, onProgress?: DesktopProgressHandler) {
  return runTrackedJob<DesktopSeparationResult>(() => startRawJob("separate", file), onProgress);
}

/** One pitched track of the band MIDI and the sound it was played with. */
export type StudioPart = { index: number; name: string; program: number; notes: number; sound: string };

export type DesktopStudioResult = {
  mode: "studio";
  /** The studio job folder (for playing it again with other sounds). */
  jobDir: string;
  parts: StudioPart[];
  audioPath: string;
  audioFileName: string;
  videoPath?: string;
  videoFileName?: string;
  /** The same part of the original, for comparing (original.mp4 or mix.wav). */
  originalVideoPath?: string;
  originalAudioPath: string;
  midiPath: string;
  midiFileName: string;
  start: number;
  duration: number | null;
  /** "studio" when the downloaded studio sample pack was used, "app" for the built-in samples. */
  samples: "app" | "studio";
};

/** Studio version demo straight from a file (separates it first). */
export function runDesktopStudio(file: File, onProgress?: DesktopProgressHandler) {
  return runTrackedJob<DesktopStudioResult>(() => startRawJob("studio", file), onProgress);
}

/** Studio version from an earlier separation in this app (reuses its stems). */
export function runDesktopStudioFromStems(
  options: { sourcePath: string; stemsDir: string; start?: number; duration?: number },
  onProgress?: DesktopProgressHandler
) {
  return runTrackedJob<DesktopStudioResult>(
    () =>
      invoke<string>("start_studio_from_stems", {
        sourcePath: options.sourcePath,
        stemsDir: options.stemsDir,
        start: options.start ?? null,
        duration: options.duration ?? null,
      }),
    onProgress
  );
}

/** Play an earlier studio version again with other sounds per track (takes seconds). */
export function runDesktopStudioRerender(
  jobDir: string,
  sounds: Record<string, string>,
  onProgress?: DesktopProgressHandler
) {
  return runTrackedJob<DesktopStudioResult>(
    () => invoke<string>("start_studio_rerender", { jobDir, sounds: JSON.stringify(sounds) }),
    onProgress
  );
}

export function runDesktopInstallSamples(onProgress?: DesktopProgressHandler) {
  return runTrackedJob<{ installed: boolean; path: string }>(() => invoke<string>("start_install_samples"), onProgress);
}
