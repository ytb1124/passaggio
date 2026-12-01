import { convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { JobCancelledError } from "./jobs";

export type DesktopMode = "piano" | "bass" | "drums" | "general";

type BackendEvent = {
  jobId: string;
  event: {
    type?: "progress" | "completed" | "error" | "cancelled";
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
  onProgress?: DesktopProgressHandler,
  signal?: AbortSignal
) {
  // Raw bytes like the other jobs; beat tracking on, as on the web.
  return runTrackedJob<DesktopTranscriptionResult>(async () => {
    const bytes = new Uint8Array(await file.arrayBuffer());
    return invoke<string>("start_raw_job", bytes, {
      headers: { "x-kind": "transcribe", "x-mode": mode, "x-beat-grid": "true", "x-file-ext": fileExtension(file) },
    });
  }, onProgress, signal);
}

/**
 * Runs one backend job and settles with its own "completed" event. Events are matched by
 * job id (events that arrive before the id is known are held, then filtered), so several
 * jobs can run at once. Aborting the signal stops the job (cancel_job) and rejects with
 * JobCancelledError.
 */
async function runTrackedJob<T>(
  start: () => Promise<string>,
  onProgress?: DesktopProgressHandler,
  signal?: AbortSignal
): Promise<T> {
  type Payload = { job_id: string; event: BackendEvent["event"] };
  let jobId: string | undefined;
  let unlisten: UnlistenFn | undefined;
  let onAbort: (() => void) | undefined;
  const early: Payload[] = [];
  if (signal?.aborted) throw new JobCancelledError();
  try {
    return await new Promise<T>(async (resolve, reject) => {
      const handle = ({ job_id, event }: Payload) => {
        if (job_id !== jobId || !event) return;
        if (event.type === "progress") onProgress?.(event.progress ?? 0, event.status ?? "");
        if (event.type === "error") reject(new Error(event.error || "Desktop backend failed."));
        if (event.type === "cancelled") reject(new JobCancelledError());
        if (event.type === "completed") resolve(event as unknown as T);
      };
      onAbort = () => {
        if (jobId) void invoke("cancel_job", { jobId });
        reject(new JobCancelledError());
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      try {
        unlisten = await listen<Payload>("passaggio://backend-event", ({ payload }) => {
          if (jobId === undefined) early.push(payload);
          else handle(payload);
        });
        jobId = await start();
        // Cancelled while the job was starting: stop it now that it has an id.
        if (signal?.aborted) void invoke("cancel_job", { jobId });
        early.splice(0).forEach(handle);
      } catch (error) {
        reject(error instanceof Error ? error : new Error(String(error)));
      }
    });
  } finally {
    if (onAbort) signal?.removeEventListener("abort", onAbort);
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

export function runDesktopSeparation(file: File, onProgress?: DesktopProgressHandler, signal?: AbortSignal) {
  return runTrackedJob<DesktopSeparationResult>(() => startRawJob("separate", file), onProgress, signal);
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
export function runDesktopStudio(file: File, onProgress?: DesktopProgressHandler, signal?: AbortSignal) {
  return runTrackedJob<DesktopStudioResult>(() => startRawJob("studio", file), onProgress, signal);
}

/** Studio version from an earlier separation in this app (reuses its stems). */
export function runDesktopStudioFromStems(
  options: { sourcePath: string; stemsDir: string; start?: number; duration?: number },
  onProgress?: DesktopProgressHandler,
  signal?: AbortSignal
) {
  return runTrackedJob<DesktopStudioResult>(
    () =>
      invoke<string>("start_studio_from_stems", {
        sourcePath: options.sourcePath,
        stemsDir: options.stemsDir,
        start: options.start ?? null,
        duration: options.duration ?? null,
      }),
    onProgress,
    signal
  );
}

/** Play an earlier studio version again with other sounds per track (takes seconds). */
export function runDesktopStudioRerender(
  jobDir: string,
  sounds: Record<string, string>,
  onProgress?: DesktopProgressHandler,
  signal?: AbortSignal
) {
  return runTrackedJob<DesktopStudioResult>(
    () => invoke<string>("start_studio_rerender", { jobDir, sounds: JSON.stringify(sounds) }),
    onProgress,
    signal
  );
}

export function runDesktopInstallSamples(onProgress?: DesktopProgressHandler, signal?: AbortSignal) {
  return runTrackedJob<{ installed: boolean; path: string }>(
    () => invoke<string>("start_install_samples"),
    onProgress,
    signal
  );
}

/** One of the user's own instruments (Audio Unit or VST3) found on this Mac. */
export type UserInstrument = { format: "au" | "vst3"; id: string; name: string; manufacturer?: string; path?: string };
export type InstrumentList = { instruments: UserInstrument[]; failed: { name: string; error: string }[] };
export type InstrumentRenderPartResult = { label: string; instrument?: string; ok: boolean; error?: string };

export function runDesktopListInstruments(onProgress?: DesktopProgressHandler, signal?: AbortSignal) {
  return runTrackedJob<InstrumentList>(() => invoke<string>("start_list_instruments"), onProgress, signal);
}

/** Plays MIDI parts through the chosen instruments and mixes them to one WAV. */
export function runDesktopInstrumentRender(
  parts: { midi: Uint8Array; label: string; instrument: UserInstrument }[],
  onProgress?: DesktopProgressHandler,
  signal?: AbortSignal
) {
  return runTrackedJob<{ audioPath: string; audioFileName: string; parts: InstrumentRenderPartResult[] }>(
    () =>
      invoke<string>("start_instrument_render", {
        parts: parts.map((part) => ({ midi: Array.from(part.midi), label: part.label, instrument: part.instrument })),
      }),
    onProgress,
    signal
  );
}
