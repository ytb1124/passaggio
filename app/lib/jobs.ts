// Backend jobs that the user can cancel, for the web API (polling) and the desktop app (events).

export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000").replace(/\/$/, "");

/** Thrown when the user cancelled the job. The caller puts its screen back to the start. */
export class JobCancelledError extends Error {
  constructor() {
    super("Cancelled.");
    this.name = "JobCancelledError";
  }
}

export function isJobCancelled(error: unknown): error is JobCancelledError {
  return error instanceof JobCancelledError;
}

export type ProgressHandler = (progress: number, status: string) => void;

function sleep(ms: number, signal?: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) return reject(new JobCancelledError());
    const timer = window.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new JobCancelledError());
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/** Asks the web backend to stop a job (kills its worker processes, removes its files). */
export async function cancelWebJob(jobId: string) {
  try {
    await fetch(`${API_BASE_URL}/api/jobs/${jobId}/cancel`, { method: "POST" });
  } catch {
    // The job keeps running on the backend; the screen still goes back to the start.
  }
}

/** Polls a started web job until it has a result. Aborting the signal cancels it on the backend. */
export async function pollWebJob<T>(
  jobId: string,
  onProgress?: ProgressHandler,
  signal?: AbortSignal,
  intervalMs = 1000
): Promise<T> {
  try {
    for (;;) {
      await sleep(intervalMs, signal);
      const response = await fetch(`${API_BASE_URL}/api/jobs/${jobId}`, { signal });
      if (!response.ok) throw new Error("Job polling failed.");
      const job = await response.json();
      if (job.cancelled) throw new JobCancelledError();
      onProgress?.(job.progress ?? 0, job.status ?? "");
      if (job.error) throw new Error(String(job.error));
      if (job.result) return job.result as T;
    }
  } catch (error) {
    if (signal?.aborted) {
      void cancelWebJob(jobId);
      throw new JobCancelledError();
    }
    throw error;
  }
}

/** Starts a web job (POST returning {jobId}) and polls it. */
export async function runWebJob<T>(
  path: string,
  body: FormData | null,
  onProgress?: ProgressHandler,
  signal?: AbortSignal,
  intervalMs = 1000
): Promise<T> {
  let started: { jobId?: string; error?: string };
  try {
    const response = await fetch(`${API_BASE_URL}${path}`, { method: "POST", body: body ?? undefined, signal });
    started = await response.json();
    if (!response.ok || started.error || !started.jobId) {
      throw new Error(started.error || `Request failed (${response.status}).`);
    }
  } catch (error) {
    if (signal?.aborted) throw new JobCancelledError();
    throw error;
  }
  if (signal?.aborted) {
    void cancelWebJob(started.jobId!);
    throw new JobCancelledError();
  }
  return pollWebJob<T>(started.jobId!, onProgress, signal, intervalMs);
}
