"use client";

// "Play with my instruments": the edited MIDI is played through the user's own VST3 / Audio Unit
// instruments installed on this Mac and mixed to a WAV to listen to and save. Rendering is offline
// (not live). Desktop runs it in the app; the web (development) uses the backend on the same Mac.
import { useRef, useState } from "react";
import {
  desktopAssetUrl,
  isDesktopRuntime,
  runDesktopInstrumentRender,
  runDesktopListInstruments,
  type InstrumentList,
  type InstrumentRenderPartResult,
  type UserInstrument,
} from "./lib/desktop-backend";
import { isJobCancelled, runWebJob } from "./lib/jobs";

export type RenderPartSource = {
  /** Track index in the editor, or -1 for a file without tracks. */
  key: number;
  label: string;
  noteCount: number;
  /** The part's notes as a MIDI file (with the song's tempo map). */
  midi: () => Uint8Array;
};

const COPY = {
  en: {
    title: "Play with my instruments",
    hint: "Your own VST3 and Audio Unit instruments on this Mac. The MIDI is played through them into a WAV.",
    find: "Find my instruments",
    finding: "Looking for instruments...",
    none: "No VST3 or Audio Unit instruments found.",
    skip: "Don't play",
    render: "Play through instruments",
    rendering: "Playing through your instruments...",
    cancel: "Cancel",
    save: "Save WAV",
    failedPart: (label: string, error: string) => `${label}: ${error}`,
    failedPlugins: (count: number) => `${count} plugin(s) could not be loaded`,
    failed: "That didn't work.",
    notes: (count: number) => `${count} notes`,
    pickOne: "Choose an instrument for at least one track.",
  },
  ko: {
    title: "내 가상악기로 듣기",
    hint: "이 Mac에 설치된 VST3·Audio Unit 악기로 MIDI를 연주해 WAV로 만들어요.",
    find: "내 악기 찾기",
    finding: "악기를 찾는 중...",
    none: "VST3나 Audio Unit 악기를 찾지 못했어요.",
    skip: "연주 안 함",
    render: "가상악기로 연주하기",
    rendering: "가상악기로 연주하는 중...",
    cancel: "취소",
    save: "WAV 저장",
    failedPart: (label: string, error: string) => `${label}: ${error}`,
    failedPlugins: (count: number) => `불러오지 못한 플러그인 ${count}개`,
    failed: "실패했어요.",
    notes: (count: number) => `노트 ${count}개`,
    pickOne: "트랙 하나 이상에 악기를 골라 주세요.",
  },
};

export function InstrumentRenderPanel({ language, parts }: { language: "en" | "ko"; parts: RenderPartSource[] }) {
  const copy = COPY[language];
  const [list, setList] = useState<InstrumentList | null>(null);
  const [scan, setScan] = useState({ busy: false, error: "" });
  const [choices, setChoices] = useState<Record<number, string>>({});
  const [job, setJob] = useState<{ busy: boolean; progress: number; error: string }>({ busy: false, progress: 0, error: "" });
  const [result, setResult] = useState<{ url: string; fileName: string; parts: InstrumentRenderPartResult[] } | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  async function findInstruments() {
    setScan({ busy: true, error: "" });
    try {
      const found = isDesktopRuntime()
        ? await runDesktopListInstruments()
        : await runWebJob<InstrumentList>("/api/instruments", null);
      setList(found);
      // A sensible first choice: the first instrument for every track that has notes.
      const first = found.instruments[0]?.id;
      if (first) setChoices(Object.fromEntries(parts.filter((part) => part.noteCount > 0).map((part) => [part.key, first])));
      setScan({ busy: false, error: "" });
    } catch (error) {
      setScan({ busy: false, error: error instanceof Error ? error.message : String(error) });
    }
  }

  async function renderParts() {
    if (!list) return;
    const chosen = parts
      .filter((part) => part.noteCount > 0 && choices[part.key])
      .map((part) => ({ part, instrument: list.instruments.find((item) => item.id === choices[part.key]) }))
      .filter((item): item is { part: RenderPartSource; instrument: UserInstrument } => Boolean(item.instrument));
    if (chosen.length === 0) {
      setJob({ busy: false, progress: 0, error: copy.pickOne });
      return;
    }
    const controller = (abortRef.current = new AbortController());
    setJob({ busy: true, progress: 0, error: "" });
    setResult(null);
    const onProgress = (progress: number) => setJob((state) => ({ ...state, progress }));
    try {
      if (isDesktopRuntime()) {
        const done = await runDesktopInstrumentRender(
          chosen.map(({ part, instrument }) => ({ midi: part.midi(), label: part.label, instrument })),
          onProgress,
          controller.signal
        );
        setResult({ url: `${desktopAssetUrl(done.audioPath)}?v=${Date.now()}`, fileName: done.audioFileName, parts: done.parts });
      } else {
        const form = new FormData();
        chosen.forEach(({ part }, index) => {
          const bytes = part.midi();
          const buffer = new ArrayBuffer(bytes.byteLength);
          new Uint8Array(buffer).set(bytes);
          form.append("files", new Blob([buffer], { type: "audio/midi" }), `part${index + 1}.mid`);
        });
        form.append("parts", JSON.stringify(chosen.map(({ part, instrument }) => ({ label: part.label, instrument }))));
        const done = await runWebJob<{ audioUrl: string; audioFileName: string; parts: InstrumentRenderPartResult[] }>(
          "/api/instrument-render",
          form,
          onProgress,
          controller.signal
        );
        setResult({ url: done.audioUrl, fileName: done.audioFileName, parts: done.parts });
      }
      setJob({ busy: false, progress: 100, error: "" });
    } catch (error) {
      setJob({ busy: false, progress: 0, error: isJobCancelled(error) ? "" : error instanceof Error ? error.message : String(error) });
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
    }
  }

  const instruments = list?.instruments ?? [];
  return (
    <div className="instrument-render-panel">
      <div className="instrument-render-heading">
        <strong>{copy.title}</strong>
        <span>{copy.hint}</span>
      </div>
      {!list ? (
        <button type="button" onClick={() => void findInstruments()} disabled={scan.busy || parts.every((part) => part.noteCount === 0)}>
          {scan.busy ? copy.finding : copy.find}
        </button>
      ) : instruments.length === 0 ? (
        <p className="instrument-render-note">{copy.none}</p>
      ) : (
        <>
          <div className="instrument-render-rows">
            {parts.map((part) => (
              <label key={part.key} className="instrument-render-row">
                <span>
                  {part.label} <small>{copy.notes(part.noteCount)}</small>
                </span>
                <select
                  value={choices[part.key] ?? ""}
                  disabled={part.noteCount === 0 || job.busy}
                  onChange={(event) => setChoices((current) => ({ ...current, [part.key]: event.target.value }))}
                >
                  <option value="">{copy.skip}</option>
                  {instruments.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name}
                      {item.manufacturer ? ` · ${item.manufacturer}` : ""} ({item.format === "au" ? "AU" : "VST3"})
                    </option>
                  ))}
                </select>
              </label>
            ))}
          </div>
          <div className="instrument-render-actions">
            <button type="button" onClick={() => void renderParts()} disabled={job.busy}>
              {job.busy ? copy.rendering : copy.render}
            </button>
            {job.busy && (
              <>
                <div className="processing-track" aria-label={`${job.progress}%`}>
                  <div style={{ width: `${job.progress}%` }} />
                </div>
                <button type="button" className="job-cancel-button" onClick={() => abortRef.current?.abort()}>
                  {copy.cancel}
                </button>
              </>
            )}
          </div>
          {list.failed.length > 0 && (
            <p className="instrument-render-note" title={list.failed.map((item) => `${item.name}: ${item.error}`).join("\n")}>
              {copy.failedPlugins(list.failed.length)}
            </p>
          )}
        </>
      )}
      {scan.error && <p className="next-step-error">{copy.failed} {scan.error}</p>}
      {job.error && <p className="next-step-error">{copy.failed} {job.error}</p>}
      {result && (
        <div className="instrument-render-result">
          <audio controls src={result.url} />
          <a href={result.url} download={result.fileName}>
            {copy.save}
          </a>
          {result.parts
            .filter((part) => !part.ok)
            .map((part) => (
              <p key={part.label} className="next-step-error">
                {copy.failedPart(part.label, part.error ?? "")}
              </p>
            ))}
        </div>
      )}
    </div>
  );
}
