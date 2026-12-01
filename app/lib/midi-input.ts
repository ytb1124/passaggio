// MIDI keyboard input with one interface for both runtimes:
// - desktop app (Tauri): the macOS WebView has no Web MIDI, so Rust (midir) reads the port and
//   sends the raw bytes as "passaggio://midi" events;
// - browser (development): Web MIDI.
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { isDesktopRuntime } from "./desktop-backend";

export type MidiInputDevice = { id: string; name: string };

export type MidiKeyMessage =
  | { type: "noteon"; note: number; velocity: number }
  | { type: "noteoff"; note: number }
  | { type: "sustain"; down: boolean };

/** Raw MIDI bytes -> the messages the editor uses (note on/off on any channel, CC64 sustain). */
export function parseMidiBytes(data: ArrayLike<number>): MidiKeyMessage | null {
  if (data.length < 2) return null;
  const kind = data[0] & 0xf0;
  const note = data[1] & 0x7f;
  const value = data.length > 2 ? data[2] & 0x7f : 0;
  if (kind === 0x90 && value > 0) return { type: "noteon", note, velocity: value };
  if (kind === 0x80 || (kind === 0x90 && value === 0)) return { type: "noteoff", note };
  if (kind === 0xb0 && note === 64) return { type: "sustain", down: value >= 64 };
  return null;
}

export interface MidiInputBackend {
  /** False when this runtime cannot read MIDI (e.g. Safari without Web MIDI). */
  readonly supported: boolean;
  list(): Promise<MidiInputDevice[]>;
  /** Opens one input; messages arrive until disconnect() or until another connect(). */
  connect(id: string, onMessage: (message: MidiKeyMessage) => void): Promise<void>;
  disconnect(): Promise<void>;
}

class WebMidiBackend implements MidiInputBackend {
  private access: MIDIAccess | null = null;
  private input: MIDIInput | null = null;

  get supported() {
    return typeof navigator !== "undefined" && "requestMIDIAccess" in navigator;
  }

  private async getAccess() {
    if (!this.access) this.access = await navigator.requestMIDIAccess();
    return this.access;
  }

  async list() {
    if (!this.supported) return [];
    const access = await this.getAccess();
    return [...access.inputs.values()]
      .filter((input) => input.state === "connected")
      .map((input) => ({ id: input.id, name: input.name || input.id }));
  }

  async connect(id: string, onMessage: (message: MidiKeyMessage) => void) {
    await this.disconnect();
    const access = await this.getAccess();
    const input = access.inputs.get(id);
    if (!input) throw new Error("That MIDI input is not connected.");
    input.onmidimessage = (event) => {
      const message = event.data ? parseMidiBytes(event.data) : null;
      if (message) onMessage(message);
    };
    await input.open();
    this.input = input;
  }

  async disconnect() {
    if (this.input) {
      this.input.onmidimessage = null;
      await this.input.close().catch(() => undefined);
      this.input = null;
    }
  }
}

class DesktopMidiBackend implements MidiInputBackend {
  private unlisten: UnlistenFn | null = null;
  readonly supported = true;

  async list() {
    return invoke<MidiInputDevice[]>("midi_list_inputs");
  }

  async connect(id: string, onMessage: (message: MidiKeyMessage) => void) {
    await this.disconnect();
    this.unlisten = await listen<{ bytes: number[] }>("passaggio://midi", ({ payload }) => {
      const message = parseMidiBytes(payload.bytes);
      if (message) onMessage(message);
    });
    try {
      await invoke("midi_connect", { id });
    } catch (error) {
      await this.disconnect();
      throw error instanceof Error ? error : new Error(String(error));
    }
  }

  async disconnect() {
    this.unlisten?.();
    this.unlisten = null;
    await invoke("midi_disconnect").catch(() => undefined);
  }
}

let backend: MidiInputBackend | null = null;

export function midiInputBackend(): MidiInputBackend {
  if (!backend) backend = isDesktopRuntime() ? new DesktopMidiBackend() : new WebMidiBackend();
  return backend;
}
