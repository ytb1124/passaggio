"""Host for the user's own VST3 instruments (pedalboard, GPL-3.0).

Audio Units are not hosted here: they go through the native helper passaggio-au-render
(packaging/au_render), because loading an AU through pedalboard took 45-80 s per plugin.

Every plugin is loaded in its own process (this script), so a plugin that crashes or hangs
cannot take the backend down; the caller runs it with a timeout.

  plugin_host.py candidates                 # JSON: VST3 instrument bundles, from their metadata only
  plugin_host.py probe <bundle>             # JSON: [{name, isInstrument}] after loading each plugin
  plugin_host.py render <bundle> <name> <in.mid> <out.wav> [--sample-rate 44100] [--tail 2.0]

Candidates come from bundle metadata (VST3 moduleinfo.json sub-category "Instrument"), so effect
plugins are never loaded during a scan.
"""
from __future__ import annotations

import argparse
import json
import mmap
import re
import sys
from pathlib import Path

PLUGIN_DIRS = [
    Path("/Library/Audio/Plug-Ins/VST3"),
    Path.home() / "Library/Audio/Plug-Ins/VST3",
]


_INSTRUMENT_CATEGORY = re.compile(rb"\x00Instrument\|[A-Za-z|]+\x00")


def _vst3_is_instrument(bundle: Path) -> bool:
    """moduleinfo.json (newer VST3 SDK) when there is one; otherwise the sub-category string the
    plugin factory carries in its binary ("Instrument|Synth" ...). Many VST3s (Surge XT, FabFilter,
    iZotope) have no moduleinfo.json. Shells that host hundreds of plugins (Waves) are skipped:
    listing one took minutes, and their instruments are also installed as Audio Units."""
    if bundle.name.lower().startswith("waveshell"):
        return False
    info = bundle / "Contents/Resources/moduleinfo.json"
    try:
        text = info.read_text(errors="ignore")
        return '"Instrument' in text or "|Instrument" in text
    except OSError:
        pass
    macos = bundle / "Contents/MacOS"
    try:
        binaries = [path for path in macos.iterdir() if path.is_file()]
    except OSError:
        return False
    for binary in binaries[:1]:
        try:
            with binary.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                return _INSTRUMENT_CATEGORY.search(data) is not None
        except (OSError, ValueError):
            return False
    return False


def cmd_candidates() -> list[dict]:
    found = []
    for folder in PLUGIN_DIRS:
        if not folder.is_dir():
            continue
        for bundle in sorted(folder.iterdir()):
            if bundle.suffix == ".vst3" and _vst3_is_instrument(bundle):
                found.append({"path": str(bundle), "format": "vst3", "names": []})
    return found


def cmd_probe(bundle: str) -> list[dict]:
    from pedalboard import VST3Plugin, load_plugin

    names = list(VST3Plugin.get_plugin_names_for_file(bundle))
    out = []
    for name in names:
        try:
            plugin = load_plugin(bundle, plugin_name=name)
            out.append({"name": name, "isInstrument": bool(plugin.is_instrument)})
        except Exception as error:  # a plugin that will not load says why
            out.append({"name": name, "isInstrument": False, "error": str(error).splitlines()[0][:200]})
    return out


def _midi_messages(midi_path: str):
    """Note on/off, sustain pedal and pitch bend of every track, with absolute times in seconds."""
    import mido
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(midi_path)
    events = []
    for inst in pm.instruments:
        for note in inst.notes:
            events.append((note.start, mido.Message("note_on", note=note.pitch, velocity=max(1, note.velocity))))
            events.append((note.end, mido.Message("note_off", note=note.pitch, velocity=0)))
        for cc in inst.control_changes:
            if cc.number == 64:
                events.append((cc.time, mido.Message("control_change", control=64, value=cc.value)))
        for bend in inst.pitch_bends:
            events.append((bend.time, mido.Message("pitchwheel", pitch=max(-8192, min(8191, bend.pitch)))))
    # Note-offs before note-ons at the same time, so repeated notes restart cleanly.
    events.sort(key=lambda item: (item[0], 0 if item[1].type == "note_off" else 1))
    messages = []
    for time, message in events:
        messages.append(message.copy(time=max(0.0, float(time))))
    end = max((time for time, _ in events), default=0.0)
    return messages, end


def cmd_render(bundle: str, name: str, midi_path: str, out_path: str, sample_rate: int, tail: float) -> dict:
    import numpy as np
    import soundfile as sf
    from pedalboard import load_plugin

    plugin = load_plugin(bundle, plugin_name=name or None)
    if not plugin.is_instrument:
        raise SystemExit(f"{name or bundle} is not an instrument.")
    messages, end = _midi_messages(midi_path)
    if not messages:
        raise SystemExit("The MIDI file has no notes.")
    duration = end + tail
    audio = plugin(messages, duration=duration, sample_rate=sample_rate, num_channels=2, buffer_size=512, reset=True)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = np.stack([audio, audio])
    sf.write(out_path, audio.T, sample_rate, subtype="FLOAT")
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return {"path": out_path, "seconds": round(duration, 3), "peak": round(peak, 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("candidates")
    p = sub.add_parser("probe")
    p.add_argument("bundle")
    r = sub.add_parser("render")
    r.add_argument("bundle")
    r.add_argument("name")
    r.add_argument("midi")
    r.add_argument("out")
    r.add_argument("--sample-rate", type=int, default=44100)
    r.add_argument("--tail", type=float, default=2.0)
    a = ap.parse_args()
    if a.cmd == "candidates":
        result = cmd_candidates()
    elif a.cmd == "probe":
        result = cmd_probe(a.bundle)
    else:
        result = cmd_render(a.bundle, a.name, a.midi, a.out, a.sample_rate, a.tail)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
