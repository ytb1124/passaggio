"""Virtual MIDI keyboard for testing: opens a CoreMIDI virtual source, waits for a 'go' file,
plays a short phrase (with a sustain pedal), then keeps the port open for a while.

usage (needs python-rtmidi): python eval/tools/virtual_midi_keyboard.py <go_file> <seconds_open>
Expected notes (relative to the first note): C4 0.0-0.5 vel 100, E4 0.6-1.5 vel 60 (pedal holds it
from 0.9 to 1.5), G4 1.6-2.0 vel 120.
"""
import os
import sys
import time

import rtmidi

go_file, seconds_open = sys.argv[1], float(sys.argv[2])
out = rtmidi.MidiOut()
out.open_virtual_port("Passaggio Test Keyboard")
print("port open", flush=True)
deadline = time.time() + seconds_open
while not os.path.exists(go_file) and time.time() < deadline:
    time.sleep(0.05)
if os.path.exists(go_file):
    phrase = [
        (0.0, [0x90, 60, 100]), (0.5, [0x80, 60, 0]),
        (0.6, [0x90, 64, 60]), (0.7, [0xB0, 64, 127]), (0.9, [0x80, 64, 0]),
        (1.5, [0xB0, 64, 0]),
        (1.6, [0x90, 67, 120]), (2.0, [0x90, 67, 0]),
    ]
    t0 = time.time()
    for at, message in phrase:
        time.sleep(max(0.0, t0 + at - time.time()))
        out.send_message(message)
    print("phrase sent", flush=True)
time.sleep(max(0.0, deadline - time.time()))
out.close_port()
