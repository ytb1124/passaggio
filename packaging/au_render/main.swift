// passaggio-au-render: lists the Audio Unit instruments installed on this Mac and renders a MIDI
// file through one of them, offline (AVAudioEngine manual rendering + AVAudioSequencer).
//
//   passaggio-au-render list
//       -> JSON [{"id": "aumu:samp:appl", "name": ..., "manufacturer": ..., "version": ...}]
//   passaggio-au-render render <id> <in.mid> <out.wav> [tail-seconds]
//       -> JSON {"path": ..., "seconds": ..., "peak": ...}
//
// Native AU hosting is used because loading an Audio Unit through pedalboard (JUCE) took 45-80 s
// per plugin on a Mac with many installed units; macOS loads the same unit in about 0.02 s.
// Build: packaging/build_au_render.sh
import AVFoundation
import Foundation

func fail(_ message: String) -> Never {
  FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
  exit(1)
}

func fourCC(_ s: String) -> OSType {
  let bytes = Array(s.utf8)
  guard bytes.count == 4 else { fail("Bad four-character code: \(s)") }
  return bytes.reduce(0) { ($0 << 8) | OSType($1) }
}

func string(_ code: OSType) -> String {
  let bytes = [24, 16, 8, 0].map { UInt8((code >> $0) & 0xff) }
  return String(bytes: bytes, encoding: .ascii) ?? "????"
}

func printJSON(_ value: Any) {
  let data = try! JSONSerialization.data(withJSONObject: value, options: [])
  print(String(data: data, encoding: .utf8)!)
}

func listInstruments() {
  var any = AudioComponentDescription()
  any.componentType = kAudioUnitType_MusicDevice
  let components = AVAudioUnitComponentManager.shared().components(matching: any)
  printJSON(components.map { c -> [String: Any] in
    let d = c.audioComponentDescription
    return [
      "id": "\(string(d.componentType)):\(string(d.componentSubType)):\(string(d.componentManufacturer))",
      "name": c.name,
      "manufacturer": c.manufacturerName,
      "version": c.versionString,
    ]
  })
}

func render(id: String, midiPath: String, outPath: String, tail: Double) {
  let parts = id.split(separator: ":", omittingEmptySubsequences: false).map(String.init)
  guard parts.count == 3 else { fail("Bad instrument id: \(id)") }
  let desc = AudioComponentDescription(
    componentType: fourCC(parts[0]), componentSubType: fourCC(parts[1]),
    componentManufacturer: fourCC(parts[2]), componentFlags: 0, componentFlagsMask: 0)

  var loaded: AVAudioUnit?
  var loadError: Error?
  var finished = false
  // AUv3 units (app extensions) load out of process and report back on the main queue, so the
  // main run loop keeps turning while we wait (a semaphore here would deadlock them).
  AVAudioUnit.instantiate(with: desc, options: []) { unit, error in
    loaded = unit
    loadError = error
    finished = true
  }
  let deadline = Date().addingTimeInterval(60)
  while !finished && Date() < deadline {
    RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.05))
  }
  guard let unit = loaded else { fail("Could not load the instrument: \(loadError?.localizedDescription ?? "unknown error")") }

  let sampleRate = 44100.0
  guard let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2) else { fail("No audio format") }
  let engine = AVAudioEngine()
  engine.attach(unit)
  engine.connect(unit, to: engine.mainMixerNode, format: format)
  do {
    try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 4096)
  } catch {
    fail("Offline rendering is not available: \(error.localizedDescription)")
  }

  let sequencer = AVAudioSequencer(audioEngine: engine)
  do {
    try sequencer.load(from: URL(fileURLWithPath: midiPath), options: [])
  } catch {
    fail("Could not read the MIDI file: \(error.localizedDescription)")
  }
  var length = 0.0
  for track in sequencer.tracks {
    track.destinationAudioUnit = unit
    length = max(length, track.lengthInSeconds)
  }
  if length <= 0 { fail("The MIDI file has no notes.") }

  do {
    try engine.start()
    sequencer.prepareToPlay()
    try sequencer.start()
  } catch {
    fail("Could not start rendering: \(error.localizedDescription)")
  }

  let total = AVAudioFramePosition((length + tail) * sampleRate)
  guard let buffer = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: engine.manualRenderingMaximumFrameCount)
  else { fail("No render buffer") }
  let file: AVAudioFile
  do {
    let settings: [String: Any] = [
      AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: sampleRate, AVNumberOfChannelsKey: 2,
      AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true,
    ]
    file = try AVAudioFile(forWriting: URL(fileURLWithPath: outPath), settings: settings,
                           commonFormat: .pcmFormatFloat32, interleaved: false)
  } catch {
    fail("Could not write \(outPath): \(error.localizedDescription)")
  }
  var peak: Float = 0
  while engine.manualRenderingSampleTime < total {
    let frames = min(AVAudioFrameCount(total - engine.manualRenderingSampleTime), buffer.frameCapacity)
    do {
      let status = try engine.renderOffline(frames, to: buffer)
      guard status == .success else { fail("Rendering stopped (\(status.rawValue)).") }
      if let channels = buffer.floatChannelData {
        for ch in 0..<Int(buffer.format.channelCount) {
          for i in 0..<Int(buffer.frameLength) { peak = max(peak, abs(channels[ch][i])) }
        }
      }
      try file.write(from: buffer)
    } catch {
      fail("Rendering failed: \(error.localizedDescription)")
    }
  }
  sequencer.stop()
  engine.stop()
  printJSON(["path": outPath, "seconds": length + tail, "peak": Double(peak)])
}

let args = CommandLine.arguments
switch args.count > 1 ? args[1] : "" {
case "list":
  listInstruments()
case "render" where args.count >= 5:
  render(id: args[2], midiPath: args[3], outPath: args[4], tail: args.count > 5 ? Double(args[5]) ?? 2.0 : 2.0)
default:
  fail("usage: passaggio-au-render list | render <id> <in.mid> <out.wav> [tail-seconds]")
}
