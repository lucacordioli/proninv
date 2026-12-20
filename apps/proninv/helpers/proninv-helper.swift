// proninv-helper: the two things the app needs from AppKit/AVFoundation
// that Rust cannot ask for cleanly. Built by scripts/build-bundle.sh and
// shipped as Contents/MacOS/proninv-helper.
//
//   proninv-helper permissions check|request microphone|screen
//       Prints "granted" or "denied". `request` shows the system prompt.
//   proninv-helper audio-devices
//       Prints one JSON object: {"input":[..],"output":[..],"default_input":..,"default_output":..}
//       with the CoreAudio device names screenpipe's --audio-device expects.
import AVFoundation
import AudioToolbox
import CoreAudio
import CoreGraphics
import Foundation

setvbuf(stdout, nil, _IOLBF, 0)
let args = Array(CommandLine.arguments.dropFirst())

func usage() -> Never {
    FileHandle.standardError.write("usage: proninv-helper permissions check|request microphone|screen | audio-devices\n".data(using: .utf8)!)
    exit(2)
}

// MARK: permissions

func runPermissions(_ verb: String, _ what: String) -> Never {
    var granted = false
    switch (verb, what) {
    case ("check", "microphone"):
        granted = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
    case ("request", "microphone"):
        let sema = DispatchSemaphore(value: 0)
        AVCaptureDevice.requestAccess(for: .audio) { ok in granted = ok; sema.signal() }
        _ = sema.wait(timeout: .now() + 120)
    case ("check", "screen"):
        granted = CGPreflightScreenCaptureAccess()
    case ("request", "screen"):
        granted = CGRequestScreenCaptureAccess()
    default:
        usage()
    }
    print(granted ? "granted" : "denied")
    exit(granted ? 0 : 1)
}

// MARK: audio devices

func deviceName(_ id: AudioDeviceID) -> String? {
    var address = AudioObjectPropertyAddress(mSelector: kAudioObjectPropertyName, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    var name: CFString = "" as CFString
    var size = UInt32(MemoryLayout<CFString>.size)
    let status = withUnsafeMutablePointer(to: &name) { AudioObjectGetPropertyData(id, &address, 0, nil, &size, $0) }
    return status == noErr ? (name as String) : nil
}

func channelCount(_ id: AudioDeviceID, _ scope: AudioObjectPropertyScope) -> Int {
    var address = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreamConfiguration, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(id, &address, 0, nil, &size) == noErr, size > 0 else { return 0 }
    let list = UnsafeMutablePointer<AudioBufferList>.allocate(capacity: Int(size))
    defer { list.deallocate() }
    guard AudioObjectGetPropertyData(id, &address, 0, nil, &size, list) == noErr else { return 0 }
    return UnsafeMutableAudioBufferListPointer(list).reduce(0) { $0 + Int($1.mNumberChannels) }
}

func defaultDevice(_ selector: AudioObjectPropertySelector) -> AudioDeviceID? {
    var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    var id = AudioDeviceID(0)
    var size = UInt32(MemoryLayout<AudioDeviceID>.size)
    return AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &id) == noErr ? id : nil
}

func allDeviceIDs() -> [AudioDeviceID] {
    var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    var size: UInt32 = 0
    AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size)
    var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
    AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &ids)
    return ids
}

func runAudioDevices() -> Never {
    let ids = allDeviceIDs()
    var input: [String] = [], output: [String] = []
    for id in ids {
        guard let name = deviceName(id) else { continue }
        if channelCount(id, kAudioObjectPropertyScopeInput) > 0 { input.append(name) }
        if channelCount(id, kAudioObjectPropertyScopeOutput) > 0 { output.append(name) }
    }
    let result: [String: Any] = [
        "input": input, "output": output,
        "default_input": defaultDevice(kAudioHardwarePropertyDefaultInputDevice).flatMap(deviceName) ?? NSNull(),
        "default_output": defaultDevice(kAudioHardwarePropertyDefaultOutputDevice).flatMap(deviceName) ?? NSNull(),
    ]
    let data = try! JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
    print(String(data: data, encoding: .utf8)!)
    exit(0)
}

switch args.first {
case "permissions" where args.count == 3: runPermissions(args[1], args[2])
case "audio-devices": runAudioDevices()
default: usage()
}
