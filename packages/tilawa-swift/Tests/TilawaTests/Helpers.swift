import AVFoundation
import XCTest
@testable import Tilawa

/// The repository root: tests read the fixtures in place (the iOS simulator can read the host's files).
let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    .deletingLastPathComponent().deletingLastPathComponent()
let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures")
let tinyV6 = repo.appendingPathComponent("packages/tilawa-core/test/fixtures/tiny-v6")
let quietClip = repo.appendingPathComponent("packages/tilawa-core/test/fixtures/tlog-clean-00010-630.wav")
/// Yā-Sīn 36:1–5, one reciter, 28.6 s at 44.1 kHz.
let yasinClip = repo.appendingPathComponent("web/frontend/e2e/fixtures/multi_036_001_005.wav")

/// A cache directory holding the default (v6) reference, so nothing is downloaded.
func seededCache() throws -> URL {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("tilawa-test-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir.appendingPathComponent("reference"), withIntermediateDirectories: true)
    try FileManager.default.copyItem(at: repo.appendingPathComponent("packages/tilawa-core/assets/ref-v6-45.json"),
                                     to: dir.appendingPathComponent("reference/ref-v6-45.json"))
    return dir
}

func tinyOptions(telemetry: Bool = false) throws -> TilawaOptions {
    var o = TilawaOptions(telemetry: telemetry)
    o.modelDirectory = tinyV6
    o.cacheDirectory = try seededCache()
    o.recordEvidence = true
    return o
}

/// A WAV file's samples as floats (x / 32768, as `@tilawa/core/node`'s `readWav`), and its rate.
func readClip(_ url: URL) throws -> (samples: [Float], rate: Double) {
    let file = try AVAudioFile(forReading: url)
    let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
    try file.read(into: buffer)
    return (Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength))), file.processingFormat.sampleRate)
}

/// Free recitation of a clip in 100 ms pushes, as scripts/expected-events.mjs does: every event's JSON.
func recite(_ tilawa: Tilawa, _ clip: (samples: [Float], rate: Double)) async throws -> (events: [String], session: TilawaSession) {
    let session = try await tilawa.startFreeRecitation()
    let stream = session.events
    let collected = Task { try await stream.reduce(into: [String]()) { $0.append($1.json) } }
    let chunk = Int(clip.rate / 10)
    for start in stride(from: 0, to: clip.samples.count, by: chunk) {
        session.pushAudio(Array(clip.samples[start..<min(start + chunk, clip.samples.count)]), sampleRate: clip.rate)
    }
    _ = try await session.end()
    return (try await collected.value, session)
}

/// The lines of a fixture written by scripts/expected-events.mjs, with Node's backend name swapped for this host's.
func expectedEvents(_ name: String) throws -> [String] {
    try String(contentsOf: fixtures.appendingPathComponent(name), encoding: .utf8)
        .replacingOccurrences(of: "\"backend\":\"onnxruntime-node\"", with: "\"backend\":\"onnxruntime-native\"")
        .split(separator: "\n").map { String($0.hasSuffix(",") ? $0.dropLast() : $0) }.filter { $0 != "[" && $0 != "]" }
}

/// JSON equal up to the last bits of a double: JavaScriptCore's and V8's `Math` functions can differ in the last ulp.
/// Returns the path of the first difference, or nil.
func jsonDifference(_ a: String, _ b: String) -> String? {
    func diff(_ a: Any, _ b: Any, _ path: String) -> String? {
        switch (a, b) {
        case let (x as String, y as String): return x == y ? nil : path
        case let (x as NSNumber, y as NSNumber):
            let (p, q) = (x.doubleValue, y.doubleValue)
            return abs(p - q) <= 1e-9 * max(1, abs(p), abs(q)) ? nil : "\(path): \(p) vs \(q)"
        case let (x as [Any], y as [Any]):
            guard x.count == y.count else { return "\(path): \(x.count) vs \(y.count) items" }
            return zip(x, y).enumerated().lazy.compactMap { diff($1.0, $1.1, "\(path)[\($0)]") }.first
        case let (x as [String: Any], y as [String: Any]):
            guard Set(x.keys) == Set(y.keys) else { return "\(path): keys \(x.keys.sorted()) vs \(y.keys.sorted())" }
            return x.keys.sorted().lazy.compactMap { diff(x[$0]!, y[$0]!, "\(path).\($0)") }.first
        case (is NSNull, is NSNull): return nil
        default: return "\(path): \(a) vs \(b)"
        }
    }
    let parse = { (s: String) in try? JSONSerialization.jsonObject(with: Data(s.utf8), options: .fragmentsAllowed) }
    guard let x = parse(a), let y = parse(b) else { return "not JSON" }
    return diff(x, y, "$")
}

/// The events as one JSON array.
func array(_ events: [String]) -> String { "[" + events.joined(separator: ",") + "]" }
