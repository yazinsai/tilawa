import AVFoundation
import XCTest
@testable import Tilawa

/// The real v6 lite model + verifier on Yā-Sīn 36:1–5. It reads the models from `~/.cache/tilawa`
/// and skips when they aren't there: tests never download.
final class LiteModelTests: XCTestCase {
    func testLiteModelMatchesNodeAndMeasure() async throws {
        let home = ProcessInfo.processInfo.environment["SIMULATOR_HOST_HOME"] ?? NSHomeDirectory()
        let key = "tilawa-v6-lite-int8@2/model.onnx"
        let vKey = "tilawa-v6-verifier-int8@2/verifier.onnx"
        let model = URL(fileURLWithPath: home).appendingPathComponent(".cache/tilawa/\(key)")
        let verifier = URL(fileURLWithPath: home).appendingPathComponent(".cache/tilawa/\(vKey)")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: model.path) && FileManager.default.fileExists(atPath: verifier.path), "no v6 lite models in ~/.cache/tilawa")

        var options = TilawaOptions(tier: .lite, telemetry: false)
        options.cacheDirectory = try seededCache()
        for (k, src) in [(key, model), (vKey, verifier)] {
            try FileManager.default.createDirectory(at: options.cacheDirectory.appendingPathComponent(k).deletingLastPathComponent(),
                                                    withIntermediateDirectories: true)
            try FileManager.default.copyItem(at: src, to: options.cacheDirectory.appendingPathComponent(k))
        }

        let clock = Date()
        let tilawa = try await Tilawa.create(options)
        let create = Date().timeIntervalSince(clock)
        XCTAssertEqual(tilawa.model.id, "tilawa-v6-lite-int8")

        // The clip as Node got it (44.1 kHz floats, resampled by the engine): the same events.
        let clip = try readClip(yasinClip)
        let seconds = Double(clip.samples.count) / clip.rate
        let (events, _) = try await recite(tilawa, clip)
        XCTAssertNil(jsonDifference(array(events), array(try expectedEvents("lite-events.json"))))
        XCTAssertEqual(events, try expectedEvents("lite-events.json"), "byte for byte")

        // Cost, the way the microphone feeds a session: 100 ms buffers resampled natively. Median of 3.
        let file = try AVAudioFile(forReading: yasinClip)
        var costs: [(total: Double, inference: Double, locked: Bool)] = []
        for _ in 0..<3 {
            file.framePosition = 0
            let session = try await tilawa.startFreeRecitation()
            let stream = session.events
            let locked = Task { try await stream.contains { if case .position(let p) = $0 { p.state == .locked } else { false } } }
            let inference = tilawa.engine.inferenceSeconds
            let start = Date()
            while file.framePosition < file.length {
                let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 4410)!
                try file.read(into: buffer, frameCount: 4410)
                session.pushAudio(buffer)
            }
            _ = try await session.end()
            costs.append((Date().timeIntervalSince(start), tilawa.engine.inferenceSeconds - inference, try await locked.value))
        }
        await tilawa.dispose()
        XCTAssertTrue(costs.allSatisfy(\.locked), "natively resampled audio is tracked too")

        let median = costs.sorted { $0.total < $1.total }[1]
        let ms = { (s: Double) in String(format: "%.1f", s * 1000 / seconds) }
        print("TILAWA-PERF create \(String(format: "%.2f", create)) s; session (start + \(String(format: "%.1f", seconds)) s of audio + end, "
            + "16 kHz native resample), median of 3: \(ms(median.total)) ms per audio second = inference \(ms(median.inference)) + JS and host "
            + "\(ms(median.total - median.inference)); all runs \(costs.map { ms($0.total) })")
    }
}
