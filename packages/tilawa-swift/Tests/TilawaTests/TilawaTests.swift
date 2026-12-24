import XCTest
@testable import Tilawa

final class TilawaTests: XCTestCase {
    func testTinyV6SessionMatchesNode() async throws {
        let tilawa = try await Tilawa.create(try tinyOptions())
        XCTAssertEqual(tilawa.model.id, "tiny-v6-random")
        XCTAssertEqual(tilawa.model.backend, "onnxruntime-native")
        XCTAssertEqual(tilawa.capabilities.modelVersion, "tiny-v6-random")

        let (events, session) = try await recite(tilawa, try readClip(quietClip))
        XCTAssertNil(jsonDifference(array(events), array(try expectedEvents("tiny-v6-events.json"))))
        let evidence = try await session.evidenceJSON()
        XCTAssertNil(jsonDifference(evidence, try String(contentsOf: fixtures.appendingPathComponent("tiny-v6-evidence.json"), encoding: .utf8)))
        await tilawa.dispose()
    }

    func testEngineErrorsAreSwiftErrors() async throws {
        let tilawa = try await Tilawa.create(try tinyOptions())
        do {
            _ = try await tilawa.startMemorization(Passage(surah: 1, fromAyah: 5, toAyah: 2))
            XCTFail("a reversed passage started")
        } catch let e as TilawaError {
            XCTAssertEqual(e.name, "RangeError")
        }
        let session = try await tilawa.startMemorization(Passage(surah: 36, fromAyah: 1, toAyah: 5))
        XCTAssertEqual(session.mode, .memorization)
        XCTAssertEqual(session.passage, Passage(surah: 36, fromAyah: 1, toAyah: 5))
        _ = try await session.end()
        session.pushAudio([0, 0, 0], sampleRate: 16000) // after end: dropped
        var types: [String] = []
        for try await e in session.events { types.append(e.type) }
        XCTAssertEqual(types, [], "an ended session's stream finishes at once")
        await tilawa.dispose()
        do {
            _ = try await tilawa.startFreeRecitation()
            XCTFail("a session started after dispose")
        } catch let e as TilawaError {
            XCTAssertEqual(e.message, "This Tilawa instance was disposed")
        }
    }

    /// JavaScriptCore has no crypto, so without the host's randomUUID the engine falls back to Math.random: pinned to 0 here.
    func testIdsComeFromTheHostsCSPRNG() async throws {
        let tilawa = try await Tilawa.create(try tinyOptions())
        _ = try await tilawa.engine.perform({ ctx in ctx.evaluateScript("Math.random = () => 0")! }, { _ in () })
        var ids: [String] = []
        for _ in 0..<3 { ids.append(try await tilawa.startFreeRecitation().id) }
        let v4 = try NSRegularExpression(pattern: "^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
        XCTAssertTrue(ids.allSatisfy { v4.firstMatch(in: $0, range: NSRange($0.startIndex..., in: $0)) != nil }, "\(ids)")
        XCTAssertEqual(Set(ids).count, 3, "\(ids)")
        await tilawa.dispose()
    }

    func testEngineEndsWithItsObjects() async throws {
        weak var engine: Engine?
        do {
            let tilawa = try await Tilawa.create(try tinyOptions())
            engine = tilawa.engine
            let session = try await tilawa.startFreeRecitation()
            session.pushAudio([], sampleRate: 16000)
            session.pushAudio([Float](repeating: 0, count: 16000), sampleRate: 16000)
            await tilawa.dispose()
            // Calls after dispose still answer: the engine runs until its objects are gone.
            let mistakes = try await session.mistakes()
            XCTAssertEqual(mistakes, [])
        }
        for _ in 0..<40 where engine != nil { try await Task.sleep(nanoseconds: 50_000_000) }
        XCTAssertNil(engine, "dropping the Tilawa and its sessions ends the engine")
    }

    func testInferenceFailureEndsTheStreamWithItsError() async throws {
        // The manifest names a state input the model doesn't have, so the first inference fails.
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("tilawa-badstate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: tinyV6.appendingPathComponent("model.onnx"), to: dir.appendingPathComponent("model.onnx"))
        try FileManager.default.copyItem(at: tinyV6.appendingPathComponent("verifier.onnx"), to: dir.appendingPathComponent("verifier.onnx"))
        try FileManager.default.copyItem(at: tinyV6.appendingPathComponent("verifier-manifest.json"), to: dir.appendingPathComponent("verifier-manifest.json"))
        let manifest = try String(contentsOf: tinyV6.appendingPathComponent("manifest.json"), encoding: .utf8)
        try manifest.replacingOccurrences(of: "\"state_in_0\"", with: "\"no_such_state\"").write(to: dir.appendingPathComponent("manifest.json"), atomically: true, encoding: .utf8)
        var options = try tinyOptions()
        options.modelDirectory = dir
        let tilawa = try await Tilawa.create(options)
        let session = try await tilawa.startFreeRecitation()
        let stream = session.events
        session.pushAudio([Float](repeating: 0, count: 16000), sampleRate: 16000)
        do {
            for try await _ in stream {}
            XCTFail("the stream finished without the error")
        } catch let e as TilawaError {
            XCTAssertEqual(e.name, "OrtError")
        }
    }

    func testMissingModelIsALoadError() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("tilawa-nomodel-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: tinyV6.appendingPathComponent("manifest.json"), to: dir.appendingPathComponent("manifest.json"))
        var options = try tinyOptions()
        options.modelDirectory = dir
        do {
            _ = try await Tilawa.create(options)
            XCTFail("created without a model file")
        } catch let e as TilawaError {
            XCTAssertEqual(e.name, "TilawaLoadError")
            XCTAssertEqual(e.stage, "model")
        }
    }

    func testTelemetryGoesThroughTheHost() async throws {
        Capture.start()
        defer { Capture.stop() }
        UserDefaults.standard.removeObject(forKey: "tilawa.telemetry.installId")
        let tilawa = try await Tilawa.create(try tinyOptions(telemetry: true))
        let (_, _) = try await recite(tilawa, (Array(try readClip(quietClip).samples.prefix(16000)), 16000))
        await tilawa.dispose()

        let bodies = try await Capture.bodies(atLeast: 1)
        let payload = try XCTUnwrap(JSONSerialization.jsonObject(with: bodies[0]) as? [String: Any])
        #if os(iOS)
        XCTAssertEqual(payload["platform"] as? String, "ios")
        #else
        XCTAssertEqual(payload["platform"] as? String, "macos")
        #endif
        XCTAssertEqual(payload["app"] as? String, Bundle.main.bundleIdentifier)
        let types = try bodies.flatMap { try (JSONSerialization.jsonObject(with: $0) as! [String: Any])["events"] as! [[String: Any]] }.map { $0["type"] as! String }
        XCTAssertEqual(types, ["session_start", "session_end"])
        // The install id was kept in UserDefaults.
        XCTAssertEqual(UserDefaults.standard.string(forKey: "tilawa.telemetry.installId"), payload["installId"] as? String)
    }

    func testTelemetryPlatformForWrappers() async throws {
        Capture.start()
        defer { Capture.stop() }
        var options = try tinyOptions(telemetry: true)
        options.telemetryPlatform = "flutter-ios"
        let tilawa = try await Tilawa.create(options)
        _ = try await recite(tilawa, (Array(repeating: 0, count: 16000), 16000))
        await tilawa.dispose()
        let payload = try JSONSerialization.jsonObject(with: try await Capture.bodies(atLeast: 1)[0]) as? [String: Any]
        XCTAssertEqual(payload?["platform"] as? String, "flutter-ios")
    }

    func testTelemetryOff() async throws {
        Capture.start()
        defer { Capture.stop() }
        let tilawa = try await Tilawa.create(try tinyOptions(telemetry: false))
        _ = try await recite(tilawa, (Array(repeating: 0, count: 16000), 16000))
        await tilawa.dispose()
        try await Task.sleep(nanoseconds: 300_000_000)
        XCTAssertEqual(Capture.count, 0)
    }
}

/// Answers every request to tilawa.dev with 202 and keeps its body.
final class Capture: URLProtocol {
    private static let lock = NSLock()
    private static var captured: [Data] = []

    static func start() {
        lock.lock()
        captured = []
        lock.unlock()
        URLProtocol.registerClass(Capture.self)
    }

    static func stop() { URLProtocol.unregisterClass(Capture.self) }

    static var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return captured.count
    }

    static func bodies(atLeast n: Int) async throws -> [Data] {
        for _ in 0..<100 where count < n { try await Task.sleep(nanoseconds: 50_000_000) }
        return snapshot
    }

    private static var snapshot: [Data] {
        lock.lock()
        defer { lock.unlock() }
        return captured
    }

    override class func canInit(with request: URLRequest) -> Bool { request.url?.host == "tilawa.dev" }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        var body = request.httpBody ?? Data()
        if let stream = request.httpBodyStream {
            stream.open()
            var chunk = [UInt8](repeating: 0, count: 4096)
            while case let n = stream.read(&chunk, maxLength: chunk.count), n > 0 { body.append(chunk, count: n) }
            stream.close()
        }
        Self.lock.lock()
        Self.captured.append(body)
        Self.lock.unlock()
        client?.urlProtocol(self, didReceive: HTTPURLResponse(url: request.url!, statusCode: 202, httpVersion: nil, headerFields: nil)!, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data("{\"ok\":true}".utf8))
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
