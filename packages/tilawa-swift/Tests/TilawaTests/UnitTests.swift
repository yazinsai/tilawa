import XCTest
@testable import Tilawa

final class EventTests: XCTestCase {
    func testDecodesTheContractsEvents() {
        // From docs/adr/0002-native-sdks-embed-the-js-engine.md, with fields a later engine might add.
        let position = #"{"type":"position","v":1,"timeMs":1320,"referenceVersion":"ref-v6-45","expected":{"surah":36,"ayah":1,"word":1},"observed":[{"word":{"surah":36,"ayah":1,"word":1},"span":{"start":{"surah":36,"ayah":1,"word":1},"end":{"surah":36,"ayah":1,"word":1}},"confidence":1,"cost":0,"per":0}],"state":"locked","pronunciation":{"score":0.9}}"#
        guard case .position(let p) = TilawaEvent(json: position) else { return XCTFail("not a position") }
        XCTAssertEqual(p.state, .locked)
        XCTAssertEqual(p.observed.first?.word, WordRef(surah: 36, ayah: 1, word: 1))
        XCTAssertEqual(p.json, position, "unknown fields pass through in json")

        let checker = #"{"type":"checker","v":1,"id":"36:3:1#1","timeMs":17520,"state":"confirmed","errorClass":"skipped_passage","location":{"surah":36,"ayah":3,"word":1},"expected":"x","confidence":0.81,"occurrence":1}"#
        guard case .checker(let c) = TilawaEvent(json: checker) else { return XCTFail("not a checker") }
        XCTAssertEqual(c.errorClass, .skippedPassage)
        XCTAssertEqual(c.state, .confirmed)

        // Values and types this SDK doesn't know yet.
        let tajweed = #"{"type":"checker","v":1,"id":"a","timeMs":1,"state":"hinted","errorClass":"madd_natural","location":{"surah":1,"ayah":1,"word":1},"confidence":0.5}"#
        guard case .checker(let t) = TilawaEvent(json: tajweed) else { return XCTFail("not a checker") }
        XCTAssertEqual(t.state.rawValue, "hinted")
        XCTAssertEqual(t.errorClass, "madd_natural")
        let future = #"{"type":"pronunciation","v":1,"timeMs":5}"#
        guard case .other(let type, let json) = TilawaEvent(json: future) else { return XCTFail("not other") }
        XCTAssertEqual(type, "pronunciation")
        XCTAssertEqual(json, future)
        // A known type whose shape changed still arrives.
        XCTAssertEqual(TilawaEvent(json: #"{"type":"position","v":2}"#).type, "position")
    }

    func testPolicyEncodesAsTheEngineReadsIt() throws {
        let json = String(decoding: try JSONEncoder().encode(SessionPolicy(confirm: .nextWord, minConfidence: 0.5)), as: UTF8.self)
        XCTAssertTrue(json.contains(#""after":"next-word""#))
        XCTAssertEqual(try JSONDecoder().decode(SessionPolicy.self, from: Data(json.utf8)).confirm, .nextWord)
    }

    func testRefinementsSurviveTheFlutterPluginsPolicyMap() throws {
        let json = #"{"refinements":{"passageHold":false}}"#
        let policy = try JSONDecoder().decode(SessionPolicy.self, from: Data(json.utf8))
        XCTAssertEqual(policy, SessionPolicy(refinements: ["passageHold": false]))
        XCTAssertEqual(String(decoding: try JSONEncoder().encode(policy), as: UTF8.self), json)
    }

    func testPronunciationEncodesAsTheEngineReadsIt() throws {
        for (policy, expected) in [(SessionPolicy.Pronunciation.all, #"{"pronunciation":true}"#),
                                   (.only(["madd_natural"]), #"{"pronunciation":{"classes":["madd_natural"]}}"#)] {
            let encoded = try JSONEncoder().encode(SessionPolicy(pronunciation: policy))
            XCTAssertEqual(String(decoding: encoded, as: UTF8.self), expected)
            XCTAssertEqual(try JSONDecoder().decode(SessionPolicy.self, from: encoded).pronunciation, policy)
        }
    }
}

final class FileCacheTests: XCTestCase {
    let model = tinyV6.appendingPathComponent("model.onnx")
    let sha = "6b7ce8d47fcd7bc23b8d38197ce859a823a5bf01e7ef93b4bda112280076a36b"

    func testDownloadsVerifiesCachesAndPrunes() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("tilawa-cache-\(UUID().uuidString)")
        let old = root.appendingPathComponent("tiny@1/model.onnx")
        try FileManager.default.createDirectory(at: old.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("old".utf8).write(to: old)
        let cache = FileCache(root: root)
        let file = HostFile(url: model, key: "tiny@2/model.onnx", bytes: 18436, sha256: sha)

        let fresh = Flag()
        let path = try await cache.ensure(file) { _, _, cached in if !cached { fresh.set() } }
        XCTAssertTrue(fresh.value)
        XCTAssertEqual(try sha256(path), sha)
        XCTAssertFalse(FileManager.default.fileExists(atPath: old.path), "other versions of the model are deleted")

        let cached = Flag()
        _ = try await cache.ensure(file) { _, _, c in if c { cached.set() } }
        XCTAssertTrue(cached.value)
    }

    func testRejectsAFileThatDoesNotMatch() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("tilawa-cache-\(UUID().uuidString)")
        let file = HostFile(url: model, key: "tiny@1/model.onnx", bytes: 18436, sha256: String(repeating: "0", count: 64))
        do {
            _ = try await FileCache(root: root).ensure(file, progress: nil)
            XCTFail("a mismatched file was accepted")
        } catch let e as TilawaError {
            XCTAssertEqual(e.name, "ModelIntegrityError")
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent(file.key).path))
    }
}

/// The host functions the engine calls, on an engine with no model: their promises settle back in JS.
final class HostTests: XCTestCase {
    func call(_ fn: String, _ json: String) async throws -> String {
        var options = TilawaOptions(telemetry: false)
        options.cacheDirectory = FileManager.default.temporaryDirectory.appendingPathComponent("tilawa-host-\(UUID().uuidString)")
        let engine = Engine(options: options)
        return try await engine.perform({ ctx in engine.makeHost(ctx).invokeMethod(fn, withArguments: [ctx.parse(json: json)]) }, { $0.toString() })
    }

    func testFetchWithABadURLRejectsInsteadOfCrashing() async throws {
        do {
            _ = try await call("fetch", #"{"url":"","method":"POST","headers":{},"body":null}"#)
            XCTFail("resolved")
        } catch let e as TilawaError {
            XCTAssertEqual(e.name, "TypeError")
        }
    }

    func testLoadTextResolvesWithTheFileAndRejectsABadOne() async throws {
        let file = tinyV6.appendingPathComponent("manifest.json")
        let bytes = try Data(contentsOf: file)
        let json = #"{"url":"\#(file.absoluteString)","key":"t/manifest.json","bytes":\#(bytes.count),"sha256":"\#(try sha256(file))"}"#
        let text = try await call("loadText", json)
        XCTAssertEqual(text, String(decoding: bytes, as: UTF8.self))
        do {
            _ = try await call("loadText", #"{"key":"t/x"}"#)
            XCTFail("resolved")
        } catch let e as TilawaError {
            XCTAssertEqual(e.name, "TilawaError")
        }
    }
}

final class Flag: @unchecked Sendable {
    private let lock = NSLock()
    private var on = false
    var value: Bool { lock.lock(); defer { lock.unlock() }; return on }
    func set() { lock.lock(); on = true; lock.unlock() }
}

final class PrivacyManifestTests: XCTestCase {
    /// Xcode reads an SDK's privacy manifest from the PrivacyInfo.xcprivacy at the root of its resource bundle.
    func manifest() throws -> [String: Any] {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "PrivacyInfo", withExtension: "xcprivacy"))
        return try XCTUnwrap(PropertyListSerialization.propertyList(from: Data(contentsOf: url), format: nil) as? [String: Any])
    }

    func testDeclaresTheRequiredReasonAPIsTheSourcesUse() throws {
        let plist = try manifest()
        XCTAssertEqual(plist["NSPrivacyTracking"] as? Bool, false)
        let apis = try XCTUnwrap(plist["NSPrivacyAccessedAPITypes"] as? [[String: Any]])
        let declared = Dictionary(uniqueKeysWithValues: apis.map {
            ($0["NSPrivacyAccessedAPIType"] as? String ?? "", $0["NSPrivacyAccessedAPITypeReasons"] as? [String] ?? [])
        })
        XCTAssertEqual(declared, ["NSPrivacyAccessedAPICategoryUserDefaults": ["CA92.1"]])
    }

    /// What telemetry sends by default (docs/telemetry.md): an install id, session starts and lengths, and errors.
    func testDeclaresTheDataTelemetryCollects() throws {
        let types = try XCTUnwrap(try manifest()["NSPrivacyCollectedDataTypes"] as? [[String: Any]])
        let declared = Dictionary(uniqueKeysWithValues: types.map {
            ($0["NSPrivacyCollectedDataType"] as? String ?? "", $0["NSPrivacyCollectedDataTypePurposes"] as? [String] ?? [])
        })
        XCTAssertEqual(declared, [
            "NSPrivacyCollectedDataTypeDeviceID": ["NSPrivacyCollectedDataTypePurposeAnalytics"],
            "NSPrivacyCollectedDataTypeProductInteraction": ["NSPrivacyCollectedDataTypePurposeAnalytics"],
            "NSPrivacyCollectedDataTypeOtherDiagnosticData": ["NSPrivacyCollectedDataTypePurposeAppFunctionality"],
        ])
        for type in types {
            XCTAssertEqual(type["NSPrivacyCollectedDataTypeLinked"] as? Bool, false)
            XCTAssertEqual(type["NSPrivacyCollectedDataTypeTracking"] as? Bool, false)
        }
    }
}
