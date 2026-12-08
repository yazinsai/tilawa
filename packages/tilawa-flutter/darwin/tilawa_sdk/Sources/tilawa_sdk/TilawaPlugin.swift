import Foundation
import Tilawa
#if os(iOS)
import Flutter
#else
import FlutterMacOS
#endif

/// The iOS and macOS host of the plugin's channels (lib/tilawa_sdk.dart), over the Tilawa Swift SDK. Every call and every
/// event runs on the main actor.
public final class TilawaPlugin: NSObject, FlutterPlugin, FlutterStreamHandler {
    private var sink: FlutterEventSink?
    private var tilawas: [Int: Tilawa] = [:]
    private var sessions: [String: TilawaSession] = [:]
    private var microphones: [String: Microphone] = [:]
    private var recorders: [String: TilawaRecorder] = [:]
    /// The Tilawa each session and recorder belongs to, by its id (uuids: the two never collide).
    private var owners: [String: Int] = [:]

    public static func register(with registrar: FlutterPluginRegistrar) {
        #if os(iOS)
        let messenger = registrar.messenger()
        #else
        let messenger = registrar.messenger
        #endif
        let plugin = TilawaPlugin()
        registrar.addMethodCallDelegate(plugin, channel: FlutterMethodChannel(name: "dev.tilawa/methods", binaryMessenger: messenger))
        FlutterEventChannel(name: "dev.tilawa/events", binaryMessenger: messenger).setStreamHandler(plugin)
    }

    public func onListen(withArguments _: Any?, eventSink events: @escaping FlutterEventSink) -> FlutterError? {
        sink = events
        return nil
    }

    public func onCancel(withArguments _: Any?) -> FlutterError? {
        sink = nil
        return nil
    }

    public func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
        let args = call.arguments as? [String: Any] ?? [:]
        Task { @MainActor in
            do {
                result(try await self.handle(call.method, args))
            } catch let e as TilawaError {
                result(FlutterError(code: e.name, message: e.message, details: e.stage ?? e.reason))
            } catch {
                result(FlutterError(code: "Error", message: error.localizedDescription, details: nil))
            }
        }
    }

    @MainActor
    private func handle(_ method: String, _ a: [String: Any]) async throws -> Any? {
        func tilawa() throws -> Tilawa {
            guard let t = tilawas[a["tilawa"] as? Int ?? 0] else { throw TilawaError(name: "Error", message: "This Tilawa is disposed") }
            return t
        }
        func session() throws -> TilawaSession {
            guard let s = sessions[a["session"] as? String ?? ""] else { throw TilawaError(name: "SessionEndedError", message: "The session is disposed") }
            return s
        }
        switch method {
        case "create":
            let id = a["id"] as? Int ?? 0
            let o = a["options"] as? [String: Any] ?? [:]
            var options = TilawaOptions(tier: TilawaOptions.Tier(rawValue: o["tier"] as? String ?? "") ?? .auto,
                                        telemetry: o["telemetry"] as? Bool ?? true) { [weak self] p in
                Task { @MainActor in
                    self?.sink?(["tilawa": id, "progress": ["stage": p.stage, "loaded": p.loaded, "total": p.total]])
                }
            }
            options.models = o["models"] as? String
            options.assetBase = (o["assetBase"] as? String).flatMap(URL.init(string:))
            options.threads = o["threads"] as? Int
            #if os(iOS)
            options.telemetryPlatform = "flutter-ios"
            #else
            options.telemetryPlatform = "flutter-macos"
            #endif
            await drop(id)?.dispose() // a hot restart reuses ids
            let t = try await Tilawa.create(options)
            tilawas[id] = t
            return ["model": String(decoding: try JSONEncoder().encode(t.model), as: UTF8.self), "capabilities": t.capabilities.json]
        case "start":
            let t = try tilawa()
            let policy = try (a["policy"] as? [String: Any]).map {
                try JSONDecoder().decode(SessionPolicy.self, from: JSONSerialization.data(withJSONObject: $0))
            }
            let s = if let p = a["passage"] as? [String: Int] {
                try await t.startMemorization(Passage(surah: p["surah"] ?? 0, fromAyah: p["fromAyah"] ?? 0, toAyah: p["toAyah"] ?? 0), policy: policy)
            } else {
                try await t.startFreeRecitation(policy: policy)
            }
            sessions[s.id] = s
            owners[s.id] = a["tilawa"] as? Int ?? 0
            forward(s)
            return ["id": s.id, "mode": s.mode.rawValue]
        case "push":
            guard let data = (a["samples"] as? FlutterStandardTypedData)?.data else { return nil }
            try session().pushAudio(data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) },
                                    sampleRate: Double(a["sampleRate"] as? Int ?? 16000))
            return nil
        case "end":
            return try await session().end().map(\.json)
        case "mistakes":
            return try await session().mistakes().map(\.json)
        case "listen":
            let s = try session()
            microphones[s.id] = try await tilawa().listen(s)
            return nil
        case "stop":
            let s = try session()
            let events = if let mic = microphones.removeValue(forKey: s.id) { try await mic.stop() } else { try await s.end() }
            return events.map(\.json)
        case "disposeSession":
            guard let s = sessions.removeValue(forKey: a["session"] as? String ?? "") else { return nil }
            owners[s.id] = nil
            _ = try? await microphones.removeValue(forKey: s.id)?.stop()
            s.dispose()
            return nil
        case "dispose":
            await drop(a["tilawa"] as? Int ?? 0)?.dispose()
            return nil
        case "record":
            let s = try session()
            let r = try await s.startRecording(source: a["source"] as? String ?? "", consent: consent(a["consent"]),
                                               contributor: a["contributor"] as? String)
            let id = UUID().uuidString
            recorders[id] = r
            owners[id] = owners[s.id]
            return id
        case "report":
            guard let r = recorders[a["recorder"] as? String ?? ""] else { throw TilawaError(name: "RecorderError", message: "The recorder is disposed", reason: "disposed") }
            guard let kind = IncidentKind(rawValue: a["kind"] as? String ?? "") else { throw TilawaError(name: "TypeError", message: "Unknown incident kind") }
            let c = a["claim"] as? [String: Any] ?? [:]
            let claim = ReportClaim(answer: (c["answer"] as? String).flatMap(ReportClaim.Answer.init(rawValue:)), question: c["question"] as? String,
                                    note: c["note"] as? String, text: c["text"] as? String)
            let report = try await r.report(kind, eventId: a["eventId"] as? String, atMs: a["atMs"] as? Double, claim: claim, consent: consent(a["consent"]))
            return ["json": report.json, "wav": FlutterStandardTypedData(bytes: report.wav)]
        case "disposeRecorder":
            owners[a["recorder"] as? String ?? ""] = nil
            recorders.removeValue(forKey: a["recorder"] as? String ?? "")?.dispose()
            return nil
        case "sendReport":
            let report = try TilawaReport(json: a["json"] as? String ?? "", wav: (a["wav"] as? FlutterStandardTypedData)?.data ?? Data())
            let receipt: ReportReceipt
            if let endpoint = a["endpoint"] as? String {
                guard let url = URL(string: endpoint) else { throw TilawaError(name: "TypeError", message: "Bad endpoint URL: \(endpoint)") }
                receipt = try await Tilawa.sendReport(report, to: url, headers: a["headers"] as? [String: String] ?? [:])
            } else {
                receipt = try await Tilawa.sendReport(report)
            }
            return ["reportId": receipt.reportId, "receivedAt": receipt.receivedAt as Any, "deleteToken": receipt.deleteToken as Any,
                    "duplicate": receipt.duplicate, "status": receipt.status]
        default:
            return FlutterMethodNotImplemented
        }
    }

    private func consent(_ value: Any?) -> ReportConsent? {
        guard let c = value as? [String: Any] else { return nil }
        return ReportConsent(policy: c["policy"] as? String ?? "", version: c["version"] as? String ?? "", send: c["send"] as? Bool ?? false,
                             training: c["training"] as? Bool ?? false, publicDataset: c["publicDataset"] as? Bool ?? false)
    }

    /// Removes the Tilawa and stops and drops every microphone, session and recorder it owns. The caller disposes it.
    @MainActor
    private func drop(_ id: Int) async -> Tilawa? {
        for (key, owner) in owners where owner == id {
            owners[key] = nil
            _ = try? await microphones.removeValue(forKey: key)?.stop()
            sessions.removeValue(forKey: key)?.dispose()
            recorders.removeValue(forKey: key)?.dispose()
        }
        return tilawas.removeValue(forKey: id)
    }

    /// Sends the session's events, then `ended` (with the inference error that ended it, if one did), and stops its
    /// microphone. The session stays until it or its Tilawa is disposed: `mistakes` still answers.
    @MainActor
    private func forward(_ s: TilawaSession) {
        let events = s.events // subscribes now, before any audio
        Task { @MainActor [weak self] in
            var ended: [String: Any] = ["session": s.id, "ended": true]
            do {
                for try await e in events { self?.sink?(["session": s.id, "event": e.json]) }
            } catch {
                let e = error as? TilawaError ?? TilawaError(name: "Error", message: error.localizedDescription)
                var failure: [String: Any] = ["name": e.name, "message": e.message]
                failure["detail"] = e.stage ?? e.reason
                ended["error"] = failure
            }
            _ = try? await self?.microphones.removeValue(forKey: s.id)?.stop()
            self?.sink?(ended)
        }
    }
}
