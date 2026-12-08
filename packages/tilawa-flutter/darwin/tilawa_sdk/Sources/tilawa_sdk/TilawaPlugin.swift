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
    private var tilawas: [Int: HostedTilawa] = [:]
    private var sessions: [String: HostedSession] = [:]
    /// Each recorder's session, by the recorder's id.
    private var recorders: [String: HostedSession] = [:]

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
        let tilawaDisposed = TilawaError(name: "Error", message: "This Tilawa is disposed")
        let sessionDisposed = TilawaError(name: "SessionEndedError", message: "The session is disposed")
        func tilawa() throws -> HostedTilawa {
            guard let t = tilawas[a["tilawa"] as? Int ?? 0] else { throw tilawaDisposed }
            return t
        }
        func session() throws -> HostedSession {
            guard let h = sessions[a["session"] as? String ?? ""] else { throw sessionDisposed }
            return h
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
            // A hot restart reuses ids: the old Tilawa goes first, so its microphone stops and two models never load.
            if let previous = tilawas.removeValue(forKey: id) { await dispose(previous) }
            let t = HostedTilawa(try await Tilawa.create(options))
            if let previous = tilawas.updateValue(t, forKey: id) { await dispose(previous) } // another create with this id finished meanwhile
            return ["model": String(decoding: try JSONEncoder().encode(t.tilawa.model), as: UTF8.self), "capabilities": t.tilawa.capabilities.json]
        case "start":
            let t = try tilawa()
            let policy = try (a["policy"] as? [String: Any]).map {
                try JSONDecoder().decode(SessionPolicy.self, from: JSONSerialization.data(withJSONObject: $0))
            }
            let s = if let p = a["passage"] as? [String: Int] {
                try await t.tilawa.startMemorization(Passage(surah: p["surah"] ?? 0, fromAyah: p["fromAyah"] ?? 0, toAyah: p["toAyah"] ?? 0), policy: policy)
            } else {
                try await t.tilawa.startFreeRecitation(policy: policy)
            }
            guard !t.disposed else {
                s.dispose()
                throw tilawaDisposed
            }
            let h = HostedSession(t, s)
            t.sessions[s.id] = h
            sessions[s.id] = h
            forward(h)
            return ["id": s.id, "mode": s.mode.rawValue]
        case "push":
            guard let data = (a["samples"] as? FlutterStandardTypedData)?.data else { return nil }
            try session().session.pushAudio(data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) },
                                            sampleRate: Double(a["sampleRate"] as? Int ?? 16000))
            return nil
        case "end":
            let h = try session()
            let events = try await h.session.end()
            h.ended = true // now, not once `forward` hears of it: a listen after this fails at once
            return events.map(\.json)
        case "mistakes":
            return try await session().session.mistakes().map(\.json)
        case "listen":
            let h = try session()
            guard !h.ended else { throw TilawaError(name: "SessionEndedError", message: "listen() on a session that has ended") }
            guard !h.listening else { throw TilawaError(name: "MicrophoneError", message: "This session is already listening", reason: "busy") }
            h.listening = true
            let mic: Microphone
            do {
                mic = try await h.owner.tilawa.listen(h.session)
            } catch {
                h.listening = false
                throw error
            }
            // It ended or went while the system asked for the microphone: nothing else would stop this one.
            guard !h.ended, !h.disposed else {
                _ = try? await mic.stop()
                throw TilawaError(name: "SessionEndedError", message: "listen() on a session that has ended")
            }
            h.microphone = mic
            return nil
        case "stop":
            let h = try session()
            let events = if let mic = h.microphone { try await mic.stop() } else { try await h.session.end() }
            h.ended = true
            return events.map(\.json)
        case "disposeSession":
            if let h = sessions[a["session"] as? String ?? ""] { _ = try? await forget(h)?.stop() }
            return nil
        case "dispose":
            if let t = tilawas.removeValue(forKey: a["tilawa"] as? Int ?? 0) { await dispose(t) }
            return nil
        case "record":
            let h = try session()
            let r = try await h.session.startRecording(source: a["source"] as? String ?? "", consent: consent(a["consent"]),
                                                       contributor: a["contributor"] as? String)
            guard !h.disposed else {
                r.dispose()
                throw sessionDisposed
            }
            let id = UUID().uuidString
            h.recorders[id] = r
            recorders[id] = h
            return id
        case "report":
            let id = a["recorder"] as? String ?? ""
            guard let r = recorders[id]?.recorders[id] else { throw TilawaError(name: "RecorderError", message: "The recorder is disposed", reason: "disposed") }
            guard let kind = IncidentKind(rawValue: a["kind"] as? String ?? "") else { throw TilawaError(name: "TypeError", message: "Unknown incident kind") }
            let c = a["claim"] as? [String: Any] ?? [:]
            let claim = ReportClaim(answer: (c["answer"] as? String).flatMap(ReportClaim.Answer.init(rawValue:)), question: c["question"] as? String,
                                    note: c["note"] as? String, text: c["text"] as? String)
            let report = try await r.report(kind, eventId: a["eventId"] as? String, atMs: a["atMs"] as? Double, claim: claim, consent: consent(a["consent"]))
            return ["json": report.json, "wav": FlutterStandardTypedData(bytes: report.wav)]
        case "disposeRecorder":
            let id = a["recorder"] as? String ?? ""
            recorders.removeValue(forKey: id)?.recorders.removeValue(forKey: id)?.dispose()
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

    /// Forgets the session and disposes it and its recorders at once, so no call that resumes later finds them. Returns its
    /// microphone for the caller to stop: after the session's disposal, so the stop drains nothing.
    @MainActor
    private func forget(_ h: HostedSession) -> Microphone? {
        h.disposed = true
        sessions[h.session.id] = nil
        h.owner.sessions[h.session.id] = nil
        for (id, r) in h.recorders {
            recorders[id] = nil
            r.dispose()
        }
        h.session.dispose()
        return h.microphone
    }

    /// Forgets every session the Tilawa owns before anything waits, then stops their microphones and releases its model.
    @MainActor
    private func dispose(_ t: HostedTilawa) async {
        t.disposed = true
        for mic in t.sessions.values.compactMap(forget) { _ = try? await mic.stop() }
        await t.tilawa.dispose()
    }

    /// Sends the session's events, then `ended` (with the inference error that ended it, if one did), and stops its
    /// microphone. The session stays until it or its Tilawa is disposed: `mistakes` still answers.
    @MainActor
    private func forward(_ h: HostedSession) {
        let s = h.session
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
            h.ended = true
            _ = try? await h.microphone?.stop()
            self?.sink?(ended)
        }
    }
}

/// A Tilawa and the sessions it owns. `disposed` is set before its teardown waits on anything; a call that waits
/// re-checks it.
private final class HostedTilawa {
    let tilawa: Tilawa
    var sessions: [String: HostedSession] = [:]
    var disposed = false

    init(_ tilawa: Tilawa) { self.tilawa = tilawa }
}

/// A session and what it owns. `ended` and `disposed` are set the moment they happen; a call that waits re-checks them.
private final class HostedSession {
    let owner: HostedTilawa
    let session: TilawaSession
    var microphone: Microphone?
    /// Set from the moment `listen` is called, so a second `listen` fails instead of starting another microphone.
    var listening = false
    var recorders: [String: TilawaRecorder] = [:]
    var ended = false
    var disposed = false

    init(_ owner: HostedTilawa, _ session: TilawaSession) {
        self.owner = owner
        self.session = session
    }
}
