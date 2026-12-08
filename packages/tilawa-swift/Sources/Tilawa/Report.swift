import Foundation
import JavaScriptCore

/// What the reader agreed to, in your app's own consent screen (docs/reporting.md#consent). A report is built and sent
/// only with `send: true`.
public struct ReportConsent: Codable, Sendable, Equatable {
    /// Which policy text the reader saw, and its version.
    public var policy: String
    public var version: String
    /// The reader agreed to send this report. Required.
    public var send: Bool
    /// The reader agreed to model training and testing.
    public var training: Bool
    /// The reader agreed to publication in a public dataset.
    public var publicDataset: Bool

    public init(policy: String, version: String, send: Bool, training: Bool = false, publicDataset: Bool = false) {
        self.policy = policy
        self.version = version
        self.send = send
        self.training = training
        self.publicDataset = publicDataset
    }
}

/// What the reader is reporting (docs/reporting.md#the-artifact).
public enum IncidentKind: String, Codable, Sendable {
    case warning, falseWarning = "false_warning", missedMistake = "missed_mistake", wrongPosition = "wrong_position"
    case stumble, unflaggedSample = "unflagged_sample", other
}

/// What the reader said about the moment.
public struct ReportClaim: Codable, Sendable, Equatable {
    public enum Answer: String, Codable, Sendable { case yes, no, unsure, skipped }

    public var answer: Answer?
    public var question: String?
    /// Free text, at most 2000 characters.
    public var note: String?
    /// What the reader says they actually recited, at most 2000 characters.
    public var text: String?

    public init(answer: Answer? = nil, question: String? = nil, note: String? = nil, text: String? = nil) {
        self.answer = answer
        self.question = question
        self.note = note
        self.text = text
    }
}

/// One report's files: `report.json` and `audio.wav` (docs/reporting.md#the-artifact).
public struct TilawaReport: Sendable, Equatable {
    public let reportId: String
    public let consent: ReportConsent
    /// `report.json`.
    public let json: String
    /// `audio.wav`: PCM16, mono, 16 kHz.
    public let wav: Data

    /// A report from its files, such as one you saved to send later. Throws `TilawaError` named `ReportValidationError`
    /// when `json` has no `reportId` or `consent`. The server checks the rest.
    public init(json: String, wav: Data) throws {
        struct Head: Decodable { var reportId: String, consent: ReportConsent }
        guard let head = try? JSONDecoder().decode(Head.self, from: Data(json.utf8)) else {
            throw TilawaError(name: "ReportValidationError", message: "report.json needs a reportId and a consent")
        }
        reportId = head.reportId
        consent = head.consent
        self.json = json
        self.wav = wav
    }
}

/// The server's answer to `Tilawa.sendReport`.
public struct ReportReceipt: Sendable, Equatable {
    public var reportId: String
    /// When the server stored it. Nil when its reply had none.
    public var receivedAt: String?
    /// Show it to the reader once: it deletes the report (`DELETE <endpoint>/<reportId>` with `X-Delete-Token`).
    public var deleteToken: String?
    /// The server already had this report (HTTP 200 for a repeated upload).
    public var duplicate: Bool
    public var status: Int
}

/// Keeps a session's recent audio in memory and builds reports from it. From `TilawaSession.startRecording`.
public final class TilawaRecorder: @unchecked Sendable {
    private let engine: Engine
    private let js: JSValue

    /// On the engine thread.
    init(engine: Engine, js: JSValue) {
        self.engine = engine
        self.js = js
    }

    /// Cuts a clip around the moment, 10 s before to 5 s after, and returns it with what the engine showed. The moment is
    /// `atMs` on the session clock, else the checker event `eventId`'s time, else now. Waits for the 5 s after it, or for
    /// the session to end. Throws `TilawaError` named `ConsentError` without consent (here or in `startRecording`).
    public func report(_ kind: IncidentKind, eventId: String? = nil, atMs: Double? = nil, claim: ReportClaim = ReportClaim(),
                       consent: ReportConsent? = nil) async throws -> TilawaReport {
        struct Input: Encodable { var kind: IncidentKind, eventId: String?, atMs: Double?, claim: ReportClaim, consent: ReportConsent? }
        let input = json(Input(kind: kind, eventId: eventId, atMs: atMs, claim: claim, consent: consent))
        return try await engine.perform({ [js] ctx in js.invokeMethod("report", withArguments: [ctx.parse(json: input)]) }) { report in
            let ctx = report.context!
            let files = ctx.objectForKeyedSubscript("Tilawa").invokeMethod("encodeReport", withArguments: [report])!
            try ctx.rethrow()
            return try TilawaReport(json: files.forProperty("json").toString(), wav: files.forProperty("wav").typedArrayBytes)
        }
    }

    /// Drops every retained sample. Pending reports fail. Idempotent.
    public func dispose() {
        engine.thread.async { [js] in js.invokeMethod("dispose", withArguments: []) }
    }
}

extension Tilawa {
    /// The Tilawa team's report collection (docs/reporting.md#sending-reports-to-tilawa).
    public static let reportsEndpoint = URL(string: "https://tilawa.dev/help/api/v2/reports")!

    /// Sends a report to the Tilawa team. See `sendReport(_:to:headers:retries:backoff:)`.
    public static func sendReport(_ report: TilawaReport, retries: Int = 3, backoff: TimeInterval = 0.5) async throws -> ReportReceipt {
        try await upload(report, to: reportsEndpoint, headers: [:], retries: retries, backoff: backoff)
    }

    /// POSTs the report as `multipart/form-data` (`report`: report.json, `audio`: audio.wav), as `@tilawa/core/report`'s
    /// `sendReport` does. Retries the same bytes on network errors, 429 and 5xx, waiting `backoff` seconds, doubled each
    /// time: servers deduplicate on `reportId`, so a retry never stores a report twice. Throws `TilawaError` named
    /// `ConsentError` unless the report's consent has `send: true`, and `ReportSendError` (`reason`: the HTTP status) for
    /// any other 4xx or when the retries run out.
    public static func sendReport(_ report: TilawaReport, to endpoint: URL, headers: [String: String] = [:], retries: Int = 3,
                                  backoff: TimeInterval = 0.5) async throws -> ReportReceipt {
        try await upload(report, to: endpoint, headers: headers, retries: retries, backoff: backoff)
    }

    private static func upload(_ report: TilawaReport, to endpoint: URL, headers: [String: String], retries: Int,
                               backoff: TimeInterval) async throws -> ReportReceipt {
        guard report.consent.send else { throw TilawaError(name: "ConsentError", message: "Reporting needs consent with send: true") }
        let boundary = "tilawa-\(UUID().uuidString.lowercased())"
        var body = Data()
        for (name, file, type, bytes) in [("report", "report.json", "application/json", Data(report.json.utf8)), ("audio", "audio.wav", "audio/wav", report.wav)] {
            body.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"; filename=\"\(file)\"\r\nContent-Type: \(type)\r\n\r\n".utf8))
            body.append(bytes)
            body.append(Data("\r\n".utf8))
        }
        body.append(Data("--\(boundary)--\r\n".utf8))
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        for (k, v) in headers { request.setValue(v, forHTTPHeaderField: k) }
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var last = TilawaError(name: "ReportSendError", message: "Report upload failed")
        for attempt in 0...max(0, retries) {
            if attempt > 0 { try await Task.sleep(nanoseconds: UInt64(max(0, backoff) * pow(2, Double(attempt - 1)) * 1e9)) }
            let data: Data, response: URLResponse
            do {
                (data, response) = try await URLSession.shared.upload(for: request, from: body)
            } catch {
                last = TilawaError(name: "ReportSendError", message: "Network error sending report: \(error.localizedDescription)")
                continue
            }
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            if (200..<300).contains(status) { return try receipt(report.reportId, status, data) }
            last = TilawaError(name: "ReportSendError", message: "Report upload failed with HTTP \(status): \(String(decoding: data, as: UTF8.self))",
                               reason: String(status))
            if status != 429 && status < 500 { throw last }
        }
        throw last
    }

    private static func receipt(_ reportId: String, _ status: Int, _ data: Data) throws -> ReportReceipt {
        let body = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        if let id = body["reportId"] as? String, id != reportId {
            throw TilawaError(name: "ReportSendError", message: "The server acknowledged report \(id), not \(reportId)", reason: String(status))
        }
        return ReportReceipt(reportId: reportId, receivedAt: body["receivedAt"] as? String, deleteToken: body["deleteToken"] as? String,
                             duplicate: status == 200 || body["duplicate"] as? Bool == true, status: status)
    }
}
