import Network
import XCTest
@testable import Tilawa

final class ReportTests: XCTestCase {
    let consent = ReportConsent(policy: "test-report", version: "1", send: true)

    /// A free session over the quiet clip, recorded, with one false-warning report at 1 s.
    func recordedReport(consent: ReportConsent?) async throws -> TilawaReport {
        let tilawa = try await Tilawa.create(try tinyOptions())
        let session = try await tilawa.startFreeRecitation()
        let recorder = try await session.startRecording(source: "dev.tilawa.test", consent: consent)
        let clip = try readClip(quietClip)
        let chunk = Int(clip.rate / 10)
        for start in stride(from: 0, to: clip.samples.count, by: chunk) {
            session.pushAudio(Array(clip.samples[start..<min(start + chunk, clip.samples.count)]), sampleRate: clip.rate)
        }
        _ = try await session.end()
        defer { recorder.dispose() }
        let report = try await recorder.report(.falseWarning, atMs: 1000, claim: ReportClaim(answer: .no, note: "تجربة"))
        await tilawa.dispose()
        return report
    }

    func testReportUploadsMultipartAndRetriesTheSameBytes() async throws {
        let report = try await recordedReport(consent: consent)
        let r = try JSONSerialization.jsonObject(with: Data(report.json.utf8)) as! [String: Any]
        XCTAssertEqual(r["schema"] as? String, "tilawa.report/1")
        XCTAssertEqual(r["source"] as? String, "dev.tilawa.test")
        XCTAssertEqual((r["incidents"] as! [[String: Any]]).first?["kind"] as? String, "false_warning")
        XCTAssertEqual((r["engine"] as! [String: Any])["backend"] as? String, "onnxruntime-native")
        let audio = r["audio"] as! [String: Any]
        XCTAssertEqual(report.wav.prefix(4), Data("RIFF".utf8))
        XCTAssertEqual(report.wav.count, 44 + (audio["durationMs"] as! Int) * 32)
        XCTAssertGreaterThan(report.wav.count, 44 + 5000 * 32)

        let server = try await TestServer(replies: [(503, "{}"), (201, #"{"receivedAt":"2026-12-08T00:00:00Z","deleteToken":"t1"}"#), (200, "{}")])
        defer { server.stop() }
        let receipt = try await Tilawa.sendReport(report, to: server.url, retries: 2, backoff: 0.01)
        XCTAssertEqual(receipt, ReportReceipt(reportId: report.reportId, receivedAt: "2026-12-08T00:00:00Z", deleteToken: "t1", duplicate: false, status: 201))
        let again = try await Tilawa.sendReport(report, to: server.url, backoff: 0.01)
        XCTAssertEqual([again.duplicate, again.status == 200], [true, true])

        let requests = server.requests
        XCTAssertEqual(requests.count, 3)
        // The retry after the 503 carried exactly the same bytes.
        XCTAssertEqual(requests[0].body, requests[1].body)
        let boundary = try XCTUnwrap(requests[0].head.range(of: "boundary=").map { requests[0].head[$0.upperBound...].prefix { !$0.isNewline } })
        XCTAssertTrue(requests[0].head.hasPrefix("POST / HTTP/1.1"))
        let body = requests[0].body
        func part(_ name: String, _ file: String, _ type: String, _ bytes: Data) -> Data {
            Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"; filename=\"\(file)\"\r\nContent-Type: \(type)\r\n\r\n".utf8) + bytes + Data("\r\n".utf8)
        }
        XCTAssertEqual(body, part("report", "report.json", "application/json", Data(report.json.utf8)) + part("audio", "audio.wav", "audio/wav", report.wav)
                       + Data("--\(boundary)--\r\n".utf8))
    }

    func testNothingIsBuiltOrSentWithoutConsent() async throws {
        let server = try await TestServer(replies: [(409, #"{"error":"conflict"}"#)])
        defer { server.stop() }
        do {
            _ = try await recordedReport(consent: nil)
            XCTFail("a report was built without consent")
        } catch let e as TilawaError {
            XCTAssertEqual(e.name, "ConsentError")
        }
        let report = try await recordedReport(consent: consent)
        let refused = try TilawaReport(json: report.json.replacingOccurrences(of: #""send":true"#, with: #""send":false"#), wav: report.wav)
        do {
            _ = try await Tilawa.sendReport(refused, to: server.url)
            XCTFail("a report was sent without consent")
        } catch let e as TilawaError {
            XCTAssertEqual(e.name, "ConsentError")
        }
        XCTAssertEqual(server.requests.count, 0)
        // A 4xx other than 429 is final: no retry.
        do {
            _ = try await Tilawa.sendReport(report, to: server.url, backoff: 0.01)
            XCTFail("a 409 succeeded")
        } catch let e as TilawaError {
            XCTAssertEqual([e.name, e.reason], ["ReportSendError", "409"])
        }
        XCTAssertEqual(server.requests.count, 1)
    }

    /// Sends one report to a Tilawa server you run, never tilawa.dev: `TILAWA_E2E_REPORTS=http://127.0.0.1:5000/help/api/v2/reports`.
    func testSendsToALocalTilawaServer() async throws {
        guard let endpoint = ProcessInfo.processInfo.environment["TILAWA_E2E_REPORTS"].flatMap(URL.init(string:)) else {
            throw XCTSkip("set TILAWA_E2E_REPORTS to a local server's report endpoint")
        }
        XCTAssertNotEqual(endpoint.host, "tilawa.dev")
        let report = try await recordedReport(consent: ReportConsent(policy: "tilawa-help-report", version: "2026-11-report-1", send: true))
        let receipt = try await Tilawa.sendReport(report, to: endpoint)
        XCTAssertEqual(receipt.status, 201)
        print("e2e: stored report \(receipt.reportId) at \(receipt.receivedAt ?? "?")")
    }
}

/// An HTTP server on 127.0.0.1 that answers each request with the next of `replies` (the last one repeats).
final class TestServer: @unchecked Sendable {
    struct Request { var head: String; var body: Data }

    private let listener: NWListener
    private let lock = NSLock()
    private var received: [Request] = []
    private var replies: [(Int, String)]
    private(set) var url: URL!

    var requests: [Request] { lock.withLock { received } }

    init(replies: [(Int, String)]) async throws {
        self.replies = replies
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        listener = try NWListener(using: parameters)
        listener.newConnectionHandler = { [self] c in
            c.start(queue: .global())
            receive(c, Data())
        }
        let port: UInt16 = try await withCheckedThrowingContinuation { k in
            listener.stateUpdateHandler = { [listener] state in
                switch state {
                case .ready: k.resume(returning: listener.port!.rawValue)
                case .failed(let e): k.resume(throwing: e)
                default: return
                }
                listener.stateUpdateHandler = nil
            }
            listener.start(queue: .global())
        }
        url = URL(string: "http://127.0.0.1:\(port)/")!
    }

    func stop() { listener.cancel() }

    private func receive(_ c: NWConnection, _ buffer: Data) {
        c.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [self] data, _, done, error in
            let buffer = buffer + (data ?? Data())
            if let end = buffer.range(of: Data("\r\n\r\n".utf8)) {
                let head = String(decoding: buffer[..<end.lowerBound], as: UTF8.self)
                let length = head.split(separator: "\r\n").first { $0.lowercased().hasPrefix("content-length:") }
                    .flatMap { Int($0.split(separator: ":")[1].trimmingCharacters(in: .whitespaces)) } ?? 0
                if buffer.count - end.upperBound >= length {
                    let (status, body) = lock.withLock {
                        received.append(Request(head: head, body: Data(buffer[end.upperBound..<end.upperBound + length])))
                        return replies.count > 1 ? replies.removeFirst() : replies[0]
                    }
                    let reply = "HTTP/1.1 \(status) Reply\r\nContent-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n\(body)"
                    c.send(content: Data(reply.utf8), completion: .contentProcessed { _ in c.cancel() })
                    return
                }
            }
            if done || error != nil { return c.cancel() }
            receive(c, buffer)
        }
    }
}
