import AVFoundation
import JavaScriptCore

/// One take (docs/api.md#sessions). Push audio in, read events out.
public final class TilawaSession: @unchecked Sendable {
    public enum Mode: String, Sendable { case free, memorization }

    /// uuid v4.
    public let id: String
    public let mode: Mode
    public let passage: Passage?

    private let engine: Engine
    private let js: JSValue
    private let lock = NSLock()
    private var streams: [UUID: AsyncThrowingStream<TilawaEvent, Error>.Continuation] = [:]
    private var capabilities: TilawaEvent?
    private var ended = false
    /// The inference error that ended the session, if one did.
    private var failure: Error?
    private var resampler: AVAudioConverter?
    private static let rate16k = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!

    /// On the engine thread.
    init(engine: Engine, js: JSValue) {
        self.engine = engine
        self.js = js
        id = js.forProperty("id").toString()
        mode = Mode(rawValue: js.forProperty("mode").toString()) ?? .free
        passage = try? JSONDecoder().decode(Passage.self, from: Data(js.forProperty("passage").json.utf8))
        let onEvent: @convention(block) (JSValue) -> Void = { [weak self] e in self?.emit(TilawaEvent(json: e.json)) }
        let onEnded: @convention(block) () -> Void = { [weak self, thread = engine.thread] in
            // After this turn's microtasks, so a failed push has recorded its error first.
            thread.async { self?.finish() }
        }
        js.invokeMethod("subscribe", withArguments: [JSValue(object: onEvent, in: js.context)!])
        js.invokeMethod("onEnded", withArguments: [JSValue(object: onEnded, in: js.context)!])
    }

    /// The `capabilities` event, then every event the session sends, until it ends or is disposed. Each access makes a
    /// new stream. The stream throws the error that ended the session, if one did (an inference failure).
    public var events: AsyncThrowingStream<TilawaEvent, Error> {
        AsyncThrowingStream { k in
            lock.lock()
            defer { lock.unlock() }
            if ended {
                k.finish(throwing: failure)
                return
            }
            if let capabilities { k.yield(capabilities) }
            let key = UUID()
            streams[key] = k
            k.onTermination = { [weak self] _ in
                guard let self else { return }
                lock.lock()
                streams.removeValue(forKey: key)
                lock.unlock()
            }
        }
    }

    /// Queues mono float audio. Returns at once; safe from any thread, including an audio callback. Pushes run one at a
    /// time in call order. Their events arrive on `events`.
    ///
    /// Push 16 kHz. The engine resamples any other rate itself, in JavaScript, at about ten times the cost of the rest of
    /// the session on iOS (measured on an M4: 439 ms of JS per audio second at 44.1 kHz, against 42 at 16 kHz).
    /// `pushAudio(_: AVAudioPCMBuffer)` resamples natively.
    public func pushAudio(_ samples: [Float], sampleRate: Double) {
        engine.thread.async { [self] in
            let pushed = js.invokeMethod("pushAudio", withArguments: [engine.float32Array(samples), sampleRate])!
            engine.settle(pushed, ok: { _ in }, fail: { [weak self] e in
                guard let self, e.name != "SessionEndedError" else { return }
                lock.lock()
                failure = e
                lock.unlock()
            })
        }
    }

    /// Queues a buffer of any format, mixed to mono and resampled to 16 kHz natively (as `listen` does).
    /// Calls must not overlap: one capture callback, or one thread.
    public func pushAudio(_ buffer: AVAudioPCMBuffer) {
        if resampler?.inputFormat != buffer.format {
            resampler = AVAudioConverter(from: buffer.format, to: Self.rate16k)
            resampler?.downmix = true
        }
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * 16000 / buffer.format.sampleRate) + 32
        guard let converter = resampler, let out = AVAudioPCMBuffer(pcmFormat: Self.rate16k, frameCapacity: capacity) else { return }
        var given = false
        // `noDataNow` keeps the converter's state between buffers: one continuous stream. Its last few ms stay in the
        // filter when the session ends.
        converter.convert(to: out, error: nil) { _, status in
            status.pointee = given ? .noDataNow : .haveData
            defer { given = true }
            return given ? nil : buffer
        }
        pushAudio(Array(UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength))), sampleRate: 16000)
    }

    /// Drains the audio still in the model, decides every open mistake and ends the session. Returns the events the drain
    /// produced. Idempotent.
    public func end() async throws -> [TilawaEvent] {
        try await engine.perform({ [js] _ in js.invokeMethod("end", withArguments: [])! }, Self.events)
    }

    /// The confirmed mistakes (plus `resolved` ones with `countSelfCorrections`).
    public func mistakes() async throws -> [CheckerEvent] {
        try await engine.perform({ [js] _ in js.invokeMethod("mistakes", withArguments: [])! }, Self.events).compactMap {
            if case .checker(let c) = $0 { c } else { nil }
        }
    }

    /// The phoneme evidence so far, as JSON, with `TilawaOptions.recordEvidence`.
    public func evidenceJSON() async throws -> String {
        try await engine.perform({ [js] _ in js.invokeMethod("evidence", withArguments: [])! }, \.json)
    }

    /// Starts keeping this session's recent audio in memory, for reports (docs/reporting.md): the last 45 s, until
    /// `dispose()` or 10 minutes after the session ends. Call it right after starting the session. Nothing leaves the
    /// device unless you pass a report to `Tilawa.sendReport`. A report needs `consent` with `send: true`, here or in
    /// `report`. `source` names your app (1 to 128 characters, such as its bundle id).
    public func startRecording(source: String, consent: ReportConsent? = nil, contributor: String? = nil) async throws -> TilawaRecorder {
        struct Options: Encodable { var source: String, consent: ReportConsent?, contributor: String? }
        let options = json(Options(source: source, consent: consent, contributor: contributor))
        return try await engine.perform({ [js] ctx in
            ctx.objectForKeyedSubscript("Tilawa").invokeMethod("createRecorder", withArguments: [js, ctx.parse(json: options)])
        }, { [engine] in TilawaRecorder(engine: engine, js: $0) })
    }

    /// Drops the session's audio and listeners. Queued pushes are discarded.
    public func dispose() {
        engine.thread.async { [js] in js.invokeMethod("dispose", withArguments: []) }
    }

    private static func events(_ array: JSValue) -> [TilawaEvent] {
        (0..<Int(array.forProperty("length").toInt32())).map { TilawaEvent(json: array.atIndex($0).json) }
    }

    private func emit(_ event: TilawaEvent) {
        lock.lock()
        defer { lock.unlock() }
        if capabilities == nil, case .capabilities = event {
            capabilities = event
            return
        }
        for k in streams.values { k.yield(event) }
    }

    private func finish() {
        lock.lock()
        let error = failure
        ended = true
        let all = streams.values
        streams.removeAll()
        lock.unlock()
        for k in all { k.finish(throwing: error) }
    }
}
