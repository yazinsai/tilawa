import AVFoundation

/// The microphone streaming into a session (`tilawa.listen(session)`), resampled to 16 kHz mono. It survives
/// interruptions (a call, Siri) and route changes (headphones), resuming when the system allows.
///
/// Every change to the audio engine runs on `queue`, so a restart from a notification can't race `stop()`.
public final class Microphone: @unchecked Sendable {
    /// The device's input rate.
    public private(set) var sampleRate: Double = 0

    private let session: TilawaSession
    private let engine = AVAudioEngine()
    private let queue = DispatchQueue(label: "dev.tilawa.microphone")
    // On `queue` once started.
    private var observers: [NSObjectProtocol] = []
    private var closed = false

    private init(_ session: TilawaSession) { self.session = session }

    static func start(_ session: TilawaSession) async throws -> Microphone {
        guard await permitted() else {
            throw TilawaError(name: "MicrophoneError", message: "Microphone access was denied", reason: "denied")
        }
        let mic = Microphone(session)
        do {
            #if os(iOS)
            let audio = AVAudioSession.sharedInstance()
            // `measurement` turns off the voice processing (AGC, noise suppression) the models weren't trained with.
            try audio.setCategory(.playAndRecord, mode: .measurement, options: [.defaultToSpeaker])
            try audio.setActive(true)
            mic.observers.append(NotificationCenter.default.addObserver(forName: AVAudioSession.interruptionNotification, object: audio, queue: nil) { [weak mic] note in
                let info = note.userInfo ?? [:]
                let ended = (info[AVAudioSessionInterruptionTypeKey] as? UInt) == AVAudioSession.InterruptionType.ended.rawValue
                let resume = AVAudioSession.InterruptionOptions(rawValue: info[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0).contains(.shouldResume)
                if ended && resume { mic?.restart() }
            })
            #endif
            mic.observers.append(NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: mic.engine, queue: nil) { [weak mic] _ in
                mic?.restart()
            })
            try mic.queue.sync { try mic.run() }
        } catch {
            mic.close()
            throw error as? TilawaError ?? TilawaError(name: "MicrophoneError", message: error.localizedDescription, reason: "unavailable")
        }
        return mic
    }

    /// Stops the microphone, then ends the session and returns the events its drain produced. Idempotent.
    public func stop() async throws -> [TilawaEvent] {
        close()
        return try await session.end()
    }

    private func run() throws {
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw TilawaError(name: "MicrophoneError", message: "No audio input", reason: "unavailable")
        }
        sampleRate = format.sampleRate
        input.installTap(onBus: 0, bufferSize: 4096, format: format) { [session] buffer, _ in session.pushAudio(buffer) }
        engine.prepare()
        try engine.start()
    }

    /// After an interruption or a route change, which stop the engine and can change the input format. Not once closed.
    private func restart() {
        queue.async { [weak self] in
            guard let self, !closed else { return }
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
            try? run()
        }
    }

    private func close() {
        queue.sync {
            guard !closed else { return }
            teardown()
        }
    }

    /// Without `stop()`, the observers and the tap go with the microphone. Nothing else can hold it here, so no queue.
    deinit {
        if !closed { teardown() }
    }

    private func teardown() {
        closed = true
        observers.forEach(NotificationCenter.default.removeObserver)
        observers = []
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }

    private static func permitted() async -> Bool {
        #if os(iOS)
        await withCheckedContinuation { k in AVAudioSession.sharedInstance().requestRecordPermission { k.resume(returning: $0) } }
        #else
        await AVCaptureDevice.requestAccess(for: .audio)
        #endif
    }
}
