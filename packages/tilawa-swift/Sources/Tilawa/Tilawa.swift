import Foundation
import JavaScriptCore

/// The engine, loaded: the Swift side of `createTilawa` (docs/api.md#tilawa). Make one per app session, early, and show
/// loading until `create` returns: it downloads the model once, then builds the engine's tables (seconds on a phone).
public final class Tilawa: @unchecked Sendable {
    /// The model in use.
    public let model: ModelInfo
    /// The `capabilities` event every session sends first.
    public let capabilities: CapabilityEvent

    let engine: Engine
    private let js: JSValue

    /// Loads the model and the Quran reference (downloading them the first time) and builds the engine.
    /// Throws `TilawaError` named `TilawaLoadError` (with `stage`) when a file can't be loaded.
    public static func create(_ options: TilawaOptions = TilawaOptions()) async throws -> Tilawa {
        let engine = Engine(options: options)
        let (js, model, capabilities) = try await engine.create()
        return Tilawa(engine: engine, js: js, model: model, capabilities: capabilities)
    }

    private init(engine: Engine, js: JSValue, model: ModelInfo, capabilities: CapabilityEvent) {
        self.engine = engine
        self.js = js
        self.model = model
        self.capabilities = capabilities
    }

    /// A session for recitation from anywhere in the Quran: the tracker finds the place.
    public func startFreeRecitation(policy: SessionPolicy? = nil) async throws -> TilawaSession {
        try await start("startFreeRecitation", [policy.map(json)])
    }

    /// A session for a declared passage: the tracker stays in it and mistakes are judged against it.
    public func startMemorization(_ passage: Passage, policy: SessionPolicy? = nil) async throws -> TilawaSession {
        try await start("startMemorization", [json(passage), policy.map(json)])
    }

    /// Opens the microphone and streams it into `session` at 16 kHz. Asks for permission the first time.
    /// Throws `TilawaError` named `MicrophoneError` with `reason` `denied` or `unavailable`.
    public func listen(_ session: TilawaSession) async throws -> Microphone {
        try await Microphone.start(session)
    }

    /// Ends every session and releases the model. Idempotent. The engine's memory goes once you drop this object and
    /// its sessions.
    public func dispose() async {
        _ = try? await engine.perform({ [js] _ in js.invokeMethod("dispose", withArguments: []) }, { _ in () })
    }

    /// Calls a method of the JS `Tilawa` with JSON arguments (nil is `undefined`).
    private func start(_ method: String, _ args: [String?]) async throws -> TilawaSession {
        let engine = engine
        return try await engine.perform({ [js] ctx in
            js.invokeMethod(method, withArguments: args.map { $0.map(ctx.parse) ?? JSValue(undefinedIn: ctx)! })
        }, { session in TilawaSession(engine: engine, js: session) })
    }
}

/// `createTilawa`'s options for a native app.
public struct TilawaOptions: Sendable {
    public enum Tier: String, Sendable { case auto, lite }

    /// Tilawa v6 ships the `lite` tier across iPhone, iPad and Mac.
    public var tier: Tier = .auto
    /// Mirror for the models and the reference. Default `https://tilawa.dev/v6/`.
    public var assetBase: URL?
    /// ONNX Runtime intra-op threads. Default 1.
    public var threads: Int?
    /// Keep each session's phoneme evidence (bug reports).
    public var recordEvidence = false
    /// Anonymous usage counts (docs/telemetry.md): session starts and ends, and errors. Never audio, text or positions.
    public var telemetry = true
    /// Telemetry's platform name. Default `ios` or `macos`; a wrapper names itself (the Flutter plugin sends `flutter-ios`).
    public var telemetryPlatform: String?
    /// Where the model and the reference are kept. Default `Caches/tilawa`.
    public var cacheDirectory: URL = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("tilawa")
    /// A model outside the registry (a lab model, a test fixture): a directory with `manifest.json` and its `.onnx` file.
    public var modelDirectory: URL?
    /// Download progress of the model and the reference, from a background thread.
    public var onProgress: (@Sendable (LoadProgress) -> Void)?

    public init(tier: Tier = .auto, telemetry: Bool = true, onProgress: (@Sendable (LoadProgress) -> Void)? = nil) {
        self.tier = tier
        self.telemetry = telemetry
        self.onProgress = onProgress
    }
}

public struct LoadProgress: Sendable {
    /// `model` or `reference`.
    public var stage: String
    public var loaded: Int64
    public var total: Int64
    public var fromCache: Bool
    public var fraction: Double { total > 0 ? Double(loaded) / Double(total) : 0 }
}

/// `tilawa.model`.
public struct ModelInfo: Codable, Sendable, Equatable {
    public var id: String
    public var version: String?
    public var sha256: String?
    public var tier: String?
    public var backend: String
}

/// A declared passage: ayahs `fromAyah` through `toAyah` of `surah`.
public struct Passage: Codable, Sendable, Hashable {
    public var surah: Int
    public var fromAyah: Int
    public var toAyah: Int

    public init(surah: Int, fromAyah: Int, toAyah: Int) {
        self.surah = surah
        self.fromAyah = fromAyah
        self.toAyah = toAyah
    }
}

/// docs/api.md#sessionpolicy. Nil fields take the engine's defaults.
public struct SessionPolicy: Codable, Sendable, Equatable {
    public enum Confirm: Codable, Sendable, Equatable {
        /// A fixed delay after the mistake (default 2500 ms).
        case delay(ms: Double)
        /// Once the next word has begun.
        case nextWord

        public init(from decoder: Decoder) throws {
            struct C: Decodable { var after: String; var ms: Double? }
            let c = try C(from: decoder)
            self = c.after == "next-word" ? .nextWord : .delay(ms: c.ms ?? 2500)
        }

        public func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: Keys.self)
            switch self {
            case .delay(let ms):
                try c.encode("delay", forKey: .after)
                try c.encode(ms, forKey: .ms)
            case .nextWord:
                try c.encode("next-word", forKey: .after)
            }
        }

        private enum Keys: String, CodingKey { case after, ms }
    }

    public var confirm: Confirm?
    /// Below this mean confidence a mistake ends `uncertain`. Default 0.6.
    public var minConfidence: Double?
    /// Whether `resolved` mistakes count in `mistakes()`. Default false.
    public var countSelfCorrections: Bool?
    /// Opt-in Pronunciation Mode (Tilawa v6). Default off.
    public var pronunciation: Pronunciation?
    /// Tracker and checker rules, all on unless set `false`. `["passageHold": false]` follows a reader who leaves the
    /// declared passage's order, instead of waiting at their place.
    public var refinements: [String: Bool]?

    /// Pronunciation Mode: check aligned words for makharij, harakat, shadda, madd and tajweed too.
    public enum Pronunciation: Codable, Sendable, Equatable {
        /// Every pronunciation class.
        case all
        /// Only these classes.
        case only([ErrorClass])

        public init(from decoder: Decoder) throws {
            struct C: Decodable { var classes: [ErrorClass]? }
            if let on = try? decoder.singleValueContainer().decode(Bool.self) {
                guard on else { throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "pronunciation: false is no policy; leave it out")) }
                self = .all
            } else {
                self = try C(from: decoder).classes.map(Self.only) ?? .all
            }
        }

        public func encode(to encoder: Encoder) throws {
            switch self {
            case .all:
                var c = encoder.singleValueContainer()
                try c.encode(true)
            case .only(let classes):
                var c = encoder.container(keyedBy: Keys.self)
                try c.encode(classes, forKey: .classes)
            }
        }

        private enum Keys: String, CodingKey { case classes }
    }

    public init(confirm: Confirm? = nil, minConfidence: Double? = nil, countSelfCorrections: Bool? = nil, pronunciation: Pronunciation? = nil,
                refinements: [String: Bool]? = nil) {
        self.confirm = confirm
        self.minConfidence = minConfidence
        self.countSelfCorrections = countSelfCorrections
        self.pronunciation = pronunciation
        self.refinements = refinements
    }
}

/// An error from the engine or the host, named as in docs/api.md#errors: `TilawaLoadError` (with `stage`),
/// `SessionEndedError`, `MicrophoneError` (with `reason`), `ModelIntegrityError`, `RangeError`; and from this SDK,
/// `DownloadError` and `OrtError`. Names the SDK doesn't know yet pass through.
public struct TilawaError: Error, LocalizedError, Sendable, Equatable {
    public var name: String
    public var message: String
    /// `TilawaLoadError`: `model`, `reference` or `warmup`.
    public var stage: String?
    /// `MicrophoneError`: `denied` or `unavailable`. `ReportSendError`: the HTTP status, nil for a network error.
    public var reason: String?

    public init(name: String, message: String, stage: String? = nil, reason: String? = nil) {
        self.name = name
        self.message = message
        self.stage = stage
        self.reason = reason
    }

    public var errorDescription: String? { "\(name): \(message)" }

    init(js e: JSValue) {
        let text = { (key: String) -> String? in
            let v = e.forProperty(key)
            return v?.isString == true ? v?.toString() : nil
        }
        self.init(name: text("name") ?? "Error", message: text("message") ?? e.toString() ?? "", stage: text("stage"), reason: text("reason"))
    }
}

func json<T: Encodable>(_ value: T) -> String {
    String(decoding: try! JSONEncoder().encode(value), as: UTF8.self)
}
