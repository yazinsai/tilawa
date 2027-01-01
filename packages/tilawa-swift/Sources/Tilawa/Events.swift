import Foundation

/// One engine event, schema v1 (docs/api.md#events-schema-v1), the same on every Tilawa platform.
///
/// Decoding is lenient: unknown fields are ignored, unknown values of open sets (states, error classes) are kept, and an
/// event type this SDK doesn't know arrives as `.other` with its JSON. Every case carries the event's JSON exactly as the
/// engine sent it, so later fields pass through without an SDK release.
public enum TilawaEvent: Sendable {
    case capabilities(CapabilityEvent)
    case position(PositionEvent)
    case checker(CheckerEvent)
    case other(type: String, json: String)

    /// The event as the engine sent it.
    public var json: String {
        switch self {
        case .capabilities(let e): e.json
        case .position(let e): e.json
        case .checker(let e): e.json
        case .other(_, let json): json
        }
    }

    public var type: String {
        switch self {
        case .capabilities: "capabilities"
        case .position: "position"
        case .checker: "checker"
        case .other(let type, _): type
        }
    }

    public init(json: String) {
        let data = Data(json.utf8)
        func decode<T: RawJSON>(_: T.Type) -> T? {
            guard var e = try? JSONDecoder().decode(T.self, from: data) else { return nil }
            e.json = json
            return e
        }
        let type = (try? JSONDecoder().decode(Typed.self, from: data))?.type ?? ""
        switch type {
        case "capabilities": if let e = decode(CapabilityEvent.self) { self = .capabilities(e); return }
        case "position": if let e = decode(PositionEvent.self) { self = .position(e); return }
        case "checker": if let e = decode(CheckerEvent.self) { self = .checker(e); return }
        default: break
        }
        self = .other(type: type, json: json)
    }
}

private struct Typed: Decodable { var type: String }

protocol RawJSON: Decodable { var json: String { get set } }

/// What the model checks. Sent first to every subscriber.
public struct CapabilityEvent: RawJSON, Sendable, Equatable {
    public var v: Int
    /// The model's id, e.g. `tilawa-v6-lite-int8`.
    public var modelVersion: String
    /// The model's registry version, e.g. `1`.
    public var modelRelease: String?
    public var referenceVersion: String
    public var supported: [ErrorClass]
    public var unsupported: [ErrorClass]
    public var sdkVersion: String?
    public var modelSha256: String?
    public var tier: String?
    public var backend: String?
    public internal(set) var json = ""

    enum CodingKeys: String, CodingKey {
        case v, modelVersion, modelRelease, referenceVersion, supported, unsupported, sdkVersion, modelSha256, tier, backend
    }
}

/// Where the reader is.
public struct PositionEvent: RawJSON, Sendable, Equatable {
    public var v: Int
    /// Session clock: ms of audio received when this happened.
    public var timeMs: Double
    public var referenceVersion: String
    public var state: TrackerState
    /// Candidate places, best first. Can be empty.
    public var observed: [PositionCandidate]
    /// Memorization: the passage word the reader should be on. Nil in free recitation.
    public var expected: WordRef?
    public var hold: String?
    public var relocated: Relocation?
    public var spanHold: Bool?
    /// Memorization: the reader left their place, and this is the word heard there. `observed` stays at the place left.
    public var away: WordRef?
    public var hypotheses: [PositionCandidate]?
    public internal(set) var json = ""

    enum CodingKeys: String, CodingKey {
        case v, timeMs, referenceVersion, state, observed, expected, hold, relocated, spanHold, away, hypotheses
    }
}

/// A possible mistake, keyed by `id` across its states. Show it once `confirmed` (or `suspected` with `due`), and take it
/// down if the same `id` later ends `resolved` or `uncertain`.
public struct CheckerEvent: RawJSON, Sendable, Equatable {
    public var v: Int
    public var id: String
    public var timeMs: Double
    public var state: CheckerState
    public var errorClass: ErrorClass
    /// The word the mistake is at. For `skipped_passage`, the first skipped word.
    public var location: WordRef
    /// Phonemes expected there.
    public var expected: String?
    /// Phonemes heard.
    public var observed: String?
    public var confidence: Double
    public var occurrence: Int?
    /// A suspected omission the reader has read past: show it as a word still owed.
    public var due: Bool?
    public internal(set) var json = ""

    enum CodingKeys: String, CodingKey {
        case v, id, timeMs, state, errorClass, location, expected, observed, confidence, occurrence, due
    }
}

/// `{ surah, ayah, word }`, all 1-based. `word` indexes the ayah's words as the reference lists them (Uthmani text).
public struct WordRef: Codable, Sendable, Hashable {
    public var surah: Int
    public var ayah: Int
    public var word: Int

    public init(surah: Int, ayah: Int, word: Int) {
        self.surah = surah
        self.ayah = ayah
        self.word = word
    }
}

public struct WordSpan: Codable, Sendable, Hashable {
    public var start: WordRef
    public var end: WordRef
}

public struct PositionCandidate: Codable, Sendable, Equatable {
    /// The most recently recited word.
    public var word: WordRef
    public var span: WordSpan
    public var confidence: Double
    public var cost: Double
    public var per: Double
    public var prefix: String?
}

public struct Relocation: Codable, Sendable, Equatable {
    public var from: WordRef
    public var to: WordRef
}

/// An open set of string values: the known ones as constants, any other kept as is.
public protocol OpenString: RawRepresentable, Codable, Hashable, Sendable, ExpressibleByStringLiteral where RawValue == String {
    init(rawValue: String)
}

public extension OpenString {
    init(stringLiteral value: String) { self.init(rawValue: value) }
    init(from decoder: Decoder) throws { self.init(rawValue: try decoder.singleValueContainer().decode(String.self)) }
    func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        try c.encode(rawValue)
    }
}

public struct TrackerState: OpenString {
    public let rawValue: String
    public init(rawValue: String) { self.rawValue = rawValue }
    public static let acquiring: Self = "acquiring"
    public static let locked: Self = "locked"
    public static let ambiguous: Self = "ambiguous"
    public static let lost: Self = "lost"
}

public struct CheckerState: OpenString {
    public let rawValue: String
    public init(rawValue: String) { self.rawValue = rawValue }
    public static let suspected: Self = "suspected"
    public static let confirmed: Self = "confirmed"
    public static let resolved: Self = "resolved"
    public static let uncertain: Self = "uncertain"
}

public struct ErrorClass: OpenString {
    public let rawValue: String
    public init(rawValue: String) { self.rawValue = rawValue }
    public static let wrongWord: Self = "wrong_word"
    public static let omittedWord: Self = "omitted_word"
    public static let addedWord: Self = "added_word"
    public static let skippedPassage: Self = "skipped_passage"
}
