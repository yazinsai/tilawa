import 'dart:convert';

/// `{ surah, ayah, word }`, all 1-based. `word` indexes the ayah's words as the reference lists them (Uthmani text).
typedef WordRef = ({int surah, int ayah, int word});

/// The words a candidate's evidence covers.
typedef WordSpan = ({WordRef start, WordRef end});

/// One engine event, schema v1 (docs/api.md#events-schema-v1), the same on every Tilawa platform.
///
/// Decoding is lenient: fields this version doesn't type are ignored, and an event type it doesn't know (or can't
/// read) arrives as [OtherEvent]. Every event keeps [json], the event exactly as the engine sent it, so a later
/// engine's fields and events need no plugin release.
sealed class TilawaEvent {
  const TilawaEvent(this.json);

  /// The event as the engine sent it, with every field.
  final String json;

  String get type;

  /// Decodes one event. Never throws on an event the engine sent.
  factory TilawaEvent.parse(String json) {
    final m = jsonDecode(json) as Map<String, Object?>;
    final type = m['type'] as String? ?? '';
    try {
      return switch (type) {
        'capabilities' => CapabilitiesEvent._(m, json),
        'position' => PositionEvent._(m, json),
        'checker' => CheckerEvent._(m, json),
        _ => OtherEvent(type, json),
      };
      // A field of an unexpected type (a later schema): keep the event rather than drop it.
    } on TypeError {
      return OtherEvent(type, json);
    }
  }
}

/// Sent first to every listener: what this model checks.
final class CapabilitiesEvent extends TilawaEvent {
  CapabilitiesEvent._(Map<String, Object?> m, super.json)
      : modelVersion = m['modelVersion'] as String,
        modelRelease = m['modelRelease'] as String?,
        referenceVersion = m['referenceVersion'] as String,
        supported = _strings(m['supported']),
        unsupported = _strings(m['unsupported']),
        sdkVersion = m['sdkVersion'] as String?,
        modelSha256 = m['modelSha256'] as String?,
        tier = m['tier'] as String?,
        backend = m['backend'] as String?;

  @override
  String get type => 'capabilities';

  /// The model's id, e.g. `tilawa-v6-lite-int8`.
  final String modelVersion;

  /// The model's registry version, e.g. `1`.
  final String? modelRelease;
  final String referenceVersion;

  /// Error classes this model checks (`wrong_word`, `omitted_word`, `added_word`, `skipped_passage`, ...).
  final List<String> supported;
  final List<String> unsupported;
  final String? sdkVersion;
  final String? modelSha256;
  final String? tier;
  final String? backend;
}

/// Where the reader is.
final class PositionEvent extends TilawaEvent {
  PositionEvent._(Map<String, Object?> m, super.json)
      : timeMs = (m['timeMs'] as num).toDouble(),
        referenceVersion = m['referenceVersion'] as String,
        state = m['state'] as String,
        expected = m['expected'] == null ? null : _word(m['expected']),
        observed = _candidates(m['observed']),
        hold = m['hold'] as String?,
        relocated = m['relocated'] == null ? null : _relocation(m['relocated']),
        spanHold = m['spanHold'] as bool? ?? false,
        away = m['away'] == null ? null : _word(m['away']),
        withdrawn = [for (final w in m['withdrawn'] as List? ?? const []) _word(w)],
        hypotheses = _candidates(m['hypotheses']);

  @override
  String get type => 'position';

  /// Session clock: ms of audio received when this happened.
  final double timeMs;
  final String referenceVersion;

  /// `acquiring`, `locked`, `ambiguous` or `lost` (an open set: later engines may add states).
  final String state;

  /// Memorization: the passage word the reader should be on. Null in free recitation.
  final WordRef? expected;

  /// Candidate places, best first. Can be empty.
  final List<PositionCandidate> observed;
  final String? hold;
  final ({WordRef from, WordRef to})? relocated;
  final bool spanHold;

  /// Memorization: the reader left their place, and this is the word heard there. [observed] stays at the place left.
  final WordRef? away;

  /// Words shown earlier that should go dark again.
  final List<WordRef> withdrawn;
  final List<PositionCandidate> hypotheses;
}

/// A possible mistake, keyed by [id] across its states. Show it once `confirmed` (or `suspected` with [due]), and
/// take it down if the same [id] later ends `resolved` or `uncertain`.
final class CheckerEvent extends TilawaEvent {
  CheckerEvent._(Map<String, Object?> m, super.json)
      : id = m['id'] as String,
        timeMs = (m['timeMs'] as num).toDouble(),
        state = m['state'] as String,
        errorClass = m['errorClass'] as String,
        location = _word(m['location']),
        expected = m['expected'] as String?,
        observed = m['observed'] as String?,
        confidence = (m['confidence'] as num).toDouble(),
        occurrence = m['occurrence'] as int?,
        due = m['due'] as bool? ?? false;

  @override
  String get type => 'checker';

  final String id;
  final double timeMs;

  /// `suspected`, `confirmed`, `resolved` or `uncertain` (an open set).
  final String state;

  /// `wrong_word`, `omitted_word`, `added_word`, `skipped_passage`, ... (an open set).
  final String errorClass;

  /// The word the mistake is at. For `skipped_passage`, the first skipped word.
  final WordRef location;

  /// Phonemes expected there.
  final String? expected;

  /// Phonemes heard.
  final String? observed;
  final double confidence;
  final int? occurrence;

  /// A suspected omission the reader has read past: show it as a word still owed.
  final bool due;
}

/// An event type this version doesn't know (a later engine's). Read its fields from [json].
final class OtherEvent extends TilawaEvent {
  const OtherEvent(this.type, super.json);

  @override
  final String type;
}

/// A candidate place.
final class PositionCandidate {
  PositionCandidate._(Map<String, Object?> m)
      : word = _word(m['word']),
        span = (start: _word((m['span'] as Map)['start']), end: _word((m['span'] as Map)['end'])),
        confidence = (m['confidence'] as num).toDouble(),
        cost = (m['cost'] as num).toDouble(),
        per = (m['per'] as num).toDouble(),
        prefix = m['prefix'] as String?;

  /// The most recently recited word.
  final WordRef word;
  final WordSpan span;
  final double confidence;
  final double cost;
  final double per;
  final String? prefix;
}

WordRef _word(Object? o) {
  final m = o as Map<String, Object?>;
  return (surah: m['surah'] as int, ayah: m['ayah'] as int, word: m['word'] as int);
}

({WordRef from, WordRef to}) _relocation(Object? o) {
  final m = o as Map<String, Object?>;
  return (from: _word(m['from']), to: _word(m['to']));
}

List<String> _strings(Object? o) => [for (final s in o as List) s as String];

List<PositionCandidate> _candidates(Object? o) =>
    [for (final c in o as List? ?? const []) PositionCandidate._(c as Map<String, Object?>)];
