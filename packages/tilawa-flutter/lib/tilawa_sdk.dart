/// Live, word-by-word Quran recitation tracking and memorization-mistake detection, on the device. The same engine,
/// sessions and events as `@tilawa/core`, through the Swift SDK on iOS and macOS, the Kotlin SDK on Android and
/// `@tilawa/core/web` in the browser.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/services.dart';

import 'src/events.dart';

export 'src/events.dart';

// One protocol, three hosts (darwin/, android/, lib/src/web.dart): calls on `methods`; on `events`, maps of
// `{session, event}` (the engine's JSON), `{session, ended, error?}` and `{tilawa, progress}`.
const _methods = MethodChannel('dev.tilawa/methods');
const _events = EventChannel('dev.tilawa/events');

/// `createTilawa`'s options.
class TilawaOptions {
  const TilawaOptions({
    this.tier = TilawaTier.auto,
    this.assetBase,
    this.threads,
    this.telemetry = true,
    this.onProgress,
  });

  /// Tilawa v6 ships the `lite` tier across iOS, macOS, Android and web.
  final TilawaTier tier;

  /// Mirror for the models and the reference. Default `https://tilawa.dev/v6/`.
  final String? assetBase;

  /// ONNX Runtime intra-op threads. Default 1.
  final int? threads;

  /// Anonymous usage counts (docs/telemetry.md): sessions started and ended, and errors. Never audio, text or
  /// positions. `false` turns them off.
  final bool telemetry;

  /// Download progress of the model and the reference.
  final void Function(LoadProgress progress)? onProgress;

  Map<String, Object?> _toMap() => {
        'tier': tier.name,
        'assetBase': ?assetBase,
        'threads': ?threads,
        'telemetry': telemetry,
      };
}

enum TilawaTier { auto, lite }

class LoadProgress {
  const LoadProgress(this.stage, this.loaded, this.total);

  /// `model` or `reference` (and `warmup` on the web).
  final String stage;
  final int loaded;
  final int total;

  double get fraction => total > 0 ? loaded / total : 0;
}

/// `tilawa.model`. `version`, `sha256` and `tier` are null for a model outside the registry.
class ModelInfo {
  ModelInfo._(Map<String, Object?> m)
      : id = m['id'] as String,
        version = m['version'] as String?,
        sha256 = m['sha256'] as String?,
        tier = m['tier'] as String?,
        backend = m['backend'] as String;

  final String id;
  final String? version;
  final String? sha256;
  final String? tier;
  final String backend;
}

/// A declared passage: ayahs [fromAyah] through [toAyah] of [surah].
class Passage {
  const Passage({required this.surah, required this.fromAyah, required this.toAyah});

  final int surah;
  final int fromAyah;
  final int toAyah;
}

/// docs/api.md#sessionpolicy. Null fields take the engine's defaults.
class SessionPolicy {
  const SessionPolicy({this.confirm, this.minConfidence, this.countSelfCorrections, this.pronunciation, this.refinements});

  final Confirm? confirm;

  /// Below this mean confidence a mistake ends `uncertain`. Default 0.6.
  final double? minConfidence;

  /// Whether `resolved` mistakes count in `mistakes()`. Default false.
  final bool? countSelfCorrections;

  /// Opt-in Pronunciation Mode (Tilawa v6). Null is off.
  final Pronunciation? pronunciation;

  /// Tracker and checker rules, all on unless set `false`. `{'passageHold': false}` follows a reader who leaves the
  /// declared passage's order, instead of waiting at their place.
  final Map<String, bool>? refinements;

  Map<String, Object?> _toMap() => {
        if (confirm case final c?) 'confirm': {'after': c._after, 'ms': ?c._ms},
        'minConfidence': ?minConfidence,
        'countSelfCorrections': ?countSelfCorrections,
        if (pronunciation case final p?) 'pronunciation': p._classes == null ? true : {'classes': p._classes},
        'refinements': ?refinements,
      };
}

/// Pronunciation Mode: check aligned words for makharij, harakat, shadda, madd and tajweed too.
final class Pronunciation {
  /// Only these classes (`short_vowel`, `madd_natural`, ...).
  const Pronunciation.only(List<String> classes) : _classes = classes;

  const Pronunciation._() : _classes = null;

  /// Every pronunciation class.
  static const all = Pronunciation._();

  final List<String>? _classes;
}

/// When a suspected mistake is confirmed.
final class Confirm {
  /// A fixed delay after the mistake (the engine's default is 2500 ms).
  const Confirm.delay(int ms) : this._('delay', ms);

  const Confirm._(this._after, [this._ms]);

  /// Once the next word has begun.
  static const nextWord = Confirm._('next-word');

  final String _after;
  final int? _ms;
}

/// An error from the engine or a host, named as in docs/api.md#errors: `TilawaLoadError`, `SessionEndedError`,
/// `MicrophoneError`, `ModelIntegrityError`, `RangeError` (a bad passage), `DownloadError`, `OrtError`. Names this
/// version doesn't know pass through.
class TilawaException implements Exception {
  const TilawaException(this.name, this.message, [this.detail]);

  final String name;
  final String message;

  /// `TilawaLoadError`: the stage (`model` or `reference`). `MicrophoneError`: the reason (`denied`, `unavailable` or
  /// `busy`).
  final String? detail;

  @override
  String toString() => '$name: $message';
}

/// The engine, loaded. Make one per app session, early, and show loading until [create] completes: it downloads the
/// model once, then builds the engine's tables, which takes seconds on a phone.
class Tilawa {
  Tilawa._(this._id, this.model, this.capabilities);

  final int _id;

  /// The model in use.
  final ModelInfo model;

  /// The `capabilities` event every session sends first.
  final CapabilitiesEvent capabilities;

  static int _created = 0;

  /// Loads the model and the Quran reference (downloading them the first time) and builds the engine. Throws
  /// [TilawaException] named `TilawaLoadError` (with the stage as [TilawaException.detail]) when a file can't load.
  static Future<Tilawa> create([TilawaOptions options = const TilawaOptions()]) async {
    final id = ++_created;
    if (options.onProgress case final onProgress?) _Hub.progress[id] = onProgress;
    try {
      final r = (await _call('create', {'id': id, 'options': options._toMap()}))! as Map;
      return Tilawa._(
        id,
        ModelInfo._(jsonDecode(r['model'] as String) as Map<String, Object?>),
        TilawaEvent.parse(r['capabilities'] as String) as CapabilitiesEvent,
      );
    } finally {
      _Hub.progress.remove(id);
    }
  }

  /// A session for recitation from anywhere in the Quran: the tracker finds the place.
  Future<TilawaSession> startFreeRecitation({SessionPolicy? policy}) => _start(null, policy);

  /// A session for a declared passage. Throws [TilawaException] named `RangeError` for an empty or reversed passage.
  Future<TilawaSession> startMemorization(Passage passage, {SessionPolicy? policy}) => _start(passage, policy);

  Future<TilawaSession> _start(Passage? passage, SessionPolicy? policy) async {
    final r = (await _call('start', {
      'tilawa': _id,
      if (passage != null) 'passage': {'surah': passage.surah, 'fromAyah': passage.fromAyah, 'toAyah': passage.toAyah},
      if (policy != null) 'policy': policy._toMap(),
    }))! as Map;
    return TilawaSession._(this, r['id'] as String, r['mode'] as String, passage);
  }

  /// Ends every session and releases the model. Idempotent.
  Future<void> dispose() => _call('dispose', {'tilawa': _id});

  /// The Tilawa team's report collection (docs/reporting.md#sending-reports-to-tilawa).
  static const reportsEndpoint = 'https://tilawa.dev/help/api/v2/reports';

  /// POSTs the report's two files as `multipart/form-data` to [endpoint], or to [reportsEndpoint] when you leave it out,
  /// as `@tilawa/core/report`'s `sendReport` does. Retries the same bytes on network errors, 429 and 5xx; servers
  /// deduplicate on `reportId`. Throws [TilawaException] named `ConsentError` unless the report's consent has `send:
  /// true`, and `ReportSendError` (detail: the HTTP status) for any other 4xx or when the retries run out. [headers] go
  /// only to an [endpoint] you name.
  static Future<ReportReceipt> sendReport(TilawaReport report, {String? endpoint, Map<String, String> headers = const {}}) async {
    if (endpoint != null && endpoint.isEmpty) throw ArgumentError.value(endpoint, 'endpoint', 'must be a URL');
    if (endpoint == null && headers.isNotEmpty) throw ArgumentError('headers go only to an endpoint you name');
    final r = (await _call('sendReport', {'json': report.json, 'wav': report.wav, 'endpoint': ?endpoint, 'headers': headers}))! as Map;
    return ReportReceipt._(r.cast<String, Object?>());
  }
}

/// One take: push audio (or [listen]) and listen to [events].
class TilawaSession {
  TilawaSession._(this._tilawa, this.id, this.mode, this.passage) {
    _Hub.sessions[id] = this;
  }

  final Tilawa _tilawa;

  /// uuid v4.
  final String id;

  /// `free` or `memorization`.
  final String mode;
  final Passage? passage;

  final _live = StreamController<TilawaEvent>.broadcast(sync: true);
  bool _ended = false;
  TilawaException? _failure;

  /// True once the session has ended (after [end], an inference failure or [dispose]).
  bool get isEnded => _ended;

  /// The `capabilities` event, then every event from the moment you listen, as `@tilawa/core`'s `subscribe`: listen
  /// before pushing audio. Done when the session ends or is disposed; if an inference failure ended it, the stream
  /// emits that error first. Each listen gets its own stream.
  Stream<TilawaEvent> get events {
    late final StreamController<TilawaEvent> out;
    StreamSubscription<TilawaEvent>? live;
    out = StreamController(
      onListen: () {
        out.add(_tilawa.capabilities);
        if (_ended) {
          if (_failure case final e?) out.addError(e);
          out.close();
        } else {
          live = _live.stream.listen(out.add, onError: out.addError, onDone: out.close);
        }
      },
      onCancel: () => live?.cancel(),
    );
    return out.stream;
  }

  /// Queues mono float samples. Push 16 kHz: the engine resamples any other rate itself, in JavaScript, at several
  /// times the cost of the rest of the session. Pushes run in call order and their events arrive on [events].
  Future<void> pushAudio(Float32List samples, {int sampleRate = 16000}) =>
      _call('push', {'session': id, 'samples': samples, 'sampleRate': sampleRate});

  /// Drains the audio still in the model, decides every open mistake and ends the session. Returns the events the
  /// drain produced. Idempotent.
  Future<List<TilawaEvent>> end() async => _parse(await _call('end', {'session': id}));

  /// The confirmed mistakes (plus `resolved` ones with `countSelfCorrections`).
  Future<List<CheckerEvent>> mistakes() async => _parse(await _call('mistakes', {'session': id})).cast<CheckerEvent>();

  /// Records the microphone into this session (16 kHz mono) until [Microphone.stop]. Asks for permission the first
  /// time. Throws [TilawaException] named `MicrophoneError` with detail `denied` or `unavailable`, or `busy` at once when
  /// this session is already listening (or still asking), and `SessionEndedError` at once when the session has ended.
  Future<Microphone> listen() async {
    await _call('listen', {'tilawa': _tilawa._id, 'session': id});
    return Microphone._(this);
  }

  /// Starts keeping this session's recent audio in memory, for reports (docs/reporting.md): the last 45 s, until
  /// [TilawaRecorder.dispose], this session's [dispose], or 10 minutes after the session ends. Call it right after
  /// starting the session. Nothing leaves the device unless you pass a report to [Tilawa.sendReport]. A report needs
  /// [consent] with `send: true`, here or in [TilawaRecorder.report]. [source] names your app (1 to 128 characters, such
  /// as its bundle id).
  Future<TilawaRecorder> startRecording({required String source, ReportConsent? consent, String? contributor}) async =>
      TilawaRecorder._((await _call('record', {'session': id, 'source': source, 'consent': ?consent?._toMap(), 'contributor': ?contributor}))! as String);

  /// Stops its microphone without draining, and drops the session's audio, listeners and recorders. Doesn't release
  /// the model.
  Future<void> dispose() => _call('disposeSession', {'session': id});

  void _deliver(TilawaEvent event) {
    // Every listener got capabilities when it started listening.
    if (event is! CapabilitiesEvent) _live.add(event);
  }

  void _finish(TilawaException? failure) {
    _ended = true;
    _failure = failure;
    _Hub.sessions.remove(id);
    if (failure != null) _live.addError(failure);
    _live.close();
  }
}

/// The microphone streaming into a session, from [TilawaSession.listen].
class Microphone {
  Microphone._(this._session);

  final TilawaSession _session;

  /// Stops the microphone, then ends the session and returns the events its drain produced.
  Future<List<TilawaEvent>> stop() async => _parse(await _call('stop', {'session': _session.id}));
}

/// What the reader agreed to, in your app's own consent screen (docs/reporting.md#consent). Reports need `send: true`.
class ReportConsent {
  const ReportConsent({required this.policy, required this.version, required this.send, this.training = false, this.publicDataset = false});

  /// Which policy text the reader saw, and its version.
  final String policy;
  final String version;

  /// The reader agreed to send this report. Required.
  final bool send;

  /// The reader agreed to model training and testing.
  final bool training;

  /// The reader agreed to publication in a public dataset.
  final bool publicDataset;

  Map<String, Object?> _toMap() => {'policy': policy, 'version': version, 'send': send, 'training': training, 'publicDataset': publicDataset};
}

/// What the reader is reporting (docs/reporting.md#the-artifact).
enum IncidentKind {
  warning('warning'),
  falseWarning('false_warning'),
  missedMistake('missed_mistake'),
  wrongPosition('wrong_position'),
  stumble('stumble'),
  unflaggedSample('unflagged_sample'),
  other('other');

  const IncidentKind(this.json);

  /// The name in `report.json`.
  final String json;
}

enum ClaimAnswer { yes, no, unsure, skipped }

/// What the reader said about the moment. [note] and [text] are at most 2000 characters.
class ReportClaim {
  const ReportClaim({this.answer, this.question, this.note, this.text});

  final ClaimAnswer? answer;
  final String? question;
  final String? note;

  /// What the reader says they actually recited.
  final String? text;

  Map<String, Object?> _toMap() => {'answer': answer?.name, 'question': ?question, 'note': ?note, 'text': ?text};
}

/// One report's files: [json] (`report.json`) and [wav] (`audio.wav`, PCM16 mono 16 kHz).
class TilawaReport {
  /// A report from its files, such as one you saved to send later.
  TilawaReport(this.json, this.wav) : reportId = (jsonDecode(json) as Map)['reportId'] as String;

  final String reportId;
  final String json;
  final Uint8List wav;
}

/// The server's answer to [Tilawa.sendReport]. Show [deleteToken] to the reader once: it deletes the report.
class ReportReceipt {
  ReportReceipt._(Map<String, Object?> m)
      : reportId = m['reportId'] as String,
        receivedAt = m['receivedAt'] as String?,
        deleteToken = m['deleteToken'] as String?,
        duplicate = m['duplicate'] as bool,
        status = (m['status']! as num).toInt();

  final String reportId;
  final String? receivedAt;
  final String? deleteToken;

  /// The server already had this report (HTTP 200 for a repeated upload).
  final bool duplicate;
  final int status;
}

/// Keeps a session's recent audio in memory and builds reports from it. From [TilawaSession.startRecording].
class TilawaRecorder {
  TilawaRecorder._(this._id);

  final String _id;

  /// Cuts a clip around the moment, 10 s before to 5 s after, and returns it with what the engine showed. The moment is
  /// [atMs] on the session clock, else the checker event [eventId]'s time, else now. Waits for the 5 s after it, or for
  /// the session to end. Throws [TilawaException] named `ConsentError` without consent, here or in `startRecording`.
  Future<TilawaReport> report(IncidentKind kind, {String? eventId, double? atMs, ReportClaim claim = const ReportClaim(), ReportConsent? consent}) async {
    final r = (await _call('report', {
      'recorder': _id,
      'kind': kind.json,
      'eventId': ?eventId,
      'atMs': ?atMs,
      'claim': claim._toMap(),
      'consent': ?consent?._toMap(),
    }))! as Map;
    return TilawaReport(r['json'] as String, r['wav'] as Uint8List);
  }

  /// Drops every retained sample. Pending reports fail.
  Future<void> dispose() => _call('disposeRecorder', {'recorder': _id});
}

/// Routes the one event channel to sessions and load progress.
abstract final class _Hub {
  static final sessions = <String, TilawaSession>{};
  static final progress = <int, void Function(LoadProgress)>{};

  static final _listening = _events.receiveBroadcastStream().listen((m) {
    final e = (m as Map).cast<String, Object?>();
    if (e['progress'] case final Map p) {
      progress[e['tilawa']]?.call(LoadProgress(p['stage'] as String, (p['loaded'] as num).toInt(), (p['total'] as num).toInt()));
    } else if (sessions[e['session']] case final s?) {
      if (e['event'] case final String json) {
        s._deliver(TilawaEvent.parse(json));
      } else if (e['ended'] == true) {
        s._finish(switch (e['error']) {
          final Map x => TilawaException(x['name'] as String, x['message'] as String, x['detail'] as String?),
          _ => null,
        });
      }
    }
  });

  /// Listens before the first call, so no event of it is missed.
  static void start() => _listening;
}

Future<Object?> _call(String method, Map<String, Object?> args) async {
  _Hub.start();
  try {
    return await _methods.invokeMethod<Object?>(method, args);
  } on PlatformException catch (e) {
    throw TilawaException(e.code, e.message ?? '', e.details as String?);
  }
}

List<TilawaEvent> _parse(Object? jsons) => [for (final j in jsons! as List) TilawaEvent.parse(j as String)];
