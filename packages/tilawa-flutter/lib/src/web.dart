import 'dart:async';
import 'dart:convert';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:ui_web' as ui_web;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_web_plugins/flutter_web_plugins.dart';
import 'package:web/web.dart' as web;

/// The web host: answers the plugin's channels (see lib/tilawa_sdk.dart) with `@tilawa/core/web`, which the plugin ships
/// as one ES module (`assets/tilawa-web.js`, built by `npm run sync-flutter` in packages/tilawa-core).
class TilawaWeb {
  TilawaWeb._(this._load);

  /// A host over [core], an object with `@tilawa/core/web`'s exports, instead of the plugin's module: for tests.
  @visibleForTesting
  TilawaWeb.withCore(JSObject core) : this._(() async => _Core(core));

  static void registerWith(Registrar registrar) {
    final host = TilawaWeb._(_loadModule);
    MethodChannel('dev.tilawa/methods', const StandardMethodCodec(), registrar).setMethodCallHandler(host.handle);
    PluginEventChannel<Object?>('dev.tilawa/events', const StandardMethodCodec(), registrar).setController(host._events);
  }

  final Future<_Core> Function() _load;
  late final Future<_Core> _core = _load();
  final _events = StreamController<Object?>.broadcast();

  /// What the host sends on `dev.tilawa/events`.
  @visibleForTesting
  Stream<Object?> get events => _events.stream;

  final _tilawas = <int, _HostedTilawa>{};
  final _sessions = <String, _HostedSession>{};

  /// Each recorder's session, by the recorder's id.
  final _recorders = <String, _HostedSession>{};
  var _recorderSeq = 0;

  static Future<_Core> _loadModule() async {
    final url = Uri.parse(web.document.baseURI).resolve(ui_web.assetManager.getAssetUrl('packages/tilawa_sdk/assets/tilawa-web.js'));
    return (await importModule(url.toString().toJS).toDart) as _Core;
  }

  /// Answers a call on `dev.tilawa/methods`.
  @visibleForTesting
  Future<Object?> handle(MethodCall call) async {
    final a = (call.arguments as Map).cast<String, Object?>();
    try {
      switch (call.method) {
        case 'create':
          final id = a['id']! as int;
          final o = (a['options']! as Map).cast<String, Object?>();
          final options = {...o, 'telemetry': o['telemetry'] == true ? {'platform': 'flutter-web'} : false}.jsify()! as JSObject;
          options['onProgress'] = ((JSObject p) => _events.add({'tilawa': id, 'progress': p.dartify()})).toJS;
          // A hot restart reuses ids: the old Tilawa goes first, so its microphone stops and two models never load.
          if (_tilawas.remove(id) case final previous?) await _dispose(previous);
          final t = _HostedTilawa(await (await _core).createTilawa(options).toDart);
          final previous = _tilawas[id];
          _tilawas[id] = t;
          if (previous != null) await _dispose(previous); // another create with this id finished meanwhile
          return {'model': _json(t.tilawa.model), 'capabilities': _json(t.tilawa.capabilities)};
        case 'start':
          final t = _tilawas[a['tilawa']] ?? (throw _error('Error', 'This Tilawa is disposed'));
          // Arguments left out, not null: the engine defaults a missing policy only when it is undefined.
          final s = t.tilawa.callMethodVarArgs<_Session>(
            (a['passage'] == null ? 'startFreeRecitation' : 'startMemorization').toJS,
            [?a['passage'].jsify(), ?a['policy'].jsify()],
          );
          final h = _HostedSession(t, s);
          t.sessions[s.id] = _sessions[s.id] = h;
          s.subscribe(((JSObject e) => _events.add({'session': s.id, 'event': _json(e)})).toJS);
          s.onEnded((() => unawaited(_ended(h))).toJS);
          return {'id': s.id, 'mode': s.mode};
        case 'push':
          final h = _session(a);
          final pushed = h.session.pushAudio((a['samples']! as Float32List).toJS, a['sampleRate']! as int).toDart;
          h.lastPush = pushed.then((_) {}, onError: (Object e) => _fail(h, e));
          return null;
        case 'end':
          return _jsons(await _session(a).session.end().toDart);
        case 'mistakes':
          return _jsons(_session(a).session.mistakes());
        case 'listen':
          final h = _session(a);
          if (h.ended) throw _error('SessionEndedError', 'listen() on a session that has ended');
          if (h.listening) throw PlatformException(code: 'MicrophoneError', message: 'This session is already listening', details: 'busy');
          h.listening = true;
          // A failed push from the microphone rides along with `ended`, as a channel push's does.
          final options = {}.jsify()! as JSObject;
          options['onError'] = ((JSAny e) => _fail(h, e)).toJS;
          final _Microphone mic;
          try {
            mic = await h.owner.tilawa.listen(h.session, options).toDart;
          } catch (_) {
            h.listening = false;
            rethrow;
          }
          // It ended or went while the browser asked for the microphone: nothing else would stop this one.
          if (h.ended || h.disposed) {
            await _stop(mic);
            throw _error('SessionEndedError', 'listen() on a session that has ended');
          }
          h.microphone = mic;
          return null;
        case 'stop':
          final h = _session(a);
          // The microphone stays with its session: `ended` waits for this same stop, which waits for its last push.
          return _jsons(await (h.microphone?.stop() ?? h.session.end()).toDart);
        case 'disposeSession':
          if (_sessions[a['session']] case final h?) await _forget(h);
          return null;
        case 'dispose':
          if (_tilawas.remove(a['tilawa']) case final t?) await _dispose(t);
          return null;
        case 'record':
          final core = await _core;
          final h = _session(a); // after the wait: the session may have gone meanwhile
          final options = {'source': a['source'], 'consent': ?a['consent'], 'contributor': ?a['contributor']};
          final id = '${++_recorderSeq}';
          h.recorders[id] = core.createRecorder(h.session, options.jsify()! as JSObject);
          _recorders[id] = h;
          return id;
        case 'report':
          final id = a['recorder'];
          final r = _recorders[id]?.recorders[id] ?? (throw _error('RecorderError', 'The recorder is disposed'));
          final input = {...a}..remove('recorder');
          final files = (await _core).encodeReport(await r.report(input.jsify()! as JSObject).toDart);
          return {'json': files.json, 'wav': files.wav.toDart};
        case 'disposeRecorder':
          final id = a['recorder'];
          _recorders.remove(id)?.recorders.remove(id)?.dispose();
          return null;
        case 'sendReport':
          // Consent first, as the native SDKs check it: decodeReport would reject a report without it as invalid.
          final consent = (jsonDecode(a['json']! as String) as Map)['consent'];
          if (consent is! Map || consent['send'] != true) throw _error('ConsentError', 'Reporting needs consent with send: true');
          final core = await _core;
          final report = await core.decodeReport(a['json']! as String, (a['wav']! as Uint8List).toJS).toDart;
          // Only a missing endpoint means the Tilawa team's.
          final options = a['endpoint'] == null ? <String, Object?>{} : {'endpoint': a['endpoint'], 'headers': a['headers']};
          return (await core.sendReport(report, options.jsify()! as JSObject).toDart).dartify();
      }
      throw MissingPluginException();
    } catch (e) {
      throw _platform(e);
    }
  }

  _HostedSession _session(Map<String, Object?> a) =>
      _sessions[a['session']] ?? (throw _error('SessionEndedError', 'The session is disposed'));

  /// Records a failed push, unless it only found the session ended.
  void _fail(_HostedSession h, Object e) {
    final x = _platform(e);
    if (x.code != 'SessionEndedError') h.failure = x;
  }

  /// Forgets the session and disposes it and its recorders at once, so no call that resumes later finds them. Then
  /// stops its microphone: after the session's disposal, so the stop drains nothing.
  Future<void> _forget(_HostedSession h) {
    h.disposed = true;
    _sessions.remove(h.session.id);
    h.owner.sessions.remove(h.session.id);
    for (final MapEntry(:key, :value) in h.recorders.entries) {
      _recorders.remove(key);
      value.dispose();
    }
    h.session.dispose();
    return _stop(h.microphone);
  }

  /// Forgets every session the Tilawa owns before anything waits, then stops their microphones and releases its model.
  Future<void> _dispose(_HostedTilawa t) async {
    await Future.wait([for (final h in [...t.sessions.values]) _forget(h)]);
    await t.tilawa.dispose().toDart;
  }

  /// After the session's last push has settled, so an inference failure that ended it rides along. Stops its
  /// microphone, which a browser would otherwise keep open. The session stays until it or its Tilawa is disposed.
  Future<void> _ended(_HostedSession h) async {
    h.ended = true;
    await _stop(h.microphone); // waits for the microphone's last push
    await h.lastPush;
    _events.add({
      'session': h.session.id,
      'ended': true,
      if (h.failure case final e?) 'error': {'name': e.code, 'message': e.message, 'detail': e.details},
    });
  }
}

/// Stops a microphone (its tracks, its context and its last push), ignoring a failure the session's events report.
Future<void> _stop(_Microphone? mic) async => mic?.stop().toDart.then((_) {}, onError: (_) {});

/// A Tilawa and the sessions it owns.
class _HostedTilawa {
  _HostedTilawa(this.tilawa);

  final _Tilawa tilawa;
  final sessions = <String, _HostedSession>{};
}

/// A session and what it owns. [ended] and [disposed] are set the moment they happen; a call that waits re-checks them.
class _HostedSession {
  _HostedSession(this.owner, this.session);

  final _HostedTilawa owner;
  final _Session session;
  _Microphone? microphone;

  /// Set from the moment `listen` is called, so a second `listen` fails instead of starting another microphone.
  var listening = false;
  final recorders = <String, _Recorder>{};
  Future<void>? lastPush;
  PlatformException? failure;
  var ended = false;
  var disposed = false;
}

PlatformException _error(String name, String message) => PlatformException(code: name, message: message);

/// A JS error (`name`, `message`, and `stage` or `reason`) as the channel's error.
PlatformException _platform(Object e) {
  if (e is PlatformException) return e;
  // dart2js turns a JS RangeError thrown synchronously (startMemorization's bad passage) into an ArgumentError.
  if (e is ArgumentError) return _error('RangeError', '${e.message}');
  if (e is Error || e is Exception) return _error('Error', '$e');
  final o = e as JSObject;
  String? text(String key) => o.has(key) && o[key].isA<JSString>() ? (o[key]! as JSString).toDart : null;
  // ReportSendError's `status` is numeric (null for a network error); the native SDKs send it as a string.
  final status = o.has('status') && o['status'].isA<JSNumber>() ? '${(o['status']! as JSNumber).toDartInt}' : null;
  return PlatformException(code: text('name') ?? 'Error', message: text('message') ?? '$e', details: text('stage') ?? text('reason') ?? status);
}

@JS('JSON.stringify')
external String _json(JSAny? value);

List<String> _jsons(JSArray<JSObject> events) => [for (final e in events.toDart) _json(e)];

extension type _Core(JSObject _) implements JSObject {
  external JSPromise<_Tilawa> createTilawa(JSObject options);
  external _Recorder createRecorder(_Session session, JSObject options);
  external _Files encodeReport(JSObject report);
  external JSPromise<JSObject> decodeReport(String json, JSUint8Array wav);
  external JSPromise<JSObject> sendReport(JSObject report, JSObject options);
}

extension type _Recorder(JSObject _) implements JSObject {
  external JSPromise<JSObject> report(JSObject input);
  external void dispose();
}

extension type _Files(JSObject _) implements JSObject {
  external String get json;
  external JSUint8Array get wav;
}

extension type _Tilawa(JSObject _) implements JSObject {
  external JSObject get model;
  external JSObject get capabilities;
  external JSPromise<_Microphone> listen(_Session session, JSObject options);
  external JSPromise<JSAny?> dispose();
}

extension type _Session(JSObject _) implements JSObject {
  external String get id;
  external String get mode;
  external JSFunction subscribe(JSFunction listener);
  external JSFunction onEnded(JSFunction listener);
  external JSPromise<JSArray<JSObject>> pushAudio(JSFloat32Array samples, int sampleRate);
  external JSPromise<JSArray<JSObject>> end();
  external JSArray<JSObject> mistakes();
  external void dispose();
}

extension type _Microphone(JSObject _) implements JSObject {
  external JSPromise<JSArray<JSObject>> stop();
}
