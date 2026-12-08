import 'dart:async';
import 'dart:convert';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:typed_data';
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
  final _tilawas = <int, _Tilawa>{};
  final _sessions = <String, _Session>{};
  final _microphones = <String, _Microphone>{};
  final _lastPush = <String, Future<void>>{};
  final _failures = <String, PlatformException>{};
  final _recorders = <String, _Recorder>{};
  /// The Tilawa each session and recorder belongs to, by its id (a session's uuid, a recorder's number).
  final _owners = <String, int>{};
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
          await _drop(id)?.dispose().toDart; // a hot restart reuses ids
          final t = await (await _core).createTilawa(options).toDart;
          _tilawas[id] = t;
          return {'model': _json(t.model), 'capabilities': _json(t.capabilities)};
        case 'start':
          final t = _tilawas[a['tilawa']] ?? (throw _error('Error', 'This Tilawa is disposed'));
          // Arguments left out, not null: the engine defaults a missing policy only when it is undefined.
          final s = t.callMethodVarArgs<_Session>(
            (a['passage'] == null ? 'startFreeRecitation' : 'startMemorization').toJS,
            [?a['passage'].jsify(), ?a['policy'].jsify()],
          );
          _sessions[s.id] = s;
          _owners[s.id] = a['tilawa']! as int;
          s.subscribe(((JSObject e) => _events.add({'session': s.id, 'event': _json(e)})).toJS);
          s.onEnded((() => unawaited(_ended(s.id))).toJS);
          return {'id': s.id, 'mode': s.mode};
        case 'push':
          final s = _session(a);
          final pushed = s.pushAudio((a['samples']! as Float32List).toJS, a['sampleRate']! as int).toDart;
          _lastPush[s.id] = pushed.then((_) {}, onError: (Object e) => _fail(s.id, e));
          return null;
        case 'end':
          return _jsons(await _session(a).end().toDart);
        case 'mistakes':
          return _jsons(_session(a).mistakes());
        case 'listen':
          final s = _session(a);
          final t = _tilawas[a['tilawa']] ?? (throw _error('Error', 'This Tilawa is disposed'));
          // A failed push from the microphone rides along with `ended`, as a channel push's does.
          final options = {}.jsify()! as JSObject;
          options['onError'] = ((JSAny e) => _fail(s.id, e)).toJS;
          _microphones[s.id] = await t.listen(s, options).toDart;
          return null;
        case 'stop':
          final s = _session(a);
          final mic = _microphones.remove(s.id);
          return _jsons(await (mic == null ? s.end() : mic.stop()).toDart);
        case 'disposeSession':
          final id = a['session'] as String?;
          _owners.remove(id);
          await _stopMicrophone(id);
          _sessions.remove(id)?.dispose();
          return null;
        case 'dispose':
          await _drop(a['tilawa']! as int)?.dispose().toDart;
          return null;
        case 'record':
          final s = _session(a);
          final options = {'source': a['source'], 'consent': ?a['consent'], 'contributor': ?a['contributor']};
          final id = '${++_recorderSeq}';
          _recorders[id] = (await _core).createRecorder(s, options.jsify()! as JSObject);
          _owners[id] = _owners[s.id]!;
          return id;
        case 'report':
          final r = _recorders[a['recorder']] ?? (throw _error('RecorderError', 'The recorder is disposed'));
          final input = {...a}..remove('recorder');
          final files = (await _core).encodeReport(await r.report(input.jsify()! as JSObject).toDart);
          return {'json': files.json, 'wav': files.wav.toDart};
        case 'disposeRecorder':
          _owners.remove(a['recorder']);
          _recorders.remove(a['recorder'])?.dispose();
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

  _Session _session(Map<String, Object?> a) =>
      _sessions[a['session']] ?? (throw _error('SessionEndedError', 'The session is disposed'));

  /// Records a failed push, unless it only found the session ended.
  void _fail(String id, Object e) {
    final x = _platform(e);
    if (x.code != 'SessionEndedError') _failures[id] = x;
  }

  /// Stops the session's microphone, if it has one: its tracks, its context and its last push.
  Future<void> _stopMicrophone(String? id) async => _microphones.remove(id)?.stop().toDart.then((_) {}, onError: (_) {});

  /// Removes the Tilawa and stops and drops every microphone, session and recorder it owns. The caller disposes it.
  _Tilawa? _drop(int id) {
    for (final key in [for (final MapEntry(:key, :value) in _owners.entries) if (value == id) key]) {
      _owners.remove(key);
      unawaited(_stopMicrophone(key));
      _sessions.remove(key)?.dispose();
      _recorders.remove(key)?.dispose();
    }
    return _tilawas.remove(id);
  }

  /// After the session's last push has settled, so an inference failure that ended it rides along. Stops its
  /// microphone, which a browser would otherwise keep open. The session stays until it or its Tilawa is disposed.
  Future<void> _ended(String id) async {
    await _stopMicrophone(id); // waits for the microphone's last push
    await _lastPush.remove(id);
    final e = _failures.remove(id);
    _events.add({
      'session': id,
      'ended': true,
      if (e != null) 'error': {'name': e.code, 'message': e.message, 'detail': e.details},
    });
  }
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
