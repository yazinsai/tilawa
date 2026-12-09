// The web host (lib/src/web.dart) over a fake `@tilawa/core/web`: `flutter test --platform chrome`.
@TestOn('browser')
library;

import 'dart:async';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tilawa_sdk/src/web.dart';

JSObject object(Map<String, JSAny?> members) {
  final o = JSObject();
  members.forEach((k, v) => o[k] = v);
  return o;
}

JSPromise<JSArray<JSObject>> noEvents() => Future.value(<JSObject>[].toJS).toJS;

/// `@tilawa/core/web` as far as the host uses it. [log] records what reaches the engine; [open] counts microphones and
/// recorders made and not yet stopped or disposed; [listens] counts microphones asked for.
class FakeCore {
  final log = <String>[];
  var open = 0;
  var listens = 0;

  /// Makes the next `createTilawa` reject.
  var failCreate = false;

  /// The browser's permission prompt: `listen` resolves once it completes.
  var prompt = Completer<void>()..complete();

  /// The microphone's teardown and last push: its `stop` resolves once it completes.
  var lastPush = Completer<void>()..complete();

  /// The current session's onEnded listeners, and the current microphone's onError.
  final _ended = <JSFunction>[];
  JSFunction? onError;

  late final JSObject js = object({
    'createTilawa': ((JSObject _) {
      log.add('createTilawa');
      if (failCreate) return Future<JSObject>.error(object({'name': 'TilawaLoadError'.toJS})).toJS;
      return Future.value(_tilawa()).toJS;
    }).toJS,
    'createRecorder': ((JSObject _, JSObject _) {
      open++;
      var disposed = false;
      return object({
        'report': ((JSObject _) => Future<JSObject>.error(object({'name': 'Unexpected'.toJS})).toJS).toJS,
        'dispose': (() {
          if (!disposed) open--;
          disposed = true;
        }).toJS,
      });
    }).toJS,
  });

  /// What the engine does when a session ends (end, an inference failure or dispose): calls its onEnded listeners once.
  void endSession() {
    final fs = [..._ended];
    _ended.clear();
    for (final f in fs) {
      f.callAsFunction();
    }
  }

  JSObject _tilawa() {
    var sessions = 0;
    return object({
      'model': object({'id': 'fake'.toJS}),
      'capabilities': object({'type': 'capabilities'.toJS}),
      'startFreeRecitation': (() => _session('session-${++sessions}')).toJS,
      'listen': ((JSObject session, JSObject options) => _listen(session, options).toJS).toJS,
      'dispose': (() {
        log.add('tilawa.dispose');
        return Future<JSAny?>.value().toJS;
      }).toJS,
    });
  }

  JSObject _session(String id) {
    var disposed = false;
    late final JSObject session;
    session = object({
      'id': id.toJS,
      'mode': 'free'.toJS,
      'disposed': false.toJS,
      'subscribe': ((JSFunction _) => (() {}).toJS).toJS,
      'onEnded': ((JSFunction f) {
        _ended.add(f);
        return (() {}).toJS;
      }).toJS,
      'end': (() {
        log.add('end');
        endSession();
        return noEvents();
      }).toJS,
      'dispose': (() {
        if (disposed) return;
        disposed = true;
        session['disposed'] = true.toJS;
        log.add('session.dispose');
        endSession();
      }).toJS,
    });
    return session;
  }

  /// As `@tilawa/core/web`'s microphone: `stop` stops the tracks at once, waits for the last push, then ends the session
  /// (draining it) unless it was disposed. Every `stop` returns the same promise.
  Future<JSObject> _listen(JSObject session, JSObject options) async {
    listens++;
    await prompt.future;
    open++;
    onError = options['onError'] as JSFunction?;
    Future<JSArray<JSObject>>? stopping;
    return object({
      'stop': (() => (stopping ??= () async {
            open--;
            await lastPush.future;
            if ((session['disposed']! as JSBoolean).toDart) return <JSObject>[].toJS;
            return (session.callMethod<JSPromise<JSArray<JSObject>>>('end'.toJS)).toDart;
          }())
              .toJS)
          .toJS,
    });
  }
}

void main() {
  late FakeCore core;
  late TilawaWeb host;
  late List<Map<Object?, Object?>> sent;

  Future<Object?> call(String method, [Map<String, Object?> args = const {}]) => host.handle(MethodCall(method, args));

  Future<String> start() async {
    await call('create', {'id': 1, 'options': {'tier': 'auto', 'telemetry': false}});
    return ((await call('start', {'tilawa': 1}))! as Map)['id'] as String;
  }

  Matcher throwsNamed(String name) => throwsA(isA<PlatformException>().having((e) => e.code, 'code', name));

  setUp(() {
    core = FakeCore();
    host = TilawaWeb.withCore(core.js);
    sent = [];
    host.events.listen((e) => sent.add(e! as Map));
  });

  for (final teardown in ['disposeSession', 'dispose']) {
    Future<Object?> tearDown(String session) => call(teardown, {'tilawa': 1, 'session': session});

    test('$teardown during the permission prompt: the microphone stops at once and listen fails', () async {
      final id = await start();
      core.prompt = Completer();
      final listening = call('listen', {'tilawa': 1, 'session': id});
      await tearDown(id);
      core.prompt.complete();
      await expectLater(listening, throwsNamed('SessionEndedError'));
      expect(core.open, 0);
    });

    test('$teardown while a recorder starts: it is disposed and record fails', () async {
      final id = await start();
      final recording = expectLater(call('record', {'session': id, 'source': 'dev.tilawa.test'}), throwsNamed('SessionEndedError'));
      await tearDown(id);
      await recording;
      expect(core.open, 0);
    });

    test('$teardown stops the microphone and disposes recorders without draining the session', () async {
      final id = await start();
      await call('listen', {'tilawa': 1, 'session': id});
      final recorder = await call('record', {'session': id, 'source': 'dev.tilawa.test'});
      await tearDown(id);
      expect(core.open, 0);
      expect(core.log, isNot(contains('end')));
      if (teardown == 'dispose') expect(core.log.last, 'tilawa.dispose');
      await expectLater(call('report', {'recorder': recorder, 'kind': 'other'}), throwsNamed('RecorderError'));
      // The session's events end.
      await pumpEventQueue();
      expect(sent.where((e) => e['session'] == id && e['ended'] == true), hasLength(1));
    });
  }

  test("a microphone push that fails while stop runs reaches ended with its error", () async {
    final id = await start();
    await call('listen', {'tilawa': 1, 'session': id});
    core.lastPush = Completer();
    final stopping = call('stop', {'session': id});
    // The last push fails in inference, which ends the session, and then reaches the microphone's onError.
    core.endSession();
    await pumpEventQueue();
    core.onError!.callAsFunction(null, object({'name': 'OrtError'.toJS, 'message': 'run failed'.toJS}));
    core.lastPush.complete();
    await stopping;
    await pumpEventQueue();
    expect(sent.where((e) => e['ended'] == true).single['error'], {'name': 'OrtError', 'message': 'run failed', 'detail': null});
  });

  test('a second listen fails at once while the first waits for the prompt, and only one microphone starts', () async {
    final id = await start();
    core.prompt = Completer();
    final first = call('listen', {'tilawa': 1, 'session': id});
    await expectLater(
      call('listen', {'tilawa': 1, 'session': id}),
      throwsA(isA<PlatformException>().having((e) => e.code, 'code', 'MicrophoneError').having((e) => e.details, 'details', 'busy')),
    );
    core.prompt.complete();
    await first;
    expect((core.listens, core.open), (1, 1));
  });

  test('listen on an ended session fails without asking for the microphone', () async {
    final id = await start();
    await call('end', {'session': id});
    await expectLater(call('listen', {'tilawa': 1, 'session': id}), throwsNamed('SessionEndedError'));
    expect(core.listens, 0);
  });

  test('create with an id in use disposes the old Tilawa, and stops its microphone, before loading the new one', () async {
    final id = await start();
    await call('listen', {'tilawa': 1, 'session': id});
    await call('create', {'id': 1, 'options': {'tier': 'auto', 'telemetry': false}});
    expect(core.log.where((e) => e != 'session.dispose'), ['createTilawa', 'tilawa.dispose', 'createTilawa']);
    expect(core.open, 0);
  });

  test('a create that fails with an id in use leaves nothing running', () async {
    final id = await start();
    await call('listen', {'tilawa': 1, 'session': id});
    core.failCreate = true;
    await expectLater(call('create', {'id': 1, 'options': {'tier': 'auto', 'telemetry': false}}), throwsNamed('TilawaLoadError'));
    expect(core.open, 0);
    expect(core.log, contains('tilawa.dispose'));
    await expectLater(call('start', {'tilawa': 1}), throwsNamed('Error'));
  });
}
