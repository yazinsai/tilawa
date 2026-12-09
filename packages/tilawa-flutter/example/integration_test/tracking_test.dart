import 'dart:math';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:tilawa_sdk/tilawa_sdk.dart';
import 'package:tilawa_example/main.dart';

/// Pushes `clip` in 100 ms pieces as fast as the session takes them, ends the session and returns its events.
Future<List<TilawaEvent>> recite(TilawaSession session, Float32List clip) async {
  final events = session.events.toList();
  for (var at = 0; at < clip.length; at += 1600) {
    await session.pushAudio(Float32List.sublistView(clip, at, min(at + 1600, clip.length)));
  }
  await session.end();
  return events;
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  // The real lite model, downloaded from tilawa.dev the first time.
  testWidgets('follows Yā-Sīn 36:1–5 to 36:5, and flags ayah 3 skipped in a memorization', (_) async {
    final watch = Stopwatch()..start();
    final tilawa = await Tilawa.create(const TilawaOptions(tier: TilawaTier.lite, telemetry: false));
    final created = watch.elapsedMilliseconds;
    expect(tilawa.model.id, 'tilawa-v2-lite-c16-l128-int8');
    final clip = await loadClip();

    final free = await tilawa.startFreeRecitation();
    final events = await recite(free, clip);
    final places = events.whereType<PositionEvent>().where((p) => p.state == 'locked').map((p) => p.observed.first.word).toList();
    // ignore: avoid_print
    print('TILAWA create ${created}ms, ${events.length} events, locked places ${places.first} … ${places.last}');
    expect(events.first, isA<CapabilitiesEvent>());
    expect(places, contains(predicate<WordRef>((w) => w.surah == 36 && w.ayah == 5)));
    expect(free.isEnded, isTrue);
    await free.dispose();

    final memorization = await tilawa.startMemorization(const Passage(surah: 36, fromAyah: 1, toAyah: 5));
    await recite(memorization, Float32List.fromList([...clip.sublist(0, 16 * 9800), ...clip.sublist(16 * 15900)]));
    final mistakes = await memorization.mistakes();
    // ignore: avoid_print
    print('TILAWA memorization mistakes ${mistakes.map((m) => '${m.errorClass}@${m.location}').toList()}');
    expect(mistakes.map((m) => (m.errorClass, m.location)), contains(('skipped_passage', (surah: 36, ayah: 3, word: 1))));
    await memorization.dispose();
    await tilawa.dispose();
  }, timeout: const Timeout(Duration(minutes: 10)));

  // A call still running when its session or Tilawa is disposed either fails, or finishes and is torn down at once.
  testWidgets('dispose tears down the sessions and recorders still starting', (_) async {
    Matcher named(String name) => throwsA(isA<TilawaException>().having((e) => e.name, 'name', name));
    // The call's result or error, caught at once: the teardown that races it decides which.
    Future<Object?> outcome(Future<Object?> call) => call.then((v) => v, onError: (Object e) => e);
    Future<String> gone<T>(Object? outcome, Future<void> Function(T made) isDead) async {
      if (outcome is TilawaException) return 'refused (${outcome.name})';
      await isDead(outcome as T);
      return 'made, then torn down';
    }

    final tilawa = await Tilawa.create(const TilawaOptions(tier: TilawaTier.lite, telemetry: false));
    // A recorder goes with its session.
    final kept = await tilawa.startFreeRecitation();
    final recorder = await kept.startRecording(source: 'dev.tilawa.example');
    await kept.dispose();
    await expectLater(recorder.report(IncidentKind.other), named('RecorderError'));
    await kept.events.drain<void>();

    final session = await tilawa.startFreeRecitation();
    final recording = outcome(session.startRecording(source: 'dev.tilawa.example'));
    await session.dispose();
    final recorderRace = await gone<TilawaRecorder>(await recording, (r) => expectLater(r.report(IncidentKind.other), named('RecorderError')));

    final last = await tilawa.startFreeRecitation();
    final starting = outcome(tilawa.startFreeRecitation());
    final lastRecording = outcome(last.startRecording(source: 'dev.tilawa.example'));
    await tilawa.dispose();
    final startRace = await gone<TilawaSession>(await starting, (s) => expectLater(s.mistakes(), named('SessionEndedError')));
    final ownerRace = await gone<TilawaRecorder>(await lastRecording, (r) => expectLater(r.report(IncidentKind.other), named('RecorderError')));
    await expectLater(last.mistakes(), named('SessionEndedError'));
    await last.events.drain<void>();
    // ignore: avoid_print
    print('TILAWA races: record/disposeSession $recorderRace, start/dispose $startRace, record/dispose $ownerRace');
  }, timeout: const Timeout(Duration(minutes: 10)));

  // The first listen records where the app holds the microphone (Android: `adb shell pm grant dev.tilawa.tilawa_example
  // android.permission.RECORD_AUDIO`), and fails with MicrophoneError where it doesn't.
  testWidgets('a session listens once, and never after it ends', (_) async {
    Matcher named(String name, [String? detail]) =>
        throwsA(isA<TilawaException>().having((e) => e.name, 'name', name).having((e) => e.detail, 'detail', detail ?? anything));
    final tilawa = await Tilawa.create(const TilawaOptions(tier: TilawaTier.lite, telemetry: false));
    final session = await tilawa.startFreeRecitation();
    final first = session.listen().then<Object>((m) => m, onError: (Object e) => e);
    await expectLater(session.listen(), named('MicrophoneError', 'busy'));
    final mic = await first;
    // ignore: avoid_print
    print('TILAWA first listen: ${mic is Microphone ? 'recording' : mic}');
    if (mic is Microphone) {
      await mic.stop();
    } else {
      expect(mic, isA<TilawaException>().having((e) => e.name, 'name', 'MicrophoneError'));
      await session.end();
    }
    await expectLater(session.listen(), named('SessionEndedError'));
    await session.dispose();
    await tilawa.dispose();
  }, timeout: const Timeout(Duration(minutes: 10)));
}
