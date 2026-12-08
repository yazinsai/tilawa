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
}
