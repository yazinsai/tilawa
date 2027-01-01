import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tilawa_sdk/tilawa_sdk.dart';

// Events as the lite model sends them (docs/adr/0002), the checker with a field this version doesn't type.
const capabilities =
    '{"type":"capabilities","v":1,"modelVersion":"tilawa-v6-lite-int8","referenceVersion":"ref-v6-45","supported":["wrong_word","omitted_word","added_word","skipped_passage"],"unsupported":[],"sdkVersion":"3.0.0","modelRelease":"1","tier":"lite","backend":"onnxruntime-android"}';
const position =
    '{"type":"position","v":1,"timeMs":1320,"referenceVersion":"ref-v6-45","expected":{"surah":36,"ayah":1,"word":1},"observed":[{"word":{"surah":36,"ayah":1,"word":1},"span":{"start":{"surah":36,"ayah":1,"word":1},"end":{"surah":36,"ayah":1,"word":2}},"confidence":1,"cost":0,"per":0}],"state":"locked"}';
const checker =
    '{"type":"checker","v":1,"id":"36:3:1#1","timeMs":17520,"state":"confirmed","errorClass":"skipped_passage","location":{"surah":36,"ayah":3,"word":1},"expected":"ءiنa","confidence":0.81,"occurrence":1,"heads":{"x":1}}';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final messenger = TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  final calls = <MethodCall>[];
  late MockStreamHandlerEventSink host; // the host's side of the event channel
  var sessions = 0;
  Future<Object?> Function(MethodCall call)? override;

  Future<Object?> answer(MethodCall c) async => switch (c.method) {
        'create' => {
            'model': jsonEncode({'id': 'tilawa-v6-lite-int8', 'version': '1', 'sha256': 'ab12', 'tier': 'lite', 'backend': 'onnxruntime-android'}),
            'capabilities': capabilities,
          },
        'start' => {'id': 'session-${++sessions}', 'mode': (c.arguments as Map)['passage'] == null ? 'free' : 'memorization'},
        'end' || 'mistakes' || 'stop' => [checker],
        _ => null,
      };

  setUpAll(() {
    messenger.setMockStreamHandler(
      const EventChannel('dev.tilawa/events'),
      MockStreamHandler.inline(onListen: (_, events) => host = events),
    );
    messenger.setMockMethodCallHandler(const MethodChannel('dev.tilawa/methods'), (c) async {
      calls.add(c);
      return (override ?? answer)(c);
    });
  });

  setUp(() {
    calls.clear();
    override = null;
  });

  Future<(Tilawa, TilawaSession)> start() async {
    final tilawa = await Tilawa.create();
    return (tilawa, await tilawa.startFreeRecitation());
  }

  test('create sends the options and decodes the model; progress reaches onProgress', () async {
    final progress = <LoadProgress>[];
    override = (c) async {
      host.success({'tilawa': (c.arguments as Map)['id'], 'progress': {'stage': 'model', 'loaded': 5, 'total': 20}});
      await pumpEventQueue(); // a host reports progress while it downloads, before it answers
      return answer(c);
    };
    final tilawa = await Tilawa.create(TilawaOptions(tier: TilawaTier.lite, telemetry: false, onProgress: progress.add));

    expect((calls.single.arguments as Map)['options'], {'tier': 'lite', 'telemetry': false});
    expect([tilawa.model.id, tilawa.model.version, tilawa.model.backend], ['tilawa-v6-lite-int8', '1', 'onnxruntime-android']);
    expect(tilawa.capabilities.supported, contains('skipped_passage'));
    expect(progress.map((p) => (p.stage, p.fraction)), [('model', 0.25)]);
  });

  test('a session sends capabilities, then its own events, typed, and is done when it ends', () async {
    final (_, session) = await start();
    final received = session.events.toList();
    host.success({'session': session.id, 'event': position});
    host.success({'session': 'another', 'event': checker});
    host.success({'session': session.id, 'event': checker});
    host.success({'session': session.id, 'ended': true, 'error': null});
    final events = await received;

    expect(events.map((e) => e.type), ['capabilities', 'position', 'checker']);
    final p = events[1] as PositionEvent;
    expect([p.state, p.timeMs, p.expected], ['locked', 1320, (surah: 36, ayah: 1, word: 1)]);
    expect(p.observed.single.span.end, (surah: 36, ayah: 1, word: 2));
    final c = events[2] as CheckerEvent;
    expect([c.state, c.errorClass, c.location, c.due], ['confirmed', 'skipped_passage', (surah: 36, ayah: 3, word: 1), false]);
    expect(jsonDecode(c.json)['heads'], {'x': 1}); // fields this version doesn't type stay in json
    expect(session.isEnded, isTrue);
    // A listener after the end gets capabilities, then done.
    expect((await session.events.toList()).map((e) => e.type), ['capabilities']);
  });

  test('an inference failure ends the stream with its error', () async {
    final (_, session) = await start();
    final received = session.events.toList();
    host.success({'session': session.id, 'ended': true, 'error': {'name': 'OrtError', 'message': 'run failed', 'detail': null}});
    await expectLater(received, throwsA(isA<TilawaException>().having((e) => e.name, 'name', 'OrtError')));
  });

  test('pushes go as float32 samples; memorization sends the passage and the policy', () async {
    final tilawa = await Tilawa.create();
    final session = await tilawa.startMemorization(const Passage(surah: 36, fromAyah: 1, toAyah: 5),
        policy: const SessionPolicy(
            confirm: Confirm.nextWord, minConfidence: 0.7, pronunciation: Pronunciation.only(['madd_natural']), refinements: {'passageHold': false}));
    await session.pushAudio(Float32List.fromList([0.5, -0.25]));
    final drained = await session.end();
    final mistakes = await session.mistakes();

    final started = calls[1].arguments as Map;
    expect(started['passage'], {'surah': 36, 'fromAyah': 1, 'toAyah': 5});
    expect(started['policy'], {
      'confirm': {'after': 'next-word'},
      'minConfidence': 0.7,
      'pronunciation': {'classes': ['madd_natural']},
      'refinements': {'passageHold': false},
    });
    expect(session.mode, 'memorization');
    final push = calls[2].arguments as Map;
    expect([push['session'], push['samples'], push['sampleRate']], [session.id, [0.5, -0.25], 16000]);
    expect(push['samples'], isA<Float32List>());
    expect(drained.single, isA<CheckerEvent>());
    expect(mistakes.single.id, '36:3:1#1');
  });

  test("a host's error is a TilawaException with its name and detail", () async {
    override = (c) async => throw PlatformException(code: 'TilawaLoadError', message: 'Could not load the model', details: 'model');
    await expectLater(
      Tilawa.create(),
      throwsA(isA<TilawaException>()
          .having((e) => e.name, 'name', 'TilawaLoadError')
          .having((e) => e.detail, 'detail', 'model')
          .having((e) => e.message, 'message', 'Could not load the model')),
    );
  });

  test('a recorder reports a moment and sendReport uploads its files; headers need an endpoint', () async {
    final (_, session) = await start();
    final json = jsonEncode({'reportId': 'r-1', 'consent': {'policy': 'p', 'version': '1', 'send': true}});
    final wav = Uint8List.fromList(utf8.encode('RIFF'));
    override = (c) async => switch (c.method) {
          'record' => 'recorder-1',
          'report' => {'json': json, 'wav': wav},
          'sendReport' => {'reportId': 'r-1', 'receivedAt': '2026-12-08T00:00:00Z', 'deleteToken': 'd', 'duplicate': false, 'status': 201},
          _ => await answer(c),
        };
    const consent = ReportConsent(policy: 'p', version: '1', send: true);
    final recorder = await session.startRecording(source: 'dev.tilawa.test', consent: consent);
    final report = await recorder.report(IncidentKind.falseWarning, eventId: '36:3:1#1', claim: const ReportClaim(answer: ClaimAnswer.no));
    final receipt = await Tilawa.sendReport(report, endpoint: 'http://127.0.0.1:8787/reports', headers: {'Authorization': 'Bearer k'});
    await Tilawa.sendReport(report);
    await recorder.dispose();

    Map args(String method, [int i = 0]) => calls.where((c) => c.method == method).elementAt(i).arguments as Map;
    expect(args('record'), {
      'session': session.id,
      'source': 'dev.tilawa.test',
      'consent': {'policy': 'p', 'version': '1', 'send': true, 'training': false, 'publicDataset': false},
    });
    expect(args('report'), {'recorder': 'recorder-1', 'kind': 'false_warning', 'eventId': '36:3:1#1', 'claim': {'answer': 'no'}});
    expect([report.reportId, report.json, report.wav], ['r-1', json, wav]);
    expect(args('sendReport'), {'json': json, 'wav': wav, 'endpoint': 'http://127.0.0.1:8787/reports', 'headers': {'Authorization': 'Bearer k'}});
    // Without an endpoint the host sends to the Tilawa team's.
    expect(args('sendReport', 1).containsKey('endpoint'), isFalse);
    expect([receipt.reportId, receipt.deleteToken, receipt.duplicate, receipt.status], ['r-1', 'd', false, 201]);
    expect(args('disposeRecorder'), {'recorder': 'recorder-1'});
    // Keys never go to tilawa.dev by mistake, nor anywhere through an empty endpoint.
    expect(() => Tilawa.sendReport(report, headers: {'Authorization': 'Bearer k'}), throwsArgumentError);
    expect(() => Tilawa.sendReport(report, endpoint: ''), throwsArgumentError);
    expect(calls.where((c) => c.method == 'sendReport').length, 2);
  });

  test('events decode leniently and never get dropped', () {
    final later = TilawaEvent.parse('{"type":"pronunciation","v":1,"x":2}');
    expect([later.type, later is OtherEvent], ['pronunciation', true]);
    // A field of a type this version doesn't expect: kept as an OtherEvent with its JSON.
    final odd = TilawaEvent.parse('{"type":"checker","v":1,"id":7}');
    expect([odd.type, odd is OtherEvent, odd.json], ['checker', true, '{"type":"checker","v":1,"id":7}']);
    final due = TilawaEvent.parse(checker.replaceFirst('"occurrence":1', '"occurrence":1,"due":true')) as CheckerEvent;
    expect(due.due, isTrue);
  });
}
