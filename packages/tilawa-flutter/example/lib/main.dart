import 'dart:async';
import 'dart:math';
import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:tilawa_sdk/tilawa_sdk.dart';

void main() => runApp(const MaterialApp(title: 'Tilawa', home: TilawaDemo()));

/// Yā-Sīn 36:1–5 as 16 kHz mono floats, from the bundled WAV.
Future<Float32List> loadClip() async {
  final wav = await rootBundle.load('assets/yasin-16k.wav');
  var at = 12; // after "RIFF", the size and "WAVE": chunks of id, size, bytes
  while (String.fromCharCodes(wav.buffer.asUint8List(wav.offsetInBytes + at, 4)) != 'data') {
    at += 8 + wav.getUint32(at + 4, Endian.little);
  }
  final n = wav.getUint32(at + 4, Endian.little) ~/ 2;
  return Float32List.fromList([for (var i = 0; i < n; i++) wav.getInt16(at + 8 + 2 * i, Endian.little) / 32768]);
}

String ref(WordRef w) => '${w.surah}:${w.ayah}:${w.word}';

class TilawaDemo extends StatefulWidget {
  const TilawaDemo({super.key});

  @override
  State<TilawaDemo> createState() => _TilawaDemoState();
}

class _TilawaDemoState extends State<TilawaDemo> {
  Tilawa? _tilawa;
  String _status = 'Loading the engine…';
  TilawaSession? _session;
  Microphone? _microphone;
  Timer? _player;
  PositionEvent? _position;
  final _words = <WordRef>[];
  final _warnings = <String, CheckerEvent>{};

  bool get _running => _microphone != null || _player != null;

  @override
  void initState() {
    super.initState();
    Tilawa.create(TilawaOptions(
      onProgress: (p) => setState(() => _status = 'Downloading the ${p.stage}… ${(p.fraction * 100).round()}%'),
    )).then(
      (t) => setState(() {
        _tilawa = t;
        _status = 'Ready: ${t.model.tier} model on ${t.model.backend}';
      }),
      onError: (Object e) => setState(() => _status = '$e'),
    );
  }

  Future<TilawaSession> _start([Passage? passage]) async {
    await _stop();
    await _session?.dispose();
    final s = passage == null ? await _tilawa!.startFreeRecitation() : await _tilawa!.startMemorization(passage);
    setState(() {
      _session = s;
      _position = null;
      _words.clear();
      _warnings.clear();
    });
    s.events.listen(_onEvent, onError: (Object e) => setState(() => _status = '$e'));
    return s;
  }

  void _onEvent(TilawaEvent e) {
    setState(() {
      switch (e) {
        case PositionEvent p:
          _position = p;
          final word = p.observed.firstOrNull?.word;
          if (p.state == 'locked' && word != null && word != _words.lastOrNull) _words.add(word);
        case CheckerEvent c when c.state == 'confirmed' || c.due:
          _warnings[c.id] = c;
        case CheckerEvent c when c.state != 'suspected':
          _warnings.remove(c.id); // resolved or uncertain
        default:
      }
    });
  }

  Future<void> _listen() async {
    try {
      final mic = await (await _start()).listen();
      setState(() => _microphone = mic);
    } on TilawaException catch (e) {
      setState(() => _status = '$e');
    }
  }

  /// Plays the clip into a session in real time, 100 ms at a time, as a microphone delivers it.
  Future<void> _play({bool skipAyah3 = false}) async {
    final TilawaSession s;
    try {
      s = await _start(skipAyah3 ? const Passage(surah: 36, fromAyah: 1, toAyah: 5) : null);
    } on TilawaException catch (e) {
      setState(() => _status = '$e');
      return;
    }
    var clip = await loadClip();
    if (skipAyah3) clip = Float32List.fromList([...clip.sublist(0, 16 * 9800), ...clip.sublist(16 * 15900)]);
    var at = 0;
    setState(() => _player = Timer.periodic(const Duration(milliseconds: 100), (_) {
      if (at >= clip.length) {
        _stop();
        return;
      }
      final end = min(at + 1600, clip.length);
      s.pushAudio(Float32List.sublistView(clip, at, end));
      at = end;
    }));
  }

  Future<void> _stop() async {
    final mic = _microphone, player = _player, s = _session;
    if (mic == null && player == null) return;
    setState(() => _microphone = _player = null);
    player?.cancel();
    await (mic?.stop() ?? s?.end());
  }

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final word = _position?.observed.firstOrNull?.word;
    final ready = _tilawa != null;
    return Scaffold(
      appBar: AppBar(title: const Text('Tilawa')),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: [
            Text(_status, style: text.bodySmall),
            const SizedBox(height: 16),
            Text(word == null ? '–' : 'Ayah ${word.surah}:${word.ayah} · word ${word.word}', style: text.headlineMedium),
            Text([_session?.mode, _position?.state].nonNulls.join(' · '), style: text.bodyMedium),
            const SizedBox(height: 16),
            Wrap(spacing: 8, runSpacing: 8, children: [
              FilledButton(onPressed: !ready ? null : (_running ? _stop : _listen), child: Text(_running ? 'Stop' : 'Listen')),
              OutlinedButton(onPressed: ready && !_running ? _play : null, child: const Text('Play sample')),
              OutlinedButton(
                onPressed: ready && !_running ? () => _play(skipAyah3: true) : null,
                child: const Text('…skipping ayah 3'),
              ),
            ]),
            const SizedBox(height: 24),
            Text('Warnings', style: text.titleSmall),
            if (_warnings.isEmpty) Text('None', style: text.bodyMedium),
            for (final w in _warnings.values)
              Text('${w.errorClass.replaceAll('_', ' ')} at ${ref(w.location)}${w.due ? ' (still owed)' : ''}',
                  style: text.bodyMedium?.copyWith(color: Theme.of(context).colorScheme.error)),
            const SizedBox(height: 24),
            Text('Words heard', style: text.titleSmall),
            Text(_words.isEmpty ? '–' : _words.map(ref).join('  '), style: text.bodyMedium),
          ],
        ),
      ),
    );
  }
}
