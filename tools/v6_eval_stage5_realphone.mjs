/**
 * Stage 5 Sealed Real-Phone & Continuous Clean Exam Evaluator.
 *
 * Strictly gated behind `--confirm-open-sealed-exams YES`.
 * Compares ONLY shipped Tilawa v5 (`@tilawa/core` 2.5.1) vs clean-room Tilawa v6 (`createEngine` unified SDK path).
 * NEVER runs or compares against any external/competitor model.
 *
 * Supported suites:
 *   - `help-eval`:     `/help/labels.jsonl` where `split === 'eval' && scored`
 *   - `field-eval-v2`: `/private/help-v2` sessions strictly in `splits/help-v2-split.json["field-eval-v2"]` (84 sessions)
 *   - `qdat-bench`:    `/private/phase5-inputs/qdat-bench/manifest.json` (159 learner as-said clips of 5:109)
 *   - `juz-1-13`:      `/private/juz-1-13/manifest.json` (14 clean continuous recordings, 449.4 min)
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';

const sdkRequire = createRequire(new URL('../packages/sdk/package.json', import.meta.url));
const ort = sdkRequire('onnxruntime-node');

const { values } = parseArgs({
  options: {
    'confirm-open-sealed-exams': { type: 'string', default: '' },
    engine: { type: 'string' },          // v5 | v6
    suite: { type: 'string' },           // help-eval | field-eval-v2 | qdat-bench | juz-1-13
    'model-dir': { type: 'string' },
    verifier: { type: 'string' },
    gate: { type: 'string' },
    variant: { type: 'string', default: '45' },
    'help-dir': { type: 'string', default: '/help' },
    'jobs-json': { type: 'string' },
    shard: { type: 'string', default: '0' },
    shards: { type: 'string', default: '1' },
    out: { type: 'string' },
  },
});

if (values['confirm-open-sealed-exams'] !== 'YES') {
  throw new Error('Refused: Stage 5 sealed exams require explicit --confirm-open-sealed-exams YES');
}
const ALLOWED_SUITES = new Set(['help-eval', 'field-eval-v2', 'qdat-bench', 'juz-1-13']);
if (!ALLOWED_SUITES.has(values.suite)) {
  throw new Error(`Unknown Stage 5 suite: ${values.suite}`);
}

const shard = Number(values.shard);
const shards = Number(values.shards);
const CLASSES = ['wrong_word', 'omitted_word', 'added_word', 'skipped_passage'];
const key = (r) => `${r.surah}:${r.ayah}:${r.word}`;
const sig = (e) => `${e.errorClass}/${key(e.location)}`;

const coreV6 = await import('../packages/core/dist/index.js');
const sdkV6 = await import('../packages/sdk/dist/node.js');
const ortV6 = await import('../packages/sdk/dist/ort.js');

const coreV5 = await import('../packages/tilawa-core/dist/engine/index.js');
const sdkV5 = await import('../packages/tilawa-core/dist/runtime/node.js');

const assetV6 = (p) => JSON.parse(readFileSync(new URL(`../packages/core/assets/${p}`, import.meta.url), 'utf8'));
const assetV5 = (p) => JSON.parse(readFileSync(new URL(`../packages/tilawa-core/assets/${p}`, import.meta.url), 'utf8'));

const recordEvidence = values.suite === 'qdat-bench';
let refIdx, phrases, activeEngine = null;

if (values.engine === 'v5') {
  refIdx = coreV5.loadReferenceIndex(assetV5('ref-v3.json'));
  phrases = assetV5('phrases-v1.json');
  const model = await sdkV5.loadNodeModel(resolve(values['model-dir']), { threads: 1 });
  activeEngine = sdkV5.createEngine({ reference: refIdx, phrases, model, recordEvidence });
} else if (values.engine === 'v6') {
  const variant = values.variant === '40' ? '40' : '45';
  refIdx = coreV6.loadReferenceIndex(assetV6(`ref-v6-${variant}.json`));
  phrases = assetV6('phrases-v1.json');
  const v6Gate = values.gate && existsSync(resolve(values.gate))
    ? JSON.parse(readFileSync(resolve(values.gate), 'utf8'))
    : coreV6.defaultV6GateConfig();
  const sDir = resolve(values['model-dir']);
  const sMan = JSON.parse(readFileSync(join(sDir, 'manifest.json'), 'utf8'));
  const sBackend = await ortV6.ortBackend(ort, join(sDir, sMan.file), 'onnxruntime-node', {
    executionProviders: ['cpu'],
    intraOpNumThreads: 1,
  });
  let v6Verifier = undefined;
  if (values.verifier && existsSync(resolve(values.verifier))) {
    const vPath = resolve(values.verifier);
    const vExp = join(dirname(vPath), 'export.json');
    const vMeta = existsSync(vExp) ? JSON.parse(readFileSync(vExp, 'utf8')) : null;
    const vBackend = await ortV6.ortBackend(ort, vPath, 'onnxruntime-node', {
      executionProviders: ['cpu'],
      intraOpNumThreads: 1,
    });
    v6Verifier = sdkV6.createV6Verifier(
      {
        schema: 'tilawa.v6.verifier/1',
        id: 'v6-verifier',
        file: vPath,
        inventory: sMan.inventory,
        vocabSize: sMan.vocabSize,
        tokens: sMan.tokens,
        sampleRate: 16000,
        frameMs: 20,
        inDim: vMeta?.in_dim ?? 83,
        streamShift10ms: 0,
      },
      vBackend,
    );
  }
  const v6Model = {
    manifest: {
      schema: 2,
      id: sMan.id,
      format: 'onnx',
      arch: 'zipformer2-streaming-v2-multihead',
      inventory: sMan.inventory,
      tokens: sMan.tokens,
      blank: 0,
      sampleRate: sMan.sampleRate ?? 16000,
      frameMs: sMan.frameMs ?? 40,
      fbank: { mels: 80, padValue: -23.02585 },
      window: sMan.inputWindow10ms,
      shift: sMan.stride10ms,
      states: [],
      file: sMan.file,
      bytes: 0,
      sha256: '',
    },
    backend: sBackend,
    supported: CLASSES,
    v6Stream: { manifest: sMan, verifier: v6Verifier, gate: v6Gate, shift10ms: sMan.shift10ms ?? -8 },
  };
  activeEngine = sdkV6.createEngine({ reference: refIdx, phrases, model: v6Model, recordEvidence });
} else {
  throw new Error(`Unknown engine ${values.engine}`);
}

async function runSession(wav, mode, passage, policy = {}) {
  const sess = mode === 'memorization' && passage
    ? activeEngine.startMemorization(passage, policy)
    : activeEngine.startFreeRecitation(policy);
  const events = [];
  sess.subscribe((e) => events.push(e));
  const push = Math.round((20 * wav.sampleRate) / 1000);
  for (let i = 0; i < wav.samples.length; i += push) {
    await sess.pushAudio(wav.samples.subarray(i, i + push), wav.sampleRate);
  }
  await sess.end();
  let decoded = '';
  if (recordEvidence && typeof sess.evidence === 'function') {
    const cells = sess.evidence();
    decoded = cells.flatMap((c) => c.phonemes ?? []).map((p) => (typeof p === 'string' ? p : (p.p ?? p.phoneme ?? ''))).join('');
  }
  return { events, decoded };
}

function confirmedMistakes(events) {
  const latest = new Map();
  for (const e of events) if (e.type === 'checker') latest.set(e.id, e);
  return [...latest.values()].filter((e) => e.state === 'confirmed');
}

function scoreHelpClip(events, expected, repeats) {
  const confirmed = confirmedMistakes(events);
  const memo = expected.filter((e) => CLASSES.includes(e.errorClass));
  const wanted = memo.filter((e) => e.state === 'confirmed');
  const pending = new Set(memo.filter((e) => e.state === 'suspected').map(sig));
  const used = new Set();
  let fn = 0;
  for (const e of wanted) {
    const i = confirmed.findIndex((p, j) => !used.has(j) && sig(p) === sig(e));
    if (i < 0) fn++;
    else used.add(i);
  }
  const fp = confirmed.filter((p, j) => !used.has(j) && !pending.has(sig(p)));
  const repeatFp = fp.filter((p) => repeats.has(key(p.location))).length;
  const firstLock = events.find((e) => e.type === 'position' && e.state === 'locked');
  return { tp: used.size, fp: fp.length, fn, repeatFp, firstLockMs: firstLock ? firstLock.timeMs : null };
}

function trackingStats(events, durationS) {
  const pos = events.filter((e) => e.type === 'position');
  const locked = pos.filter((e) => e.state === 'locked' && e.expected);
  const firstLockS = locked.length ? locked[0].timeMs / 1000 : null;
  let bigJumps = 0;
  for (let i = 1; i < locked.length; i++) {
    const a = locked[i - 1].expected, b = locked[i].expected;
    if (a.surah !== b.surah || Math.abs(a.ayah - b.ayah) > 3) bigJumps++;
  }
  return {
    posEvents: pos.length,
    lockedEvents: locked.length,
    lockedShare: pos.length ? +(locked.length / pos.length).toFixed(4) : 0,
    firstLockS: firstLockS !== null ? +firstLockS.toFixed(3) : null,
    bigJumps,
    durationS: +durationS.toFixed(2),
  };
}

let output;
if (values.suite === 'help-eval') {
  const hDir = resolve(values['help-dir']);
  const all = readFileSync(join(hDir, 'labels.jsonl'), 'utf8').trim().split('\n').map((s) => JSON.parse(s));
  const labels = all.filter((l) => l.split === 'eval' && l.scored);
  const mine = labels.filter((_, i) => i % shards === shard);
  const clips = [];
  for (const l of mine) {
    if (l.split !== 'eval') throw new Error('Fail-closed: non-eval clip in help-eval!');
    const wav = sdkV6.decodeWav(readFileSync(resolve(hDir, l.wav)));
    const [surah, fromAyah] = l.ayahs[0].split(':').map(Number);
    const toAyah = Number(l.ayahs.at(-1).split(':')[1]);
    const repeats = new Set((l.non_errors ?? []).map((n) => key(n.location)));
    const { events: freeEv } = await runSession(wav, 'free', null, {});
    const { events: declEv } = await runSession(wav, 'memorization', { surah, fromAyah, toAyah }, {});
    const isClean = (l.events ?? []).filter((e) => CLASSES.includes(e.errorClass) && e.state === 'confirmed').length === 0;
    clips.push({
      id: l.id,
      speaker: l.speaker,
      audioS: +(wav.samples.length / wav.sampleRate).toFixed(2),
      isClean,
      free: scoreHelpClip(freeEv, l.events ?? [], repeats),
      declared: scoreHelpClip(declEv, l.events ?? [], repeats),
    });
  }
  output = { suite: 'help-eval', engine: values.engine, shard, shards, clips };
} else {
  const jobs = JSON.parse(readFileSync(resolve(values['jobs-json']), 'utf8'));
  const mine = jobs.filter((_, i) => i % shards === shard);
  const replays = [];
  for (const j of mine) {
    const wav = sdkV6.decodeWav(readFileSync(j.audioPath));
    const { events, decoded } = await runSession(wav, j.mode || 'free', j.passage ?? null, j.policy ?? {});
    const warns = confirmedMistakes(events).map((w) => ({
      id: w.id, errorClass: w.errorClass, location: w.location, timeMs: w.timeMs, confidence: w.confidence,
    }));
    replays.push({
      id: j.id,
      mode: j.mode || 'free',
      durationS: +(wav.samples.length / wav.sampleRate).toFixed(2),
      warnings: warns,
      tracking: trackingStats(events, wav.samples.length / wav.sampleRate),
      ...(recordEvidence ? { decoded } : {}),
    });
  }
  output = { suite: values.suite, engine: values.engine, shard, shards, replays };
}

mkdirSync(dirname(resolve(values.out)), { recursive: true });
writeFileSync(resolve(values.out), JSON.stringify(output) + '\n');
