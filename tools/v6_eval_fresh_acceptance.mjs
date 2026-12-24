/**
 * Fresh Untouched Clean-Room Acceptance Evaluator.
 *
 * Evaluates exact shipped Tilawa v5 (`@tilawa/core` 2.5.1) vs clean-room Tilawa v6 (`createEngine` / `createV6Session`)
 * on genuinely untouched holdout suites (`gold-per-v1`, `zaibihassan`, `qud-alignment`, `qud-mistakes-v1`).
 * NEVER runs or compares against any external/competitor model.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';

const sdkRequire = createRequire(new URL('../packages/sdk/package.json', import.meta.url));
const ort = sdkRequire('onnxruntime-node');

const { values } = parseArgs({
  options: {
    engine: { type: 'string' },          // v5 | v6
    suite: { type: 'string' },           // gold-per-v1 | zaibihassan | qud-alignment | qud-mistakes-v1
    'model-dir': { type: 'string' },
    verifier: { type: 'string' },
    'verifier-manifest': { type: 'string' },
    gate: { type: 'string' },
    variant: { type: 'string', default: '45' },
    'jobs-json': { type: 'string' },
    'record-evidence': { type: 'boolean', default: false },
    shard: { type: 'string', default: '0' },
    shards: { type: 'string', default: '1' },
    out: { type: 'string' },
  },
});

const shard = Number(values.shard);
const shards = Number(values.shards);
const CLASSES = ['wrong_word', 'omitted_word', 'added_word', 'skipped_passage'];
const recordEvidence = Boolean(values['record-evidence']);

const coreV6 = await import('../packages/core/dist/index.js');
const sdkV6 = await import('../packages/sdk/dist/node.js');
const ortV6 = await import('../packages/sdk/dist/ort.js');

const coreV5 = await import('../packages/tilawa-core/dist/engine/index.js');
const sdkV5 = await import('../packages/tilawa-core/dist/runtime/node.js');

const assetV6 = (p) => JSON.parse(readFileSync(new URL(`../packages/core/assets/${p}`, import.meta.url), 'utf8'));
const assetV5 = (p) => JSON.parse(readFileSync(new URL(`../packages/tilawa-core/assets/${p}`, import.meta.url), 'utf8'));

let refIdx, phrases, activeEngine = null;

if (values.engine === 'v5') {
  refIdx = coreV5.loadReferenceIndex(assetV5('ref-v3.json'));
  phrases = assetV5('phrases-v1.json');
  const model = await sdkV5.loadNodeModel(resolve(values['model-dir']), { threads: 1 });
  if (values.verifier && existsSync(resolve(values.verifier))) {
    const ortV5 = await import('../packages/tilawa-core/dist/runtime/ort.js');
    const wvV5 = await import('../packages/tilawa-core/dist/runtime/word-verifier.js');
    const vPath = resolve(values.verifier);
    const vMan = values['verifier-manifest'] && existsSync(resolve(values['verifier-manifest']))
      ? JSON.parse(readFileSync(resolve(values['verifier-manifest']), 'utf8'))
      : { id: 'tilawa-v5-word-microscope-int8', version: '1', base: '', file: vPath, bytes: 0, sha256: '', inventory: 'tilawa-atomic-v3', tokens: model.manifest.tokens, streamShift10ms: 8 };
    if (!vMan.tokens) vMan.tokens = model.manifest.tokens;
    if (!vMan.inventory) vMan.inventory = 'tilawa-atomic-v3';
    const vBackend = await ortV5.ortBackend(ort, vPath, 'onnxruntime-node', { executionProviders: ['cpu'], intraOpNumThreads: 1 });
    model.wordVerifier = wvV5.createWordVerifier(vMan, vBackend);
  }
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
  let liveConfirmed = 0;
  let endConfirmed = 0;
  const push = Math.round((20 * wav.sampleRate) / 1000);
  for (let i = 0; i < wav.samples.length; i += push) {
    const out = await sess.pushAudio(wav.samples.subarray(i, i + push), wav.sampleRate);
    for (const e of out) if (e.type === 'checker' && e.state === 'confirmed') liveConfirmed++;
  }
  const endOut = await sess.end();
  for (const e of endOut) if (e.type === 'checker' && e.state === 'confirmed') endConfirmed++;
  let decoded = '';
  if (recordEvidence && typeof sess.evidence === 'function') {
    const cells = sess.evidence();
    decoded = cells.flatMap((c) => c.phonemes ?? []).map((p) => (typeof p === 'string' ? p : (p.p ?? p.phoneme ?? ''))).join('');
  }
  return { events, decoded, liveConfirmed, endConfirmed };
}

function confirmedMistakes(events) {
  const latest = new Map();
  for (const e of events) if (e.type === 'checker') latest.set(e.id, e);
  return [...latest.values()].filter((e) => e.state === 'confirmed');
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

const jobs = JSON.parse(readFileSync(resolve(values['jobs-json']), 'utf8'));
const mine = jobs.filter((_, i) => i % shards === shard);
const replays = [];
for (const j of mine) {
  const wav = sdkV6.decodeWav(readFileSync(j.audioPath));
  const { events, decoded, liveConfirmed, endConfirmed } = await runSession(wav, j.mode || 'free', j.passage ?? null, j.policy ?? {});
  const warns = confirmedMistakes(events).map((w) => ({
    id: w.id, errorClass: w.errorClass, location: w.location, timeMs: w.timeMs, confidence: w.confidence,
  }));
  replays.push({
    id: j.id,
    mode: j.mode || 'free',
    durationS: +(wav.samples.length / wav.sampleRate).toFixed(2),
    warnings: warns,
    liveConfirmed,
    endConfirmed,
    tracking: trackingStats(events, wav.samples.length / wav.sampleRate),
    ...(recordEvidence ? { decoded } : {}),
  });
}

const output = { suite: values.suite, engine: values.engine, shard, shards, replays };
mkdirSync(dirname(resolve(values.out)), { recursive: true });
writeFileSync(resolve(values.out), JSON.stringify(output) + '\n');
