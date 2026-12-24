/**
 * Clean Continuous Practice & Live-Session Runner (Shipped v5 Lite vs Live v6 M2 Lite).
 *
 * Runs exact live sessions on clean continuous full-surah recordings (excluding `excluded` ayahs ±1 by
 * audio timestamp and counting ONLY clean non-excluded spoken minutes) to:
 *   1. Measure exact shipped v5 Lite (`@tilawa/core` 2.5.1) continuous clean FW rate on disjoint practice surahs.
 *   2. Dump live pre-gate `onCandidate` negatives (`source="vet"`, `domain="cont_practice"`) for v6 M2 Lite.
 *   3. Optionally replay any recording list with `pronunciation: true` to count distinct live interruptions.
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
    'model-dir': { type: 'string' },
    verifier: { type: 'string' },
    'verifier-manifest': { type: 'string' },
    gate: { type: 'string' },
    variant: { type: 'string', default: '45' },
    'jobs-json': { type: 'string' },
    'dump-features': { type: 'string' },
    pronunciation: { type: 'boolean', default: false },
    shard: { type: 'string', default: '0' },
    shards: { type: 'string', default: '1' },
    out: { type: 'string' },
  },
});

const shard = Number(values.shard);
const shards = Number(values.shards);
const pronunciation = Boolean(values.pronunciation);
const CLASSES = ['wrong_word', 'omitted_word', 'added_word', 'skipped_passage'];

const coreV6 = await import('../packages/core/dist/index.js');
const sdkV6 = await import('../packages/sdk/dist/node.js');
const ortV6 = await import('../packages/sdk/dist/ort.js');
const coreV5 = await import('../packages/tilawa-core/dist/engine/index.js');
const sdkV5 = await import('../packages/tilawa-core/dist/runtime/node.js');

const assetV6 = (p) => JSON.parse(readFileSync(new URL(`../packages/core/assets/${p}`, import.meta.url), 'utf8'));
const assetV5 = (p) => JSON.parse(readFileSync(new URL(`../packages/tilawa-core/assets/${p}`, import.meta.url), 'utf8'));
const wordKey = (w) => (w ? `${w.surah}:${w.ayah}:${w.word}` : '');

let v5Engine = null;
let v6Runtime = null;

if (values.engine === 'v5') {
  const refIdx = coreV5.loadReferenceIndex(assetV5('ref-v3.json'));
  const phrases = assetV5('phrases-v1.json');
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
  v5Engine = sdkV5.createEngine({ reference: refIdx, phrases, model });
} else if (values.engine === 'v6') {
  const variant = values.variant === '40' ? '40' : '45';
  const refIdx = coreV6.loadReferenceIndex(assetV6(`ref-v6-${variant}.json`));
  const phrases = assetV6('phrases-v1.json');
  const gateCfg = values.gate && existsSync(resolve(values.gate))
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
        inventory: sMan.inventory,
        vocabSize: sMan.vocabSize,
        tokens: sMan.tokens,
        frameMs: 20,
        inDim: vMeta?.in_dim ?? 83,
        streamShift10ms: 0,
      },
      vBackend,
    );
  }
  v6Runtime = {
    refIdx,
    phrases,
    gateCfg,
    sMan,
    v6Verifier,
    model: {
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
    },
  };
} else {
  throw new Error(`Unknown engine ${values.engine}`);
}

function inExcludedInterval(timeMs, excludedIntervalsS) {
  if (!excludedIntervalsS || !excludedIntervalsS.length) return false;
  const tS = (timeMs ?? 0) / 1000;
  for (const [lo, hi] of excludedIntervalsS) {
    if (tS >= lo && tS <= hi) return true;
  }
  return false;
}

const jobsDoc = JSON.parse(readFileSync(resolve(values['jobs-json']), 'utf8'));
const allJobs = jobsDoc.items || jobsDoc;
const mine = allJobs.filter((_, i) => i % shards === shard);
const dumpRows = values['dump-features'] ? [] : null;
const perRecording = [];
const byClass = {};
let totalCleanS = 0;
let totalRawS = 0;
let totalConfirmedClean = 0;
let totalDistinctLiveConfirmed = 0;

for (const job of mine) {
  if (!existsSync(job.wav)) continue;
  const wav = sdkV6.decodeWav(readFileSync(job.wav));
  const rawS = wav.samples.length / wav.sampleRate;
  const cleanS = job.cleanSeconds ?? rawS;
  const excl = job.excludedIntervalsS || [];
  totalRawS += rawS;
  totalCleanS += cleanS;

  const events = [];
  const liveConfirmedIds = new Set();
  const policy = { pronunciation };

  let sess;
  if (values.engine === 'v5') {
    sess = v5Engine.startFreeRecitation(policy);
  } else {
    sess = sdkV6.createV6Session({
      index: v6Runtime.refIdx,
      phrases: v6Runtime.phrases,
      model: v6Runtime.model,
      streamManifest: v6Runtime.sMan,
      verifier: v6Runtime.v6Verifier,
      gate: v6Runtime.gateCfg,
      shift10ms: v6Runtime.sMan.shift10ms ?? -8,
      mode: 'free',
      passage: undefined,
      policy,
      capabilities: { type: 'capability', v: coreV6.EVENT_SCHEMA_VERSION, timeMs: 0, features: ['memorization'] },
      onCandidate: dumpRows
        ? (errorClass, location, timeMs, features, meta) => {
            if (inExcludedInterval(timeMs, excl)) return;
            dumpRows.push({
              errorClass,
              source: 'vet',
              domain: 'cont_practice',
              label: 0,
              anyEventMatch: false,
              speaker: job.speaker,
              session: job.id,
              word: wordKey(location),
              timeMs,
              features,
              ...(meta ? { meta, unanchored: Boolean(meta.unanchored) } : {}),
            });
          }
        : undefined,
    });
  }

  sess.subscribe((e) => {
    events.push(e);
    if (e.type === 'checker' && e.state === 'confirmed' && !inExcludedInterval(e.timeMs, excl)) {
      liveConfirmedIds.add(e.id);
    }
  });

  const push = Math.round((200 * wav.sampleRate) / 1000);
  for (let i = 0; i < wav.samples.length; i += push) {
    await sess.pushAudio(wav.samples.subarray(i, Math.min(wav.samples.length, i + push)), wav.sampleRate);
  }
  await sess.end();

  const latest = new Map();
  for (const e of events) if (e.type === 'checker') latest.set(e.id, e);
  const confirmed = [...latest.values()].filter((e) => e.state === 'confirmed' && !inExcludedInterval(e.timeMs, excl));

  const recByClass = {};
  for (const e of confirmed) {
    byClass[e.errorClass] = (byClass[e.errorClass] || 0) + 1;
    recByClass[e.errorClass] = (recByClass[e.errorClass] || 0) + 1;
  }
  totalConfirmedClean += confirmed.length;
  totalDistinctLiveConfirmed += liveConfirmedIds.size;

  const pos = events.filter((e) => e.type === 'position');
  const locked = pos.filter((e) => e.state === 'locked' && e.expected);
  perRecording.push({
    id: job.id,
    speaker: job.speaker,
    rawS: +rawS.toFixed(2),
    cleanS: +cleanS.toFixed(2),
    confirmedClean: confirmed.length,
    distinctLiveConfirmed: liveConfirmedIds.size,
    byClass: recByClass,
    warnings: confirmed.map((e) => ({
      errorClass: e.errorClass,
      word: wordKey(e.location),
      timeMs: Math.round(e.timeMs ?? 0),
      confidence: +(e.confidence ?? 0).toFixed(4),
    })),
    lockedEvents: locked.length,
    lockedShare: pos.length ? +(locked.length / pos.length).toFixed(4) : 0,
    firstLockS: locked.length ? +(locked[0].timeMs / 1000).toFixed(2) : null,
  });
}

if (dumpRows && values['dump-features']) {
  mkdirSync(dirname(resolve(values['dump-features'])), { recursive: true });
  writeFileSync(
    resolve(values['dump-features']),
    dumpRows.map((r) => JSON.stringify(r)).join('\n') + (dumpRows.length ? '\n' : ''),
  );
}

mkdirSync(dirname(resolve(values.out)), { recursive: true });
writeFileSync(
  resolve(values.out),
  JSON.stringify({
    engine: values.engine,
    pronunciation,
    shard,
    shards,
    recordings: perRecording.length,
    rawSeconds: +totalRawS.toFixed(2),
    cleanSeconds: +totalCleanS.toFixed(2),
    confirmedClean: totalConfirmedClean,
    distinctLiveConfirmed: totalDistinctLiveConfirmed,
    byClass,
    perRecording,
  }) + '\n',
);
