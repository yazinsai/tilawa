/**
 * Stage 0B: Exact shipped Tilawa v5 (@tilawa/core 2.5.1 / pinned engine) dev replay runner.
 * Imports directly from the vendored `@tilawa/core` 2.5.1 build (never modified v6 research code)
 * and verifies exact SHA-256 of shipped Full, Lite, and WordMicroscope ONNX models before running.
 *
 * Usage:
 *   node tools/v6_replay_v5_dev.mjs --suite lab-practice --tier full|lite --model <dir> --verifier <onnx> --manifest <path> [--exclude <path>] --shard <i> --shards <n> --out <json>
 *   node tools/v6_replay_v5_dev.mjs --suite pron-dev --tier full|lite --model <dir> --verifier <onnx> --cases <json> --base <dir> --kind pron-ff|madd-recall|final-harakah --shard <i> --shards <n> --out <json>
 *   node tools/v6_replay_v5_dev.mjs --suite parallel --tier full|lite --model <dir> --verifier <onnx> --cases <json> --shard <i> --shards <n> --out <json>
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { buildJudgeIndex, expectedErrorClasses, lookupJudge, normalizeSite, wordKey } from './v6_pron_eval_utils.mjs';

const sdkRequire = createRequire(new URL('../packages/tilawa-core/package.json', import.meta.url));
const ort = sdkRequire('onnxruntime-node');

const { values } = parseArgs({
  options: {
    suite: { type: 'string' },
    tier: { type: 'string', default: 'full' },
    model: { type: 'string' },
    verifier: { type: 'string' },
    'verifier-manifest': { type: 'string' },
    'expected-model-sha': { type: 'string' },
    'expected-verifier-sha': { type: 'string' },
    manifest: { type: 'string' },
    exclude: { type: 'string' },
    cases: { type: 'string' },
    judge: { type: 'string' },
    base: { type: 'string' },
    kind: { type: 'string' },
    split: { type: 'string', default: 'practice' },
    shard: { type: 'string', default: '0' },
    shards: { type: 'string', default: '1' },
    out: { type: 'string' },
  },
});

const sha256File = (p) => createHash('sha256').update(readFileSync(p)).digest('hex');

// Exact shipped @tilawa/core 2.5.1 engine & runtime (never modified v6 research code!)
const core = await import('../packages/tilawa-core/dist/engine/index.js');
const disambMod = await import('../packages/tilawa-core/dist/engine/disambiguation.js');
const sdk = await import('../packages/tilawa-core/dist/runtime/node.js');
const ortMod = await import('../packages/tilawa-core/dist/runtime/ort.js');
const wvMod = await import('../packages/tilawa-core/dist/runtime/word-verifier.js');
// Scoring harness only (used strictly for lab-v1.5 session scoring, never for v5 inference)
const lab = await import('../packages/core/dist/bench/lab.js');

const shippedPkg = JSON.parse(readFileSync(new URL('../packages/tilawa-core/package.json', import.meta.url), 'utf8'));
const asset = (p) => JSON.parse(readFileSync(new URL(`../packages/tilawa-core/assets/${p}`, import.meta.url), 'utf8'));
const refV3 = core.loadReferenceIndex(asset('ref-v3.json'));
const phrases = asset('phrases-v1.json');

// Verify shipped model SHA-256 before running.
const modelDir = resolve(values.model);
const modelManifest = JSON.parse(readFileSync(join(modelDir, 'manifest.json'), 'utf8'));
const modelOnnxPath = join(modelDir, modelManifest.file);
const modelSha = sha256File(modelOnnxPath);
if (values['expected-model-sha'] && modelSha !== values['expected-model-sha']) {
  throw new Error(`Shipped v5 ${values.tier} model SHA mismatch: got ${modelSha}, expected ${values['expected-model-sha']}`);
}

const model = await sdk.loadNodeModel(modelDir, { threads: 1 });
let verifierSha = null;
if (values.verifier) {
  const vPath = resolve(values.verifier);
  verifierSha = sha256File(vPath);
  if (values['expected-verifier-sha'] && verifierSha !== values['expected-verifier-sha']) {
    throw new Error(`Shipped v5 verifier SHA mismatch: got ${verifierSha}, expected ${values['expected-verifier-sha']}`);
  }
  const vManifest = values['verifier-manifest']
    ? JSON.parse(readFileSync(resolve(values['verifier-manifest']), 'utf8'))
    : {
        id: 'tilawa-v5-word-microscope-int8',
        version: '1',
        base: '',
        file: vPath,
        bytes: readFileSync(vPath).length,
        sha256: verifierSha,
        inventory: 'tilawa-atomic-v3',
        tokens: modelManifest.tokens,
        streamShift10ms: 8,
      };
  if (!vManifest.tokens) vManifest.tokens = modelManifest.tokens;
  if (!vManifest.inventory) vManifest.inventory = 'tilawa-atomic-v3';
  const vBackend = await ortMod.ortBackend(ort, vPath, 'onnxruntime-node', {
    executionProviders: ['cpu'],
    intraOpNumThreads: 1,
  });
  model.wordVerifier = wvMod.createWordVerifier(vManifest, vBackend);
}

const shard = Number(values.shard);
const shards = Number(values.shards);
const key = (w) => `${w.surah}:${w.ayah}:${w.word}`;

const MEMORIZATION = new Set(['wrong_word', 'omitted_word', 'added_word', 'skipped_passage']);

async function runLabPractice() {
  const manifestPath = resolve(values.manifest);
  const base = dirname(manifestPath);
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
  const exclusions = values.exclude && existsSync(resolve(values.exclude))
    ? JSON.parse(readFileSync(resolve(values.exclude), 'utf8'))
    : null;
  const disamb = disambMod.disambiguationWords(refV3);
  const ctx = { index: refV3, phrases, disamb };
  const engine = sdk.createEngine({ reference: refV3, model, phrases, recordEvidence: true });

  const practiceEntries = manifest.sessions.filter((e) => e.split === values.split);
  const mine = practiceEntries.filter((_, i) => i % shards === shard);

  const results = [];
  const excluded = [];
  const oracleMissDetails = [];
  const engineMissDetails = [];

  for (const entry of mine) {
    const ex = lab.exclusionsFor(exclusions, entry.id);
    if (ex.session) {
      excluded.push({ id: entry.id, reason: 'excluded' });
      continue;
    }
    const rawSession = typeof entry.session === 'string'
      ? JSON.parse(readFileSync(resolve(base, entry.session), 'utf8'))
      : entry.session;
    const benchSession = lab.normalizeSessionForReference(rawSession, refV3);
    const evidence = {};
    const audio = {};
    for (const variant of ['phone', 'studio']) {
      const rel = entry.audio?.[variant];
      if (!rel) continue;
      const wavPath = resolve(base, rel);
      if (!existsSync(wavPath)) continue;
      const wav = sdk.decodeWav(readFileSync(wavPath));
      const sess = engine.startFreeRecitation();
      for (let at = 0; at < wav.samples.length; at += 3200) {
        await sess.pushAudio(wav.samples.subarray(at, at + 3200), wav.sampleRate);
      }
      await sess.end();
      const cells = sess.evidence();
      const rows = cells.map((c) => c.posteriors);
      const last = rows.at(-1);
      evidence[variant] = {
        inventory: model.manifest.inventory,
        frameMs: model.manifest.frameMs,
        nFrames: last.startFrame + last.nFrames,
        phonemes: cells.flatMap((c) => c.phonemes),
        cells,
        posteriors: {
          k: last.k,
          ids: rows.flatMap((r) => Array.from(r.ids)),
          probs: rows.flatMap((r) => Array.from(r.probs)),
        },
      };
      audio[variant] = rel;
    }
    if (!Object.keys(evidence).length) continue;
    const strict = entry.slices?.strict ?? entry.strict ?? entry.tags?.includes('strict');
    const source = entry.slices?.source;
    const origin = entry.slices?.origin;
    const res = lab.labSession(
      { session: benchSession, split: values.split, strict, source, origin, evidence, audio, exclude: ex.windows, trackerOracle: false },
      ctx,
    );
    results.push(res);

    // Dump detailed oracle checker misses & phone engine misses for Stage 0B root-cause analysis.
    for (const c of res.cases) {
      if (c.variant === 'phone' && c.kind === 'mistake') {
        const evObj = benchSession.events.find(
          (ev) => ev.errorClass === c.errorClass && key(ev.location) === c.word && Math.abs(ev.startS - c.startS) < 0.05,
        );
        if (c.oracle === 'miss') {
          oracleMissDetails.push({
            session: res.id,
            source: res.source ?? 'planted',
            errorClass: c.errorClass,
            word: c.word,
            startS: c.startS,
            endS: c.endS,
            mutashabihat: c.mutashabihat,
            said: evObj?.said ?? null,
            span: evObj?.span ?? null,
          });
        }
        if (c.outcome === 'miss') {
          engineMissDetails.push({
            session: res.id,
            source: res.source ?? 'planted',
            errorClass: c.errorClass,
            word: c.word,
            startS: c.startS,
            endS: c.endS,
            component: c.component,
            oracle: c.oracle,
            truePosition: c.truePosition,
            mutashabihat: c.mutashabihat,
            trackerOnPlace: c.trackerOnPlace,
            said: evObj?.said ?? null,
          });
        }
      }
    }
  }

  return {
    schema: 'tilawa.v6.stage0b-lab-shard/1',
    tier: values.tier,
    modelSha,
    verifierSha,
    shard,
    shards,
    excluded,
    results,
    oracleMissDetails,
    engineMissDetails,
  };
}

function passageFromCase(c) {
  if (c.surah && c.fromAyah && c.toAyah) {
    return { surah: Number(c.surah), fromAyah: Number(c.fromAyah), toAyah: Number(c.toAyah) };
  }
  if (c.from && c.to) {
    return { surah: Number(c.from.surah), fromAyah: Number(c.from.ayah), toAyah: Number(c.to.ayah) };
  }
  const m = /-(\d{3})-(\d{3})-(\d{3})$/.exec(c.id || '');
  if (m) return { surah: Number(m[1]), fromAyah: Number(m[2]), toAyah: Number(m[3]) };
  if (c.site?.word?.surah && c.site?.word?.ayah) {
    return { surah: Number(c.site.word.surah), fromAyah: Number(c.site.word.ayah), toAyah: Number(c.site.word.ayah) };
  }
  if (c.site && c.site.surah && c.site.ayah) {
    return { surah: Number(c.site.surah), fromAyah: Number(c.site.ayah), toAyah: Number(c.site.ayah) };
  }
  return null;
}

async function runPronDev() {
  const casesDoc = JSON.parse(readFileSync(resolve(values.cases), 'utf8'));
  const allCases = Array.isArray(casesDoc) ? casesDoc : (casesDoc.cases || casesDoc.items || []);
  const judgeDoc = values.judge && existsSync(resolve(values.judge))
    ? JSON.parse(readFileSync(resolve(values.judge), 'utf8'))
    : null;
  const judgeIndex = buildJudgeIndex(judgeDoc);
  const baseDir = resolve(values.base || dirname(resolve(values.cases)));

  // Filter strictly to the requested split (never admit dev/practice cases into exam).
  const allowedSplits = values.split === 'practice'
    ? new Set(['practice', 'dev'])
    : new Set([values.split]);
  const devCases = allCases.filter((c) => {
    if (c.split) return allowedSplits.has(c.split);
    return values.split === 'practice' && values.kind === 'final-harakah';
  });

  const mine = devCases.filter((_, i) => i % shards === shard);
  const engine = sdk.createEngine({ reference: refV3, model, phrases });
  const outCases = [];

  for (const c of mine) {
    const relWav = c.audio || c.wav || c.path || (values.kind === 'pron-ff'
      ? (c.kind === 'recall' || c.pair ? `recall/${c.id}.wav` : `studio/${c.id}.wav`)
      : values.kind === 'final-harakah'
        ? `audio/${c.id}.wav`
        : `${c.kind || 'syn'}/${c.id}.wav`);
    let wavPath = resolve(baseDir, relWav);
    if (!existsSync(wavPath)) {
      // Try common subdirectories under baseDir
      for (const sub of ['audio/syn', 'audio/control', 'audio/real', 'audio', 'studio', 'recall', 'syn', 'control', 'real', 'real_warmed']) {
        const cand = resolve(baseDir, sub, `${c.id}.wav`);
        if (existsSync(cand)) { wavPath = cand; break; }
      }
    }
    if (!existsSync(wavPath)) {
      outCases.push({ id: c.id, missingAudio: true, relWav });
      continue;
    }

    const passage = passageFromCase(c);
    const wav = sdk.decodeWav(readFileSync(wavPath));
    const durationS = wav.samples.length / wav.sampleRate;

    const sess = passage
      ? engine.startMemorization(passage, { pronunciation: true })
      : engine.startFreeRecitation({ pronunciation: true });

    const latest = new Map();
    let lockedCount = 0;
    const collect = (evs) => {
      for (const e of evs) {
        if (e.type === 'position' && e.state === 'locked') lockedCount++;
        if (e.type === 'checker') latest.set(e.id, e);
      }
    };
    for (let at = 0; at < wav.samples.length; at += 3200) {
      collect(await sess.pushAudio(wav.samples.subarray(at, at + 3200), wav.sampleRate));
    }
    collect(await sess.end());

    const allEvents = [...latest.values()];
    const pronConfirmed = allEvents
      .filter((e) => !MEMORIZATION.has(e.errorClass) && e.state === 'confirmed')
      .map((e) => ({
        at: key(e.location),
        errorClass: e.errorClass,
        confidence: +e.confidence.toFixed(3),
        expected: e.expected,
        observed: e.observed,
      }));
    const pronUncertain = allEvents
      .filter((e) => !MEMORIZATION.has(e.errorClass) && e.state === 'uncertain')
      .map((e) => ({
        at: key(e.location),
        errorClass: e.errorClass,
        confidence: +e.confidence.toFixed(3),
      }));
    const memConfirmed = allEvents
      .filter((e) => MEMORIZATION.has(e.errorClass) && e.state === 'confirmed')
      .map((e) => ({ at: key(e.location), errorClass: e.errorClass }));

    const wordsInPassage = passage
      ? refV3.words.filter(
          (w) => w.end > w.start && w.surah === passage.surah && w.ayah >= passage.fromAyah && w.ayah <= passage.toAyah,
        ).length
      : (c.words || 0);

    const normSite = normalizeSite(c);
    const judgeInfo = lookupJudge(judgeIndex, c);
    const expClasses = expectedErrorClasses(values.kind, c);
    outCases.push({
      id: c.id,
      kind: c.kind || c.type || (c.pair ? 'pair' : 'studio'),
      subtype: c.subtype || null,
      split: c.split || 'dev',
      speaker: c.reciter || c.readId || c.speaker || 'unknown',
      pair: c.pair || c.pairId || null,
      site: normSite,
      siteKey: wordKey(normSite),
      expectedClasses: expClasses,
      audible: judgeInfo.audible,
      hearsSwap: judgeInfo.hearsSwap,
      maddClass: c.maddClass || c.class || null,
      durationS: +durationS.toFixed(3),
      words: wordsInPassage,
      locked: lockedCount > 0,
      pronConfirmed,
      pronUncertain,
      memConfirmed,
    });
  }

  return {
    schema: 'tilawa.v6.stage0b-pron-shard/2',
    shippedVersion: shippedPkg.version,
    kind: values.kind,
    tier: values.tier,
    modelSha,
    verifierSha,
    shard,
    shards,
    cases: outCases,
  };
}

async function runParallelSuite() {
  const casesDoc = JSON.parse(readFileSync(resolve(values.cases), 'utf8'));
  const allTrials = Array.isArray(casesDoc) ? casesDoc : (casesDoc.trials || casesDoc.cases || []);
  const mine = allTrials.filter((_, i) => i % shards === shard);
  const engine = sdk.createEngine({ reference: refV3, model, phrases });
  const outTrials = [];

  for (const t of mine) {
    const wavPath = resolve(t.wavPath);
    if (!existsSync(wavPath)) {
      outTrials.push({ id: t.id, missingAudio: true });
      continue;
    }
    const wav = sdk.decodeWav(readFileSync(wavPath));
    const ep = t.expectedPassage;
    const passage = ep.surah != null
      ? { surah: Number(ep.surah), fromAyah: Number(ep.fromAyah), toAyah: Number(ep.toAyah) }
      : { surah: Number(ep.from.surah), fromAyah: Number(ep.from.ayah), toAyah: Number(ep.to.ayah) };
    const sess = engine.startMemorization(passage, { pronunciation: true });
    const latest = new Map();
    let lockedCount = 0;
    const collect = (evs) => {
      for (const e of evs) {
        if (e.type === 'position' && e.state === 'locked') lockedCount++;
        if (e.type === 'checker') latest.set(e.id, e);
      }
    };
    for (let at = 0; at < wav.samples.length; at += 3200) {
      collect(await sess.pushAudio(wav.samples.subarray(at, at + 3200), wav.sampleRate));
    }
    collect(await sess.end());
    const allEvents = [...latest.values()];
    const confirmed = allEvents
      .filter((e) => e.state === 'confirmed')
      .map((e) => ({ at: key(e.location), errorClass: e.errorClass, confidence: +e.confidence.toFixed(3) }));
    const uncertain = allEvents
      .filter((e) => e.state === 'uncertain')
      .map((e) => ({ at: key(e.location), errorClass: e.errorClass, confidence: +e.confidence.toFixed(3) }));
    outTrials.push({
      id: t.id,
      pairId: t.pairId,
      category: t.category,
      arm: t.arm, // "A_on_A" | "B_on_B" | "A_on_B" | "B_on_A" | "null_diff_verse" | "muted"
      speaker: t.speaker,
      targetSite: t.targetSite, // "s:a:w" or null for pass arms
      expectedClasses: t.expectedClasses || [],
      locked: lockedCount > 0,
      confirmed,
      uncertain,
    });
  }
  return {
    schema: 'tilawa.v6.parallel-shard/1',
    engine: `shipped-v5-${values.tier}`,
    shippedVersion: shippedPkg.version,
    modelSha,
    verifierSha,
    shard,
    shards,
    trials: outTrials,
  };
}

let output;
try {
  if (values.suite === 'lab-practice') {
    output = await runLabPractice();
  } else if (values.suite === 'pron-dev') {
    output = await runPronDev();
  } else if (values.suite === 'parallel') {
    output = await runParallelSuite();
  } else {
    throw new Error(`Unknown --suite ${values.suite}`);
  }
} finally {
  await model.backend.release();
  if (model.wordVerifier) await model.wordVerifier.release();
}

mkdirSync(dirname(resolve(values.out)), { recursive: true });
writeFileSync(resolve(values.out), JSON.stringify(output, null, 1) + '\n');
console.log(`Wrote ${values.out}`);
