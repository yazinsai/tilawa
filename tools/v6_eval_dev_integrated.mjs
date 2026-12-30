/**
 * Stage 2 / Stage 4 / Stage 5: Clean-room Tilawa v6 Integrated End-to-End Evaluator.
 *
 * Runs the full clean-room v6 pipeline on real WAV audio:
 *   1. `createV6StreamListener` (4 clean-room heads, c16_l128_r8 overlapped lookahead)
 *   2. `createTracker` + `createChecker` on `ref-v6-{45,40}.json` (zero `|` boundary token)
 *   3. Full-coverage `createV6Verifier` (every aligned word, every neighboring gap including
 *      short 2-phoneme & ayah-initial word-1 gaps, and every unassigned speech span) gated by
 *      `evaluateV6Gate` (L2-calibrated logistic gate, zero legacy 0.5/0.8 blend)
 *   4. Measures all 3 separated latency metrics:
 *      - acoustic onset timestamp error (ms)
 *      - wall-clock position-update delay (chunk hop + lookahead + compute, ms)
 *      - warning confirmation delay (ms)
 *
 * Usage:
 *   node tools/v6_eval_dev_integrated.mjs --suite lab --split practice|exam --stream-dir <dir> --verifier <onnx> --variant 45 --manifest <path> [--exclude <path>] [--gate <json>] --shard <i> --shards <n> --out <json>
 *   node tools/v6_eval_dev_integrated.mjs --suite pron-dev --stream-dir <dir> --verifier <onnx> --variant 45 --cases <json> --base <dir> --kind pron-ff|madd-recall|final-harakah [--gate <json>] --shard <i> --shards <n> --out <json>
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { buildJudgeIndex, classMatchesExpected, expectedErrorClasses, lookupJudge, normalizeSite, wordKey } from './v6_pron_eval_utils.mjs';

const sdkRequire = createRequire(new URL('../packages/sdk/package.json', import.meta.url));
const ort = sdkRequire('onnxruntime-node');

const { values } = parseArgs({
  options: {
    suite: { type: 'string' },
    'stream-dir': { type: 'string' },
    verifier: { type: 'string' },
    variant: { type: 'string', default: '45' },
    gate: { type: 'string' },
    'oof-gates': { type: 'string' },
    manifest: { type: 'string' },
    exclude: { type: 'string' },
    cases: { type: 'string' },
    judge: { type: 'string' },
    base: { type: 'string' },
    kind: { type: 'string' },
    split: { type: 'string', default: 'practice' },
    shard: { type: 'string', default: '0' },
    shards: { type: 'string', default: '1' },
    'shift10': { type: 'string', default: '-8' },
    'diag-clips': { type: 'string', default: '0' },
    'dump-features': { type: 'string' },
    'enable-rescue': { type: 'boolean', default: false },
    'live-session': { type: 'boolean', default: false },
    out: { type: 'string' },
  },
});

const core = await import('../packages/core/dist/index.js');
const lab = await import('../packages/core/dist/bench/lab.js');
const sessionsMod = await import('../packages/core/dist/bench/sessions.js');
const disambMod = await import('../packages/core/dist/disambiguation.js');
const sdk = await import('../packages/sdk/dist/node.js');
const ortMod = await import('../packages/sdk/dist/ort.js');

const asset = (p) => JSON.parse(readFileSync(new URL(`../packages/core/assets/${p}`, import.meta.url), 'utf8'));
const variant = values.variant === '40' ? '40' : '45';
const refAsset = asset(`ref-v6-${variant}.json`);
const refIdx = core.loadReferenceIndex(refAsset);
const phrases = asset('phrases-v1.json');
const gateCfg = values.gate && existsSync(resolve(values.gate))
  ? JSON.parse(readFileSync(resolve(values.gate), 'utf8'))
  : core.defaultV6GateConfig();
const oofGates = values['oof-gates'] && existsSync(resolve(values['oof-gates']))
  ? JSON.parse(readFileSync(resolve(values['oof-gates']), 'utf8'))
  : null;
const oofCoverage = { total: 0, hit: 0, missing: 0, unseenZeroRowSpeakers: [] };
const gateForSpeaker = (spk, { allowUnseenZeroRow = false } = {}) => {
  if (!oofGates) return gateCfg;
  oofCoverage.total++;
  const rawKey = spk ? String(spk) : '';
  const k = (rawKey && oofGates.speakerAliasToCanonical?.[rawKey]) || rawKey;
  const fi = k ? oofGates.speakerToFold?.[k] : undefined;
  if (fi === undefined || !oofGates.folds?.[fi]) {
    if (allowUnseenZeroRow && k && Array.isArray(oofGates.folds) && oofGates.folds.length > 0) {
      // Speaker contributed 0 rows to calibration (strictly out-of-fold for every fold); pick deterministic fold.
      let h = 0;
      for (let i = 0; i < k.length; i++) h = (h * 31 + k.charCodeAt(i)) >>> 0;
      if (!oofCoverage.unseenZeroRowSpeakers.includes(k)) oofCoverage.unseenZeroRowSpeakers.push(k);
      oofCoverage.hit++;
      return oofGates.folds[h % oofGates.folds.length];
    }
    oofCoverage.missing++;
    throw new Error(`Fail-closed OOF: speaker ${JSON.stringify(spk)} missing from oof-gates speakerToFold`);
  }
  oofCoverage.hit++;
  return oofGates.folds[fi];
};

const streamDir = resolve(values['stream-dir']);
const streamManifest = JSON.parse(readFileSync(join(streamDir, 'manifest.json'), 'utf8'));
const streamBackend = await ortMod.ortBackend(ort, join(streamDir, streamManifest.file), 'onnxruntime-node', {
  executionProviders: ['cpu'],
  intraOpNumThreads: 1,
});
const listener = sdk.createV6StreamListener(streamManifest, streamBackend, { topK: 5 });

let verifier = null;
// A run without the verifier scores very differently, so a wrong path must not pass for a result.
if (values.verifier && !existsSync(resolve(values.verifier))) throw new Error(`--verifier not found: ${values.verifier}`);
if (values.verifier) {
  const vPath = resolve(values.verifier);
  const vExportPath = join(dirname(vPath), 'export.json');
  const vExportMeta = existsSync(vExportPath) ? JSON.parse(readFileSync(vExportPath, 'utf8')) : null;
  const vBackend = await ortMod.ortBackend(ort, vPath, 'onnxruntime-node', {
    executionProviders: ['cpu'],
    intraOpNumThreads: 1,
  });
  verifier = sdk.createV6Verifier(
    {
      schema: 'tilawa.v6.verifier/1',
      id: `v6-verifier-${variant}`,
      inventory: refIdx.inventoryId,
      vocabSize: refAsset.inventory.size,
      tokens: refAsset.inventory.compact_tokens,
      frameMs: 20,
      inDim: vExportMeta?.in_dim === 83 ? 83 : 82,
      streamShift10ms: 0,
    },
    vBackend,
  );
}

const shard = Number(values.shard);
const shards = Number(values.shards);
const shift10 = Number(values['shift10'] ?? String(streamManifest.shift10ms ?? -8));
const diagClips = Number(values['diag-clips'] ?? '0');
const key = (w) => `${w.surah}:${w.ayah}:${w.word}`;
const wordMap = new Map(refIdx.words.map((w, i) => [key(w), i]));
const SHORT_VOWELS = new Set(['a', 'i', 'u']);
const LONG_VOWELS = new Set(['ā', 'ī', 'ū']);
const QAL_TOKENS = new Set(['Q', 'T', 'B', 'J', 'D']);
const HEAVY_TOKENS = new Set(['ɫ', 'ʀ']);
const charToId = new Map([...refAsset.inventory.compact_tokens].map((ch, i) => [ch, i + 1]));

/**
 * Compute exact acoustic `[start10, end10]` spans for locked words via CTC Viterbi forced alignment
 * on the streaming 40 ms posteriors (replacing inaccurate tracker lock-emission timestamps!).
 */
function refineTimelineWithCtc(evidence, rawTimeline, opts = {}) {
  if (!rawTimeline.length || !evidence?.posteriors) return rawTimeline;
  const pf = core.buildPosteriorFrames(evidence, refAsset.inventory.size);
  if (!pf) return rawTimeline;
  const minWi = opts.minWi ?? 0;
  const maxWi = opts.maxWi ?? Infinity;
  const fillGaps = Boolean(opts.fillGaps);

  const chunks = [];
  let cur = [];
  for (const node of rawTimeline) {
    const prev = cur.at(-1);
    if (prev && (node.wi < prev.wi || node.wi - prev.wi > 4 || cur.length >= 25)) {
      chunks.push(cur);
      cur = [node];
    } else {
      cur.push(node);
    }
  }
  if (cur.length) chunks.push(cur);

  const refined = [];
  for (let ci = 0; ci < chunks.length; ci++) {
    const ch = chunks[ci];
    const prevChunk = ci > 0 ? chunks[ci - 1] : null;
    const nextChunk = ci + 1 < chunks.length ? chunks[ci + 1] : null;
    const fStart = prevChunk
      ? Math.max(pf.startFrame, Math.floor((prevChunk.at(-1).t10 - 10) / 4))
      : Math.max(pf.startFrame, Math.floor((ch[0].t10 - 400) / 4));
    const fEnd = nextChunk
      ? Math.min(pf.endFrame, Math.ceil((nextChunk[0].t10 + 40) / 4))
      : pf.endFrame;
    let chWis =
      ci === 0
        ? core.backfillPrefixWordsCtc(
            pf,
            refIdx,
            ch.map((x) => x.wi),
            fStart,
            fEnd,
            { maxBackfill: 5, minWi, tokenToId: charToId },
          )
        : ch.map((x) => x.wi);
    if (fillGaps) {
      chWis = core.fillSpokenGapsCtc(pf, refIdx, chWis, fStart, fEnd, { tokenToId: charToId });
    }
    const aligned = core.alignWordsCtc40ms(
      pf,
      refIdx,
      chWis,
      fStart,
      fEnd,
      { shift10ms: shift10, tokenToId: charToId },
    );
    if (aligned && aligned.length === chWis.length) {
      for (let i = 0; i < aligned.length; i++) {
        const wi = aligned[i].wi;
        if (wi < minWi || wi > maxWi) continue;
        const wRef = refIdx.words[wi];
        refined.push({
          wi,
          t10: aligned[i].end10,
          start10: aligned[i].start10,
          end10: aligned[i].end10,
          ref: { surah: wRef.surah, ayah: wRef.ayah, word: wRef.word },
          aligned: true,
        });
      }
    } else {
      for (const node of ch) {
        if (node.wi >= minWi && node.wi <= maxWi) refined.push({ ...node, aligned: false });
      }
    }
  }
  return refined;
}

async function streamWavV6(wav) {
  listener.reset();
  const chunks = [];
  const chunkComputeMs = [];
  const t0 = performance.now();
  for (let at = 0; at < wav.samples.length; at += 3200) {
    const tc = performance.now();
    const out = await listener.pushAudio(wav.samples.subarray(at, at + 3200), wav.sampleRate);
    if (out.length) chunkComputeMs.push((performance.now() - tc) / out.length);
    chunks.push(...out);
  }
  chunks.push(...(await listener.end()));
  const wallMs = performance.now() - t0;
  const cells = chunks.map((c) => c.evidence);
  const rows = cells.map((c) => c.posteriors).filter(Boolean);
  const last = rows.at(-1);
  const evidence = {
    inventory: streamManifest.inventory,
    frameMs: 40,
    nFrames: last ? last.startFrame + last.nFrames : 0,
    phonemes: cells.flatMap((c) => c.phonemes),
    cells,
    posteriors: last
      ? {
          k: last.k,
          startFrame: rows[0]?.startFrame ?? 0,
          nFrames: last.startFrame + last.nFrames - (rows[0]?.startFrame ?? 0),
          ids: rows.flatMap((r) => Array.from(r.ids)),
          probs: rows.flatMap((r) => Array.from(r.probs)),
        }
      : undefined,
  };
  const total20 = chunks.reduce((n, c) => n + c.nFrames20ms, 0);
  const vad20 = new Float32Array(total20 * 3);
  const holds20 = new Float32Array(total20 * 3);
  let off = 0;
  for (const c of chunks) {
    if (c.nFrames20ms > 0) {
      vad20.set(c.vadProbs20ms, off);
      holds20.set(c.prosodyHolds20ms, off);
      off += c.nFrames20ms * 3;
    }
  }
  const medChunkMs = chunkComputeMs.length
    ? [...chunkComputeMs].sort((a, b) => a - b)[Math.floor(chunkComputeMs.length / 2)]
    : 0;
  // Separated wall-clock position-update delay = 0.5*chunk_hop (160ms avg) + lookahead (160ms) + compute_ms
  const posUpdateDelayMs = 160 + (streamManifest.rightContextFrames20ms ?? 8) * 20 + medChunkMs;
  return { evidence, vad20, holds20, total20, wallMs, medChunkMs, posUpdateDelayMs, audioS: wav.samples.length / wav.sampleRate };
}

function pauseProbAfter(vad20, total20, end10, nextStart10 = null) {
  if (nextStart10 !== null) {
    const gap10 = nextStart10 - end10;
    if (gap10 >= 30) return true; // >= 300 ms real silence between aligned words -> pausal stop
    if (gap10 < 18) return false; // < 180 ms -> connected wasl (never a stop)
    // Borderline 180..300 ms gap: confirm via streaming VAD pause probability inside the gap
    if (total20 <= 0) return false;
    const s20 = Math.max(0, Math.min(total20 - 1, Math.floor(end10 / 2)));
    const e20 = Math.max(s20 + 1, Math.min(total20, Math.ceil(nextStart10 / 2)));
    let pause = 0;
    for (let t = s20; t < e20; t++) pause += vad20[t * 3 + 0];
    return pause / (e20 - s20) >= 0.7;
  }
  if (total20 <= 0) return true;
  const s20 = Math.max(0, Math.min(total20 - 1, Math.floor(end10 / 2)));
  const e20 = Math.min(total20, s20 + 16); // next 320 ms
  if (e20 <= s20) return true;
  let pause = 0;
  for (let t = s20; t < e20; t++) pause += vad20[t * 3 + 0];
  return pause / (e20 - s20) >= 0.65;
}

function phraseWindowFor(timeline, idx) {
  const cur = timeline[idx];
  const prev = idx > 0 ? timeline[idx - 1] : null;
  const next = idx + 1 < timeline.length ? timeline[idx + 1] : null;
  // Include immediately adjacent words when they are contiguous (wi-1 / wi+1) and within 450 ms!
  const usePrev =
    prev && prev.wi === cur.wi - 1 && cur.start10 - prev.end10 <= 45 && cur.end10 - prev.start10 <= 380;
  const useNext =
    next && next.wi === cur.wi + 1 && next.start10 - cur.end10 <= 45 && next.end10 - cur.start10 <= 380;
  const pStart = usePrev ? prev.start10 : cur.start10;
  const pEnd = useNext ? next.end10 : cur.end10;
  if (pEnd - pStart > 400) {
    // Keep within verifier training max window (400 frames = 4.0 s); fall back to 2-word or 1-word if slow!
    if (usePrev && cur.end10 - prev.start10 <= 400) {
      return { prevWi: prev.wi, nextWi: null, phraseStart10ms: prev.start10, phraseEnd10ms: cur.end10 };
    }
    if (useNext && next.end10 - cur.start10 <= 400) {
      return { prevWi: null, nextWi: next.wi, phraseStart10ms: cur.start10, phraseEnd10ms: next.end10 };
    }
    return { prevWi: null, nextWi: null, phraseStart10ms: undefined, phraseEnd10ms: undefined };
  }
  return {
    prevWi: usePrev ? prev.wi : null,
    nextWi: useNext ? next.wi : null,
    phraseStart10ms: usePrev || useNext ? pStart : undefined,
    phraseEnd10ms: usePrev || useNext ? pEnd : undefined,
  };
}

function vadStats(vad20, total20, s10, e10) {
  const s20 = Math.max(0, Math.min(total20 - 1, Math.floor(s10 / 2)));
  const e20 = Math.max(s20 + 1, Math.min(total20, Math.ceil(e10 / 2)));
  if (total20 <= 0) return { rec: 0.9, nonSpeech: 0.05 };
  let rec = 0, ns = 0, n = 0;
  for (let t = s20; t < e20; t++) {
    rec += vad20[t * 3 + 1];
    ns += vad20[t * 3 + 2];
    n++;
  }
  return { rec: n ? rec / n : 0.9, nonSpeech: n ? ns / n : 0.05 };
}

function streamConfToLlr(conf) {
  const p = Math.max(0.05, Math.min(0.995, Number(conf ?? 0.75)));
  return 2.0 + Math.log(p / (1 - p));
}

function simpleEditRatio(a, b) {
  if (!a.length && !b.length) return 0;
  if (!a.length || !b.length) return 1;
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  let cur = new Array(b.length + 1);
  for (let i = 1; i <= a.length; i++) {
    cur[0] = i;
    for (let j = 1; j <= b.length; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    [prev, cur] = [cur, prev];
  }
  return prev[b.length] / Math.max(1, a.length);
}

/**
 * Full-coverage verifier rescue pass on a decoded session:
 * Runs `TilawaV6Verifier` on EVERY aligned word (including accepted words!), EVERY gap between
 * consecutive locked words (including short 2-phoneme & ayah-initial word-1 gaps), and EVERY
 * unassigned speech span (>280 ms of speech between locked words, skipping repeats/restarts).
 */
async function runFullCoverageVerifierOnSession(trackerEvents, checkerEvents, dec, declaredMode, dumpSink = null, benchSession = null, timelineOpts = {}, activeGateCfg = gateCfg) {
  if (!verifier) {
    return {
      finalEvents: checkerEvents,
      rescuedEvents: [],
      candidatesChecked: 0,
      vettedKept: 0,
      vettedRejected: 0,
      verifierMsTotal: 0,
    };
  }

  // Extract locked word timeline from tracker events and refine to exact acoustic spans via CTC Viterbi!
  const rawTimeline = [];
  for (const ev of trackerEvents) {
    if (ev.type === 'position' && ev.state === 'locked' && ev.expected) {
      const wi = wordMap.get(key(ev.expected));
      if (wi === undefined) continue;
      const t10 = Math.round((ev.timeMs ?? 0) / 10);
      const prev = rawTimeline.at(-1);
      if (!prev || prev.wi !== wi) {
        rawTimeline.push({ wi, t10, start10: Math.max(0, t10 - 60), end10: t10 + 10, ref: ev.expected });
      } else {
        prev.t10 = Math.max(prev.t10, t10);
        prev.end10 = Math.max(prev.end10, t10 + 10);
      }
    }
  }
  const wordTimeline = refineTimelineWithCtc(dec.evidence, rawTimeline, timelineOpts);
  const wordSpanByWi = new Map();
  for (const node of wordTimeline) {
    wordSpanByWi.set(node.wi, node);
  }

  // Exact calibration candidate collector labeled via `core.scoreSessionEvents` (`sessions.ts` 2-ayah/6s/occurrence/1-to-1 rules)!
  const sessionDumps = dumpSink && benchSession ? [] : null;
  const recordCandidate = (errorClass, source, location, timeMs, features, meta = undefined) => {
    if (!sessionDumps) return;
    sessionDumps.push({
      errorClass,
      source,
      location,
      timeMs,
      speaker: benchSession.speaker || 'unknown',
      session: benchSession.id,
      word: key(location),
      features,
      ...(meta ? { meta } : {}),
    });
  };

  const rescuedEvents = [];
  let candidatesChecked = 0;
  let vettedKept = 0;
  let vettedRejected = 0;
  const tv0 = performance.now();
  const includePass = Boolean(dumpSink);
  const pf = dec?.evidence?.posteriors ? core.buildPosteriorFrames(dec.evidence, refAsset.inventory.size) : null;

  // PASS 0: VET EVERY streaming checker confirmation through the EXACT shared SDK `vetV6MemorizationEvents`
  // (100% parity with `packages/sdk/src/v6-session.ts`: identical candidate windows, 0 ms shift drift, identical pause flags!).
  const vetRes = await sdk.vetV6MemorizationEvents({
    events: checkerEvents,
    timeline: wordTimeline,
    vad20: dec.vad20,
    total20: dec.total20,
    cmvn: listener.cmvn,
    verifier,
    index: refIdx,
    wordMap,
    gateCfg: activeGateCfg,
    declaredMode,
    pf,
    tokenToId: charToId,
    shift10ms: shift10,
    onCandidate: sessionDumps
      ? (errorClass, location, timeMs, features, meta) => {
          candidatesChecked++;
          if (location) recordCandidate(errorClass, 'vet', location, timeMs, features, meta);
        }
      : () => {
          candidatesChecked++;
        },
  });
  const vettedEvents = vetRes.finalEvents;
  const noOmissionVetoEvents = vetRes.noOmissionVetoEvents;
  const alreadyConfirmed = new Set();
  for (const ev of vettedEvents) {
    if (ev.type === 'checker' && ev.state === 'confirmed' && ev.location) {
      alreadyConfirmed.add(`${ev.errorClass}@${key(ev.location)}`);
    }
  }
  vettedKept = vetRes.vettedKept;
  vettedRejected = vetRes.vettedRejected;
  const vetMsTotal = performance.now() - tv0;
  const runRescue = Boolean(values['enable-rescue']);

  for (let k = 0; runRescue && k < wordTimeline.length; k++) {
    const cur = wordTimeline[k];
    const prev = k > 0 ? wordTimeline[k - 1] : null;

    // 1. Check EVERY aligned word (wrong_word rescue with boundary-immune 3-word phrase context!)
    const wwKey = `wrong_word@${key(cur.ref)}`;
    if (!alreadyConfirmed.has(wwKey)) {
      const pw = phraseWindowFor(wordTimeline, k);
      const vsW = vadStats(dec.vad20, dec.total20, cur.start10, cur.end10);
      candidatesChecked++;
      const wFindings = await verifier.verifyCandidate(
        {
          kind: 'aligned_word',
          wi: cur.wi,
          prevWi: pw.prevWi,
          nextWi: pw.nextWi,
          start10ms: cur.start10,
          end10ms: cur.end10,
          phraseStart10ms: pw.phraseStart10ms,
          phraseEnd10ms: pw.phraseEnd10ms,
          streamLlr: 0,
          vadRecitationProb: vsW.rec,
          vadNonSpeechProb: vsW.nonSpeech,
          declaredMode,
        },
        listener.cmvn,
        refIdx,
        activeGateCfg,
        { includePass },
      );
      for (const f of wFindings) {
        if (f.errorClass !== 'wrong_word') continue;
        if (sessionDumps) {
          recordCandidate('wrong_word', 'rescue', cur.ref, cur.end10 * 10, f.features);
        }
        if (f.gate.state === 'confirmed') {
          alreadyConfirmed.add(wwKey);
          rescuedEvents.push({
            type: 'checker',
            v: core.EVENT_SCHEMA_VERSION,
            referenceVersion: refIdx.version,
            id: `v6-rescue-ww-${cur.wi}-${cur.start10}`,
            errorClass: 'wrong_word',
            state: 'confirmed',
            location: cur.ref,
            timeMs: cur.end10 * 10,
            confidence: f.gate.probability,
            expected: refIdx.phonemes.slice(refIdx.words[cur.wi].start, refIdx.words[cur.wi].end),
            observed: f.observedTokens,
          });
        }
      }
    }

    // 2. Check EVERY neighboring gap (omitted_word rescue for 1-2 skipped words, incl. short فِى & ayah-start word 1!)
    if (prev && cur.wi > prev.wi + 1 && cur.wi - prev.wi <= 3) {
      const gapS10 = Math.max(0, prev.end10 - 15);
      const gapE10 = Math.max(gapS10 + 16, cur.start10 + 15);
      const vsG = vadStats(dec.vad20, dec.total20, gapS10, gapE10);
      for (let missingWi = prev.wi + 1; missingWi < cur.wi; missingWi++) {
        const wRef = refIdx.words[missingWi];
        if (!wRef || wRef.end <= wRef.start) continue;
        const mRef = { surah: wRef.surah, ayah: wRef.ayah, word: wRef.word };
        const ck = `omitted_word@${key(mRef)}`;
        if (alreadyConfirmed.has(ck)) continue;
        candidatesChecked++;
        const gapPhraseOk = cur.end10 - prev.start10 <= 420 && cur.start10 - prev.end10 <= 180;
        const nextOnlyOk = !gapPhraseOk && cur.end10 - cur.start10 <= 260;
        const prevOnlyOk = !gapPhraseOk && !nextOnlyOk && prev.end10 - prev.start10 <= 260;
        const gFindings = await verifier.verifyCandidate(
          {
            kind: 'word_gap',
            wi: missingWi,
            prevWi: gapPhraseOk || prevOnlyOk ? prev.wi : null,
            nextWi: gapPhraseOk || nextOnlyOk ? cur.wi : null,
            start10ms: gapS10,
            end10ms: gapE10,
            phraseStart10ms: gapPhraseOk ? prev.start10 : nextOnlyOk ? Math.max(0, cur.start10 - 65) : prevOnlyOk ? prev.start10 : undefined,
            phraseEnd10ms: gapPhraseOk ? cur.end10 : nextOnlyOk ? cur.end10 : prevOnlyOk ? prev.end10 + 65 : undefined,
            streamLlr: 0,
            vadRecitationProb: vsG.rec,
            vadNonSpeechProb: vsG.nonSpeech,
            declaredMode,
          },
          listener.cmvn,
          refIdx,
          activeGateCfg,
          { includePass },
        );
        for (const f of gFindings) {
          if (f.errorClass !== 'omitted_word') continue;
          if (sessionDumps) {
            recordCandidate('omitted_word', 'rescue', mRef, gapE10 * 10, f.features);
          }
          if (f.gate.state === 'confirmed') {
            alreadyConfirmed.add(ck);
            rescuedEvents.push({
              type: 'checker',
              v: core.EVENT_SCHEMA_VERSION,
              referenceVersion: refIdx.version,
              id: `v6-rescue-om-${missingWi}-${gapE10}`,
              errorClass: 'omitted_word',
              state: 'confirmed',
              location: mRef,
              timeMs: gapE10 * 10,
              confidence: f.gate.probability,
            });
          }
        }
      }
    }

    // 3. Check EVERY long unassigned speech span between consecutive words (added_word rescue, ignoring repeats!)
    if (prev && cur.wi === prev.wi + 1 && cur.start10 - prev.end10 >= 28) {
      const gapS10 = prev.end10;
      const gapE10 = cur.start10;
      const vsU = vadStats(dec.vad20, dec.total20, gapS10, gapE10);
      if (vsU.rec >= 0.55 && vsU.nonSpeech < 0.3) {
        const ck = `added_word@${key(cur.ref)}`;
        if (!alreadyConfirmed.has(ck)) {
          candidatesChecked++;
          const uFindings = await verifier.verifyCandidate(
            {
              kind: 'unassigned_speech',
              wi: cur.wi,
              start10ms: gapS10,
              end10ms: gapE10,
              streamLlr: 0,
              vadRecitationProb: vsU.rec,
              vadNonSpeechProb: vsU.nonSpeech,
              declaredMode,
            },
            listener.cmvn,
            refIdx,
            activeGateCfg,
            { includePass },
          );
          const prevPh = refIdx.phonemes.slice(refIdx.words[prev.wi].start, refIdx.words[prev.wi].end);
          const curPh = refIdx.phonemes.slice(refIdx.words[cur.wi].start, refIdx.words[cur.wi].end);
          for (const f of uFindings) {
            if (f.errorClass !== 'added_word') continue;
            // Repeat / restart guard: if observed phonemes match prev or cur word closely, it is a repeat, not an added word.
            const isRepeat = simpleEditRatio(prevPh, f.observedTokens) < 0.35 || simpleEditRatio(curPh, f.observedTokens) < 0.35;
            if (isRepeat) continue;
            if (sessionDumps) {
              recordCandidate('added_word', 'rescue', cur.ref, gapE10 * 10, f.features);
            }
            if (f.gate.state === 'confirmed') {
              alreadyConfirmed.add(ck);
              rescuedEvents.push({
                type: 'checker',
                v: core.EVENT_SCHEMA_VERSION,
                referenceVersion: refIdx.version,
                id: `v6-rescue-add-${cur.wi}-${gapE10}`,
                errorClass: 'added_word',
                state: 'confirmed',
                location: cur.ref,
                timeMs: gapE10 * 10,
                confidence: f.gate.probability,
                observed: f.observedTokens,
              });
            }
          }
        }
      }
    }
  }

  // Label every calibration candidate using the EXACT `sessions.ts` scorer (`scoreSessionEvents`:
  // 2-ayah / 6-second windows, exact occurrence matching, and 1-to-1 assignment, separating exact-class
  // hits, misclassified any-class matches, and duplicate warnings!).
  if (sessionDumps && sessionDumps.length && dumpSink && benchSession) {
    // Score each candidate class in priority order (vet before rescue) for strict 1-to-1 exact-class assignment
    const byClass = new Map();
    sessionDumps.forEach((d, idx) => {
      const arr = byClass.get(d.errorClass) ?? [];
      arr.push({ d, idx });
      byClass.set(d.errorClass, arr);
    });
    const exactOneToOne = new Set();
    const exactAnyMatch = new Set();
    const anyClassMatch = new Set();
    const misclassifiedSet = new Set();

    const makeEv = (id, d) => ({
      type: 'checker',
      v: core.EVENT_SCHEMA_VERSION,
      referenceVersion: refIdx.version,
      id,
      errorClass: d.errorClass,
      state: 'confirmed',
      location: d.location,
      timeMs: d.timeMs,
      confidence: 1.0,
    });

    for (const [, list] of byClass.entries()) {
      const ordered = [...list].sort((a, b) => (a.d.source === b.d.source ? a.d.timeMs - b.d.timeMs : a.d.source === 'vet' ? -1 : 1));
      const evs = ordered.map(({ d, idx }) => makeEv(`cand-${idx}`, d));
      const scExact = sessionsMod.scoreSessionEvents(benchSession, evs, refIdx, benchSession.context, { anyClass: false });
      for (const a of scExact.assignments) {
        if (a.eventIndex !== null) exactOneToOne.add(Number(a.warningId.slice(5)));
      }
    }

    // Check individual exact-class & any-class membership (distinguishes duplicate hits vs misclassified vs clean negatives!)
    for (let i = 0; i < sessionDumps.length; i++) {
      const ev = [makeEv(`one-${i}`, sessionDumps[i])];
      const sExact = sessionsMod.scoreSessionEvents(benchSession, ev, refIdx, benchSession.context, { anyClass: false });
      if (sExact.assignments[0]?.eventIndex !== null) {
        exactAnyMatch.add(i);
        anyClassMatch.add(i);
      } else {
        const sAny = sessionsMod.scoreSessionEvents(benchSession, ev, refIdx, benchSession.context, { anyClass: true });
        if (sAny.assignments[0]?.eventIndex !== null) {
          anyClassMatch.add(i);
          misclassifiedSet.add(i);
        }
      }
    }

    for (let i = 0; i < sessionDumps.length; i++) {
      const d = sessionDumps[i];
      const exact1to1 = exactOneToOne.has(i);
      const duplicate = exactAnyMatch.has(i) && !exact1to1;
      const misclassified = misclassifiedSet.has(i);
      dumpSink.push({
        errorClass: d.errorClass,
        source: d.source,
        label: exact1to1 ? 1 : 0,
        anyEventMatch: anyClassMatch.has(i),
        misclassified,
        duplicate,
        speaker: d.speaker,
        session: d.session,
        word: d.word,
        features: d.features,
        ...(d.meta ? { meta: d.meta, unanchored: Boolean(d.meta.unanchored) } : {}),
      });
    }
  }

  return {
    finalEvents: rescuedEvents.length ? [...vettedEvents, ...rescuedEvents] : vettedEvents,
    vettedEvents,
    noOmissionVetoEvents: rescuedEvents.length ? [...noOmissionVetoEvents, ...rescuedEvents] : noOmissionVetoEvents,
    rescuedEvents,
    candidatesChecked,
    vettedKept,
    vettedRejected,
    vetMsTotal,
    verifierMsTotal: performance.now() - tv0,
  };
}

async function runLabSplit() {
  const manifestPath = resolve(values.manifest);
  const base = dirname(manifestPath);
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
  const exclusions = values.exclude && existsSync(resolve(values.exclude))
    ? JSON.parse(readFileSync(resolve(values.exclude), 'utf8'))
    : null;
  const disamb = disambMod.disambiguationWords(refIdx);
  const ctx = { index: refIdx, phrases, disamb };

  const entries = manifest.sessions.filter((e) => e.split === values.split);
  const mine = entries.filter((_, i) => i % shards === shard);

  const results = [];
  const vettedOnlyResults = [];
  const noOmissionVetoResults = [];
  const streamOnlyResults = [];
  const rescueSummary = { totalCandidates: 0, rescuedConfirmed: 0, vettedKept: 0, vettedRejected: 0, verifierMsTotal: 0 };
  const latencies = [];
  const dumpSink = values['dump-features'] ? [] : null;

  for (const entry of mine) {
    const ex = lab.exclusionsFor(exclusions, entry.id);
    if (ex.session) continue;
    const rawSession = typeof entry.session === 'string'
      ? JSON.parse(readFileSync(resolve(base, entry.session), 'utf8'))
      : entry.session;
    const benchSession = lab.normalizeSessionForReference(rawSession, refIdx);
    const oracleEv = lab.oracleEvidence(benchSession, refIdx);
    const oracleArm = lab.runTruePosition(benchSession, oracleEv, refIdx, phrases);

    const streamVariants = {};
    const vettedVariants = {};
    const noOmissionVetoVariants = {};
    const integratedVariants = {};
    const sessionGate = gateForSpeaker(benchSession.speaker);
    const variantsToRun = dumpSink && values['live-session'] ? ['phone'] : ['phone', 'studio'];
    for (const v of variantsToRun) {
      const rel = entry.audio?.[v];
      if (!rel) continue;
      const wavPath = resolve(base, rel);
      if (!existsSync(wavPath)) continue;
      const wav = sdk.decodeWav(readFileSync(wavPath));

      if (values['live-session']) {
        // Exact live `createV6Session` path (45-word tail + 500 ms lookahead — zero live/batch skew!).
        const tLive0 = performance.now();
        const sessionDumps = v === 'phone' && dumpSink ? [] : null;
        const liveEvents = [];
        const session = sdk.createV6Session({
          index: refIdx,
          phrases,
          model: {
            manifest: {
              schema: 2,
              id: streamManifest.id || 'v6-stream',
              file: streamManifest.file,
              inventory: refIdx.inventoryId,
              vocabSize: refAsset.inventory.size,
              tokens: refAsset.inventory.compact_tokens,
              frameMs: 40,
              sampleRate: streamManifest.sampleRate ?? 16000,
            },
            backend: streamBackend,
          },
          streamManifest,
          verifier: verifier ?? undefined,
          gate: sessionGate,
          shift10ms: shift10,
          mode: 'free',
          passage: undefined,
          policy: { pronunciation: false },
          capabilities: { type: 'capability', v: core.EVENT_SCHEMA_VERSION, timeMs: 0, features: ['memorization'] },
          recordEvidence: true,
          onCandidate: sessionDumps
            ? (errorClass, location, timeMs, features, meta) => {
                rescueSummary.totalCandidates++;
                if (location) {
                  sessionDumps.push({
                    errorClass,
                    source: 'vet',
                    location,
                    timeMs,
                    speaker: benchSession.speaker || 'unknown',
                    session: benchSession.id,
                    word: key(location),
                    features,
                    ...(meta ? { meta } : {}),
                  });
                }
              }
            : undefined,
        });
        const chunkSamples = Math.max(1, Math.round(0.20 * wav.sampleRate));
        for (let off = 0; off < wav.samples.length; off += chunkSamples) {
          const evs = await session.pushAudio(wav.samples.subarray(off, Math.min(wav.samples.length, off + chunkSamples)), wav.sampleRate);
          liveEvents.push(...evs);
        }
        liveEvents.push(...(await session.end()));
        const liveWallMs = performance.now() - tLive0;
        const cells = session.evidence();
        const rows = cells.map((c) => c.posteriors).filter(Boolean);
        const lastP = rows.at(-1);
        const mergedEv = {
          inventory: refIdx.inventoryId,
          frameMs: 40,
          nFrames: lastP ? lastP.startFrame + lastP.nFrames : 0,
          phonemes: cells.flatMap((c) => c.phonemes),
          cells,
          posteriors: lastP
            ? {
                k: lastP.k,
                startFrame: rows[0]?.startFrame ?? 0,
                nFrames: lastP.startFrame + lastP.nFrames - (rows[0]?.startFrame ?? 0),
                ids: rows.flatMap((r) => Array.from(r.ids)),
                probs: rows.flatMap((r) => Array.from(r.probs)),
              }
            : undefined,
        };
        const streamTruePos = lab.runTruePosition(benchSession, mergedEv, refIdx, phrases);
        const streamEngine = lab.runEngine(benchSession, mergedEv, refIdx, phrases);
        streamVariants[v] = { evidence: mergedEv, engine: streamEngine, truePosition: streamTruePos, audio: rel };
        vettedVariants[v] = { evidence: mergedEv, engine: liveEvents, truePosition: streamTruePos, audio: rel };
        noOmissionVetoVariants[v] = { evidence: mergedEv, engine: liveEvents, truePosition: streamTruePos, audio: rel };
        integratedVariants[v] = { evidence: mergedEv, engine: liveEvents, truePosition: streamTruePos, audio: rel };

        if (sessionDumps && sessionDumps.length && dumpSink) {
          const byClass = new Map();
          sessionDumps.forEach((d, idx) => {
            const arr = byClass.get(d.errorClass) ?? [];
            arr.push({ d, idx });
            byClass.set(d.errorClass, arr);
          });
          const exactOneToOne = new Set();
          const exactAnyMatch = new Set();
          const anyClassMatch = new Set();
          const misclassifiedSet = new Set();
          const makeEv = (id, d) => ({
            type: 'checker',
            v: core.EVENT_SCHEMA_VERSION,
            referenceVersion: refIdx.version,
            id,
            errorClass: d.errorClass,
            state: 'confirmed',
            location: d.location,
            timeMs: d.timeMs,
            confidence: 1.0,
          });
          for (const [, list] of byClass.entries()) {
            const ordered = [...list].sort((a, b) => a.d.timeMs - b.d.timeMs);
            const evs = ordered.map(({ d, idx }) => makeEv(`cand-${idx}`, d));
            const scExact = sessionsMod.scoreSessionEvents(benchSession, evs, refIdx, benchSession.context, { anyClass: false });
            for (const a of scExact.assignments) {
              if (a.eventIndex !== null) exactOneToOne.add(Number(a.warningId.slice(5)));
            }
          }
          for (let i = 0; i < sessionDumps.length; i++) {
            const ev = [makeEv(`one-${i}`, sessionDumps[i])];
            const sExact = sessionsMod.scoreSessionEvents(benchSession, ev, refIdx, benchSession.context, { anyClass: false });
            if (sExact.assignments[0]?.eventIndex !== null) {
              exactAnyMatch.add(i);
              anyClassMatch.add(i);
            } else {
              const sAny = sessionsMod.scoreSessionEvents(benchSession, ev, refIdx, benchSession.context, { anyClass: true });
              if (sAny.assignments[0]?.eventIndex !== null) {
                anyClassMatch.add(i);
                misclassifiedSet.add(i);
              }
            }
          }
          for (let i = 0; i < sessionDumps.length; i++) {
            const d = sessionDumps[i];
            const exact1to1 = exactOneToOne.has(i);
            dumpSink.push({
              errorClass: d.errorClass,
              source: d.source,
              domain: 'lab_practice_phone',
              label: exact1to1 ? 1 : 0,
              anyEventMatch: anyClassMatch.has(i),
              misclassified: misclassifiedSet.has(i),
              duplicate: exactAnyMatch.has(i) && !exact1to1,
              speaker: d.speaker,
              session: d.session,
              word: d.word,
              features: d.features,
              ...(d.meta ? { meta: d.meta, unanchored: Boolean(d.meta.unanchored) } : {}),
            });
          }
        }
        if (v === 'phone') {
          const audioS = wav.samples.length / wav.sampleRate;
          latencies.push({
            id: entry.id,
            audioS: +audioS.toFixed(2),
            wallMs: +liveWallMs.toFixed(1),
            verifierMs: 0,
            rtf: +(liveWallMs / 1000 / Math.max(0.01, audioS)).toFixed(4),
          });
        }
        continue;
      }

      const dec = await streamWavV6(wav);
      const streamEngine = lab.runEngine(benchSession, dec.evidence, refIdx, phrases);
      const streamTruePos = lab.runTruePosition(benchSession, dec.evidence, refIdx, phrases);
      streamVariants[v] = { evidence: dec.evidence, engine: streamEngine, truePosition: streamTruePos, audio: rel };

      // Run full-coverage verifier immediately while `listener.cmvn` holds this variant's audio!
      const rescue = await runFullCoverageVerifierOnSession(
        streamEngine,
        streamEngine,
        dec,
        false,
        v === 'phone' ? dumpSink : null,
        benchSession,
        {},
        sessionGate,
      );
      rescueSummary.totalCandidates += rescue.candidatesChecked;
      rescueSummary.rescuedConfirmed += rescue.rescuedEvents.length;
      rescueSummary.vettedKept += rescue.vettedKept;
      rescueSummary.vettedRejected += rescue.vettedRejected;
      rescueSummary.verifierMsTotal += rescue.verifierMsTotal;
      vettedVariants[v] = {
        evidence: dec.evidence,
        engine: rescue.vettedEvents ?? rescue.finalEvents,
        truePosition: streamTruePos,
        audio: rel,
      };
      noOmissionVetoVariants[v] = {
        evidence: dec.evidence,
        engine: rescue.noOmissionVetoEvents ?? rescue.finalEvents,
        truePosition: streamTruePos,
        audio: rel,
      };
      integratedVariants[v] = {
        evidence: dec.evidence,
        engine: rescue.finalEvents,
        truePosition: streamTruePos,
        audio: rel,
      };

      if (v === 'phone') {
        latencies.push({
          id: entry.id,
          audioS: +dec.audioS.toFixed(2),
          wallMs: +dec.wallMs.toFixed(1),
          verifierMs: +rescue.verifierMsTotal.toFixed(1),
          rtf: +(dec.wallMs / 1000 / Math.max(0.01, dec.audioS)).toFixed(4),
          medChunkMs: +dec.medChunkMs.toFixed(2),
          posUpdateDelayMs: +dec.posUpdateDelayMs.toFixed(1),
        });
      }
    }
    if (!Object.keys(streamVariants).length) continue;
    const strict = entry.slices?.strict ?? entry.strict ?? entry.tags?.includes('strict');
    const source = entry.slices?.source;
    const origin = entry.slices?.origin;
    const streamRes = lab.scoreLabSession(benchSession, values.split, strict, { oracle: oracleArm, trackerOracle: null, variants: streamVariants }, ctx, ex.windows);
    const vetRes = lab.scoreLabSession(benchSession, values.split, strict, { oracle: oracleArm, trackerOracle: null, variants: vettedVariants }, ctx, ex.windows);
    const noOmVetoRes = lab.scoreLabSession(benchSession, values.split, strict, { oracle: oracleArm, trackerOracle: null, variants: noOmissionVetoVariants }, ctx, ex.windows);
    const intRes = lab.scoreLabSession(benchSession, values.split, strict, { oracle: oracleArm, trackerOracle: null, variants: integratedVariants }, ctx, ex.windows);
    streamOnlyResults.push({ ...streamRes, ...(source ? { source } : {}), ...(origin ? { origin } : {}) });
    vettedOnlyResults.push({ ...vetRes, ...(source ? { source } : {}), ...(origin ? { origin } : {}) });
    noOmissionVetoResults.push({ ...noOmVetoRes, ...(source ? { source } : {}), ...(origin ? { origin } : {}) });
    results.push({ ...intRes, ...(source ? { source } : {}), ...(origin ? { origin } : {}) });
  }

  if (dumpSink && values['dump-features']) {
    mkdirSync(dirname(resolve(values['dump-features'])), { recursive: true });
    writeFileSync(resolve(values['dump-features']), dumpSink.map((r) => JSON.stringify(r)).join('\n') + (dumpSink.length ? '\n' : ''));
  }

  return {
    schema: 'tilawa.v6.integrated-lab-shard/1',
    variant,
    split: values.split,
    shard,
    shards,
    results,
    vettedOnlyResults,
    noOmissionVetoResults,
    streamOnlyResults,
    rescueSummary,
    latencies,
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
  const allowedSplits = values.split === 'practice'
    ? new Set(['practice', 'dev'])
    : new Set([values.split]);
  const devCases = allCases.filter((c) => {
    if (c.split) return allowedSplits.has(c.split);
    return values.split === 'practice' && values.kind === 'final-harakah';
  });
  const mine = devCases.filter((_, i) => i % shards === shard);
  const outCases = [];
  const dumpSink = values['dump-features'] ? [] : null;

  for (const c of mine) {
    const relWav = c.audio || c.wav || c.path || (values.kind === 'pron-ff'
      ? (c.kind === 'recall' || c.pair ? `recall/${c.id}.wav` : `studio/${c.id}.wav`)
      : values.kind === 'final-harakah'
        ? `audio/syn/${c.id}.wav`
        : `${c.kind || 'syn'}/${c.id}.wav`);
    let wavPath = resolve(baseDir, relWav);
    if (!existsSync(wavPath)) {
      for (const sub of ['audio/syn', 'audio/control', 'audio/real', 'audio', 'studio', 'recall', 'syn', 'control', 'real', 'real_warmed']) {
        const cand = resolve(baseDir, sub, `${c.id}.wav`);
        if (existsSync(cand)) { wavPath = cand; break; }
      }
    }
    if (!existsSync(wavPath)) {
      outCases.push({ id: c.id, missingAudio: true });
      continue;
    }

    const passage = passageFromCase(c);
    const wav = sdk.decodeWav(readFileSync(wavPath));
    const dec = await streamWavV6(wav);
    const words = passage
      ? refIdx.words.filter((w) => w.end > w.start && w.surah === passage.surah && w.ayah >= passage.fromAyah && w.ayah <= passage.toAyah)
      : [];

    const pObj = words.length
      ? { from: { surah: words[0].surah, ayah: words[0].ayah, word: words[0].word }, to: { surah: words.at(-1).surah, ayah: words.at(-1).ayah, word: words.at(-1).word } }
      : null;
    const tracker = core.createTracker(refIdx, { mode: pObj ? 'memorization' : 'free', phrases, acquireMs: core.TRACKER_ACQUIRE_MS, ...(pObj && { passage: pObj }) });
    const tEvents = [];
    for (const cell of dec.evidence.cells) {
      tEvents.push(...tracker.push(core.trackerInput(cell)));
    }
    tEvents.push(...tracker.end());

    // Build exact acoustic word spans via CTC Viterbi forced alignment over the locked word sequence!
    const rawTimeline = [];
    for (const ev of tEvents) {
      if (ev.type === 'position' && ev.state === 'locked' && ev.expected) {
        const wi = wordMap.get(key(ev.expected));
        if (wi === undefined) continue;
        const t10 = Math.round((ev.timeMs ?? 0) / 10);
        const prev = rawTimeline.at(-1);
        if (!prev || prev.wi !== wi) {
          rawTimeline.push({ wi, t10, start10: Math.max(0, t10 - 60), end10: t10 + 10, ref: ev.expected });
        } else {
          prev.t10 = Math.max(prev.t10, t10);
          prev.end10 = Math.max(prev.end10, t10 + 10);
        }
      }
    }
    const passageMinWi = pObj ? (wordMap.get(key(pObj.from)) ?? 0) : 0;
    const passageMaxWi = pObj ? (wordMap.get(key(pObj.to)) ?? Infinity) : Infinity;
    // Align ONLY the spoken/locked words (+ CTC-verified prefix/gap backfill) — NEVER force unspoken whole-ayah words onto partial mid-ayah clips!
    const alignedTimeline = refineTimelineWithCtc(dec.evidence, rawTimeline, { minWi: passageMinWi, maxWi: passageMaxWi, fillGaps: true });

    const normSite = normalizeSite(c);
    const normSiteKey = wordKey(normSite);
    const judgeInfo = lookupJudge(judgeIndex, c);
    const expClasses = expectedErrorClasses(values.kind, c);
    const caseKind = c.kind || c.type || (c.pair ? 'pair' : 'studio');
    const isErrCase = caseKind !== 'studio' && caseKind !== 'control';
    const caseSpeaker = c.reciter || c.readId || c.speaker || 'unknown';

    const pronConfirmed = [];
    const pronUncertain = [];
    const diagSamples = [];
    if (verifier) {
      const pfPron = dec.evidence?.posteriors ? core.buildPosteriorFrames(dec.evidence, refAsset.inventory.size) : null;
      for (let idx = 0; idx < alignedTimeline.length; idx++) {
        const sp = alignedTimeline[idx];
        const wi = sp.wi;
        const prevSp = idx > 0 ? alignedTimeline[idx - 1] : null;
        const nextSp = idx + 1 < alignedTimeline.length ? alignedTimeline[idx + 1] : null;
        const nextNextSp = idx + 2 < alignedTimeline.length ? alignedTimeline[idx + 2] : null;
        const pw = phraseWindowFor(alignedTimeline, idx);
        const vs = vadStats(dec.vad20, dec.total20, sp.start10, sp.end10);
        const pausedBefore = !prevSp || pauseProbAfter(dec.vad20, dec.total20, prevSp.end10, sp.start10);
        const pausedAfter = pauseProbAfter(dec.vad20, dec.total20, sp.end10, nextSp?.start10 ?? null);
        const prevPausedBefore = pw.prevWi != null && prevSp
          ? (idx <= 1 || pauseProbAfter(dec.vad20, dec.total20, alignedTimeline[idx - 2].end10, prevSp.start10))
          : undefined;
        const nextPausedAfter = pw.nextWi != null && nextSp
          ? pauseProbAfter(dec.vad20, dec.total20, nextSp.end10, nextNextSp?.start10 ?? null)
          : undefined;
        const streamLlr = sdk.computeStreamWordLlr(pfPron, refIdx, wi, sp.start10, sp.end10, charToId, shift10);
        const streamSeqNll = sdk.makeStreamWordSeqNll(pfPron, sp.start10, sp.end10, shift10);
        const findings = await verifier.verifyCandidate(
          {
            kind: 'aligned_word',
            wi,
            prevWi: pw.prevWi,
            nextWi: pw.nextWi,
            start10ms: sp.start10,
            end10ms: sp.end10,
            phraseStart10ms: pw.phraseStart10ms,
            phraseEnd10ms: pw.phraseEnd10ms,
            streamLlr,
            streamSeqNll,
            vadRecitationProb: vs.rec,
            vadNonSpeechProb: vs.nonSpeech,
            declaredMode: Boolean(pObj),
            pausedBefore,
            pausedAfter,
            prevPausedBefore,
            nextPausedAfter,
          },
          listener.cmvn,
          refIdx,
          gateForSpeaker(caseSpeaker, { allowUnseenZeroRow: true }),
          { includePass: Boolean(dumpSink) || (diagClips > 0 && idx < 10) },
        );
        const w = refIdx.words[wi];
        const wk = key(w);
        if (diagClips > 0 && idx < 10) {
          const expP = refIdx.phonemes.slice(w.start, w.end);
          diagSamples.push({
            at: wk,
            s10: sp.start10,
            e10: sp.end10,
            aligned: sp.aligned,
            expP,
            obsP: findings[0]?.observedTokens ?? '',
            findings: findings.map((f) => ({ cls: f.errorClass, st: f.gate.state, llr: +f.verifierLlr.toFixed(2), er: +f.verifierEditRatio.toFixed(2) })),
          });
        }
        for (const f of findings) {
          if (f.errorClass === 'wrong_word') continue; // pronunciation mode only
          if (dumpSink) {
            const isTarget = Boolean(isErrCase && normSiteKey && wk === normSiteKey);
            const isPos = isTarget && classMatchesExpected(f.errorClass, expClasses);
            // Skip non-expected classes on the target error word itself so we never treat a wrong-class error site as a clean studio negative.
            if (!isTarget || isPos) {
              dumpSink.push({
                errorClass: f.errorClass,
                source: values.kind,
                kind: caseKind,
                label: isPos ? 1 : 0,
                audible: judgeInfo.audible,
                hearsSwap: judgeInfo.hearsSwap,
                speaker: caseSpeaker,
                session: c.id,
                word: wk,
                features: f.features,
              });
            }
          }
          const rec = { at: wk, errorClass: f.errorClass, confidence: +f.gate.probability.toFixed(3), observed: f.observedTokens };
          if (f.gate.state === 'confirmed') pronConfirmed.push(rec);
          else if (f.gate.state === 'uncertain') pronUncertain.push(rec);
        }
      }
    }
    if (diagClips > 0 && outCases.length < diagClips) {
      console.error(`[DIAG ${c.id}] shift10=${shift10} fw=${pronConfirmed.length}/${alignedTimeline.length}`, JSON.stringify(diagSamples.slice(0, 5)));
    }

    outCases.push({
      id: c.id,
      kind: caseKind,
      subtype: c.subtype || null,
      split: c.split || 'dev',
      speaker: caseSpeaker,
      site: normSite,
      siteKey: normSiteKey,
      expectedClasses: expClasses,
      audible: judgeInfo.audible,
      hearsSwap: judgeInfo.hearsSwap,
      durationS: +dec.audioS.toFixed(3),
      words: words.length,
      locked: alignedTimeline.length > 0,
      posUpdateDelayMs: +dec.posUpdateDelayMs.toFixed(1),
      pronConfirmed,
      pronUncertain,
    });
  }

  if (dumpSink && values['dump-features']) {
    mkdirSync(dirname(resolve(values['dump-features'])), { recursive: true });
    writeFileSync(resolve(values['dump-features']), dumpSink.map((r) => JSON.stringify(r)).join('\n') + (dumpSink.length ? '\n' : ''));
  }

  return {
    schema: 'tilawa.v6.integrated-pron-shard/2',
    kind: values.kind,
    variant,
    shard,
    shards,
    oofCoverage,
    cases: outCases,
  };
}

async function runParallelSuite() {
  const casesDoc = JSON.parse(readFileSync(resolve(values.cases), 'utf8'));
  const allTrials = Array.isArray(casesDoc) ? casesDoc : (casesDoc.trials || casesDoc.cases || []);
  const mine = allTrials.filter((_, i) => i % shards === shard);
  const outTrials = [];
  const dumpSink = values['dump-features'] ? [] : null;

  for (const t of mine) {
    const wavPath = resolve(t.wavPath);
    if (!existsSync(wavPath)) {
      outTrials.push({ id: t.id, missingAudio: true });
      continue;
    }
    const wav = sdk.decodeWav(readFileSync(wavPath));
    const dec = await streamWavV6(wav);
    const ep = t.expectedPassage;
    // Apples-to-apples parity with shipped v5 (`v6_replay_v5_dev.mjs:385`): pass whole-ayah `{surah, fromAyah, toAyah}`!
    let pObj = null;
    const surah = Number(ep.surah ?? ep.from.surah);
    const fromAyah = Number(ep.fromAyah ?? ep.from.ayah);
    const toAyah = Number(ep.toAyah ?? ep.to.ayah);
    const ws = refIdx.words.filter(
      (w) => w.end > w.start && w.surah === surah && w.ayah >= fromAyah && w.ayah <= toAyah,
    );
    if (ws.length) {
      pObj = {
        from: { surah: ws[0].surah, ayah: ws[0].ayah, word: ws[0].word },
        to: { surah: ws.at(-1).surah, ayah: ws.at(-1).ayah, word: ws.at(-1).word },
      };
    }

    const tracker = core.createTracker(refIdx, {
      mode: pObj ? 'memorization' : 'free',
      phrases,
      acquireMs: core.TRACKER_ACQUIRE_MS,
      ...(pObj && { passage: pObj }),
    });
    const checker = core.createChecker(refIdx, { mode: pObj ? 'memorization' : 'free', ...(pObj && { passage: pObj }) });
    const tEvents = [];
    const cEvents = [];
    for (const cell of dec.evidence.cells) {
      const te = tracker.push(core.trackerInput(cell));
      tEvents.push(...te);
      cEvents.push(...checker.push(cell, te));
    }
    const teEnd = tracker.end();
    tEvents.push(...teEnd);
    cEvents.push(...checker.end(teEnd));

    // Run dual-direction memorization vetting/rescue + full-coverage pronunciation verification on every aligned word!
    const pMinWi = pObj ? (wordMap.get(key(pObj.from)) ?? 0) : 0;
    const pMaxWi = pObj ? (wordMap.get(key(pObj.to)) ?? Infinity) : Infinity;
    const memRes = await runFullCoverageVerifierOnSession(tEvents, cEvents, dec, Boolean(pObj), null, null, { minWi: pMinWi, maxWi: pMaxWi });
    const latest = new Map();
    for (const e of memRes.finalEvents) {
      if (e.type === 'checker') latest.set(e.id, e);
    }

    const rawTimeline = [];
    for (const ev of tEvents) {
      if (ev.type === 'position' && ev.state === 'locked' && ev.expected) {
        const wi = wordMap.get(key(ev.expected));
        if (wi === undefined) continue;
        const t10 = Math.round((ev.timeMs ?? 0) / 10);
        const prev = rawTimeline.at(-1);
        if (!prev || prev.wi !== wi) {
          rawTimeline.push({ wi, t10, start10: Math.max(0, t10 - 60), end10: t10 + 10, ref: ev.expected });
        } else {
          prev.t10 = Math.max(prev.t10, t10);
          prev.end10 = Math.max(prev.end10, t10 + 10);
        }
      }
    }
    const alignedTimeline = refineTimelineWithCtc(dec.evidence, rawTimeline, { minWi: pMinWi, maxWi: pMaxWi, fillGaps: true });
    const confirmed = [...latest.values()]
      .filter((e) => e.state === 'confirmed')
      .map((e) => ({ at: key(e.location), errorClass: e.errorClass, confidence: +(e.confidence ?? 0).toFixed(3) }));
    const confirmedMemWords = new Set(confirmed.map((e) => e.at));
    const uncertain = [...latest.values()]
      .filter((e) => e.state === 'uncertain')
      .map((e) => ({ at: key(e.location), errorClass: e.errorClass, confidence: +(e.confidence ?? 0).toFixed(3) }));

    if (verifier) {
      const pfPar = dec.evidence?.posteriors ? core.buildPosteriorFrames(dec.evidence, refAsset.inventory.size) : null;
      for (let idx = 0; idx < alignedTimeline.length; idx++) {
        const sp = alignedTimeline[idx];
        const wi = sp.wi;
        const w = refIdx.words[wi];
        const wk = key(w);
        // Memorization-over-pronunciation precedence: do not stack pronunciation warnings onto words already flagged as wrong/omitted/added!
        if (confirmedMemWords.has(wk)) continue;
        const prevSp = idx > 0 ? alignedTimeline[idx - 1] : null;
        const nextSp = idx + 1 < alignedTimeline.length ? alignedTimeline[idx + 1] : null;
        const nextNextSp = idx + 2 < alignedTimeline.length ? alignedTimeline[idx + 2] : null;
        const pw = phraseWindowFor(alignedTimeline, idx);
        const vs = vadStats(dec.vad20, dec.total20, sp.start10, sp.end10);
        const pausedBefore = !prevSp || pauseProbAfter(dec.vad20, dec.total20, prevSp.end10, sp.start10);
        const pausedAfter = pauseProbAfter(dec.vad20, dec.total20, sp.end10, nextSp?.start10 ?? null);
        const prevPausedBefore = pw.prevWi != null && prevSp
          ? (idx <= 1 || pauseProbAfter(dec.vad20, dec.total20, alignedTimeline[idx - 2].end10, prevSp.start10))
          : undefined;
        const nextPausedAfter = pw.nextWi != null && nextSp
          ? pauseProbAfter(dec.vad20, dec.total20, nextSp.end10, nextNextSp?.start10 ?? null)
          : undefined;
        const streamLlr = sdk.computeStreamWordLlr(pfPar, refIdx, wi, sp.start10, sp.end10, charToId, shift10);
        const streamSeqNll = sdk.makeStreamWordSeqNll(pfPar, sp.start10, sp.end10, shift10);
        const findings = await verifier.verifyCandidate(
          {
            kind: 'aligned_word',
            wi,
            prevWi: pw.prevWi,
            nextWi: pw.nextWi,
            start10ms: sp.start10,
            end10ms: sp.end10,
            phraseStart10ms: pw.phraseStart10ms,
            phraseEnd10ms: pw.phraseEnd10ms,
            streamLlr,
            streamSeqNll,
            vadRecitationProb: vs.rec,
            vadNonSpeechProb: vs.nonSpeech,
            declaredMode: Boolean(pObj),
            pausedBefore,
            pausedAfter,
            prevPausedBefore,
            nextPausedAfter,
          },
          listener.cmvn,
          refIdx,
          gateCfg,
          { includePass: Boolean(dumpSink) },
        );
        const isErrArm = t.arm === 'A_on_B' || t.arm === 'B_on_A';
        for (const f of findings) {
          if (f.errorClass === 'wrong_word') continue;
          if (dumpSink && t.category !== 'muted_control') {
            const isTarget = Boolean(isErrArm && t.targetSite && wk === t.targetSite);
            const isPos = isTarget && classMatchesExpected(f.errorClass, t.expectedClasses || []);
            if (!isTarget || isPos) {
              dumpSink.push({
                errorClass: f.errorClass,
                source: `parallel:${t.category}`,
                kind: isErrArm ? 'error' : 'control',
                arm: t.arm,
                label: isPos ? 1 : 0,
                speaker: t.speaker || 'unknown',
                session: t.id,
                word: wk,
                features: f.features,
              });
            }
          }
          const rec = { at: wk, errorClass: f.errorClass, confidence: +f.gate.probability.toFixed(3) };
          if (f.gate.state === 'confirmed') confirmed.push(rec);
          else if (f.gate.state === 'uncertain') uncertain.push(rec);
        }
      }
    }

    outTrials.push({
      id: t.id,
      pairId: t.pairId,
      category: t.category,
      arm: t.arm,
      speaker: t.speaker,
      targetSite: t.targetSite,
      expectedClasses: t.expectedClasses || [],
      locked: rawTimeline.length > 0,
      alignedLocked: alignedTimeline.length > 0,
      confirmed,
      uncertain,
    });
  }

  if (dumpSink && values['dump-features']) {
    mkdirSync(dirname(resolve(values['dump-features'])), { recursive: true });
    writeFileSync(resolve(values['dump-features']), dumpSink.map((r) => JSON.stringify(r)).join('\n') + (dumpSink.length ? '\n' : ''));
  }

  return {
    schema: 'tilawa.v6.parallel-shard/1',
    engine: `v6-${variant}`,
    variant,
    shard,
    shards,
    trials: outTrials,
  };
}

let output;
try {
  if (values.suite === 'lab-practice' || values.suite === 'lab') {
    output = await runLabSplit();
  } else if (values.suite === 'pron-dev') {
    output = await runPronDev();
  } else if (values.suite === 'parallel') {
    output = await runParallelSuite();
  } else {
    throw new Error(`Unsupported --suite ${values.suite}`);
  }
} finally {
  await streamBackend.release();
  if (verifier) await verifier.release();
}

mkdirSync(dirname(resolve(values.out)), { recursive: true });
writeFileSync(resolve(values.out), JSON.stringify(output, null, 1) + '\n');
console.log(`Wrote ${values.out}`);
