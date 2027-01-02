/**
 * Unified Independently Redesigned Tilawa v6 Session & Verification Engine (`V6-005`..`V6-019`).
 *
 * Single shared implementation used by:
 *   1. Real SDK `createEngine()` (`packages/sdk/src/session.ts`) when `model.v6Stream` is installed
 *   2. Real-phone dev/eval replays (`tools/v6_eval_realphone_dev.mjs`)
 *   3. Integrated lab/pronunciation/parallel harnesses (`tools/v6_eval_dev_integrated.mjs`)
 *
 * Enforces:
 *   - Exact acoustic CTC forced alignment (`alignWordsCtc40ms` + `backfillPrefixWordsCtc`)
 *   - Vetted-only memorization verification (blind rescue disabled by default)
 *   - Memorization-over-pronunciation precedence (one primary alert per word occurrence)
 *   - Context-conditioned *wasl* / *waqf* / *hamzat al-wasl* legal forms on target and flanking words
 */

import {
  EVENT_SCHEMA_VERSION,
  PosteriorFrames,
  TRACKER_ACQUIRE_MS,
  alignWordsCtc40ms,
  backfillPrefixWordsCtc,
  buildPosteriorFrames,
  confusionClass,
  createChecker,
  createPassageHold,
  createTracker,
  istiadhaEnd,
  defaultV6GateConfig,
  fillSpokenGapsCtc,
  trackerInput,
} from "@tilawa/core";
import type {
  CapabilityEvent,
  CheckerEvent,
  EngineEvent,
  ErrorClass,
  PhonemeEvidence,
  PhraseAsset,
  ReferenceIndex,
  V6DecisionClass,
  V6GateConfig,
  V6GateFeatures,
  WordRef,
} from "@tilawa/core";
import type { LoadedModel } from "./model.js";
import type { Session, SessionPolicy } from "./session.js";
import type { RunningCmvnBuffer } from "./v6-cmvn.js";
import { createV6StreamListener } from "./v6-listener.js";
import type { V6StreamChunk, V6StreamManifest } from "./v6-listener.js";
import type { V6VerificationFinding, V6Verifier } from "./v6-verifier.js";

export interface V6TimelineNode {
  wi: number;
  t10: number;
  start10: number;
  end10: number;
  ref: WordRef;
  aligned: boolean;
}

export interface V6PhraseWindow {
  prevWi: number | null;
  nextWi: number | null;
  phraseStart10ms?: number;
  phraseEnd10ms?: number;
}

export const v6WordKey = (w: WordRef): string => `${w.surah}:${w.ayah}:${w.word}`;

export function v6StreamConfToLlr(conf: number | undefined): number {
  const p = Math.max(0.05, Math.min(0.995, Number.isFinite(conf) ? (conf as number) : 0.75));
  return 2.0 + Math.log(p / (1 - p));
}

export function v6VadStats(
  vad20: Float32Array,
  total20: number,
  s10: number,
  e10: number,
): { rec: number; nonSpeech: number } {
  if (total20 <= 0) return { rec: 0.9, nonSpeech: 0.05 };
  const s20 = Math.max(0, Math.min(total20 - 1, Math.floor(s10 / 2)));
  const e20 = Math.max(s20 + 1, Math.min(total20, Math.ceil(e10 / 2)));
  let rec = 0;
  let ns = 0;
  let n = 0;
  for (let t = s20; t < e20; t++) {
    rec += vad20[t * 3 + 1];
    ns += vad20[t * 3 + 2];
    n++;
  }
  return { rec: n ? rec / n : 0.9, nonSpeech: n ? ns / n : 0.05 };
}

export function v6PauseProbAfter(
  vad20: Float32Array,
  total20: number,
  end10: number,
  nextStart10: number | null = null,
): boolean {
  if (nextStart10 !== null) {
    const gap10 = nextStart10 - end10;
    if (gap10 >= 30) return true;
    if (gap10 < 18) return false;
    if (total20 <= 0) return false;
    const s20 = Math.max(0, Math.min(total20 - 1, Math.floor(end10 / 2)));
    const e20 = Math.max(s20 + 1, Math.min(total20, Math.ceil(nextStart10 / 2)));
    let pause = 0;
    for (let t = s20; t < e20; t++) pause += vad20[t * 3 + 0];
    return pause / (e20 - s20) >= 0.7;
  }
  if (total20 <= 0) return true;
  const s20 = Math.max(0, Math.min(total20 - 1, Math.floor(end10 / 2)));
  const e20 = Math.min(total20, s20 + 16);
  if (e20 <= s20) return true;
  let pause = 0;
  for (let t = s20; t < e20; t++) pause += vad20[t * 3 + 0];
  return pause / (e20 - s20) >= 0.65;
}

export function v6PhraseWindowFor(timeline: readonly V6TimelineNode[], idx: number): V6PhraseWindow {
  const cur = timeline[idx];
  const prev = idx > 0 ? timeline[idx - 1] : null;
  const next = idx + 1 < timeline.length ? timeline[idx + 1] : null;
  const usePrev = Boolean(
    prev && prev.wi === cur.wi - 1 && cur.start10 - prev.end10 <= 25 && cur.end10 - prev.start10 <= 380,
  );
  const useNext = Boolean(
    next && next.wi === cur.wi + 1 && next.start10 - cur.end10 <= 25 && next.end10 - cur.start10 <= 380,
  );
  const pStart = usePrev ? prev!.start10 : cur.start10;
  const pEnd = useNext ? next!.end10 : cur.end10;
  if (pEnd - pStart > 400) {
    if (usePrev && cur.end10 - prev!.start10 <= 400) {
      return { prevWi: prev!.wi, nextWi: null, phraseStart10ms: prev!.start10, phraseEnd10ms: cur.end10 };
    }
    if (useNext && next!.end10 - cur.start10 <= 400) {
      return { prevWi: null, nextWi: next!.wi, phraseStart10ms: cur.start10, phraseEnd10ms: next!.end10 };
    }
    return { prevWi: null, nextWi: null };
  }
  return {
    prevWi: usePrev ? prev!.wi : null,
    nextWi: useNext ? next!.wi : null,
    phraseStart10ms: usePrev || useNext ? pStart : undefined,
    phraseEnd10ms: usePrev || useNext ? pEnd : undefined,
  };
}

export function extractRawV6Timeline(
  events: readonly EngineEvent[],
  wordMap: ReadonlyMap<string, number>,
): V6TimelineNode[] {
  const rawTimeline: V6TimelineNode[] = [];
  for (const ev of events) {
    if (ev.type === "position" && ev.state === "locked" && ev.expected) {
      const wi = wordMap.get(v6WordKey(ev.expected));
      if (wi === undefined) continue;
      const t10 = Math.round((ev.timeMs ?? 0) / 10);
      const prev = rawTimeline.at(-1);
      if (!prev || prev.wi !== wi) {
        rawTimeline.push({ wi, t10, start10: Math.max(0, t10 - 60), end10: t10 + 10, ref: ev.expected, aligned: false });
      } else {
        prev.t10 = Math.max(prev.t10, t10);
        prev.end10 = Math.max(prev.end10, t10 + 10);
      }
    }
  }
  return rawTimeline;
}

/** Calibrated default 10 ms shift mapping causal c16_l128_r0 40 ms CTC spikes to CMVN audio frames (-80 ms). */
export const DEFAULT_V6_SHIFT_10MS = -8;

/** Words on each side of a seam between two chunks that are aligned again together, and the overlap that calls for it (80 ms). */
const SEAM_WORDS = 2;
const SEAM_OVERLAP_10MS = 8;

export function refineV6TimelineFromPosteriorFrames(
  pf: PosteriorFrames | null,
  rawTimeline: readonly V6TimelineNode[],
  index: ReferenceIndex,
  tokenToId: ReadonlyMap<string, number>,
  opts: { minWi?: number; maxWi?: number; fillGaps?: boolean; shift10ms?: number } = {},
): V6TimelineNode[] {
  if (!rawTimeline.length || !pf || pf.endFrame <= pf.startFrame) return [...rawTimeline];
  const minWi = opts.minWi ?? 0;
  const maxWi = opts.maxWi ?? Infinity;
  const fillGaps = Boolean(opts.fillGaps);
  const shift10ms = opts.shift10ms ?? DEFAULT_V6_SHIFT_10MS;

  const chunks: V6TimelineNode[][] = [];
  let cur: V6TimelineNode[] = [];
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

  const parts: { nodes: V6TimelineNode[]; fStart: number; fEnd: number }[] = [];
  const toNode = (a: { wi: number; start10: number; end10: number }): V6TimelineNode => {
    const w = index.words[a.wi];
    return { wi: a.wi, t10: a.end10, start10: a.start10, end10: a.end10, ref: { surah: w.surah, ayah: w.ayah, word: w.word }, aligned: true };
  };
  for (let ci = 0; ci < chunks.length; ci++) {
    const ch = chunks[ci];
    const prevChunk = ci > 0 ? chunks[ci - 1] : null;
    const nextChunk = ci + 1 < chunks.length ? chunks[ci + 1] : null;
    const fStart = prevChunk
      ? Math.max(pf.startFrame, Math.floor((prevChunk.at(-1)!.t10 - 10) / 4))
      : Math.max(pf.startFrame, Math.floor((ch[0].t10 - 400) / 4));
    const fEnd = nextChunk
      ? Math.min(pf.endFrame, Math.ceil((nextChunk[0].t10 + 40) / 4))
      : pf.endFrame;
    let chWis =
      ci === 0
        ? backfillPrefixWordsCtc(
            pf,
            index,
            ch.map((x) => x.wi),
            fStart,
            fEnd,
            { maxBackfill: 5, minWi, tokenToId },
          )
        : ch.map((x) => x.wi);
    if (fillGaps) {
      chWis = fillSpokenGapsCtc(pf, index, chWis, fStart, fEnd, { tokenToId });
    }
    const aligned = alignWordsCtc40ms(pf, index, chWis, fStart, fEnd, { shift10ms, tokenToId });
    const whole = aligned !== null && aligned.length === chWis.length;
    parts.push({ nodes: whole ? aligned.map(toNode) : ch.map((node) => ({ ...node, aligned: false })), fStart, fEnd });
  }

  const nllOf = (wis: readonly number[], f0: number, f1: number) =>
    pf.nll(wis.flatMap((wi) => [...index.phonemes.slice(index.words[wi].start, index.words[wi].end)].map((p) => tokenToId.get(p) ?? 0)).filter((id) => id > 0), f0, f1);

  // Each chunk was aligned in its own window, and two windows meet a little inside each other's words, so the words on
  // both sides of a seam can claim the same audio. Align those together, between the words around them.
  for (let ci = 1; ci < parts.length; ci++) {
    const before = parts[ci - 1], after = parts[ci];
    const last = before.nodes.at(-1), first = after.nodes[0];
    if (!last?.aligned || !first?.aligned || first.start10 >= last.end10 - SEAM_OVERLAP_10MS) continue;
    const left = before.nodes.slice(-SEAM_WORDS), right = after.nodes.slice(0, SEAM_WORDS);
    const outer = before.nodes.at(-SEAM_WORDS - 1), next = after.nodes[SEAM_WORDS];
    const f0 = outer ? Math.floor((outer.end10 - shift10ms) / 4) : before.fStart;
    const f1 = next ? Math.ceil((next.start10 - shift10ms) / 4) : after.fEnd;
    const said = left.map((n) => n.wi), then = right.map((n) => n.wi);
    // The tracker can lock a word for a moment and come back. When the audio reads better without that word, it was not
    // said: the audio is the next word's alone.
    if (last.wi !== first.wi - 1 && nllOf([...said.slice(0, -1), ...then], f0, f1) < nllOf([...said, ...then], f0, f1)) said.pop();
    const joint = alignWordsCtc40ms(pf, index, [...said, ...then], f0, f1, { shift10ms, tokenToId });
    if (!joint || joint.length !== said.length + then.length) continue;
    before.nodes.splice(-left.length, left.length, ...joint.slice(0, said.length).map(toNode));
    after.nodes.splice(0, right.length, ...joint.slice(said.length).map(toNode));
  }
  const refined = parts.flatMap((p) => p.nodes).filter((n) => n.wi >= minWi && n.wi <= maxWi);
  return refined;
}

export function refineV6Timeline(
  evidence: PhonemeEvidence,
  rawTimeline: readonly V6TimelineNode[],
  index: ReferenceIndex,
  tokenToId: ReadonlyMap<string, number>,
  vocabSize: number,
  opts: { minWi?: number; maxWi?: number; fillGaps?: boolean; shift10ms?: number } = {},
): V6TimelineNode[] {
  if (!rawTimeline.length || !evidence.posteriors) return [...rawTimeline];
  const pf = buildPosteriorFrames(evidence, vocabSize);
  return refineV6TimelineFromPosteriorFrames(pf, rawTimeline, index, tokenToId, opts);
}

export function mergeV6Chunks(
  chunks: readonly V6StreamChunk[],
  inventory: string,
): { evidence: PhonemeEvidence; vad20: Float32Array; holds20: Float32Array; total20: number } {
  const cells = chunks.map((c) => c.evidence);
  const rows = cells.map((c) => c.posteriors).filter((p): p is NonNullable<PhonemeEvidence["posteriors"]> => Boolean(p));
  const last = rows.at(-1);
  const evidence: PhonemeEvidence = {
    inventory,
    frameMs: 40,
    phonemes: cells.flatMap((c) => c.phonemes),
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
  return { evidence, vad20, holds20, total20 };
}

type V6WordSpanEntry = { node: V6TimelineNode; idx: number };

function buildV6WordSpanIndex(timeline: readonly V6TimelineNode[]): Map<number, V6WordSpanEntry[]> {
  const byWi = new Map<number, V6WordSpanEntry[]>();
  for (let i = 0; i < timeline.length; i++) {
    const wi = timeline[i].wi;
    const list = byWi.get(wi);
    if (list) list.push({ node: timeline[i], idx: i });
    else byWi.set(wi, [{ node: timeline[i], idx: i }]);
  }
  return byWi;
}

function nearestWordSpan(
  wordSpanByWi: ReadonlyMap<number, readonly V6WordSpanEntry[]>,
  wi: number,
  t10: number,
  maxDelta10 = Infinity,
): V6WordSpanEntry | undefined {
  const list = wordSpanByWi.get(wi);
  if (!list || !list.length) return undefined;
  let best: V6WordSpanEntry | undefined;
  let bestDist = Infinity;
  for (const entry of list) {
    const mid = 0.5 * (entry.node.start10 + entry.node.end10);
    const d = Math.abs(mid - t10);
    if (d <= maxDelta10 && d < bestDist) {
      bestDist = d;
      best = entry;
    }
  }
  return best;
}

export interface V6CandidateMeta {
  anchorLeftWis?: number[];
  anchorRightWis?: number[];
  spanCount?: number;
  cropFrames?: number;
  occ?: number;
  observed?: string;
  unanchored?: boolean;
  reason?: string;
}

export type V6CandidateCallback = (
  errorClass: V6DecisionClass,
  location: WordRef | undefined,
  timeMs: number,
  features: V6GateFeatures,
  meta?: V6CandidateMeta,
) => void;

/** Resolve exact inclusive last word index `[wi..last]` from the checker's `expected` phoneme span. */
export function resolveExactEndWi(index: ReferenceIndex, wi: number, expected?: string): number {
  let last = wi;
  if (expected && expected.length > 0 && wi >= 0 && wi < index.words.length) {
    const endP = index.words[wi].start + expected.length;
    while (last + 1 < index.words.length && index.words[last].end < endP) last++;
  }
  return last;
}

function wordPhonemeCount(index: ReferenceIndex, wi: number): number {
  const w = index.words[wi];
  return w && w.end > w.start ? w.end - w.start : 0;
}

function totalPhonemesInRange(index: ReferenceIndex, wis: readonly number[]): number {
  let n = 0;
  for (const wi of wis) n += wordPhonemeCount(index, wi);
  return n;
}

/** Count 10 ms speech frames (`vadRec >= 0.35`) inside `[from10, to10)`. */
function v6SpeechFrames10ms(vad20: Float32Array, total20: number, from10: number, to10: number): number {
  const f0 = Math.max(0, Math.floor(from10 / 2));
  const f1 = Math.min(total20, Math.ceil(to10 / 2));
  let speech20 = 0;
  for (let f = f0; f < f1; f++) {
    if (vad20[f * 3 + 1] >= 0.35) speech20++;
  }
  return speech20 * 2;
}

/** Local reciter median 10 ms frames per phoneme from recent timeline nodes near `nearIdx`. */
function localFramesPerPhoneme(timeline: readonly V6TimelineNode[], index: ReferenceIndex, nearIdx: number): number {
  const lo = Math.max(0, nearIdx - 12);
  const hi = Math.min(timeline.length, nearIdx + 12);
  const rates: number[] = [];
  for (let i = lo; i < hi; i++) {
    const n = timeline[i];
    const ph = wordPhonemeCount(index, n.wi);
    const dur = n.end10 - n.start10;
    if (ph >= 3 && dur > 0) rates.push(dur / ph);
  }
  if (rates.length < 3) return 8.0;
  rates.sort((a, b) => a - b);
  const med = rates[Math.floor(rates.length / 2)];
  return Math.max(4.0, Math.min(18.0, med));
}

interface TwoSidedAnchor {
  leftNode: V6TimelineNode;
  leftIdx: number;
  rightNode: V6TimelineNode;
  rightIdx: number;
  leftWis: number[];
  rightWis: number[];
  phraseStart10: number;
  phraseEnd10: number;
  gapStart10: number;
  gapEnd10: number;
}

/**
 * Unified chronological two-sided anchor finder for `omitted_word`, `skipped_passage`, and `added_word`.
 * - Missing/target range is `[first..last]` (for `added_word`, pass `first = wi, last = wi - 1`).
 * - Picks an ordered pair `(L, R)` from the timeline (`L.idx < R.idx`, `L.wi` in `[first-4..first-1]`,
 *   `R.wi` in `[last+1..last+4]`), expands flanks under 4 phonemes by one adjacent locked word when available,
 *   and refines `[...leftWis, ...rightWis]` in one shared 40 ms CTC window when `pf` is available.
 */
function findTwoSidedAnchors(
  timeline: readonly V6TimelineNode[],
  index: ReferenceIndex,
  first: number,
  last: number,
  t10: number,
  pf?: PosteriorFrames | null,
  tokenToId?: ReadonlyMap<string, number>,
  shift10ms = DEFAULT_V6_SHIFT_10MS,
  maxRadius = 4,
  minWi = 0,
  maxWi = Infinity,
): TwoSidedAnchor | null {
  const leftLo = Math.max(minWi, first - maxRadius);
  const leftHi = first - 1;
  const rightLo = last + 1;
  const rightHi = Math.min(index.words.length - 1, maxWi, last + maxRadius);
  if (leftHi < minWi || rightLo > Math.min(index.words.length - 1, maxWi)) return null;

  const buildRange = (lo: number, hi: number): number[] => {
    const out: number[] = [];
    for (let k = lo; k <= hi; k++) {
      if (wordPhonemeCount(index, k) > 0) out.push(k);
    }
    return out;
  };
  const encodeWis = (wis: readonly number[]): number[] => {
    if (!tokenToId) return [];
    const ids: number[] = [];
    for (const wIdx of wis) {
      const w = index.words[wIdx];
      if (!w || w.end <= w.start) continue;
      for (let p = w.start; p < w.end; p++) {
        const id = tokenToId.get(index.phonemes[p]);
        if (id !== undefined && id > 0) ids.push(id);
      }
    }
    return ids;
  };

  const leftCands: { node: V6TimelineNode; idx: number }[] = [];
  const rightCands: { node: V6TimelineNode; idx: number }[] = [];
  for (let i = 0; i < timeline.length; i++) {
    const n = timeline[i];
    if (n.wi >= leftLo && n.wi <= leftHi && n.start10 <= t10 + 200) {
      leftCands.push({ node: n, idx: i });
    }
    if (n.wi >= rightLo && n.wi <= rightHi) {
      rightCands.push({ node: n, idx: i });
    }
  }

  let bestL: { node: V6TimelineNode; idx: number } | null = null;
  let bestR: { node: V6TimelineNode; idx: number } | null = null;
  let bestScore = Infinity;
  for (const l of leftCands) {
    for (const r of rightCands) {
      if (r.idx <= l.idx) continue;
      if (r.node.end10 < l.node.start10) continue;
      if (r.node.start10 - l.node.end10 > 2500) continue;
      const wordGap = (leftHi - l.node.wi) + (r.node.wi - rightLo);
      const mid10 = 0.5 * (l.node.end10 + r.node.start10);
      const timeDist = Math.abs(mid10 - t10);
      // Prefer tight word anchors around the exact occurrence near `t10`.
      const score = wordGap * 400 + timeDist;
      if (score < bestScore) {
        bestScore = score;
        bestL = l;
        bestR = r;
      }
    }
  }

  // Acoustic pre-lock / post-restart left-anchor recovery: when no valid chronological `(L, R)` pair
  // exists (e.g. mistake in the first ~2 s before tracker lock, or after a restart where an older
  // copy of L sits > 25 s back), back-align and acoustically verify the immediate left flank in `pf`
  // strictly before the unexpanded inner right anchor (matching backfillPrefixWordsCtc rules).
  if ((!bestL || !bestR) && rightCands.length > 0 && pf && tokenToId) {
    let pickR = rightCands[0];
    let pickRScore = Infinity;
    for (const r of rightCands) {
      const s = (r.node.wi - rightLo) * 400 + Math.abs(r.node.start10 - t10);
      if (s < pickRScore) {
        pickRScore = s;
        pickR = r;
      }
    }
    const innerR = pickR;
    let rEntry = innerR;
    let rightWis = buildRange(rightLo, rEntry.node.wi);
    if (totalPhonemesInRange(index, rightWis) < 4 && rEntry.node.wi + 1 < index.words.length && rEntry.idx + 1 < timeline.length) {
      const next = timeline[rEntry.idx + 1];
      if (next.wi === rEntry.node.wi + 1 && next.start10 - rEntry.node.end10 <= 250) {
        rEntry = { node: next, idx: rEntry.idx + 1 };
        rightWis = buildRange(rightLo, rEntry.node.wi);
      }
    }
    const rightIds = encodeWis(rightWis);
    const refSurah = index.words[first]?.surah;
    // Always compute `prevNode` from the UNEXPANDED inner anchor so short-flank expansion never cuts out L!
    const prevNode = innerR.idx > 0 ? timeline[innerR.idx - 1] : null;
    const lower10 = prevNode ? Math.max(0, prevNode.end10 - 16) : 0;
    const searchStart10 = Math.max(lower10, innerR.node.start10 - 600);
    const f0 = Math.max(pf.startFrame, Math.floor((searchStart10 - shift10ms) / 4));
    const f1 = Math.min(pf.endFrame, Math.ceil((rEntry.node.end10 + 20 - shift10ms) / 4));
    if (rightIds.length > 0 && f1 > f0 + 4 && rEntry.node.end10 - searchStart10 <= 1500) {
      const nllRight = pf.nll(rightIds, f0, f1);
      const baseRightAligned = alignWordsCtc40ms(pf, index, rightWis, f0, f1, { tokenToId, shift10ms });
      const baseRightLp = baseRightAligned?.[0]?.meanLogProb ?? -10;
      // Candidate left flanks ending at `leftHi` (prefer 2-word flank when `leftHi` < 4 phonemes).
      let effLeftHi = leftHi;
      while (effLeftHi >= leftLo && wordPhonemeCount(index, effLeftHi) === 0) effLeftHi--;
      const candLeftLists: number[][] = [];
      if (effLeftHi >= leftLo && index.words[effLeftHi]?.surah === refSurah) {
        if (
          wordPhonemeCount(index, effLeftHi) < 4 &&
          effLeftHi - 1 >= leftLo &&
          index.words[effLeftHi - 1]?.surah === refSurah
        ) {
          const two = buildRange(effLeftHi - 1, effLeftHi);
          if (two.length >= 2) candLeftLists.push(two);
        }
        candLeftLists.push([effLeftHi]);
      }
      for (const leftWis of candLeftLists) {
        const leftIds = encodeWis(leftWis);
        if (!leftIds.length || f1 - f0 < leftIds.length + rightIds.length) continue;
        const nllBoth = pf.nll([...leftIds, ...rightIds], f0, f1);
        const minGain = Math.max(8.0, 2.0 * leftIds.length);
        if (!(nllBoth < nllRight - minGain)) continue;
        const flankWis = [...leftWis, ...rightWis];
        const aligned = alignWordsCtc40ms(pf, index, flankWis, f0, f1, { tokenToId, shift10ms });
        if (!aligned || aligned.length !== flankWis.length) continue;
        let leftOk = true;
        for (let pi = 0; pi < leftWis.length; pi++) {
          if (aligned[pi].meanLogProb < -1.25 || aligned[pi].end40 - aligned[pi].start40 < 2) {
            leftOk = false;
            break;
          }
        }
        if (!leftOk) continue;
        const aLeftFirst = aligned[0];
        const aLeftLast = aligned[leftWis.length - 1];
        const aRightFirst = aligned[leftWis.length];
        const aRightLast = aligned[aligned.length - 1];
        // Must not degrade the locked right flank's alignment quality and gap must stay <= 3.5 s.
        if (aRightFirst.meanLogProb < baseRightLp - 0.5) continue;
        if (aLeftLast.end10 > aRightFirst.start10 + 16) continue;
        if (aRightFirst.start10 - aLeftLast.end10 > 350) continue;
        const phraseStart10 = aLeftFirst.start10;
        const phraseEnd10 = Math.min(rEntry.node.end10 + 20, Math.max(innerR.node.start10, aRightLast.end10));
        if (phraseEnd10 <= phraseStart10) continue;
        const gapStart10 = Math.max(phraseStart10, aLeftLast.end10);
        const gapEnd10 = Math.max(gapStart10 + 4, Math.min(phraseEnd10, aRightFirst.start10));
        const lw = index.words[leftWis[0]];
        const leftNode: V6TimelineNode = {
          wi: leftWis[0],
          t10: aLeftLast.end10,
          start10: aLeftFirst.start10,
          end10: aLeftLast.end10,
          ref: { surah: lw.surah, ayah: lw.ayah, word: lw.word },
          aligned: true,
        };
        return {
          leftNode,
          leftIdx: prevNode ? innerR.idx : 0,
          rightNode: rEntry.node,
          rightIdx: rEntry.idx,
          leftWis,
          rightWis,
          phraseStart10,
          phraseEnd10,
          gapStart10,
          gapEnd10,
        };
      }
    }
  }

  // Symmetric acoustic post-lock right-anchor recovery when a clip ends right after a mistake
  // before the final word emits a locked position event (or after a tracking jump).
  if ((!bestL || !bestR) && leftCands.length > 0 && pf && tokenToId) {
    let pickL = leftCands[0];
    let pickLScore = Infinity;
    for (const l of leftCands) {
      const s = (leftHi - l.node.wi) * 400 + Math.abs(l.node.end10 - t10);
      if (s < pickLScore) {
        pickLScore = s;
        pickL = l;
      }
    }
    const innerL = pickL;
    let lEntry = innerL;
    let leftWis = buildRange(lEntry.node.wi, leftHi);
    if (totalPhonemesInRange(index, leftWis) < 4 && lEntry.node.wi > 0 && lEntry.idx > 0) {
      const prev = timeline[lEntry.idx - 1];
      if (prev.wi === lEntry.node.wi - 1 && lEntry.node.start10 - prev.end10 <= 250) {
        lEntry = { node: prev, idx: lEntry.idx - 1 };
        leftWis = buildRange(lEntry.node.wi, leftHi);
      }
    }
    const leftIds = encodeWis(leftWis);
    const refSurah = index.words[last]?.surah ?? index.words[first]?.surah;
    // Always compute `nextNode` from the UNEXPANDED inner anchor so short-flank expansion never cuts out R!
    const nextNode = innerL.idx + 1 < timeline.length ? timeline[innerL.idx + 1] : null;
    const upper10 = nextNode ? nextNode.start10 + 16 : innerL.node.end10 + 600;
    const searchEnd10 = Math.min(upper10, innerL.node.end10 + 600);
    const f0 = Math.max(pf.startFrame, Math.floor((lEntry.node.start10 - 20 - shift10ms) / 4));
    const f1 = Math.min(pf.endFrame, Math.ceil((searchEnd10 - shift10ms) / 4));
    if (leftIds.length > 0 && f1 > f0 + 4 && searchEnd10 - lEntry.node.start10 <= 1500) {
      const nllLeft = pf.nll(leftIds, f0, f1);
      const baseLeftAligned = alignWordsCtc40ms(pf, index, leftWis, f0, f1, { tokenToId, shift10ms });
      const baseLeftLp = baseLeftAligned?.[leftWis.length - 1]?.meanLogProb ?? -10;
      let effRightLo = rightLo;
      while (effRightLo <= rightHi && wordPhonemeCount(index, effRightLo) === 0) effRightLo++;
      const candRightLists: number[][] = [];
      if (effRightLo <= rightHi && index.words[effRightLo]?.surah === refSurah) {
        if (
          wordPhonemeCount(index, effRightLo) < 4 &&
          effRightLo + 1 <= rightHi &&
          index.words[effRightLo + 1]?.surah === refSurah
        ) {
          const two = buildRange(effRightLo, effRightLo + 1);
          if (two.length >= 2) candRightLists.push(two);
        }
        candRightLists.push([effRightLo]);
      }
      for (const rightWis of candRightLists) {
        const rightIds = encodeWis(rightWis);
        if (!rightIds.length || f1 - f0 < leftIds.length + rightIds.length) continue;
        const nllBoth = pf.nll([...leftIds, ...rightIds], f0, f1);
        const minGain = Math.max(8.0, 2.0 * rightIds.length);
        if (!(nllBoth < nllLeft - minGain)) continue;
        const flankWis = [...leftWis, ...rightWis];
        const aligned = alignWordsCtc40ms(pf, index, flankWis, f0, f1, { tokenToId, shift10ms });
        if (!aligned || aligned.length !== flankWis.length) continue;
        let rightOk = true;
        for (let pi = leftWis.length; pi < flankWis.length; pi++) {
          if (aligned[pi].meanLogProb < -1.25 || aligned[pi].end40 - aligned[pi].start40 < 2) {
            rightOk = false;
            break;
          }
        }
        if (!rightOk) continue;
        const aLeftFirst = aligned[0];
        const aLeftLast = aligned[leftWis.length - 1];
        const aRightFirst = aligned[leftWis.length];
        const aRightLast = aligned[aligned.length - 1];
        if (aLeftLast.meanLogProb < baseLeftLp - 0.5) continue;
        if (aLeftLast.end10 > aRightFirst.start10 + 16) continue;
        if (aRightFirst.start10 - aLeftLast.end10 > 350) continue;
        const phraseStart10 = Math.max(lEntry.node.start10 - 20, Math.min(innerL.node.end10, aLeftFirst.start10));
        const phraseEnd10 = aRightLast.end10;
        if (phraseEnd10 <= phraseStart10) continue;
        const gapStart10 = Math.max(phraseStart10, aLeftLast.end10);
        const gapEnd10 = Math.max(gapStart10 + 4, Math.min(phraseEnd10, aRightFirst.start10));
        const rw = index.words[rightWis[0]];
        const rightNode: V6TimelineNode = {
          wi: rightWis[0],
          t10: aRightLast.end10,
          start10: aRightFirst.start10,
          end10: aRightLast.end10,
          ref: { surah: rw.surah, ayah: rw.ayah, word: rw.word },
          aligned: true,
        };
        return {
          leftNode: lEntry.node,
          leftIdx: lEntry.idx,
          rightNode,
          rightIdx: nextNode ? innerL.idx : timeline.length,
          leftWis,
          rightWis,
          phraseStart10,
          phraseEnd10,
          gapStart10,
          gapEnd10,
        };
      }
    }
  }

  if (!bestL || !bestR) return null;

  let lEntry = bestL;
  let rEntry = bestR;

  let leftWis = buildRange(lEntry.node.wi, leftHi);
  let rightWis = buildRange(rightLo, rEntry.node.wi);

  // Expand a short (< 4 phonemes) flank by one adjacent locked word on that side when chronologically nearby.
  if (totalPhonemesInRange(index, leftWis) < 4 && lEntry.node.wi > 0 && lEntry.idx > 0) {
    const prev = timeline[lEntry.idx - 1];
    if (prev.wi === lEntry.node.wi - 1 && lEntry.node.start10 - prev.end10 <= 250) {
      lEntry = { node: prev, idx: lEntry.idx - 1 };
      leftWis = buildRange(lEntry.node.wi, leftHi);
    }
  }
  if (totalPhonemesInRange(index, rightWis) < 4 && rEntry.node.wi + 1 < index.words.length && rEntry.idx + 1 < timeline.length) {
    const next = timeline[rEntry.idx + 1];
    if (next.wi === rEntry.node.wi + 1 && next.start10 - rEntry.node.end10 <= 250) {
      rEntry = { node: next, idx: rEntry.idx + 1 };
      rightWis = buildRange(rightLo, rEntry.node.wi);
    }
  }
  if (!leftWis.length || !rightWis.length) return null;

  let phraseStart10 = lEntry.node.start10;
  let phraseEnd10 = rEntry.node.end10;
  let gapStart10 = Math.max(0, lEntry.node.end10);
  let gapEnd10 = Math.max(gapStart10 + 4, rEntry.node.start10);

  // Re-align `[...leftWis, ...rightWis]` in one shared 40 ms CTC window so boundaries across
  // > 4-word jumps and unlocked short function words are mutually consistent.
  if (pf && tokenToId && phraseEnd10 - phraseStart10 <= 1500) {
    const flankWis = [...leftWis, ...rightWis];
    const f0 = Math.max(pf.startFrame, Math.floor((phraseStart10 - 20 - shift10ms) / 4));
    const f1 = Math.min(pf.endFrame, Math.ceil((phraseEnd10 + 20 - shift10ms) / 4));
    const aligned = alignWordsCtc40ms(pf, index, flankWis, f0, f1, { tokenToId, shift10ms });
    if (aligned && aligned.length === flankWis.length) {
      const aLeftFirst = aligned[0];
      const aLeftLast = aligned[leftWis.length - 1];
      const aRightFirst = aligned[leftWis.length];
      const aRightLast = aligned[aligned.length - 1];
      // Clamp outer edges near the locked flanks so alignment on false skips cannot drift far outside.
      phraseStart10 = Math.max(lEntry.node.start10 - 20, Math.min(lEntry.node.end10, aLeftFirst.start10));
      phraseEnd10 = Math.min(rEntry.node.end10 + 20, Math.max(rEntry.node.start10, aRightLast.end10));
      if (phraseEnd10 <= phraseStart10) {
        phraseStart10 = lEntry.node.start10;
        phraseEnd10 = rEntry.node.end10;
      } else {
        gapStart10 = Math.max(phraseStart10, aLeftLast.end10);
        gapEnd10 = Math.max(gapStart10 + 4, Math.min(phraseEnd10, aRightFirst.start10));
      }
    }
  }

  return {
    leftNode: lEntry.node,
    leftIdx: lEntry.idx,
    rightNode: rEntry.node,
    rightIdx: rEntry.idx,
    leftWis,
    rightWis,
    phraseStart10,
    phraseEnd10,
    gapStart10,
    gapEnd10,
  };
}

/** Build a 40 ms streaming CTC scorer + greedy token-ID decode over `[start10, end10]` for > 4.0 s speech crops. */
function makeStreamPhraseScorer(
  pf: PosteriorFrames | null | undefined,
  start10: number,
  end10: number,
  tokenToId: ReadonlyMap<string, number> | undefined,
  shift10ms = DEFAULT_V6_SHIFT_10MS,
): { seqNll?: (ids: number[], repeats?: ReadonlyArray<readonly [number, number]>) => number; hyp?: number[] } {
  if (!pf || pf.endFrame <= pf.startFrame) return {};
  const f0 = Math.max(pf.startFrame, Math.floor((start10 - shift10ms) / 4));
  const f1 = Math.min(pf.endFrame, Math.ceil((end10 - shift10ms) / 4));
  if (f1 <= f0) return {};
  const nsId = tokenToId?.get("§") ?? -1;
  const hyp: number[] = [];
  let prev = 0;
  for (let f = f0; f < f1; f++) {
    const row = pf.row(f);
    let bestId = 0;
    let bestLp = row[0];
    for (let v = 1; v < row.length; v++) {
      if (row[v] > bestLp) {
        bestLp = row[v];
        bestId = v;
      }
    }
    const eff = bestId === nsId ? 0 : bestId;
    if (eff !== prev) {
      if (eff > 0) hyp.push(eff);
      prev = eff;
    }
  }
  return {
    seqNll: (ids, repeats) => pf.nll(ids, f0, f1, repeats),
    hyp,
  };
}

export async function vetSingleV6MemorizationEvent(opts: {
  ev: CheckerEvent;
  timeline: readonly V6TimelineNode[];
  wordSpanByWi: ReadonlyMap<number, readonly V6WordSpanEntry[]>;
  vad20: Float32Array;
  total20: number;
  cmvn: RunningCmvnBuffer;
  verifier: V6Verifier;
  index: ReferenceIndex;
  wordMap: ReadonlyMap<string, number>;
  gateCfg: V6GateConfig;
  declaredMode: boolean;
  pf?: PosteriorFrames | null;
  tokenToId?: ReadonlyMap<string, number>;
  shift10ms?: number;
  minWi?: number;
  maxWi?: number;
  onCandidate?: V6CandidateCallback;
}): Promise<{ keep: boolean; vetted: boolean }> {
  const {
    ev,
    timeline,
    wordSpanByWi,
    vad20,
    total20,
    cmvn,
    verifier,
    index,
    wordMap,
    gateCfg,
    declaredMode,
    pf,
    tokenToId,
    shift10ms = DEFAULT_V6_SHIFT_10MS,
    minWi = 0,
    maxWi = Infinity,
    onCandidate,
  } = opts;
  const wi = ev.location ? wordMap.get(v6WordKey(ev.location)) : undefined;
  const t10 = Math.round((ev.timeMs ?? 0) / 10);

  if (wi !== undefined && ev.errorClass === "wrong_word") {
    const hit = nearestWordSpan(wordSpanByWi, wi, t10);
    let s10: number;
    let e10: number;
    let pw: V6PhraseWindow = { prevWi: null, nextWi: null };
    let leftWis: number[] | undefined;
    let rightWis: number[] | undefined;
    let pausedBefore: boolean | undefined;
    let pausedAfter: boolean | undefined;
    let prevPausedBefore: boolean | undefined;
    let nextPausedAfter: boolean | undefined;
    if (hit) {
      s10 = hit.node.start10;
      e10 = hit.node.end10;
      pw = v6PhraseWindowFor(timeline, hit.idx);
      const prevNode = hit.idx > 0 ? timeline[hit.idx - 1] : null;
      const nextNode = hit.idx + 1 < timeline.length ? timeline[hit.idx + 1] : null;
      const nextNextNode = hit.idx + 2 < timeline.length ? timeline[hit.idx + 2] : null;
      pausedBefore = !prevNode || v6PauseProbAfter(vad20, total20, prevNode.end10, hit.node.start10);
      pausedAfter = v6PauseProbAfter(vad20, total20, hit.node.end10, nextNode?.start10 ?? null);
      if (pw.prevWi != null && hit.idx > 0) {
        const prevPrev = hit.idx > 1 ? timeline[hit.idx - 2] : null;
        prevPausedBefore = !prevPrev || v6PauseProbAfter(vad20, total20, prevPrev.end10, prevNode!.start10);
      }
      if (pw.nextWi != null && nextNode) {
        nextPausedAfter = v6PauseProbAfter(vad20, total20, nextNode.end10, nextNextNode?.start10 ?? null);
      }
    } else {
      // Word missing from aligned timeline: NEVER crop around checker confirmation time `t10`
      // (which sits several words later!). Anchor chronologically between flanking locked words,
      // and fail closed if no two-sided anchor exists.
      const anchor = findTwoSidedAnchors(timeline, index, wi, wi, t10, pf, tokenToId, shift10ms, 4, minWi, maxWi);
      if (!anchor) {
        if (onCandidate) {
          onCandidate(
            "wrong_word",
            ev.location,
            ev.timeMs ?? 0,
            {
              verifierLlr: -60,
              streamLlr: v6StreamConfToLlr(ev.confidence),
              holdDurationRatio: 1,
              holdPeakProb: 1,
              vadRecitationProb: 0,
              vadNonSpeechProb: 0,
              signalQuality: 0,
              verifierEditRatio: 0,
              declaredMode,
            },
            { unanchored: true, reason: "wrong_word_no_anchor" },
          );
        }
        return { keep: false, vetted: true };
      }
      s10 = anchor.gapStart10;
      e10 = anchor.gapEnd10;
      leftWis = anchor.leftWis;
      rightWis = anchor.rightWis;
      pw = {
        prevWi: anchor.leftWis[anchor.leftWis.length - 1],
        nextWi: anchor.rightWis[0],
        phraseStart10ms: anchor.phraseStart10,
        phraseEnd10ms: anchor.phraseEnd10,
      };
      const prevPrev = anchor.leftIdx > 0 ? timeline[anchor.leftIdx - 1] : null;
      const nextNext = anchor.rightIdx + 1 < timeline.length ? timeline[anchor.rightIdx + 1] : null;
      prevPausedBefore = !prevPrev || v6PauseProbAfter(vad20, total20, prevPrev.end10, anchor.leftNode.start10);
      nextPausedAfter = v6PauseProbAfter(vad20, total20, anchor.rightNode.end10, nextNext?.start10 ?? null);
    }
    const vs = v6VadStats(vad20, total20, s10, e10);
    const findings = await verifier.verifyCandidate(
      {
        kind: "aligned_word",
        wi,
        prevWi: pw.prevWi,
        nextWi: pw.nextWi,
        leftWis,
        rightWis,
        start10ms: s10,
        end10ms: e10,
        phraseStart10ms: pw.phraseStart10ms,
        phraseEnd10ms: pw.phraseEnd10ms,
        vad20,
        total20,
        streamLlr: v6StreamConfToLlr(ev.confidence),
        vadRecitationProb: vs.rec,
        vadNonSpeechProb: vs.nonSpeech,
        declaredMode,
        pausedBefore,
        pausedAfter,
        prevPausedBefore,
        nextPausedAfter,
      },
      cmvn,
      index,
      gateCfg,
      { includePass: true },
    );
    const match = findings.find((f) => f.errorClass === "wrong_word");
    if (match && onCandidate) {
      onCandidate("wrong_word", ev.location, ev.timeMs ?? 0, match.features, {
        anchorLeftWis: leftWis,
        anchorRightWis: rightWis,
        cropFrames: Math.max(0, (pw.phraseEnd10ms ?? e10) - (pw.phraseStart10ms ?? s10)),
        observed: match.observedTokens,
      });
    }
    if (match) {
      // Require positive verifier support: never confirm `wrong_word` when verifier prefers the expected legal form!
      return { keep: match.gate.state === "confirmed" && match.features.verifierLlr > 0, vetted: true };
    }
    return { keep: false, vetted: true };
  }

  if (wi !== undefined && (ev.errorClass === "omitted_word" || ev.errorClass === "skipped_passage" || ev.errorClass === "added_word")) {
    const isAdded = ev.errorClass === "added_word";
    const isSkip = ev.errorClass === "skipped_passage";
    const endWi = isAdded ? wi - 1 : resolveExactEndWi(index, wi, ev.expected);
    const spanCount = isAdded ? 0 : endWi - wi + 1;
    const anchor = findTwoSidedAnchors(timeline, index, wi, endWi, t10, pf, tokenToId, shift10ms, isSkip ? 6 : 4, minWi, maxWi);
    if (!anchor) {
      // Fail closed when no chronological two-sided anchor exists!
      if (onCandidate) {
        onCandidate(
          ev.errorClass,
          ev.location,
          ev.timeMs ?? 0,
          {
            verifierLlr: -60,
            streamLlr: v6StreamConfToLlr(ev.confidence),
            holdDurationRatio: 1,
            holdPeakProb: 1,
            vadRecitationProb: 0,
            vadNonSpeechProb: 0,
            signalQuality: 0,
            verifierEditRatio: 0,
            declaredMode,
          },
          { spanCount, unanchored: true, reason: "no_two_sided_anchor" },
        );
      }
      return { keep: false, vetted: true };
    }

    const prevPrev = anchor.leftIdx > 0 ? timeline[anchor.leftIdx - 1] : null;
    const nextNext = anchor.rightIdx + 1 < timeline.length ? timeline[anchor.rightIdx + 1] : null;
    const prevPausedBefore = !prevPrev || v6PauseProbAfter(vad20, total20, prevPrev.end10, anchor.leftNode.start10);
    const nextPausedAfter = v6PauseProbAfter(vad20, total20, anchor.rightNode.end10, nextNext?.start10 ?? null);

    const vs = v6VadStats(vad20, total20, anchor.gapStart10, anchor.gapEnd10);
    let occ: number | undefined;
    if (isSkip) {
      const fpp = localFramesPerPhoneme(timeline, index, anchor.leftIdx);
      const leftPh = totalPhonemesInRange(index, anchor.leftWis);
      const rightPh = totalPhonemesInRange(index, anchor.rightWis);
      const skipWis: number[] = [];
      for (let k = wi; k <= endWi; k++) skipWis.push(k);
      const skipPh = totalPhonemesInRange(index, skipWis);
      const denom = Math.max(8, skipPh * fpp);
      const outerSpeech10 = v6SpeechFrames10ms(vad20, total20, anchor.phraseStart10, anchor.phraseEnd10);
      const innerSpeech10 = v6SpeechFrames10ms(vad20, total20, anchor.gapStart10, anchor.gapEnd10);
      const occOuter = Math.max(0, Math.min(2, (outerSpeech10 - (leftPh + rightPh) * fpp) / denom));
      const occInner = Math.max(0, Math.min(2, innerSpeech10 / denom));
      // Use min(outer, inner) so an elongated slow flank cannot falsely inflate `occ` on a true skip!
      occ = Math.min(occOuter, occInner);
    }

    const kind =
      ev.errorClass === "omitted_word"
        ? "word_gap"
        : ev.errorClass === "skipped_passage"
          ? "skipped_span"
          : "unassigned_speech";
    const streamPhrase = makeStreamPhraseScorer(pf, anchor.phraseStart10, anchor.phraseEnd10, tokenToId, shift10ms);
    const findings = await verifier.verifyCandidate(
      {
        kind,
        wi,
        endWi: isAdded ? undefined : endWi,
        prevWi: anchor.leftWis[anchor.leftWis.length - 1],
        nextWi: anchor.rightWis[0],
        leftWis: anchor.leftWis,
        rightWis: anchor.rightWis,
        observedHint: isAdded ? ev.observed : undefined,
        occupancyRatio: occ,
        vad20,
        total20,
        start10ms: anchor.gapStart10,
        end10ms: anchor.gapEnd10,
        phraseStart10ms: anchor.phraseStart10,
        phraseEnd10ms: anchor.phraseEnd10,
        streamLlr: v6StreamConfToLlr(ev.confidence),
        streamSeqNll: streamPhrase.seqNll,
        streamPhraseHyp: streamPhrase.hyp,
        vadRecitationProb: vs.rec,
        vadNonSpeechProb: vs.nonSpeech,
        declaredMode,
        prevPausedBefore,
        nextPausedAfter,
      },
      cmvn,
      index,
      gateCfg,
      { includePass: true },
    );
    const targetCls = ev.errorClass;
    const match = findings.find((f) => f.errorClass === targetCls);
    if (match && onCandidate) {
      onCandidate(targetCls, ev.location, ev.timeMs ?? 0, match.features, {
        anchorLeftWis: anchor.leftWis,
        anchorRightWis: anchor.rightWis,
        spanCount,
        cropFrames: Math.max(0, anchor.phraseEnd10 - anchor.phraseStart10),
        occ,
        observed: match.observedTokens,
      });
    }
    if (match) {
      // Require positive verifier support for `added_word`: never confirm when verifier prefers L+R/repeat/Basmalah!
      const verifierAgrees = !isAdded || match.features.verifierLlr > 0;
      return { keep: match.gate.state === "confirmed" && verifierAgrees, vetted: true };
    }
    // Fail closed when verifier returns no valid finding (e.g. > 6.0 s speech crop or no interior added phonemes).
    if (onCandidate) {
      onCandidate(
        targetCls,
        ev.location,
        ev.timeMs ?? 0,
        {
          verifierLlr: -60,
          streamLlr: v6StreamConfToLlr(ev.confidence),
          holdDurationRatio: occ !== undefined ? Math.max(0, Math.min(1, occ)) : 1,
          holdPeakProb: 1,
          vadRecitationProb: vs.rec,
          vadNonSpeechProb: vs.nonSpeech,
          signalQuality: 0,
          verifierEditRatio: 0,
          declaredMode,
        },
        {
          anchorLeftWis: anchor.leftWis,
          anchorRightWis: anchor.rightWis,
          spanCount,
          cropFrames: Math.max(0, anchor.phraseEnd10 - anchor.phraseStart10),
          occ,
          unanchored: true,
          reason: "verifier_no_finding",
        },
      );
    }
    return { keep: false, vetted: true };
  }

  return { keep: true, vetted: false };
}

export async function vetV6MemorizationEvents(opts: {
  events: readonly EngineEvent[];
  timeline: readonly V6TimelineNode[];
  vad20: Float32Array;
  total20: number;
  cmvn: RunningCmvnBuffer;
  verifier: V6Verifier;
  index: ReferenceIndex;
  wordMap: ReadonlyMap<string, number>;
  gateCfg: V6GateConfig;
  declaredMode: boolean;
  pf?: PosteriorFrames | null;
  tokenToId?: ReadonlyMap<string, number>;
  shift10ms?: number;
  minWi?: number;
  maxWi?: number;
  onCandidate?: V6CandidateCallback;
}): Promise<{
  finalEvents: EngineEvent[];
  noOmissionVetoEvents: EngineEvent[];
  vettedKept: number;
  vettedRejected: number;
  confirmedMemWords: Set<string>;
}> {
  const {
    events,
    timeline,
    vad20,
    total20,
    cmvn,
    verifier,
    index,
    wordMap,
    gateCfg,
    declaredMode,
    pf,
    tokenToId,
    shift10ms = DEFAULT_V6_SHIFT_10MS,
    minWi = 0,
    maxWi = Infinity,
    onCandidate,
  } = opts;
  const wordSpanByWi = buildV6WordSpanIndex(timeline);

  const finalEvents: EngineEvent[] = [];
  const noOmissionVetoEvents: EngineEvent[] = [];
  const confirmedMemWords = new Set<string>();
  let vettedKept = 0;
  let vettedRejected = 0;

  for (const ev of events) {
    if (ev.type !== "checker" || ev.state !== "confirmed") {
      finalEvents.push(ev);
      noOmissionVetoEvents.push(ev);
      continue;
    }
    const res = await vetSingleV6MemorizationEvent({
      ev,
      timeline,
      wordSpanByWi,
      vad20,
      total20,
      cmvn,
      verifier,
      index,
      wordMap,
      gateCfg,
      declaredMode,
      pf,
      tokenToId,
      shift10ms,
      minWi,
      maxWi,
      onCandidate,
    });
    if (res.keep) {
      if (res.vetted) vettedKept++;
      finalEvents.push(ev);
      noOmissionVetoEvents.push(ev);
      if (ev.location) confirmedMemWords.add(v6WordKey(ev.location));
    } else {
      if (res.vetted) vettedRejected++;
      finalEvents.push({ ...ev, state: "uncertain" });
      noOmissionVetoEvents.push(ev.errorClass === "omitted_word" ? ev : { ...ev, state: "uncertain" });
    }
  }

  return { finalEvents, noOmissionVetoEvents, vettedKept, vettedRejected, confirmedMemWords };
}

/**
 * Acoustic stream CTC log-likelihood ratio for a single aligned word `[start10, end10]`.
 * Compares the best legal reading of `wi` against the stream's own greedy decode on the same
 * 40 ms posterior window (`pf.nll(bestLegal) - pf.nll(streamHeard)`), clamped to `[0, 30]`.
 * Returns `0` whenever the stream heard any legal form of the word (or when posteriors are absent).
 */
export function computeStreamWordLlr(
  pf: PosteriorFrames | null | undefined,
  index: ReferenceIndex,
  wi: number,
  start10: number,
  end10: number,
  tokenToId: ReadonlyMap<string, number>,
  shift10ms = DEFAULT_V6_SHIFT_10MS,
): number {
  if (!pf || pf.endFrame <= pf.startFrame) return 0;
  const w = index.words[wi];
  if (!w || w.end <= w.start) return 0;
  const f0 = Math.max(pf.startFrame, Math.floor((start10 - shift10ms) / 4));
  const f1 = Math.min(pf.endFrame, Math.ceil((end10 - shift10ms) / 4));
  if (f1 <= f0) return 0;

  const nsId = tokenToId.get("§") ?? -1;
  const heardIds: number[] = [];
  let prev = 0;
  for (let f = f0; f < f1; f++) {
    const row = pf.row(f);
    let bestId = 0;
    let bestLp = row[0];
    for (let v = 1; v < row.length; v++) {
      if (row[v] > bestLp) {
        bestLp = row[v];
        bestId = v;
      }
    }
    const eff = bestId === nsId ? 0 : bestId;
    if (eff !== prev) {
      if (eff > 0) heardIds.push(eff);
      prev = eff;
    }
  }
  if (heardIds.length === 0) return 0;
  const heardNll = pf.nll(heardIds, f0, f1);
  if (!Number.isFinite(heardNll)) return 0;

  const formSet = new Set<string>();
  const base = index.phonemes.slice(w.start, w.end);
  if (base) formSet.add(base);
  for (const s of index.waqfForms?.[wi] ?? []) if (s) formSet.add(s);
  for (const s of index.waslForms?.[wi] ?? []) if (s) formSet.add(s);
  const iso = index.isolatedWordForms?.[wi];
  if (iso) formSet.add(iso);

  let bestExpNll = Infinity;
  for (const form of formSet) {
    const ids: number[] = [];
    for (const ch of form) {
      const id = tokenToId.get(ch);
      if (id !== undefined && id > 0 && id !== nsId) ids.push(id);
    }
    if (ids.length === 0) continue;
    const nll = pf.nll(ids, f0, f1);
    if (Number.isFinite(nll) && nll < bestExpNll) bestExpNll = nll;
  }
  if (!Number.isFinite(bestExpNll)) return 0;
  return Math.max(0, Math.min(30, bestExpNll - heardNll));
}

/**
 * Site-local stream CTC NLL scorer over the aligned 40 ms frames `[f0, f1)` of a single word.
 * Passing this callback to `V6CandidateSpan.streamSeqNll` scores exact minimal-pair contrasts
 * (`NLL(expected) - NLL(swapped)`) so neighbor-word boundary spillover cancels out cleanly!
 */
export function makeStreamWordSeqNll(
  pf: PosteriorFrames | null | undefined,
  start10: number,
  end10: number,
  shift10ms = DEFAULT_V6_SHIFT_10MS,
): ((ids: number[]) => number) | undefined {
  if (!pf || pf.endFrame <= pf.startFrame) return undefined;
  const f0 = Math.max(pf.startFrame, Math.floor((start10 - shift10ms) / 4) - 1);
  const f1 = Math.min(pf.endFrame, Math.ceil((end10 - shift10ms) / 4) + 1);
  if (f1 <= f0) return undefined;
  return (ids: number[]) => pf.nll(ids, f0, f1);
}

async function verifyV6PronunciationNode(opts: {
  timeline: readonly V6TimelineNode[];
  idx: number;
  vad20: Float32Array;
  total20: number;
  cmvn: RunningCmvnBuffer;
  verifier: V6Verifier;
  index: ReferenceIndex;
  gateCfg: V6GateConfig;
  declaredMode: boolean;
  confirmedMemWords?: ReadonlySet<string>;
  includePass?: boolean;
  pf: PosteriorFrames | null;
  tokenToId?: ReadonlyMap<string, number>;
  shift10ms: number;
  nextSeq: () => number;
  allowedClasses?: ReadonlySet<ErrorClass> | null;
}): Promise<{ findings: V6VerificationFinding[]; events: CheckerEvent[] }> {
  const { timeline, idx, vad20, total20, cmvn, verifier, index, gateCfg, declaredMode, confirmedMemWords, includePass, pf, tokenToId, shift10ms, nextSeq, allowedClasses } = opts;
  const sp = timeline[idx];
  const w = index.words[sp.wi];
  const wk = v6WordKey(w);
  if (confirmedMemWords?.has(wk)) return { findings: [], events: [] };

  const prevSp = idx > 0 ? timeline[idx - 1] : null;
  const nextSp = idx + 1 < timeline.length ? timeline[idx + 1] : null;
  const nextNextSp = idx + 2 < timeline.length ? timeline[idx + 2] : null;
  const pw = v6PhraseWindowFor(timeline, idx);
  const vs = v6VadStats(vad20, total20, sp.start10, sp.end10);
  const pausedBefore = !prevSp || v6PauseProbAfter(vad20, total20, prevSp.end10, sp.start10);
  const pausedAfter = v6PauseProbAfter(vad20, total20, sp.end10, nextSp?.start10 ?? null);
  let prevPausedBefore: boolean | undefined;
  if (pw.prevWi != null && prevSp) {
    const prevPrev = idx > 1 ? timeline[idx - 2] : null;
    prevPausedBefore = !prevPrev || v6PauseProbAfter(vad20, total20, prevPrev.end10, prevSp.start10);
  }
  let nextPausedAfter: boolean | undefined;
  if (pw.nextWi != null && nextSp) {
    nextPausedAfter = v6PauseProbAfter(vad20, total20, nextSp.end10, nextNextSp?.start10 ?? null);
  }

  const streamLlr =
    pf && tokenToId ? computeStreamWordLlr(pf, index, sp.wi, sp.start10, sp.end10, tokenToId, shift10ms) : 0;
  const streamSeqNll = makeStreamWordSeqNll(pf, sp.start10, sp.end10, shift10ms);

  const findings = await verifier.verifyCandidate(
    {
      kind: "aligned_word",
      wi: sp.wi,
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
      declaredMode,
      pausedBefore,
      pausedAfter,
      prevPausedBefore,
      nextPausedAfter,
    },
    cmvn,
    index,
    gateCfg,
    { includePass: Boolean(includePass) },
  );

  const outFindings: V6VerificationFinding[] = [];
  const outEvents: CheckerEvent[] = [];
  const lexicalSwap = findings.find((f) => f.errorClass === "wrong_word" && f.lexicalWordSwap && f.gate.state === "confirmed");
  if (lexicalSwap) {
    outFindings.push(lexicalSwap);
    outEvents.push({
      type: "checker",
      v: EVENT_SCHEMA_VERSION,
      id: `v6-lex-${nextSeq()}`,
      state: "confirmed",
      errorClass: "wrong_word",
      location: { surah: w.surah, ayah: w.ayah, word: w.word },
      timeMs: sp.end10 * 10,
      confidence: lexicalSwap.gate.probability,
      expected: index.phonemes.slice(w.start, w.end),
      observed: lexicalSwap.observedTokens,
    });
    return { findings: outFindings, events: outEvents };
  }
  for (const f of findings) {
    if (f.errorClass === "wrong_word") continue;
    outFindings.push(f);
    if (f.gate.state === "confirmed" || f.gate.state === "uncertain") {
      const errorClass = mapV6FindingToErrorClass(f);
      if (allowedClasses && !allowedClasses.has(errorClass)) continue;
      outEvents.push({
        type: "checker",
        v: EVENT_SCHEMA_VERSION,
        id: `v6-pron-${nextSeq()}`,
        state: f.gate.state,
        errorClass,
        location: { surah: w.surah, ayah: w.ayah, word: w.word },
        timeMs: sp.end10 * 10,
        confidence: f.gate.probability,
        expected: index.phonemes.slice(w.start, w.end),
        observed: f.observedTokens,
      });
    }
  }
  return { findings: outFindings, events: outEvents };
}

export async function verifyV6PronunciationTimeline(opts: {
  timeline: readonly V6TimelineNode[];
  vad20: Float32Array;
  total20: number;
  cmvn: RunningCmvnBuffer;
  verifier: V6Verifier;
  index: ReferenceIndex;
  gateCfg: V6GateConfig;
  declaredMode: boolean;
  confirmedMemWords?: ReadonlySet<string>;
  includePass?: boolean;
  evidence?: PhonemeEvidence;
  tokenToId?: ReadonlyMap<string, number>;
  vocabSize?: number;
  shift10ms?: number;
  allowedClasses?: ReadonlySet<ErrorClass> | null;
}): Promise<{ findings: V6VerificationFinding[]; events: CheckerEvent[] }> {
  const {
    timeline,
    vad20,
    total20,
    cmvn,
    verifier,
    index,
    gateCfg,
    declaredMode,
    confirmedMemWords,
    includePass,
    evidence,
    tokenToId,
    vocabSize,
    shift10ms = DEFAULT_V6_SHIFT_10MS,
    allowedClasses = null,
  } = opts;
  const pf = evidence && vocabSize ? buildPosteriorFrames(evidence, vocabSize) : null;
  const allFindings: V6VerificationFinding[] = [];
  const events: CheckerEvent[] = [];
  let seq = 0;
  const nextSeq = () => ++seq;

  for (let idx = 0; idx < timeline.length; idx++) {
    const res = await verifyV6PronunciationNode({
      timeline,
      idx,
      vad20,
      total20,
      cmvn,
      verifier,
      index,
      gateCfg,
      declaredMode,
      confirmedMemWords,
      includePass,
      pf,
      tokenToId,
      shift10ms,
      nextSeq,
      allowedClasses,
    });
    allFindings.push(...res.findings);
    events.push(...res.events);
  }

  return { findings: allFindings, events };
}

export function mapV6FindingToErrorClass(
  f: Pick<V6VerificationFinding, "errorClass" | "expectedToken" | "observedToken">,
): ErrorClass {
  const cls = f.errorClass;
  if (cls === "shadda") return "missing_shadda";
  if (cls === "madd_natural") return "madd_natural";
  if (cls === "makharij") {
    const mapped = f.expectedToken && f.observedToken ? confusionClass(f.expectedToken, f.observedToken) : null;
    return mapped && mapped.startsWith("consonant_") ? mapped : "consonant_other";
  }
  if (cls === "long_vowel") {
    const mapped = f.expectedToken && f.observedToken ? confusionClass(f.expectedToken, f.observedToken) : null;
    return mapped === "vowel_length" ? "vowel_length" : "long_vowel";
  }
  return cls as ErrorClass;
}

export interface CreateV6SessionOptions {
  index: ReferenceIndex;
  phrases?: PhraseAsset;
  model: LoadedModel;
  streamManifest: V6StreamManifest;
  verifier?: V6Verifier;
  gate?: V6GateConfig;
  shift10ms?: number;
  mode: Session["mode"];
  passage: Session["passage"];
  policy: SessionPolicy;
  capabilities: CapabilityEvent;
  recordEvidence?: boolean;
  /** Optional pre-gate memorization candidate hook for live calibration/diagnostics. */
  onCandidate?: V6CandidateCallback;
}

/**
 * Full SDK `Session` implementation backed by `TilawaV6StreamListener` + `TilawaV6Verifier` + `refineV6Timeline`.
 */
export function createV6Session(opts: CreateV6SessionOptions): Session {
  const { index, phrases, model, streamManifest, verifier, mode, passage, policy, capabilities } = opts;
  const gateCfg = opts.gate ?? defaultV6GateConfig();
  const pronAllowedClasses: ReadonlySet<ErrorClass> | null =
    policy.pronunciation && typeof policy.pronunciation === "object" && Array.isArray(policy.pronunciation.classes)
      ? new Set<ErrorClass>(policy.pronunciation.classes)
      : null;
  const pronEnabled = Boolean(policy.pronunciation) && (pronAllowedClasses === null || pronAllowedClasses.size > 0);
  // Alignment shift (default -80 ms for causal c16_l128_r0) converts 40 ms streaming CTC spikes to
  // audio-aligned 10 ms CMVN frames. Never conflate with `verifier.manifest.streamShift10ms` (0).
  const shift10ms = opts.shift10ms ?? streamManifest.shift10ms ?? DEFAULT_V6_SHIFT_10MS;
  const listener = createV6StreamListener(streamManifest, model.backend, { topK: 5 });

  const wordMap = new Map<string, number>();
  for (let i = 0; i < index.words.length; i++) {
    wordMap.set(v6WordKey(index.words[i]), i);
  }
  const tokenToId = new Map<string, number>();
  for (let i = 0; i < streamManifest.tokens.length; i++) {
    tokenToId.set(streamManifest.tokens[i], i + 1);
  }
  const pMinWi = passage ? (wordMap.get(v6WordKey(passage.from)) ?? 0) : 0;
  const pMaxWi = passage ? (wordMap.get(v6WordKey(passage.to)) ?? Infinity) : Infinity;

  const newTracker = () => createTracker(index, {
    mode,
    phrases,
    acquireMs: TRACKER_ACQUIRE_MS,
    refinements: policy.refinements,
    ...(passage ? { passage } : policy.near && { priorRange: { ranges: [policy.near], weight: 1 } }),
  });
  const newChecker = () => createChecker(index, {
    phrases,
    policy: {
      countResolved: policy.countSelfCorrections ?? false,
      confirm: policy.confirm,
      confirmOmission: policy.confirmOmission,
      minConfidence: policy.minConfidence,
      refinements: policy.refinements,
    },
    ...(passage && { passage }),
  });

  let tracker = newTracker();
  let checker = newChecker();
  /** Everything decoded since the start, while it may still be the opening isti'adha; null once settled. */
  let opening: string | null = phrases ? "" : null;

  // The tracker and the checker follow the speech; what is shown stays with the reader's passage.
  const hold = passage && policy.refinements?.passageHold !== false ? createPassageHold(index, passage) : null;

  const shownMistakes = () => (hold ? (hold.show(checker.mistakes()) as CheckerEvent[]) : checker.mistakes());

  const subscribers = new Set<(e: EngineEvent) => void>();
  // Incremental O(1)-amortized buffers (eliminates O(N^2) chunk re-merging on every pushAudio!).
  const pf = new PosteriorFrames(streamManifest.vocabSize);
  let vad20Buf = new Float32Array(3000);
  let total20 = 0;
  const rawTimeline: V6TimelineNode[] = [];
  const recorded: PhonemeEvidence[] = [];
  const pendingVet: CheckerEvent[] = [];
  const latestChecker = new Map<string, CheckerEvent>();
  const confirmedMemWords = new Set<string>();
  const verifiedPronStartsByWi = new Map<number, number[]>();
  const wasPronVerified = (wi: number, start10: number): boolean => {
    const prev = verifiedPronStartsByWi.get(wi);
    return prev !== undefined && prev.some((t) => Math.abs(t - start10) <= 80);
  };
  const markPronVerified = (wi: number, start10: number): void => {
    let prev = verifiedPronStartsByWi.get(wi);
    if (!prev) {
      prev = [];
      verifiedPronStartsByWi.set(wi, prev);
    }
    prev.push(start10);
  };
  let pronSeq = 0;
  const nextPronSeq = () => ++pronSeq;
  let lastPronRawLen = 0;
  let alignedPrefixFrozen: V6TimelineNode[] = [];
  let frozenRawStart = 0;
  let usedAudio = false;
  let finalMistakes: CheckerEvent[] = [];
  let queue = Promise.resolve();
  // Opening-speech buffer for free mode: retains up to the first 5 s of evidence before initial
  // tracker lock so early word-2/3 mistakes made during acquisition can be recovered & acoustically vetted.
  const openingChunks: PhonemeEvidence[] = [];
  let openingReplayed = mode !== "free";
  let openingReplaySeq = 0;
  const OPENING_BUFFER_MAX_MS = 5000;
  const LIVE_VET_LOOKAHEAD_10MS = 50; // 500 ms lookahead for flanking word onset + ±160 ms verifier context
  const LIVE_PRON_PAD_10MS = 30;     // 300 ms trailing audio after next word before live pronunciation check

  const appendChunkBuffers = (ch: V6StreamChunk) => {
    if (ch.evidence.posteriors) pf.append(ch.evidence.posteriors);
    if (ch.nFrames20ms > 0) {
      const need = (total20 + ch.nFrames20ms) * 3;
      if (need > vad20Buf.length) {
        let cap = vad20Buf.length;
        while (cap < need) cap *= 2;
        const next = new Float32Array(cap);
        next.set(vad20Buf.subarray(0, total20 * 3));
        vad20Buf = next;
      }
      vad20Buf.set(ch.vadProbs20ms, total20 * 3);
      total20 += ch.nFrames20ms;
    }
  };

  const emit = (events: EngineEvent[]) => {
    if (hold) {
      events = hold.show(events);
      tracker.awaitReturn(hold.home());
    }
    // The v6 listener provides finalized posterior rows, even during silence. Date the emitted
    // position with that watermark without changing the evidence used for tracker acquisition.
    const audioMs = pf.endFrame * streamManifest.frameMs;
    if (usedAudio && audioMs > 0) {
      events = events.map(e => e.type === "position" ? { ...e, audioMs } : e);
    }
    for (const e of events) {
      if (e.type === "checker") latestChecker.set(e.id, e);
      for (const s of subscribers) s(e);
    }
    if (events.some((e) => e.type === "checker")) {
      finalMistakes = [...latestChecker.values()].filter(
        (e) => e.state === "confirmed" || (policy.countSelfCorrections && e.state === "resolved"),
      );
    }
    return events;
  };

  const stepEvidence = (ev: PhonemeEvidence): EngineEvent[] => {
    if (opts.recordEvidence) recorded.push(ev);
    if (!openingReplayed) {
      const endMs = (ev.posteriors ? ev.posteriors.startFrame + ev.posteriors.nFrames : (ev.phonemes.at(-1)?.end ?? 0)) * ev.frameMs;
      if (endMs <= OPENING_BUFFER_MAX_MS) {
        openingChunks.push(ev);
      } else {
        openingReplayed = true;
        openingChunks.length = 0;
      }
    }
    // Nothing waits for the opening isti'adha. Once it has been said, whatever it was matched to is withdrawn and
    // the search starts over on what follows.
    const withdrawn: EngineEvent[] = [];
    if (opening !== null) {
      const before = opening.length;
      opening += ev.phonemes.map((p) => p.p).join("");
      const end = istiadhaEnd(opening, index, phrases!);
      if (end !== 0) opening = null;
      if (end) {
        let at = before;
        let used = 0;
        while (used < ev.phonemes.length && at < end) at += ev.phonemes[used++].p.length;
        ev = { ...ev, phonemes: ev.phonemes.slice(used) };
        const timeMs = (ev.posteriors ? ev.posteriors.startFrame + ev.posteriors.nFrames : 0) * ev.frameMs;
        if (rawTimeline.length) {
          withdrawn.push({ type: "position", v: EVENT_SCHEMA_VERSION, timeMs, referenceVersion: index.version, expected: null, observed: [], state: "acquiring" });
        }
        for (const e of latestChecker.values()) {
          if (e.state === "suspected" || e.state === "confirmed") withdrawn.push({ ...e, timeMs, state: "uncertain" });
        }
        tracker = newTracker();
        checker = newChecker();
        rawTimeline.length = 0;
        pendingVet.length = 0;
        latestChecker.clear();
        finalMistakes = [];
        alignedPrefixFrozen = [];
        frozenRawStart = 0;
        openingChunks.length = 0;
        openingReplayed = mode !== "free";
      }
    }
    const te = tracker.push(trackerInput(ev));
    const ce = checker.push(ev, te);
    hold?.hear(ev);
    const out = [...withdrawn, ...te, ...ce];
    const wasEmpty = rawTimeline.length === 0;
    for (const e of te) {
      if (e.type === "position" && e.state === "locked" && e.expected) {
        const wi = wordMap.get(v6WordKey(e.expected));
        if (wi !== undefined) {
          const t10 = Math.round((e.timeMs ?? 0) / 10);
          const prev = rawTimeline.at(-1);
          if (!prev || prev.wi !== wi) {
            rawTimeline.push({ wi, t10, start10: Math.max(0, t10 - 60), end10: t10 + 10, ref: e.expected, aligned: false });
          } else {
            prev.t10 = Math.max(prev.t10, t10);
            prev.end10 = Math.max(prev.end10, t10 + 10);
          }
        }
      }
    }
    // One-shot opening replay in free mode: when the tracker first locks mid-ayah (word 2..6),
    // replay the buffered opening audio declared from word 1 of that ayah to recover early mistakes
    // on words 2..(firstLock-1), then send every candidate through the exact same acoustic verifier!
    if (!openingReplayed && wasEmpty && rawTimeline.length > 0 && verifier && usedAudio) {
      openingReplayed = true;
      const firstNode = rawTimeline[0];
      const replayBuf = openingChunks.splice(0);
      if (firstNode.ref.word >= 2 && firstNode.ref.word <= 6 && replayBuf.length >= 2) {
        const startWi = firstNode.wi - (firstNode.ref.word - 1);
        const startWord = index.words[startWi];
        if (startWord && startWord.surah === firstNode.ref.surah && startWord.ayah === firstNode.ref.ayah && startWord.word === 1) {
          const endWi = Math.min(index.words.length - 1, firstNode.wi + 2);
          const openingPassage = { from: startWord, to: index.words[endWi] };
          const rTracker = createTracker(index, {
            mode: "memorization",
            phrases,
            acquireMs: TRACKER_ACQUIRE_MS,
            refinements: policy.refinements,
            passage: openingPassage,
          });
          const rChecker = createChecker(index, {
            phrases,
            policy: {
              countResolved: policy.countSelfCorrections ?? false,
              confirm: policy.confirm,
              confirmOmission: policy.confirmOmission,
              minConfidence: policy.minConfidence,
              refinements: policy.refinements,
            },
            passage: openingPassage,
          });
          const prefixNodes: V6TimelineNode[] = [];
          const replayChecks: CheckerEvent[] = [];
          for (const chunk of replayBuf) {
            const rte = rTracker.push(trackerInput(chunk));
            const rce = rChecker.push(chunk, rte);
            for (const re of rte) {
              if (re.type === "position" && re.state === "locked" && re.expected) {
                const rwi = wordMap.get(v6WordKey(re.expected));
                if (rwi !== undefined && rwi >= startWi && rwi < firstNode.wi) {
                  const rt10 = Math.round((re.timeMs ?? 0) / 10);
                  const rprev = prefixNodes.at(-1);
                  if (!rprev || rprev.wi !== rwi) {
                    prefixNodes.push({ wi: rwi, t10: rt10, start10: Math.max(0, rt10 - 60), end10: rt10 + 10, ref: re.expected, aligned: false });
                  } else {
                    rprev.t10 = Math.max(rprev.t10, rt10);
                    rprev.end10 = Math.max(rprev.end10, rt10 + 10);
                  }
                }
              }
            }
            replayChecks.push(...rce);
          }
          const rteEnd = rTracker.end();
          replayChecks.push(...rChecker.end(rteEnd));
          // Only keep prefix/candidates if word 1 itself was actually heard (prevents false alarms when
          // a user intentionally starts mid-ayah at word 3 or 4!).
          const heardWord1 = prefixNodes.some((n) => n.wi === startWi);
          if (heardWord1) {
            rawTimeline.unshift(...prefixNodes);
            const seenLoc = new Set<string>();
            for (const rce of replayChecks) {
              if (
                rce.state === "confirmed" &&
                (rce.errorClass === "wrong_word" || rce.errorClass === "omitted_word" || rce.errorClass === "added_word") &&
                rce.location.surah === firstNode.ref.surah &&
                rce.location.ayah === firstNode.ref.ayah &&
                rce.location.word >= 2 &&
                rce.location.word < firstNode.ref.word
              ) {
                const lk = `${rce.errorClass}@${v6WordKey(rce.location)}`;
                if (seenLoc.has(lk)) continue;
                seenLoc.add(lk);
                pendingVet.push({ ...rce, id: `v6-open-${++openingReplaySeq}` });
              }
            }
          }
        }
      }
    }
    if (verifier && usedAudio) {
      // Stream position events AND suspected/resolved checker updates live immediately!
      // Queue `confirmed` checker alerts for low-latency (~500 ms) live mid-session verifier vetting.
      const live: EngineEvent[] = [];
      for (const e of out) {
        if (e.type === "checker" && e.state === "confirmed") {
          pendingVet.push(e);
        } else {
          if (e.type === "checker" && e.state === "resolved" && pendingVet.length) {
            for (let i = pendingVet.length - 1; i >= 0; i--) {
              if (pendingVet[i].id === e.id) pendingVet.splice(i, 1);
            }
          }
          live.push(e);
        }
      }
      return emit(live);
    }
    return emit(out);
  };

  // Effective upper word bound: honour declared passage, while expanding if the tracker follows past `toAyah`.
  const effectiveMaxWi = () => {
    if (!Number.isFinite(pMaxWi)) return pMaxWi;
    let hi = pMaxWi;
    for (let i = rawTimeline.length - 1; i >= 0 && i >= rawTimeline.length - 12; i--) {
      if (rawTimeline[i].wi > hi) hi = rawTimeline[i].wi;
    }
    return hi;
  };

  // Aligns only the active tail of rawTimeline (keeping finalized earlier 25-word chunks frozen so
  // incremental pushAudio alignment stays O(1) even on 30-minute continuous recitations!).
  const getAlignedTimeline = (fillGaps: boolean): V6TimelineNode[] => {
    if (!rawTimeline.length) return [];
    const curMaxWi = effectiveMaxWi();
    if (fillGaps) {
      // Split rawTimeline into the same deterministic chunks as refineV6TimelineFromPosteriorFrames
      // and freeze completed prefix chunks once >2 chunks exist.
      const tailRaw = rawTimeline.slice(frozenRawStart);
      const tailAligned = refineV6TimelineFromPosteriorFrames(pf, tailRaw, index, tokenToId, {
        minWi: pMinWi,
        maxWi: curMaxWi,
        fillGaps: true,
        shift10ms,
      });
      return alignedPrefixFrozen.length ? [...alignedPrefixFrozen, ...tailAligned] : tailAligned;
    }
    // For memorization vetting, align the recent 80-word tail so delayed skip confirmations keep their left anchor.
    const tailStart = Math.max(0, rawTimeline.length - 80);
    return refineV6TimelineFromPosteriorFrames(pf, rawTimeline.slice(tailStart), index, tokenToId, {
      minWi: pMinWi,
      maxWi: curMaxWi,
      fillGaps: false,
      shift10ms,
    });
  };

  const flushPendingVet = async (forceAll: boolean): Promise<EngineEvent[]> => {
    if (!verifier || !pendingVet.length) return [];
    const audioEnd10 = total20 * 2;
    const ready: CheckerEvent[] = [];
    const keepPending: CheckerEvent[] = [];
    for (const ev of pendingVet) {
      const t10 = Math.round((ev.timeMs ?? 0) / 10);
      if (forceAll || audioEnd10 >= t10 + LIVE_VET_LOOKAHEAD_10MS) {
        ready.push(ev);
      } else {
        keepPending.push(ev);
      }
    }
    if (!ready.length) return [];
    pendingVet.length = 0;
    pendingVet.push(...keepPending);

    const alignedTimeline = getAlignedTimeline(false);
    const wordSpanByWi = buildV6WordSpanIndex(alignedTimeline);

    const vettedOut: CheckerEvent[] = [];
    for (const ev of ready) {
      const res = await vetSingleV6MemorizationEvent({
        ev,
        timeline: alignedTimeline,
        wordSpanByWi,
        vad20: vad20Buf,
        total20,
        cmvn: listener.cmvn,
        verifier,
        index,
        wordMap,
        gateCfg,
        declaredMode: mode === "memorization",
        pf,
        tokenToId,
        shift10ms,
        minWi: pMinWi,
        maxWi: effectiveMaxWi(),
        onCandidate: opts.onCandidate,
      });
      if (res.keep) {
        vettedOut.push(ev);
        if (ev.location) confirmedMemWords.add(v6WordKey(ev.location));
      } else {
        vettedOut.push({ ...ev, state: "uncertain" });
      }
    }
    return emit(vettedOut);
  };

  const flushIncrementalPronunciation = async (forceAll: boolean): Promise<EngineEvent[]> => {
    if (!verifier || !pronEnabled || !rawTimeline.length) return [];
    if (!forceAll && rawTimeline.length === lastPronRawLen) {
      return [];
    }
    lastPronRawLen = rawTimeline.length;
    const audioEnd10 = total20 * 2;

    // Freeze any completed 25-word prefix chunk directly from the current tail alignment once
    // >= 30 tail words exist so long sessions stay O(1) per word without re-emitting earlier words.
    if (!forceAll && rawTimeline.length - frozenRawStart >= 30) {
      const cutRawIdx = frozenRawStart + 25;
      const cutNode = rawTimeline[cutRawIdx - 1];
      const tailRaw = rawTimeline.slice(frozenRawStart);
      const tailAligned = refineV6TimelineFromPosteriorFrames(pf, tailRaw, index, tokenToId, {
        minWi: pMinWi,
        maxWi: effectiveMaxWi(),
        fillGaps: true,
        shift10ms,
      });
      let splitIdx = -1;
      for (let i = tailAligned.length - 1; i >= 0; i--) {
        if (tailAligned[i].wi === cutNode.wi && tailAligned[i].start10 <= cutNode.end10 + 40) {
          splitIdx = i;
          break;
        }
      }
      if (splitIdx >= 0) {
        alignedPrefixFrozen = [...alignedPrefixFrozen, ...tailAligned.slice(0, splitIdx + 1)];
        frozenRawStart = cutRawIdx;
      }
    }

    const aligned = getAlignedTimeline(true);
    const pendingMemWis = new Set<number>();
    for (const ev of pendingVet) {
      if (ev.location) {
        const w = wordMap.get(v6WordKey(ev.location));
        if (w !== undefined) pendingMemWis.add(w);
      }
    }

    // Verify word `idx` only once `idx + 1` is complete and `idx + 2` has locked (so `nextWi` and
    // `nextPausedAfter` are settled, matching batch!), unless `forceAll` at session end.
    const maxIdx = forceAll ? aligned.length : Math.max(0, aligned.length - 2);
    const pronEvents: CheckerEvent[] = [];
    for (let idx = 0; idx < maxIdx; idx++) {
      const sp = aligned[idx];
      if (wasPronVerified(sp.wi, sp.start10)) continue;
      if (!forceAll) {
        const nextSp = aligned[idx + 1];
        if (!nextSp || audioEnd10 < nextSp.end10 + LIVE_PRON_PAD_10MS) break;
        if (pendingMemWis.has(sp.wi)) continue;
      }
      markPronVerified(sp.wi, sp.start10);
      const res = await verifyV6PronunciationNode({
        timeline: aligned,
        idx,
        vad20: vad20Buf,
        total20,
        cmvn: listener.cmvn,
        verifier,
        index,
        gateCfg,
        declaredMode: mode === "memorization",
        confirmedMemWords,
        pf,
        tokenToId,
        shift10ms,
        nextSeq: nextPronSeq,
        allowedClasses: pronAllowedClasses,
      });
      if (res.events.length) {
        for (const ev of res.events) {
          if (ev.errorClass === "wrong_word" && ev.location) confirmedMemWords.add(v6WordKey(ev.location));
        }
        pronEvents.push(...res.events);
      }
    }
    return pronEvents.length ? emit(pronEvents) : [];
  };

  const serial = <T>(f: () => Promise<T>) => {
    const run = queue.then(f);
    queue = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  };

  return {
    mode,
    passage,
    capabilities,
    subscribe(fn) {
      subscribers.add(fn);
      fn(capabilities);
      return () => subscribers.delete(fn);
    },
    pushAudio: (samples, sampleRate) =>
      serial(async () => {
        usedAudio = true;
        const outChunks = await listener.pushAudio(samples, sampleRate);
        const emitted: EngineEvent[] = [];
        for (const ch of outChunks) {
          appendChunkBuffers(ch);
          emitted.push(...stepEvidence(ch.evidence));
        }
        if (verifier && pendingVet.length) {
          emitted.push(...(await flushPendingVet(false)));
        }
        if (verifier && pronEnabled) {
          emitted.push(...(await flushIncrementalPronunciation(false)));
        }
        return emitted;
      }),
    end: () =>
      serial(async () => {
        const tailChunks = await listener.end();
        const emitted: EngineEvent[] = [];
        for (const ch of tailChunks) {
          appendChunkBuffers(ch);
          emitted.push(...stepEvidence(ch.evidence));
        }
        const teEnd = tracker.end();
        const ceEnd = checker.end(teEnd);
        for (const e of teEnd) {
          if (e.type === "position" && e.state === "locked" && e.expected) {
            const wi = wordMap.get(v6WordKey(e.expected));
            if (wi !== undefined) {
              const t10 = Math.round((e.timeMs ?? 0) / 10);
              const prev = rawTimeline.at(-1);
              if (!prev || prev.wi !== wi) {
                rawTimeline.push({ wi, t10, start10: Math.max(0, t10 - 60), end10: t10 + 10, ref: e.expected, aligned: false });
              } else {
                prev.t10 = Math.max(prev.t10, t10);
                prev.end10 = Math.max(prev.end10, t10 + 10);
              }
            }
          }
        }
        emitted.push(...emit(teEnd));

        if (!verifier) {
          emitted.push(...emit(ceEnd));
          finalMistakes = shownMistakes();
          return emitted;
        }

        const nonConfirmedEnd: CheckerEvent[] = [];
        for (const e of ceEnd) {
          if (e.state === "confirmed") pendingVet.push(e);
          else nonConfirmedEnd.push(e);
        }
        if (nonConfirmedEnd.length) emitted.push(...emit(nonConfirmedEnd));
        emitted.push(...(await flushPendingVet(true)));

        if (pronEnabled) {
          emitted.push(...(await flushIncrementalPronunciation(true)));
        }

        return emitted;
      }),
    pushEvidence: (e) => {
      if (usedAudio) throw new Error("Cannot mix pushEvidence() with pushAudio() in the same session");
      return stepEvidence(e);
    },
    endEvidence: () => {
      if (usedAudio) throw new Error("Cannot call endEvidence() after pushAudio(); use await session.end() for acoustic verification");
      const te = tracker.end();
      const ce = checker.end(te);
      finalMistakes = shownMistakes();
      return emit([...te, ...ce]);
    },
    mistakes: () => finalMistakes,
    evidence: () => (opts.recordEvidence ? recorded : []),
  };
}
