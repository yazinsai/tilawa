/**
 * Tilawa v6 CTC Viterbi forced aligner for exact acoustic word spans (`[start10ms, end10ms]`).
 *
 * Maps a sequence of reference word indices onto 40 ms streaming `PosteriorFrames` so
 * `TilawaV6Verifier` receives exact acoustic word boundaries (to ±40 ms) rather than
 * tracker lock-emission timestamps.
 */

import { PosteriorFrames } from "./ctc.js";
import type { PhonemeEvidence } from "./evidence.js";
import type { ReferenceIndex } from "./reference.js";

export interface AlignedWordSpan {
  wi: number;
  start40: number;
  end40: number; // exclusive
  start10: number;
  end10: number; // exclusive
  meanLogProb: number;
}

/**
 * Forced-align `wordIndices` onto `posteriors` over 40 ms frame window `[frameFrom, frameTo)`.
 * Returns exact acoustic spans for each word in `wordIndices`, or null if alignment is infeasible.
 */
export function alignWordsCtc40ms(
  pf: PosteriorFrames,
  index: ReferenceIndex,
  wordIndices: readonly number[],
  frameFrom: number,
  frameTo: number,
  options: { shift10ms?: number; tokenToId: ReadonlyMap<string, number> },
): AlignedWordSpan[] | null {
  const f0 = Math.max(pf.startFrame, frameFrom);
  const f1 = Math.min(pf.endFrame, frameTo);
  const T = f1 - f0;
  if (T <= 0 || wordIndices.length === 0) return null;

  const tokMap = options.tokenToId;

  const labels: number[] = [];
  const wordLabelRanges: { wi: number; lo: number; hi: number }[] = [];
  for (const wi of wordIndices) {
    const w = index.words[wi];
    if (!w || w.end <= w.start) continue;
    const lo = labels.length;
    for (let p = w.start; p < w.end; p++) {
      const id = tokMap.get(index.phonemes[p]);
      if (id !== undefined && id > 0) labels.push(id);
    }
    if (labels.length > lo) {
      wordLabelRanges.push({ wi, lo, hi: labels.length });
    }
  }
  const L = labels.length;
  if (L === 0) return null;

  // Standard CTC expanded state sequence: [0, l_0, 0, l_1, ..., 0], length S = 2*L + 1
  const S = 2 * L + 1;
  if (T < L) return null; // Too few frames to emit every label (strict CTC feasibility)

  const stateTok = new Int32Array(S);
  for (let i = 0; i < L; i++) stateTok[2 * i + 1] = labels[i];

  const NEG_INF = -1e30;
  let prev = new Float64Array(S).fill(NEG_INF);
  let cur = new Float64Array(S).fill(NEG_INF);
  // Backpointer stores delta in {0, 1, 2} (s - prevS) using Uint8Array (tiny memory!)
  const bp = new Uint8Array(T * S);

  const row0 = pf.row(f0);
  prev[0] = row0[0];
  prev[1] = row0[stateTok[1]];

  for (let t = 1; t < T; t++) {
    const row = pf.row(f0 + t);
    const bpOff = t * S;
    cur.fill(NEG_INF);
    for (let s = 0; s < S; s++) {
      let best = prev[s];
      let delta = 0;
      if (s >= 1 && prev[s - 1] > best) {
        best = prev[s - 1];
        delta = 1;
      }
      if (s >= 2 && stateTok[s] !== 0 && stateTok[s] !== stateTok[s - 2] && prev[s - 2] > best) {
        best = prev[s - 2];
        delta = 2;
      }
      if (best > NEG_INF * 0.5) {
        cur[s] = best + row[stateTok[s]];
        bp[bpOff + s] = delta;
      }
    }
    const tmp = prev;
    prev = cur;
    cur = tmp;
  }

  let s = prev[S - 1] >= prev[S - 2] ? S - 1 : S - 2;
  if (prev[s] <= NEG_INF * 0.5) return null;

  const path = new Int32Array(T);
  for (let t = T - 1; t >= 0; t--) {
    path[t] = s;
    s -= bp[t * S + s];
  }

  // Extract first & last 40 ms frame for each label index 0..L-1
  const lblFirst = new Int32Array(L).fill(-1);
  const lblLast = new Int32Array(L).fill(-1);
  const lblSumLp = new Float64Array(L);
  const lblCnt = new Int32Array(L);

  for (let t = 0; t < T; t++) {
    const st = path[t];
    if ((st & 1) === 1) {
      const li = st >> 1;
      const absF = f0 + t;
      if (lblFirst[li] === -1) lblFirst[li] = absF;
      lblLast[li] = absF;
      lblSumLp[li] += pf.row(absF)[stateTok[st]];
      lblCnt[li]++;
    }
  }

  const shift10 = options.shift10ms ?? 0;
  const spans: AlignedWordSpan[] = [];
  for (const r of wordLabelRanges) {
    let wStart = -1;
    let wEnd = -1;
    let sumLp = 0;
    let cnt = 0;
    for (let li = r.lo; li < r.hi; li++) {
      if (lblFirst[li] !== -1) {
        if (wStart === -1 || lblFirst[li] < wStart) wStart = lblFirst[li];
        if (lblLast[li] + 1 > wEnd) wEnd = lblLast[li] + 1;
        sumLp += lblSumLp[li];
        cnt += lblCnt[li];
      }
    }
    if (wStart === -1 || wEnd <= wStart) continue;
    // Expand word edge symmetrically by 1 half-frame (20 ms) so CTC peak spikes cover the full phoneme body
    const s10 = Math.max(0, wStart * 4 + shift10 - 2);
    const e10 = Math.max(s10 + 8, wEnd * 4 + shift10 + 2);
    spans.push({
      wi: r.wi,
      start40: wStart,
      end40: wEnd,
      start10: s10,
      end10: e10,
      meanLogProb: cnt > 0 ? sumLp / cnt : -10,
    });
  }
  return spans;
}

/** Convenience wrapper that constructs `PosteriorFrames` from a `PhonemeEvidence` object. */
export function buildPosteriorFrames(evidence: PhonemeEvidence, vocabSize: number): PosteriorFrames | null {
  if (!evidence.posteriors || evidence.posteriors.nFrames <= 0) return null;
  const pf = new PosteriorFrames(vocabSize);
  pf.append(evidence.posteriors);
  return pf;
}

/**
 * When a tracker acquires mid-phrase (e.g., on word 2 or 3 of a short clip or ayah),
 * test prepending `k = 0..maxBackfill` preceding words from the same ayah before `lockedWords[0]`
 * and pick the prefix minimizing total CTC NLL over `[frameFrom, frameTo)`.
 *
 * This both (a) stops CTC forced alignment from swallowing unspoken/un-locked lead-in audio
 * into `lockedWords[0]`, and (b) brings early acquisition words (e.g. word 1 of Al-Fatihah or
 * word 2 of a 3-word clip) cleanly into full-coverage verification without any oracle info!
 */
export function backfillPrefixWordsCtc(
  pf: PosteriorFrames,
  index: ReferenceIndex,
  lockedWordIndices: readonly number[],
  frameFrom: number,
  frameTo: number,
  options: { maxBackfill?: number; minWi?: number; tokenToId: ReadonlyMap<string, number> },
): number[] {
  if (lockedWordIndices.length === 0) return [];
  const firstWi = lockedWordIndices[0];
  const firstW = index.words[firstWi];
  if (!firstW) return [...lockedWordIndices];
  const maxK = options.maxBackfill ?? 3;
  const minWi = options.minWi ?? 0;
  const f0 = Math.max(pf.startFrame, frameFrom);
  const f1 = Math.min(pf.endFrame, frameTo);
  if (f1 <= f0) return [...lockedWordIndices];

  const encodeWord = (wi: number): number[] => {
    const w = index.words[wi];
    if (!w || w.end <= w.start) return [];
    const ids: number[] = [];
    for (let p = w.start; p < w.end; p++) {
      const id = options.tokenToId.get(index.phonemes[p]);
      if (id !== undefined && id > 0) ids.push(id);
    }
    return ids;
  };

  // Bound scoring strictly to the acoustic end of `tailWis` (never past `tailWis` into later words of a chunk!).
  const tailWis = lockedWordIndices.slice(0, Math.min(6, lockedWordIndices.length));
  const tailIds = tailWis.flatMap(encodeWord);
  if (!tailIds.length) return [...lockedWordIndices];

  const fullBaseAligned = alignWordsCtc40ms(pf, index, lockedWordIndices, f0, f1, { tokenToId: options.tokenToId });
  const tailEnd =
    fullBaseAligned && fullBaseAligned.length >= tailWis.length
      ? Math.min(f1, fullBaseAligned[tailWis.length - 1].end40 + 2)
      : f1;
  const baseTailAligned = alignWordsCtc40ms(pf, index, tailWis, f0, tailEnd, { tokenToId: options.tokenToId });
  const baseFirstLp = baseTailAligned?.[0]?.meanLogProb ?? -10;

  let bestK = 0;
  let bestNll = pf.nll(tailIds, f0, tailEnd);
  const prefWis: number[] = [];
  for (let k = 1; k <= maxK; k++) {
    const candWi = firstWi - k;
    if (candWi < minWi) break;
    const cw = index.words[candWi];
    if (!cw || cw.surah !== firstW.surah || cw.ayah !== firstW.ayah) break;
    const candWordIds = encodeWord(candWi);
    if (!candWordIds.length) break;
    prefWis.unshift(candWi);
    const candWis = [...prefWis, ...tailWis];
    const fullIds = [...prefWis.flatMap(encodeWord), ...tailIds];
    if (tailEnd - f0 < fullIds.length) break;
    const nll = pf.nll(fullIds, f0, tailEnd);
    const minGain = Math.max(8.0, 2.0 * candWordIds.length);
    if (nll >= bestNll - minGain) break;
    // Acoustic verification: every prepended prefix word must have strong acoustic evidence (meanLogProb >= -1.25,
    // duration >= 80 ms) and must NOT degrade the original first locked word's alignment quality!
    const candAligned = alignWordsCtc40ms(pf, index, candWis, f0, tailEnd, { tokenToId: options.tokenToId });
    if (!candAligned || candAligned.length !== candWis.length) break;
    let prefixValid = true;
    for (let pi = 0; pi < k; pi++) {
      const sp = candAligned[pi];
      if (sp.meanLogProb < -1.25 || sp.end40 - sp.start40 < 2) {
        prefixValid = false;
        break;
      }
    }
    if (!prefixValid || candAligned[k].meanLogProb < baseFirstLp - 0.35) break;
    bestNll = nll;
    bestK = k;
  }
  if (bestK === 0) return [...lockedWordIndices];
  const added: number[] = [];
  for (let k = bestK; k >= 1; k--) added.push(firstWi - k);
  return [...added, ...lockedWordIndices];
}

/**
 * Fill 1-word interior tracker skips (e.g., `wi -> wi+2`) ONLY when the intermediate word `wi+1`
 * improves CTC NLL by at least 3.0 nats (meaning the word WAS actually recited and merely skipped
 * by the tracker's lock cadence — never filling genuinely omitted words!).
 */
export function fillSpokenGapsCtc(
  pf: PosteriorFrames,
  index: ReferenceIndex,
  wordIndices: readonly number[],
  frameFrom: number,
  frameTo: number,
  options: { tokenToId: ReadonlyMap<string, number>; minGainNats?: number },
): number[] {
  if (wordIndices.length < 2) return [...wordIndices];
  const f0 = Math.max(pf.startFrame, frameFrom);
  const f1 = Math.min(pf.endFrame, frameTo);
  if (f1 <= f0) return [...wordIndices];
  const minGain = options.minGainNats ?? 3.0;

  const encodeWord = (wi: number): number[] => {
    const w = index.words[wi];
    if (!w || w.end <= w.start) return [];
    const ids: number[] = [];
    for (let p = w.start; p < w.end; p++) {
      const id = options.tokenToId.get(index.phonemes[p]);
      if (id !== undefined && id > 0) ids.push(id);
    }
    return ids;
  };

  let cur = [...wordIndices];
  let curIds = cur.flatMap(encodeWord);
  if (f1 - f0 < curIds.length) return cur;
  let curNll = pf.nll(curIds, f0, f1);

  for (let i = 0; i < cur.length - 1; i++) {
    if (cur[i + 1] === cur[i] + 2) {
      const midWi = cur[i] + 1;
      const wA = index.words[cur[i]];
      const wM = index.words[midWi];
      const wB = index.words[cur[i + 1]];
      if (!wA || !wM || !wB || wM.surah !== wA.surah || wM.ayah !== wA.ayah) continue;
      const cand = [...cur.slice(0, i + 1), midWi, ...cur.slice(i + 1)];
      const candIds = cand.flatMap(encodeWord);
      if (f1 - f0 < candIds.length) continue;
      const candNll = pf.nll(candIds, f0, f1);
      if (candNll < curNll - minGain) {
        cur = cand;
        curNll = candNll;
        i++; // skip past newly inserted word
      }
    }
  }
  return cur;
}
