import {
  ARTICULATORY_CLASSES,
  confusionClass,
  ctcNll,
  effectiveArticulatoryClass,
} from "@tilawa/core";
import type {
  CompletedPronunciationWord,
  PronunciationConfig,
  PronunciationErrorClass,
  PronunciationJudgment,
  ReferenceIndex,
  VerifiedPronunciationJudgment,
} from "@tilawa/core";
import type { InferenceBackend } from "./model.js";

/** Manifest metadata for the Tilawa v5 LocalWordMicroscope ONNX verifier. */
export interface WordVerifierSpec {
  id: string;
  version: string;
  /** URL prefix of the verifier file; `file` is fetched from here. */
  base: string;
  file: string;
  bytes: number;
  sha256: string;
  inventory: string;
  /** Token `i + 1` is `tokens[i]`; 0 is CTC blank (38 tokens total for `tilawa-atomic-v3`). */
  tokens: string;
  /** Causal latency shift of the streaming tracker in 10 ms fbank frames (default 8 = 80 ms). */
  streamShift10ms?: number;
}

export interface WordVerifier {
  readonly spec: WordVerifierSpec;
  readonly backend: InferenceBackend;
  /** Runs the local word verifier on one completed aligned word and returns any pronunciation/tajweed findings. */
  verifyWord(
    site: CompletedPronunciationWord,
    fbankSlice: (startFrame10ms: number, endFrame10ms: number) => Float32Array | null,
    totalFrames10ms: number,
    index: ReferenceIndex,
    cfg: PronunciationConfig,
  ): Promise<VerifiedPronunciationJudgment[]>;
  release(): Promise<void>;
}

const MEL_BINS = 80;
const VOCAB_SIZE = 38;
const MIN_CROP_10MS = 16;
const MAX_CROP_10MS = 380;
const CROP_PAD_10MS = 6;
const DEFAULT_SHIFT_10MS = 8;
const GEM_SPAN_PAD_20MS = 4;
const MAX_DROP_GAP_20MS = 20; // 400 ms or less between consonants to avoid scoring interruptions
const DROP_VOWEL_LOGP = -2.5; // a peak above ~8% is enough to veto a deletion
const MIN_LOCAL_DROP_LLR = 2; // require local support even when the early head is very confident

/** Nats by which a word with one consonant replaced must beat the word as written. */
const WAW_FA_NEED = 5;
const ATTESTED_SWAP_NEED = 9;

const CONSONANTS = [..."ءبتثجحخدذرزسشصضطظعغفقكلمنهوي"];
const SHORT_VOWELS = new Set(["a", "i", "u"]);
/** The consonant a final short vowel glides into without a seam. */
const GLIDE_OF: Record<string, string> = { u: "و", i: "ي" };
const ALL_VOWELS = new Set(["a", "i", "u", "A", "I", "U"]);
const NASALS = new Set(["ن", "م", "ں"]);
const QALQALAH_LETTERS = new Set(["ق", "ط", "ب", "ج", "د"]);

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

function softmax3At(logits: Float32Array, frame: number): [number, number, number] {
  const o = frame * 3;
  const a = logits[o], b = logits[o + 1], c = logits[o + 2];
  const m = Math.max(a, b, c);
  const ea = Math.exp(a - m), eb = Math.exp(b - m), ec = Math.exp(c - m);
  const z = ea + eb + ec;
  return [ea / z, eb / z, ec / z];
}

/** Per-crop CMVN normalization matching `tools/v5_word_microscope.py:normalize_crop_fbank`. */
export function normalizeCropFbank(raw: Float32Array, t10: number): Float32Array {
  const out = new Float32Array(t10 * MEL_BINS);
  for (let m = 0; m < MEL_BINS; m++) {
    let sum = 0;
    for (let t = 0; t < t10; t++) sum += raw[t * MEL_BINS + m];
    const mean = sum / t10;
    let sq = 0;
    for (let t = 0; t < t10; t++) {
      const d = raw[t * MEL_BINS + m] - mean;
      sq += d * d;
    }
    const invStd = 1 / (Math.sqrt(sq / t10) + 1e-5);
    for (let t = 0; t < t10; t++) {
      out[t * MEL_BINS + m] = (raw[t * MEL_BINS + m] - mean) * invStd;
    }
  }
  return out;
}

/**
 * Exact 0-latency 20 ms CTC Viterbi forced alignment of `targetIds` over `[T20, VOCAB_SIZE]` log-probabilities.
 * Returns half-open `[startFrame20, endFrame20)` spans per target token, or null if alignment is impossible.
 */
export function ctcViterbiAlign20ms(
  logProbs: Float32Array,
  t20: number,
  targetIds: readonly number[],
  vocabSize: number = VOCAB_SIZE,
): [number, number][] | null {
  const L = targetIds.length;
  if (L === 0 || t20 < L) return null;
  const M = 2 * L + 1;
  const S = new Int32Array(M);
  for (let i = 0; i < L; i++) S[2 * i + 1] = targetIds[i];

  const NEG_INF = -1e30;
  let prev = new Float64Array(M).fill(NEG_INF);
  let curr = new Float64Array(M).fill(NEG_INF);
  const back = new Int8Array(t20 * M);

  prev[0] = logProbs[S[0]];
  if (M > 1) prev[1] = logProbs[S[1]];

  for (let t = 1; t < t20; t++) {
    curr.fill(NEG_INF);
    const rowOff = t * vocabSize;
    const bpOff = t * M;
    for (let s = 0; s < M; s++) {
      let best = prev[s];
      let step = 0;
      if (s > 0 && prev[s - 1] > best) {
        best = prev[s - 1];
        step = 1;
      }
      if (s > 1 && S[s] !== 0 && S[s] !== S[s - 2] && prev[s - 2] > best) {
        best = prev[s - 2];
        step = 2;
      }
      if (best > NEG_INF * 0.5) {
        curr[s] = best + logProbs[rowOff + S[s]];
        back[bpOff + s] = step;
      }
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }

  let s = M - 1;
  if (M >= 2 && prev[M - 2] > prev[M - 1]) s = M - 2;
  if (!(prev[s] > NEG_INF * 0.5)) return null;

  const path = new Int32Array(t20);
  path[t20 - 1] = s;
  for (let t = t20 - 1; t > 0; t--) {
    s -= back[t * M + s];
    path[t - 1] = s;
  }

  const spans: [number, number][] = Array.from({ length: L }, () => [-1, -1]);
  for (let t = 0; t < t20; t++) {
    const st = path[t];
    if ((st & 1) === 1) {
      const k = st >> 1;
      if (spans[k][0] < 0) spans[k][0] = t;
      spans[k][1] = t + 1;
    }
  }
  for (let k = 0; k < L; k++) {
    if (spans[k][0] < 0) return null;
  }
  return spans;
}

/** `max_{j != exp, 2 <= j <= 36} peak(j) - peak(exp)` over aligned 20 ms span `[a20, b20)`. */
export function wordCtcPhoneLlr(
  logProbs: Float32Array,
  t20: number,
  a20: number,
  b20: number,
  expectedId: number,
  vocabSize: number = VOCAB_SIZE,
): { llr: number; bestId: number } {
  const a = Math.max(0, Math.min(t20 - 1, a20));
  const b = Math.max(a + 1, Math.min(t20, b20));
  let expPeak = -1e30;
  let bestId = -1;
  let bestPeak = -1e30;
  // Valid non-blank, non-boundary, non-foreign phoneme tokens are 2..vocabSize-2 (2..36 for tilawa-atomic-v3).
  const maxValid = vocabSize - 2;
  for (let j = 2; j <= maxValid; j++) {
    let peak = -1e30;
    for (let t = a; t < b; t++) {
      const v = logProbs[t * vocabSize + j];
      if (v > peak) peak = v;
    }
    if (j === expectedId) {
      expPeak = peak;
    } else if (peak > bestPeak) {
      bestPeak = peak;
      bestId = j;
    }
  }
  return { llr: bestPeak - expPeak, bestId };
}

interface ConsonantSwap {
  word: string;
  at: number;
  letter: string;
  need: number;
}

const swapCache = new WeakMap<ReferenceIndex, { words: Set<string>; swaps: Map<string, ConsonantSwap[]> }>();

/**
 * Readings of `word` with one consonant replaced, outside `MAKHARIJ_TABLE`: a word-initial و or ف as the other, and
 * any replacement that is itself a word of the reference. Two equal letters in a row are left out.
 */
function consonantSwaps(index: ReferenceIndex, word: string): ConsonantSwap[] {
  let cache = swapCache.get(index);
  if (!cache) {
    cache = { words: new Set(index.words.map(w => index.phonemes.slice(w.start, w.end))), swaps: new Map() };
    swapCache.set(index, cache);
  }
  let swaps = cache.swaps.get(word);
  if (!swaps) {
    swaps = [];
    for (let at = 0; at < word.length; at++) {
      const ch = word[at];
      if (!CONSONANTS.includes(ch) || word[at - 1] === ch || word[at + 1] === ch) continue;
      for (const letter of CONSONANTS) {
        if (letter === ch || confusionClass(ch, letter)) continue;
        const heard = word.slice(0, at) + letter + word.slice(at + 1);
        const wawFa = at === 0 && (ch + letter === "وف" || ch + letter === "فو");
        if (wawFa || cache.words.has(heard)) {
          swaps.push({ word: heard, at, letter, need: wawFa ? WAW_FA_NEED : ATTESTED_SWAP_NEED });
        }
      }
    }
    cache.swaps.set(word, swaps);
  }
  return swaps;
}

/** Creates a runtime-neutral Tilawa v5 LocalWordMicroscope verifier over any ONNX `InferenceBackend`. */
export function createWordVerifier(spec: WordVerifierSpec, backend: InferenceBackend): WordVerifier {
  const charToId = new Map<string, number>();
  const idToChar: string[] = [""];
  for (let i = 0; i < spec.tokens.length; i++) {
    const ch = spec.tokens[i];
    charToId.set(ch, i + 1);
    idToChar.push(ch);
  }
  const vowelIds = [...ALL_VOWELS].map(v => charToId.get(v)!);
  const shift10 = spec.streamShift10ms ?? DEFAULT_SHIFT_10MS;

  const wordText = (index: ReferenceIndex, wi: number) => index.phonemes.slice(index.words[wi].start, index.words[wi].end);
  const encodeWord = (text: string): number[] | null => {
    const ids: number[] = [];
    for (const ch of text) {
      const id = charToId.get(ch);
      if (id === undefined || id <= 1) return null;
      ids.push(id);
    }
    return ids;
  };

  return {
    spec,
    backend,
    async verifyWord(site, fbankSlice, totalFrames10ms, index, cfg) {
      const curText = wordText(index, site.wi);
      if (!curText.length) return [];
      const prevText = site.prevWi !== null ? wordText(index, site.prevWi) : "";
      const nextText = site.nextWi !== null ? wordText(index, site.nextWi) : "";
      const ids = encodeWord(prevText + curText + nextText);
      if (!ids || !ids.length) return [];

      const s10 = Math.max(0, site.cropStartFrame40 * 4 - shift10 - CROP_PAD_10MS);
      const e10 = Math.min(totalFrames10ms, site.cropEndFrame40 * 4 - shift10 + CROP_PAD_10MS);
      const t10 = e10 - s10;
      if (t10 < MIN_CROP_10MS || t10 > MAX_CROP_10MS) return [];

      const raw = fbankSlice(s10, e10);
      if (!raw || raw.length !== t10 * MEL_BINS) return [];

      const norm = normalizeCropFbank(raw, t10);
      const out = await backend.run({
        fbank: { type: "float32", data: norm, dims: [1, t10, MEL_BINS] },
        lengths: { type: "int64", data: BigInt64Array.from([BigInt(t10)]), dims: [1] },
      });

      const logProbs = out.log_probs?.data as Float32Array | undefined;
      const gemLogits = out.gem_logits?.data as Float32Array | undefined;
      const tafLogits = out.tafkheem_logits?.data as Float32Array | undefined;
      const ghLogits = out.ghunna_logits?.data as Float32Array | undefined;
      const qalLogits = out.qalqalah_logits?.data as Float32Array | undefined;
      const l20Arr = out.lengths_20ms?.data as BigInt64Array | undefined;
      if (!logProbs) return [];

      const t20 = l20Arr ? Number(l20Arr[0]) : Math.floor(logProbs.length / VOCAB_SIZE);
      const spans = ctcViterbiAlign20ms(logProbs, t20, ids, VOCAB_SIZE);
      if (!spans) return [];

      const minConf = cfg.minConf ?? 0.75;
      const judgeState: PronunciationJudgment["state"] = site.confidence >= minConf ? "confirmed" : "uncertain";
      const curStart = prevText.length;
      const wordInfo = index.words[site.wi];
      const results: VerifiedPronunciationJudgment[] = [];

      // 1. Phoneme slip (short vowel, long vowel, vowel length, makharij letter swap) — strongest single slip in the word.
      let bestSlip: { llr: number; errorClass: PronunciationErrorClass; observed: string } | null = null;
      for (let ci = 0; ci < curText.length; ci++) {
        const ch = curText[ci];
        const expId = ids[curStart + ci];
        // Waqf safety: pausing on a word legitimately drops its final short vowel to sukun.
        if (ci === curText.length - 1 && SHORT_VOWELS.has(ch) && site.boundary.pausedAfter) continue;
        const [a20, b20] = spans[curStart + ci];
        const { llr, bestId } = wordCtcPhoneLlr(logProbs, t20, a20, b20, expId, VOCAB_SIZE);
        if (bestId < 0) continue;
        const obsCh = idToChar[bestId];
        if (!obsCh) continue;
        const errClass = confusionClass(ch, obsCh);
        if (!errClass) continue;
        // A final u running into a و (مَرَضٌ وَّ), or i into a ي, sounds as long as the long vowel.
        if (errClass === "vowel_length" && ci === curText.length - 1 && index.phonemes[wordInfo.end] === GLIDE_OF[ch]) continue;
        const need = cfg.slipNeed ?? (errClass === "short_vowel" ? 6.0 : 6.8);
        if (llr < need) continue;
        const candidateWord = curText.slice(0, ci) + obsCh + curText.slice(ci + 1);
        if (site.isExactForm(candidateWord)) continue;
        if (!bestSlip || llr > bestSlip.llr) {
          bestSlip = { llr, errorClass: errClass, observed: candidateWord };
        }
      }
      // A substitution takes precedence. For a deletion, both acoustic models must favor
      // the shortened word. A vowel spike near either consonant vetoes a forced alignment
      // that placed the expected vowel on a blank frame.
      if (!bestSlip && site.internalVowelDrops && (!cfg.classes || cfg.classes.includes("short_vowel"))) {
        const row = (t: number) => logProbs.subarray(t * VOCAB_SIZE, (t + 1) * VOCAB_SIZE);
        const written = ctcNll(row, ids, 0, t20);
        for (const { position, llr: early } of site.internalVowelDrops) {
          if (position < 2 || position + 2 >= curText.length || !SHORT_VOWELS.has(curText[position])) continue;
          const k = curStart + position;
          if (spans[k + 1][0] - spans[k - 1][1] > MAX_DROP_GAP_20MS) continue;
          const from = spans[k - 1][0], to = spans[k + 1][1];
          let peak = -Infinity;
          for (let t = from; t < to; t++) {
            for (const id of vowelIds) peak = Math.max(peak, logProbs[t * VOCAB_SIZE + id]);
          }
          if (!Number.isFinite(peak) || peak >= DROP_VOWEL_LOGP) continue;
          const local = written - ctcNll(row, ids.filter((_, j) => j !== k), 0, t20);
          const llr = local + early;
          if (local < MIN_LOCAL_DROP_LLR || !Number.isFinite(llr) || llr < (cfg.slipNeed ?? 5)) continue;
          const observed = curText.slice(0, position) + curText.slice(position + 1);
          if (site.isExactForm(observed)) continue;
          if (!bestSlip || llr > bestSlip.llr) bestSlip = { llr, errorClass: "short_vowel", observed };
        }
      }
      // A consonant outside the table: compare the whole spelling over every timing, with its neighbours.
      const swaps = bestSlip || (cfg.classes && !cfg.classes.includes("consonant_other")) ? [] : consonantSwaps(index, curText);
      if (swaps.length) {
        const row = (t: number) => logProbs.subarray(t * VOCAB_SIZE, (t + 1) * VOCAB_SIZE);
        const written = ctcNll(row, ids, 0, t20);
        const alone = index.isolatedWordForms?.[site.wi] ?? curText;
        let bestOver = 0;
        for (const swap of swaps) {
          const need = cfg.slipNeed ?? swap.need;
          // No spelling is likelier than certain, so most words stop here.
          if (written < need) continue;
          // The word said on its own may have this letter, where its edge is no longer merged with a neighbour.
          if (alone[swap.at] === swap.letter || alone[swap.at - curText.length + alone.length] === swap.letter) continue;
          if (site.isExactForm(swap.word)) continue;
          const heard = ids.slice();
          heard[curStart + swap.at] = charToId.get(swap.letter)!;
          const llr = written - ctcNll(row, heard, 0, t20);
          if (llr < need || (bestSlip && llr - need <= bestOver)) continue;
          bestOver = llr - need;
          bestSlip = { llr, errorClass: "consonant_other", observed: swap.word };
        }
      }
      if (bestSlip) {
        results.push({
          wi: site.wi,
          occurrence: site.occurrence,
          siteKey: `w${site.wi}`,
          judgment: {
            errorClass: bestSlip.errorClass,
            state: judgeState,
            confidence: site.confidence,
            score: bestSlip.llr,
            expected: curText,
            observed: bestSlip.observed,
          },
        });
      }

      // 2. Shadda & Tajweed heads (tafkheem, ghunna, qalqalah) over the word's exact 0-latency 20 ms spans!
      const aux = index.aux;
      if (!aux) return results;
      const artBelow = cfg.articulatoryBelow ?? 0.20;

      for (let ci = 0; ci < curText.length; ci++) {
        const ch = curText[ci];
        const refPos = wordInfo.start + ci;
        const [a20Raw, b20Raw] = spans[curStart + ci];
        const a20 = Math.max(0, Math.min(t20 - 1, a20Raw));
        const b20 = Math.max(a20 + 1, Math.min(t20, b20Raw));
        const nF = b20 - a20;

        if (gemLogits && !ALL_VOWELS.has(ch) && aux.gem[refPos] === "1") {
          // Cross-word assimilation only applies when the words are joined.
          const pausedIdgham = ci === 0 && site.boundary.pausedBefore && index.isolatedWordForms?.[site.wi]?.startsWith(ch);
          const k = curStart + ci;
          // A held consonant can peak beside its CTC spike. Split blank gaps at the
          // midpoint so the neighboring sound cannot supply the evidence.
          const left = k > 0 ? Math.floor((a20 + spans[k - 1][1]) / 2) : 0;
          const right = k + 1 < spans.length ? Math.ceil((b20 + spans[k + 1][0]) / 2) : t20;
          const start = Math.max(left, a20 - GEM_SPAN_PAD_20MS);
          const end = Math.min(right, b20 + GEM_SPAN_PAD_20MS);
          let pGem = 0;
          for (let t = start; t < end; t++) {
            pGem = Math.max(pGem, sigmoid(gemLogits[t * 2 + 1] - gemLogits[t * 2]));
          }
          // Long holds and word boundaries need stronger evidence of an omission.
          const gemBelow = cfg.gemProbBelow ?? (ci > 0 && end - start <= 5 ? 0.12 : 0.005);
          if (!pausedIdgham && pGem < gemBelow) {
            results.push({
              wi: site.wi,
              occurrence: site.occurrence,
              siteKey: `gem${refPos}`,
              judgment: {
                errorClass: "missing_shadda",
                state: judgeState,
                confidence: site.confidence,
                score: 1 - pGem,
              },
            });
          }
        }

        // Tafkheem (heavy/light ر and ل)
        if (tafLogits && (ch === "ر" || ch === "ل")) {
          const expectedTaf = effectiveArticulatoryClass(index, "tafkheem", site.wi, refPos, site.boundary);
          const rawTaf = Number(aux.tafkheem[refPos]);
          let sumHeavy = 0;
          for (let t = a20; t < b20; t++) sumHeavy += softmax3At(tafLogits, t)[2];
          const pHeavy = sumHeavy / nF;
          if (expectedTaf === 2 && pHeavy < artBelow) {
            results.push({
              wi: site.wi,
              occurrence: site.occurrence,
              siteKey: `tafkheem${refPos}`,
              judgment: {
                errorClass: "tafkheem",
                state: judgeState,
                confidence: site.confidence,
                score: 1 - pHeavy,
                expected: ARTICULATORY_CLASSES.tafkheem[2],
                observed: ARTICULATORY_CLASSES.tafkheem[0],
              },
            });
          } else if (expectedTaf === null && rawTaf === 0 && pHeavy > 1 - Math.min(artBelow, 0.15)) {
            results.push({
              wi: site.wi,
              occurrence: site.occurrence,
              siteKey: `tafkheem${refPos}`,
              judgment: {
                errorClass: "tafkheem",
                state: judgeState,
                confidence: site.confidence,
                score: pHeavy,
                expected: ARTICULATORY_CLASSES.tafkheem[0],
                observed: ARTICULATORY_CLASSES.tafkheem[2],
              },
            });
          }
        }

        // Ghunna (held nasalization)
        if (ghLogits && NASALS.has(ch)) {
          const expectedGh = effectiveArticulatoryClass(index, "ghunna", site.wi, refPos, site.boundary);
          if (expectedGh === 2) {
            let sumHeld = 0;
            for (let t = a20; t < b20; t++) sumHeld += softmax3At(ghLogits, t)[2];
            const pHeld = sumHeld / nF;
            if (pHeld < artBelow) {
              results.push({
                wi: site.wi,
                occurrence: site.occurrence,
                siteKey: `ghunna${refPos}`,
                judgment: {
                  errorClass: "ghunna",
                  state: judgeState,
                  confidence: site.confidence,
                  score: 1 - pHeld,
                  expected: ARTICULATORY_CLASSES.ghunna[2],
                  observed: ARTICULATORY_CLASSES.ghunna[1],
                },
              });
            }
          }
        }

        // Qalqalah (ق ط ب ج د)
        if (qalLogits && QALQALAH_LETTERS.has(ch)) {
          const expectedQal = effectiveArticulatoryClass(index, "qalqalah", site.wi, refPos, site.boundary);
          if (expectedQal === 1 || expectedQal === 2) {
            let sumPresent = 0;
            for (let t = a20; t < b20; t++) sumPresent += 1 - softmax3At(qalLogits, t)[0];
            const pQal = sumPresent / nF;
            if (pQal < Math.min(artBelow, 0.18)) {
              results.push({
                wi: site.wi,
                occurrence: site.occurrence,
                siteKey: `qalqalah${refPos}`,
                judgment: {
                  errorClass: "qalqalah",
                  state: judgeState,
                  confidence: site.confidence,
                  score: 1 - pQal,
                  expected: ARTICULATORY_CLASSES.qalqalah[expectedQal],
                  observed: ARTICULATORY_CLASSES.qalqalah[0],
                },
              });
            }
          }
        }
      }

      return results;
    },
    release: () => backend.release(),
  };
}
