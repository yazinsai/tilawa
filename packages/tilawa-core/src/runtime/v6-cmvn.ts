/**
 * Tilawa v6 streaming speech-only running CMVN + 2 energy channels (82-dim) for TilawaV6Verifier.
 * Provenance (`V6-009` in `.scratch/v6/provenance.md`): exact runtime match to `tools/v6_features.py`.
 *
 * - Maintains a causal 10 s (1000-frame @ 10 ms) sliding buffer of SPEECH-ONLY frames.
 * - Uses cold-start global prior (weight = 50 frames, mean = -8.0, var = 16.0) + variance floor 1e-2.
 * - Appends [log_energy_centered, delta_energy] as channels 80..81 so qalqalah bursts and
 *   tafkheem spectral tilt are never normalized away.
 */

export const MEL_BINS = 80;
export const VERIFIER_FEAT_DIM = 82;
export const RUNNING_CMVN_WINDOW_FRAMES = 1000;
export const CMVN_PRIOR_WEIGHT = 50.0;
export const CMVN_VAR_FLOOR = 1e-2;
export const GLOBAL_PRIOR_MEAN = -8.0;
export const GLOBAL_PRIOR_VAR = 16.0;

export class RunningCmvnBuffer {
  private readonly maxFrames: number;
  private readonly windowFrames: number;
  private readonly raw: Float32Array;
  private readonly speech: Uint8Array;
  private readonly sumX = new Float64Array(MEL_BINS);
  private readonly sumX2 = new Float64Array(MEL_BINS);
  private speechCount = 0;
  private totalFrames = 0;

  // Store pre-computed normalized 82-dim frames in a ring/growable buffer for O(1) crop slicing!
  private norm82: Float32Array;
  private capacity: number;
  private prevLogE = 0;

  constructor(options: { windowFrames?: number; initialCapacity?: number } = {}) {
    this.windowFrames = options.windowFrames ?? RUNNING_CMVN_WINDOW_FRAMES;
    this.maxFrames = this.windowFrames;
    this.raw = new Float32Array(this.maxFrames * MEL_BINS);
    this.speech = new Uint8Array(this.maxFrames);
    this.capacity = options.initialCapacity ?? 4096;
    this.norm82 = new Float32Array(this.capacity * VERIFIER_FEAT_DIM);
  }

  get length(): number {
    return this.totalFrames;
  }

  private ensureCapacity(needed: number): void {
    if (needed <= this.capacity) return;
    let next = this.capacity;
    while (next < needed) next *= 2;
    const grown = new Float32Array(next * VERIFIER_FEAT_DIM);
    grown.set(this.norm82.subarray(0, this.totalFrames * VERIFIER_FEAT_DIM));
    this.norm82 = grown;
    this.capacity = next;
  }

  /**
   * Push one or more 10 ms 80-dim fbank frames (`fbank.length === nFrames * 80`)
   * with optional per-frame speech mask (`isSpeech[t] === 1` updates running CMVN).
   */
  push(fbank80: Float32Array, isSpeech?: Uint8Array | boolean[]): void {
    const nFrames = Math.floor(fbank80.length / MEL_BINS);
    if (nFrames <= 0) return;
    this.ensureCapacity(this.totalFrames + nFrames);

    const priorX = CMVN_PRIOR_WEIGHT * GLOBAL_PRIOR_MEAN;
    const priorX2 = CMVN_PRIOR_WEIGHT * (GLOBAL_PRIOR_VAR + GLOBAL_PRIOR_MEAN * GLOBAL_PRIOR_MEAN);

    for (let t = 0; t < nFrames; t++) {
      const srcOff = t * MEL_BINS;
      const slot = this.totalFrames % this.maxFrames;

      // Evict frame leaving the 10 s sliding window if it was counted as speech.
      if (this.totalFrames >= this.maxFrames && this.speech[slot] === 1) {
        const oldOff = slot * MEL_BINS;
        for (let m = 0; m < MEL_BINS; m++) {
          const v = this.raw[oldOff + m];
          this.sumX[m] -= v;
          this.sumX2[m] -= v * v;
        }
        this.speechCount--;
      }

      // Compute frame energy for channel 80/81 and fallback speech detection.
      let eSum = 0;
      for (let m = 0; m < MEL_BINS; m++) eSum += fbank80[srcOff + m];
      const frameMean = eSum / MEL_BINS;
      const spFlag = isSpeech !== undefined ? (isSpeech[t] ? 1 : 0) : (frameMean >= -13.5 ? 1 : 0);

      // Write new frame into circular window buffer.
      const dstRawOff = slot * MEL_BINS;
      for (let m = 0; m < MEL_BINS; m++) {
        const v = fbank80[srcOff + m];
        this.raw[dstRawOff + m] = v;
        if (spFlag === 1) {
          this.sumX[m] += v;
          this.sumX2[m] += v * v;
        }
      }
      this.speech[slot] = spFlag;
      if (spFlag === 1) this.speechCount++;

      // Normalize current frame using causal sliding speech-only stats + cold-start prior.
      const totN = this.speechCount + CMVN_PRIOR_WEIGHT;
      const outOff = this.totalFrames * VERIFIER_FEAT_DIM;
      for (let m = 0; m < MEL_BINS; m++) {
        const mean = (this.sumX[m] + priorX) / totN;
        const ex2 = (this.sumX2[m] + priorX2) / totN;
        const variance = Math.max(CMVN_VAR_FLOOR, ex2 - mean * mean);
        this.norm82[outOff + m] = (fbank80[srcOff + m] - mean) / Math.sqrt(variance);
      }

      const logE = (frameMean - GLOBAL_PRIOR_MEAN) * 0.25;
      const deltaE = this.totalFrames > 0 ? logE - this.prevLogE : 0;
      this.prevLogE = logE;
      this.norm82[outOff + 80] = logE;
      this.norm82[outOff + 81] = deltaE;

      this.totalFrames++;
    }
  }

  /** Slice a pre-normalized `[start10, end10)` crop with padding if shorter than `minFrames`. */
  slice(start10: number, end10: number, minFrames = 16, maxFrames = 420): { data: Float32Array; frames: number } | null {
    if (this.totalFrames === 0) return null;
    const s = Math.max(0, Math.min(start10, this.totalFrames - 1));
    let e = Math.max(s + 1, Math.min(end10, this.totalFrames));
    if (e - s > maxFrames) e = s + maxFrames;
    const rawFrames = e - s;
    const outFrames = Math.max(minFrames, rawFrames);
    const out = new Float32Array(outFrames * VERIFIER_FEAT_DIM);
    out.set(this.norm82.subarray(s * VERIFIER_FEAT_DIM, e * VERIFIER_FEAT_DIM));
    return { data: out, frames: outFrames };
  }

  /**
   * Slice `[start10, end10)` capped at `maxFrames` (default 600 = 6.0 s).
   * Whenever the raw span exceeds `trimAboveFrames` (default 350 = 3.5 s) and 20 ms VAD is supplied,
   * compresses contiguous non-speech runs (`vadRec < 0.30`) longer than `maxSilenceRun10`
   * (default 30 = 300 ms) down to `maxSilenceRun10`, keeping cross-ayah pauses inside the verifier's
   * reliable training horizon without truncating flanking speech.
   */
  sliceWithSilenceTrim(
    start10: number,
    end10: number,
    maskStart10: number,
    maskEnd10: number,
    vad20?: Float32Array,
    total20 = 0,
    minFrames = 16,
    maxFrames = 600,
    maxSilenceRun10 = 30,
    trimAboveFrames = 350,
  ): {
    data: Float32Array;
    frames: number;
    rawFrames: number;
    trimmedFrames: number;
    relLo: number;
    relHi: number;
    exceededMaxFrames: boolean;
  } | null {
    if (this.totalFrames === 0) return null;
    const s = Math.max(0, Math.min(start10, this.totalFrames - 1));
    const e = Math.max(s + 1, Math.min(end10, this.totalFrames));
    const rawFrames = e - s;

    if (rawFrames <= trimAboveFrames || !vad20 || total20 <= 0) {
      const exceededMaxFrames = rawFrames > maxFrames;
      const effEnd = exceededMaxFrames ? s + maxFrames : e;
      const keepFrames = effEnd - s;
      const outFrames = Math.max(minFrames, keepFrames);
      const out = new Float32Array(outFrames * VERIFIER_FEAT_DIM);
      out.set(this.norm82.subarray(s * VERIFIER_FEAT_DIM, effEnd * VERIFIER_FEAT_DIM));
      const relLo = Math.max(0, Math.min(outFrames, maskStart10 - s));
      const relHi = Math.max(relLo, Math.min(outFrames, maskEnd10 - s));
      return { data: out, frames: outFrames, rawFrames, trimmedFrames: rawFrames, relLo, relHi, exceededMaxFrames };
    }

    const kept: number[] = [];
    let silenceRun = 0;
    let relLo = -1;
    let relHi = 0;
    for (let t = s; t < e; t++) {
      const f20 = Math.min(total20 - 1, Math.max(0, Math.floor(t / 2)));
      const isSpeech = vad20[f20 * 3 + 1] >= 0.30;
      if (isSpeech) {
        silenceRun = 0;
      } else {
        silenceRun++;
        if (silenceRun > maxSilenceRun10) continue;
      }
      const outIdx = kept.length;
      if (relLo < 0 && t >= maskStart10) relLo = outIdx;
      if (t < maskEnd10) relHi = outIdx + 1;
      kept.push(t);
    }

    const trimmedFrames = kept.length;
    const exceededMaxFrames = trimmedFrames > maxFrames;
    const keepCount = exceededMaxFrames ? maxFrames : trimmedFrames;
    const outFrames = Math.max(minFrames, keepCount);
    const out = new Float32Array(outFrames * VERIFIER_FEAT_DIM);
    for (let i = 0; i < keepCount; i++) {
      const srcOff = kept[i] * VERIFIER_FEAT_DIM;
      out.set(this.norm82.subarray(srcOff, srcOff + VERIFIER_FEAT_DIM), i * VERIFIER_FEAT_DIM);
    }
    const finalLo = relLo < 0 ? 0 : Math.min(outFrames, relLo);
    const finalHi = Math.max(finalLo, Math.min(outFrames, relHi));
    return { data: out, frames: outFrames, rawFrames, trimmedFrames, relLo: finalLo, relHi: finalHi, exceededMaxFrames };
  }
}
