import type { WordRef } from "./events.js";

/** Auxiliary listener judgment over a complete seam, tied to one proposed spelling. */
export interface SeamInsertionEvidence {
  word: WordRef;
  observed: string;
  fromFrame: number;
  toFrame: number;
  marginal: number;
}

export interface DecodedPhoneme {
  /** One token from the evidence inventory. */
  p: string;
  /** First and last frame (inclusive) of the token's CTC spike run. */
  start: number;
  end: number;
  conf: number;
  /** Retained by token-preserving evidence serialization and rechunking. */
  seamInsertions?: SeamInsertionEvidence[];
}

/** Per-frame top-k phoneme posteriors. See docs/evidence-contract.md. */
export interface TopKPosteriors {
  k: number;
  /** Absolute frame index of the first row. */
  startFrame: number;
  nFrames: number;
  /** Row-major nFrames x k token ids; 0 is the CTC blank, 1..N index the inventory tokens. */
  ids: ArrayLike<number>;
  /** Row-major nFrames x k probabilities, descending within a row. */
  probs: ArrayLike<number>;
}

/**
 * Tilawa-v2 multi-head outputs for the same 40 ms frames as `posteriors`. Every field is optional; a single-head v1
 * model attaches none of this. See docs/evidence-contract.md.
 */
export interface MultiHeadPosteriors {
  /** Absolute 40 ms frame of the first row. */
  startFrame: number;
  nFrames: number;
  /** Classes per row: blank + inventory tokens. */
  vocab: number;
  /** Early-layer (`inter1_log_probs`) head: row-major nFrames x vocab natural-log probabilities. */
  inter1?: ArrayLike<number>;
  /** Local audio SNR estimate, in dB, per 40 ms frame. */
  snr?: ArrayLike<number>;
  /** Level of the waveform itself, in dB relative to full scale (RMS), per 40 ms frame. */
  level?: ArrayLike<number>;
  /** The 20 ms heads. Aux frame `2f` and `2f + 1` fall inside 40 ms frame `f`. */
  aux?: {
    startFrame: number;
    nFrames: number;
    /** `timing_log_probs`: row-major nFrames x vocab natural-log probabilities. */
    timing?: ArrayLike<number>;
    /** P(geminated) per frame, from the 2-class `gem` head. */
    gem?: ArrayLike<number>;
    /** P(unit onset) per frame, from the `boundary` logit. */
    boundary?: ArrayLike<number>;
    /** P(reliable frame) per frame, from the `conf` logit. */
    conf?: ArrayLike<number>;
    /** `speech_state`: row-major nFrames x 3 probabilities, `[pSilence, pSpeech, pNonSpeech]`. */
    speechState?: ArrayLike<number>;
    /** Optional articulatory heads: row-major nFrames x 3 class probabilities. */
    tafkheem?: ArrayLike<number>;
    ghunna?: ArrayLike<number>;
    qalqalah?: ArrayLike<number>;
  };
}

export interface PhonemeEvidence {
  /** Must equal the reference index inventory id. */
  inventory: string;
  frameMs: number;
  phonemes: DecodedPhoneme[];
  posteriors?: TopKPosteriors;
  /** Tilawa-v2 multi-head outputs; absent on single-head models. */
  heads?: MultiHeadPosteriors;
  /** Frames before this one are final: no later evidence has a phoneme starting earlier. Optional; streams set it. */
  decodedTo?: number;
}

export class EvidenceError extends Error {}
