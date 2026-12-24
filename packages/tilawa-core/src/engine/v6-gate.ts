/**
 * Tilawa v6 Calibrated Confirmation Gate (`V6-010`).
 *
 * Independently designed from first principles:
 * - Neyman-Pearson (1933) / Platt (1999) L2-regularized logistic calibration over
 *   multi-signal acoustic & prosodic features fitted on contributor-disjoint calibration splits.
 * - Single unified per-occurrence decision: `confirmed` | `uncertain` | `pass`.
 * - Physical `signalQuality` comes strictly from channel/SNR/clipping quality, NEVER text agreement.
 */

export type V6DecisionClass =
  | "wrong_word"
  | "omitted_word"
  | "added_word"
  | "skipped_passage"
  | "makharij"
  | "short_vowel"
  | "long_vowel"
  | "shadda"
  | "ghunna"
  | "madd_natural"
  | "tafkheem"
  | "qalqalah";

/** Standardized feature vector passed to the independently redesigned v6 confirmation gate. */
export interface V6GateFeatures {
  /** Local verifier sequence CTC LLR: `NLL(expected_best_legal) - NLL(best_alt)` (positive favors error). */
  verifierLlr: number;
  /** Streaming 40 ms CTC LLR over the same span (positive favors error). */
  streamLlr: number;
  /** Ratio of measured prosodic hold duration to expected class minimum (1.0 = exact, <1.0 = shortened). */
  holdDurationRatio: number;
  /** Mean probability on the relevant `verifier_holds` / `prosody_holds` channel over the site (0..1). */
  holdPeakProb: number;
  /** Mean `vad_probs` recitation probability across the evaluated span / gap (0..1). */
  vadRecitationProb: number;
  /** Mean `vad_probs` non-speech (cough/noise/breath) probability across the span / gap (0..1). */
  vadNonSpeechProb: number;
  /** Physical audio/channel quality from `signal_quality` / `verifier_quality` (0..1, text-independent). */
  signalQuality: number;
  /** Length-normalized phoneme edit ratio between verifier greedy decode and best legal reference (0..1+). */
  verifierEditRatio: number;
  /** True when evaluating inside a declared passage (vs free recitation). */
  declaredMode: boolean;
  /** Normalized edit distance from verifier greedy decode to the winning error hypothesis (0 = exact fit, 1+ = poor fit). */
  errorHypEditRatio?: number;
  /** How cleanly the verifier's decode matches the inner flanking words (0..1; 1 = clean flanks, 0 = bad crop). */
  flankFitRatio?: number;
  /** Length-normalized verifier LLR: `verifierLlr / max(1, targetPhonemeLen)`, clamped to `[-10, 15]`. */
  llrPerPhoneme?: number;
}

export interface V6LogisticClassParams {
  bias: number;
  wVerifierLlr: number;
  wStreamLlr: number;
  wHoldDurationDeficit: number; // applied to max(0, 1 - holdDurationRatio)
  wHoldAbsence: number;         // applied to (1 - holdPeakProb)
  wVadRecitation: number;
  wVadNonSpeech: number;
  wSignalQuality: number;
  wVerifierEditRatio: number;
  wDeclaredBonus: number;
  /** Probability threshold for `confirmed` (calibrated under Neyman-Pearson FW constraint). */
  confirmThreshold: number;
  /** Lower probability bound for `uncertain` (below -> `pass`). */
  uncertainThreshold: number;
  /** Minimum physical signal quality required to emit `confirmed` (below -> cap at `uncertain`). */
  minSignalQuality: number;
  /** Optional upper clamp for `verifierLlr` (defaults to 30 for M1/M2 compatibility; M3 uses 60). */
  maxVerifierLlr?: number;
  /** Optional weight on `errorHypEditRatio` (negative: better absolute error-hypothesis fit boosts confirmation). */
  wErrorHypEditRatio?: number;
  /** Optional weight on `flankFitRatio` (positive: cleaner inner-flank acoustic match boosts confirmation). */
  wFlankFitRatio?: number;
  /** Optional weight on `llrPerPhoneme` (positive: length-normalized LLR prevents penalizing short words). */
  wLlrPerPhoneme?: number;
}

export interface V6GateConfig {
  schema: "tilawa.v6.gate/1";
  calibrationSplit?: string;
  classes: Record<V6DecisionClass, V6LogisticClassParams>;
}

export interface V6GateResult {
  state: "confirmed" | "uncertain" | "pass";
  probability: number;
  logit: number;
  reason: "confirmed" | "low_signal_quality" | "below_confirm_threshold" | "pass";
}

const sigmoid = (x: number) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));

/** Default uncalibrated priors (overridden by `tools/v6_calibrate_gate.py` on disjoint calibration splits). */
export function defaultV6GateConfig(): V6GateConfig {
  const memBase: V6LogisticClassParams = {
    bias: -4.2,
    wVerifierLlr: 0.42,
    wStreamLlr: 0.18,
    wHoldDurationDeficit: 0.0,
    wHoldAbsence: 0.0,
    wVadRecitation: 0.35,
    wVadNonSpeech: -2.2,
    wSignalQuality: 1.4,
    wVerifierEditRatio: 2.0,
    wDeclaredBonus: 0.35,
    confirmThreshold: 0.72,
    uncertainThreshold: 0.35,
    minSignalQuality: 0.25,
  };
  const phoneBase: V6LogisticClassParams = {
    bias: -4.5,
    wVerifierLlr: 0.55,
    wStreamLlr: 0.08,
    wHoldDurationDeficit: 0.0,
    wHoldAbsence: 0.0,
    wVadRecitation: 0.4,
    wVadNonSpeech: -2.5,
    wSignalQuality: 1.5,
    wVerifierEditRatio: 1.2,
    wDeclaredBonus: 0.25,
    confirmThreshold: 0.78,
    uncertainThreshold: 0.40,
    minSignalQuality: 0.30,
  };
  const holdBase: V6LogisticClassParams = {
    bias: -3.8,
    wVerifierLlr: 0.15,
    wStreamLlr: 0.05,
    wHoldDurationDeficit: 2.6,
    wHoldAbsence: 3.2,
    wVadRecitation: 0.3,
    wVadNonSpeech: -2.5,
    wSignalQuality: 1.4,
    wVerifierEditRatio: 0.0,
    wDeclaredBonus: 0.2,
    confirmThreshold: 0.80,
    uncertainThreshold: 0.42,
    minSignalQuality: 0.32,
  };

  return {
    schema: "tilawa.v6.gate/1",
    classes: {
      wrong_word: { ...memBase },
      omitted_word: { ...memBase, wVadRecitation: -0.45, bias: -3.6 },
      added_word: { ...memBase, wVadRecitation: 1.2, bias: -4.6 },
      skipped_passage: { ...memBase, bias: -3.4 },
      makharij: { ...phoneBase },
      short_vowel: { ...phoneBase, bias: -4.3 },
      long_vowel: { ...phoneBase, bias: -4.3 },
      tafkheem: { ...phoneBase, bias: -4.1 },
      qalqalah: { ...phoneBase, bias: -4.1 },
      shadda: { ...holdBase },
      ghunna: { ...holdBase },
      madd_natural: { ...holdBase, wHoldDurationDeficit: 3.4, wHoldAbsence: 1.8 },
    },
  };
}

/** Evaluate calibrated logistic gate for one candidate site. */
export function evaluateV6Gate(
  errorClass: V6DecisionClass,
  f: V6GateFeatures,
  cfg: V6GateConfig = defaultV6GateConfig(),
): V6GateResult {
  const p = cfg.classes[errorClass];
  const deficit = Math.max(0, 1 - f.holdDurationRatio);
  const absence = Math.max(0, Math.min(1, 1 - f.holdPeakProb));
  const llrCap = p.maxVerifierLlr ?? 30;
  const llr = Math.max(-20, Math.min(llrCap, f.verifierLlr));
  const er = Math.max(0, Math.min(2, f.verifierEditRatio));
  const errFit = Math.max(0, Math.min(2, f.errorHypEditRatio ?? 0));
  const flankFit = Math.max(0, Math.min(1, f.flankFitRatio ?? 1));
  const llrPerPh = Math.max(-10, Math.min(15, f.llrPerPhoneme ?? 0));
  const logit =
    p.bias +
    p.wVerifierLlr * llr +
    p.wStreamLlr * f.streamLlr +
    p.wHoldDurationDeficit * deficit +
    p.wHoldAbsence * absence +
    p.wVadRecitation * f.vadRecitationProb +
    p.wVadNonSpeech * f.vadNonSpeechProb +
    p.wSignalQuality * f.signalQuality +
    p.wVerifierEditRatio * er +
    (f.declaredMode ? p.wDeclaredBonus : 0) +
    (p.wErrorHypEditRatio ?? 0) * errFit +
    (p.wFlankFitRatio ?? 0) * flankFit +
    (p.wLlrPerPhoneme ?? 0) * llrPerPh;

  const probability = sigmoid(logit);
  if (probability >= p.confirmThreshold) {
    if (f.signalQuality < p.minSignalQuality) {
      return { state: "uncertain", probability, logit, reason: "low_signal_quality" };
    }
    return { state: "confirmed", probability, logit, reason: "confirmed" };
  }
  if (probability >= p.uncertainThreshold) {
    return { state: "uncertain", probability, logit, reason: "below_confirm_threshold" };
  }
  return { state: "pass", probability, logit, reason: "pass" };
}
