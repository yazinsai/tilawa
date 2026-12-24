import type { MemorizationErrorClass } from "./events.js";
import type { FrameStats } from "./multihead.js";

/**
 * Tilawa-v2 confirmation gating: dual-head LLR fusion and uncertainty-adaptive margins.
 */
export interface GatingConfig {
  /** `true` forces it on, `false` off. Default `"auto"`: on once the evidence carries `inter1`, `conf` or SNR. */
  enabled?: boolean | "auto";
  /**
   * `fusedLLR = alpha * LLR_final + (1 - alpha) * LLR_inter1`, per error class. Without `inter1`, `LLR_final`.
   * Defaults: 0.5 for substitutions (`wrong_word`), 0.8 for omissions (`omitted_word`, `skipped_passage`) and additions.
   */
  alpha?: Partial<Record<MemorizationErrorClass, number>>;
  /**
   * Mean final-head entropy (nats): at `clean` or below it adds no uncertainty, at `noisy` or above, full. Default
   * 0.5 / 1.5: a top-5 row at 0.9 with the rest spread already reads about 0.5.
   */
  entropy?: { clean: number; noisy: number };
  /** Mean `conf` probability: at `clean` or above no uncertainty, at `noisy` or below full. Default 0.85 / 0.45. */
  conf?: { clean: number; noisy: number };
  /** Minimum `conf` over the span, same mapping. Default 0.6 / 0.15. */
  confMin?: { clean: number; noisy: number };
  /** Local SNR (dB): at `clean` or above no uncertainty, at `noisy` or below full. Default 25 / 5. */
  snr?: { clean: number; noisy: number };
  /** For omissions and skips, use the quality of the span that contains the gap. Default on with ref-v3. */
  absenceSpanQuality?: boolean;
  /** At full uncertainty the required margin is `need * (1 + marginGain)`. Default 1. */
  marginGain?: number;
  /** Above this uncertainty the early head must agree: its own LLR at least `agreeShare * need`. Default 0.35 / 0.5. */
  agreeAbove?: number;
  agreeShare?: number;
  /** At or above this uncertainty nothing confirms: the event ends `uncertain`. Default 0.95. */
  suppressAbove?: number;
  /**
   * `speech_state`: a short word's omission over a wide gap at least this `P(speech)` gets uncertainty 0.5 or more,
   * so a weak post-pause onset (إِذْ, قُلْ) needs a larger fused margin and early-head agreement. Default 0.55.
   */
  shortOmissionSpeechAbove?: number;
  /**
   * Minimum gap duration (ms) before `shortOmissionSpeechAbove` applies. Smooth transitions between adjacent spoken
   * words are shorter than a word and naturally carry speech frames without hiding a weak onset. Default 160 ms.
   */
  shortOmissionMinGapMs?: number;
  /**
   * On clear audio, also pass the omission of a word of at most 3 phones when the early head alone wins by 0.8 of `need`
   * and the final head does not prefer the written word. Default false.
   */
  shortOmissionEarly?: boolean;
  /** `speech_state`: at or above this mean `P(non_speech)` (cough, breath, mic bump) nothing confirms. Default 0.65. */
  nonSpeechSuppressAbove?: number;
}

/** `shortOmissionEarly`: share of `need` the early head alone must win by, and the most the audio may be in doubt. */
const SHORT_EARLY_SHARE = 0.8;
const SHORT_MAX_DOUBT = 0.1;
/**
 * `shortOmissionEarly`: speech in the gap (its length times `P(speech)`), in ms, past which something was said there that
 * the decoder missed, so the word may well have been. Real omissions of short words left up to about 300 ms.
 */
const SHORT_MAX_SPEECH_MS = 600;

export const DEFAULT_ALPHA: Record<MemorizationErrorClass, number> = {
  wrong_word: 0.5,
  omitted_word: 0.8,
  skipped_passage: 0.8,
  added_word: 0.8,
};

export interface GateInput {
  cls: MemorizationErrorClass;
  /** `nll(written) - nll(decoded)` on each head; inter1 null when the model has no early head. */
  llrFinal: number;
  llrInter1: number | null;
  /** The margin the static checker requires. */
  need: number;
  stats: FrameStats;
  /** The omitted words span at most 3 reference phonemes. */
  shortWord?: boolean;
  /** Gap duration (ms) between the surrounding heard phonemes for an omission; omitted in unit tests. */
  gapMs?: number;
}

export interface GateResult {
  pass: boolean;
  fused: number;
  required: number;
  /** 0 = clean and confident, 1 = as unreliable as the config's `noisy` ends. */
  uncertainty: number;
  agree: boolean;
}

/** 0 at `good`, 1 at `bad`, smoothstep between; either direction. Undefined input adds nothing. */
function ramp(x: number | undefined, good: number, bad: number): number {
  if (x === undefined || !Number.isFinite(x) || good === bad) return 0;
  const t = Math.min(1, Math.max(0, (x - good) / (bad - good)));
  return t * t * (3 - 2 * t);
}

export function uncertainty(stats: FrameStats, cfg: GatingConfig = {}, cls?: MemorizationErrorClass): number {
  const e = cfg.entropy ?? { clean: 0.5, noisy: 1.5 };
  const c = cfg.conf ?? { clean: 0.85, noisy: 0.45 };
  const s = cfg.snr ?? { clean: 25, noisy: 5 };
  const entropy = ramp(stats.entropy, e.clean, e.noisy);
  const mean = ramp(stats.confMean, c.clean, c.noisy);
  const snr = ramp(stats.snr, s.clean, s.noisy);
  if (cfg.absenceSpanQuality && (cls === "omitted_word" || cls === "skipped_passage")) {
    // A gap can include quiet frames by design. Mean confidence estimates channel quality over
    // the span, with SNR as a fallback when the model lacks that head.
    return Math.max(entropy, Number.isFinite(stats.confMean) ? mean : snr);
  }
  const cm = cfg.confMin ?? { clean: 0.6, noisy: 0.15 };
  const min = ramp(stats.confMin, cm.clean, cm.noisy);
  return 1 - (1 - entropy) * (1 - mean) * (1 - min) * (1 - snr);
}

export function gate(input: GateInput, cfg: GatingConfig = {}): GateResult {
  const alpha = cfg.alpha?.[input.cls] ?? DEFAULT_ALPHA[input.cls];
  const inter1 = input.llrInter1 !== null && Number.isFinite(input.llrInter1) ? input.llrInter1 : null;
  const fused = inter1 === null || !Number.isFinite(input.llrFinal) ? input.llrFinal : alpha * input.llrFinal + (1 - alpha) * inter1;
  const { speechMean, nonSpeechMean } = input.stats;
  const wideGap = input.gapMs === undefined || input.gapMs >= (cfg.shortOmissionMinGapMs ?? 160);
  const spokenGap = input.cls === "omitted_word" && input.shortWord && wideGap && speechMean !== undefined && speechMean >= (cfg.shortOmissionSpeechAbove ?? 0.55);
  const audio = uncertainty(input.stats, cfg, input.cls);
  const u = spokenGap ? Math.max(audio, 0.5) : audio;
  const nonSpeech = nonSpeechMean !== undefined && nonSpeechMean >= (cfg.nonSpeechSuppressAbove ?? 0.65);
  const required = input.need * (1 + (cfg.marginGain ?? 1) * u);
  // Cross-head agreement is asked for only once the audio is doubtful, and only of a model that has the head.
  const agree = u <= (cfg.agreeAbove ?? 0.35) || inter1 === null || inter1 >= (cfg.agreeShare ?? 0.5) * input.need;
  // The final head reads the words it expects: over a word of one or two consonants it gives up only a few nats, however
  // clean the omission. The early head leans on the text less, so there it can decide.
  const early = cfg.shortOmissionEarly === true && input.cls === "omitted_word" && input.shortWord === true &&
    audio <= SHORT_MAX_DOUBT && (input.gapMs ?? 0) * (speechMean ?? 0) <= SHORT_MAX_SPEECH_MS &&
    inter1 !== null && inter1 >= SHORT_EARLY_SHARE * input.need && input.llrFinal >= 0;
  const pass = !nonSpeech && ((u < (cfg.suppressAbove ?? 0.95) && fused >= required && agree) || early);
  return { pass, fused, required, uncertainty: u, agree };
}
