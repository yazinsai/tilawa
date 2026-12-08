import type { PronunciationErrorClass } from "./events.js";
import type { DurationRatio } from "./duration.js";
import type { HeadFrames } from "./multihead.js";

/**
 * Pronunciation Mode scorers. Each takes evidence the checker already holds over one aligned site and returns a
 * judgment, or null when the site reads as written. A judgment is `confirmed` only on reliable frames (`conf`); on
 * doubtful ones it ends `uncertain`. The thresholds are starting points for calibration on the dev suites.
 */
export interface PronunciationConfig {
  /** Mean `conf` (decoder confidence without the head) below which a found error ends `uncertain`. Default 0.6. */
  minConf?: number;
  /** Fused LLR, nats, by which the heard sound must beat the written one. Default 4. */
  slipNeed?: number;
  /** `fused = alpha * LLR_final + (1 - alpha) * LLR_inter1`. Default 0.5. */
  alpha?: number;
  /** The early head's own LLR must reach this share of `slipNeed`. Default 0.5. */
  agreeShare?: number;
  /** A madd under `min * maddShort` or over `max * maddLong` harakat. Default 0.65 / 1.6. */
  maddShort?: number;
  maddLong?: number;
  /** Harakat per `ref-v3` madd class, overriding {@link MADD_HARAKAT}. */
  maddHarakat?: Partial<Record<number, { min: number; max: number }>>;
  /** A shadda is dropped below this mean P(geminated) and this duration ratio together. Default 0.35 / 1. */
  gemProbBelow?: number;
  gemRatioBelow?: number;
  /** A tajweed site is missed below this mean probability of its expected class. Default 0.3. */
  articulatoryBelow?: number;
}

export interface PronunciationJudgment {
  errorClass: PronunciationErrorClass;
  state: "confirmed" | "uncertain";
  /** Channel reliability over the site: mean `conf`, 0 when unknown. */
  confidence: number;
  /** Evidence strength: fused LLR (nats), harakat ratio, or 1 - P(expected class). */
  score: number;
  expected?: string;
  observed?: string;
}

/** Sounds learners confuse, by articulation point: any two of one group heard for each other is its class. */
export const MAKHARIJ_TABLE: readonly { sounds: string; errorClass: PronunciationErrorClass }[] = [
  { sounds: "قك", errorClass: "consonant_qaf_kaf" },
  { sounds: "صس", errorClass: "consonant_sad_sin" },
  { sounds: "ضد", errorClass: "consonant_dad_dal" },
  { sounds: "طت", errorClass: "consonant_ta_ta" },
  { sounds: "حه", errorClass: "consonant_h_ha" },
  { sounds: "عء", errorClass: "consonant_ain_hamza" },
  { sounds: "ذزد", errorClass: "consonant_dhal_zay" },
  { sounds: "ثست", errorClass: "consonant_tha_sin" },
  { sounds: "aiu", errorClass: "short_vowel" },
];

const CONFUSION = new Map(
  MAKHARIJ_TABLE.flatMap(({ sounds, errorClass }) =>
    [...sounds].flatMap((a) => [...sounds].filter((b) => b !== a).map((b) => [a + b, errorClass] as const))),
);

/** The class of hearing `heard` for `expected`; null for a pair outside the table. */
export const confusionClass = (expected: string, heard: string): PronunciationErrorClass | null =>
  CONFUSION.get(expected + heard) ?? null;

/** Hafs 'an 'Asim (ash-Shatibiyyah) lengths, in harakat, per `ref-v3` `aux_schema.madd` class. */
export const MADD_HARAKAT: Readonly<Record<number, { name: string; min: number; max: number }>> = {
  1: { name: "tabii", min: 2, max: 2 },
  2: { name: "munfasil", min: 4, max: 5 },
  3: { name: "muttasil", min: 4, max: 5 },
  4: { name: "lazim", min: 6, max: 6 },
  5: { name: "aarid", min: 2, max: 6 },
  6: { name: "leen", min: 2, max: 6 },
  7: { name: "muttasil_waqf", min: 4, max: 6 },
};

export type ArticulatoryHead = "tafkheem" | "ghunna" | "qalqalah";

/** `ref-v3` `aux_schema` class names, by head, in the heads' class order. */
export const ARTICULATORY_CLASSES: Readonly<Record<ArticulatoryHead, readonly [string, string, string]>> = {
  tafkheem: ["moraqaq", "low_mofakham", "mofakham"],
  ghunna: ["none", "nasal", "held"],
  qalqalah: ["none", "sughra", "kubra"],
};

const state = (conf: number | undefined, cfg: PronunciationConfig): PronunciationJudgment["state"] =>
  conf !== undefined && conf >= (cfg.minConf ?? 0.6) ? "confirmed" : "uncertain";

export interface SlipInput {
  /** Written and heard phonemes of one aligned word. */
  expected: string;
  heard: string;
  /** `nll(expected) - nll(heard)` over the word's frames, on the final and early heads (null without one). */
  llrFinal: number;
  llrInter1: number | null;
  conf?: number;
}

/**
 * One consonant heard as its confusable neighbour, or one short vowel as another. Confirmed only when both heads
 * prefer the heard sound by `slipNeed` (fused) and the early head carries its share, on reliable frames.
 */
export function scorePhonemeSlip(input: SlipInput, cfg: PronunciationConfig = {}): PronunciationJudgment | null {
  const { expected, heard } = input;
  if (expected.length !== heard.length) return null;
  const at = [...expected].flatMap((p, i) => (p !== heard[i] ? [i] : []));
  if (at.length !== 1) return null;
  const errorClass = confusionClass(expected[at[0]], heard[at[0]]);
  if (!errorClass) return null;
  const alpha = cfg.alpha ?? 0.5, need = cfg.slipNeed ?? 4;
  const inter1 = input.llrInter1 !== null && Number.isFinite(input.llrInter1) ? input.llrInter1 : null;
  const fused = inter1 === null ? input.llrFinal : alpha * input.llrFinal + (1 - alpha) * inter1;
  // The written word fits the frames at least as well: the decode slipped, not the reciter.
  if (!(fused > 0)) return null;
  const clears = fused >= need && (inter1 === null || inter1 >= (cfg.agreeShare ?? 0.5) * need);
  return {
    errorClass,
    state: clears ? state(input.conf, cfg) : "uncertain",
    confidence: input.conf ?? 0,
    score: fused,
    expected,
    observed: heard,
  };
}

/**
 * A delayed duration ratio against its rule. A madd outside its class's harakat band is `madd_natural`; a written
 * shadda that the `gem` head and the consonant's length both miss is `missing_shadda`. A gem site without the `gem`
 * head is not judged.
 */
export function scoreDurationSlip(r: DurationRatio, conf: number | undefined, cfg: PronunciationConfig = {}): PronunciationJudgment | null {
  if (r.kind === "madd") {
    const band = r.maddClass === undefined ? undefined : (cfg.maddHarakat?.[r.maddClass] ?? MADD_HARAKAT[r.maddClass]);
    if (!band) return null;
    const off = r.ratio < band.min * (cfg.maddShort ?? 0.65) || r.ratio > band.max * (cfg.maddLong ?? 1.6);
    return off ? { errorClass: "madd_natural", state: state(conf, cfg), confidence: conf ?? 0, score: r.ratio } : null;
  }
  if (r.kind === "gem" && r.gemProb !== undefined) {
    const dropped = r.gemProb < (cfg.gemProbBelow ?? 0.35) && r.ratio < (cfg.gemRatioBelow ?? 1);
    return dropped ? { errorClass: "missing_shadda", state: state(conf, cfg), confidence: conf ?? 0, score: 1 - r.gemProb } : null;
  }
  return null;
}

/**
 * A tajweed site (`expected` is its `ref-v3` aux class) over the 20 ms frames `[from20, to20)`: missed when the
 * head's mean probability of that class is under `articulatoryBelow`. Null when a row is missing.
 */
export function scoreArticulatorySite(
  heads: HeadFrames, head: ArticulatoryHead, expected: number, from20: number, to20: number, cfg: PronunciationConfig = {},
): PronunciationJudgment | null {
  if (to20 <= from20) return null;
  const at = { tafkheem: heads.tafkheemAt, ghunna: heads.ghunnaAt, qalqalah: heads.qalqalahAt }[head].bind(heads);
  const mean = [0, 0, 0];
  for (let f = from20; f < to20; f++) {
    const row = at(f);
    if (!row) return null;
    for (let i = 0; i < 3; i++) mean[i] += row[i] / (to20 - from20);
  }
  if (mean[expected] >= (cfg.articulatoryBelow ?? 0.3)) return null;
  const heard = mean.indexOf(Math.max(...mean));
  const conf = heads.stats(from20 >> 1, (to20 + 1) >> 1).confMean;
  const names = ARTICULATORY_CLASSES[head];
  return { errorClass: head, state: state(conf, cfg), confidence: conf ?? 0, score: 1 - mean[expected], expected: names[expected], observed: names[heard] };
}
