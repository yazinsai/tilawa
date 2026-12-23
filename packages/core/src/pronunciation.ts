import type { MaddDetail, PronunciationErrorClass } from "./events.js";
import type { DurationRatio } from "./duration.js";
import type { HeadFrames } from "./multihead.js";
import { ayahLayout } from "./reference.js";
import type { ReferenceIndex } from "./reference.js";

/**
 * Pronunciation Mode scorers. Each takes evidence the checker already holds over one aligned site and returns a
 * judgment, or null when the site reads as written. A judgment is `confirmed` only on reliable frames (`conf`); on
 * doubtful ones it ends `uncertain`. The thresholds are starting points for calibration on the dev suites.
 */
export interface PronunciationConfig {
  /** Subset of pronunciation error classes to report; when omitted, all pronunciation classes are checked. */
  classes?: readonly PronunciationErrorClass[];
  /** Mean `conf` (decoder confidence without the head) below which a found error ends `uncertain`. Default 0.75. */
  minConf?: number;
  /** Fused LLR, nats, by which the heard sound must beat the written one. Default 5. */
  slipNeed?: number;
  /** `fused = alpha * LLR_final + (1 - alpha) * LLR_inter1`. Default 0.5. */
  alpha?: number;
  /** The early head's own LLR must reach this share of `slipNeed`. Default 0.5. */
  agreeShare?: number;
  /** Minimum onset-span ratio (in reciter madd tabii units) for obligatory 4-5 harakat madds (muttasil, muttasil_waqf). Default 1.6. */
  maddShort?: number;
  /** Per-`ref-v3` madd class minimum onset-span ratio overrides (`null` or `<= 0` disables that class). Overrides {@link MADD_SHORT_RATIO}. */
  maddShortByClass?: Partial<Record<number, number | null>>;
  /** @deprecated No effect: reciters hold long madds far past their nominal count, so an upper length isn't judged. */
  maddLong?: number;
  /** Harakat per `ref-v3` madd class, overriding {@link MADD_HARAKAT}. */
  maddHarakat?: Partial<Record<number, { min: number; max: number }>>;
  /** A shadda is dropped below this peak P(geminated) and this duration ratio together. Default 0.25 / 0.85. */
  gemProbBelow?: number;
  gemRatioBelow?: number;
  /** A tajweed site is missed below this active-window probability of its expected class. Default 0.2. */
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
  madd?: MaddDetail;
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
  { sounds: "ظذزض", errorClass: "consonant_zha_dhal" },
  { sounds: "خحغ", errorClass: "consonant_kha_ha" },
  { sounds: "شس", errorClass: "consonant_shin_sin" },
  { sounds: "aiu", errorClass: "short_vowel" },
  { sounds: "AIU", errorClass: "long_vowel" },
  { sounds: "Aa", errorClass: "vowel_length" },
  { sounds: "Ii", errorClass: "vowel_length" },
  { sounds: "Uu", errorClass: "vowel_length" },
];

const CONFUSION = new Map<string, PronunciationErrorClass>();
for (const { sounds, errorClass } of MAKHARIJ_TABLE) {
  for (const a of sounds) {
    for (const b of sounds) {
      if (a !== b && !CONFUSION.has(a + b)) CONFUSION.set(a + b, errorClass);
    }
  }
}

/** The class of hearing `heard` for `expected`; null for a pair outside the table. */
export const confusionClass = (expected: string, heard: string): PronunciationErrorClass | null =>
  CONFUSION.get(expected + heard) ?? null;

/** Hafs 'an 'Asim lengths, in harakat, per `ref-v3` `aux_schema.madd` class; munfasil includes its permitted qasr. */
export const MADD_HARAKAT: Readonly<Record<number, { name: string; min: number; max: number }>> = {
  1: { name: "tabii", min: 2, max: 2 },
  2: { name: "munfasil", min: 2, max: 5 },
  3: { name: "muttasil", min: 4, max: 5 },
  4: { name: "lazim", min: 6, max: 6 },
  5: { name: "aarid", min: 2, max: 6 },
  6: { name: "leen", min: 2, max: 6 },
  7: { name: "muttasil_waqf", min: 4, max: 6 },
};

/**
 * Default minimum onset-span ratio (in reciter madd tabii units) below which a madd class is flagged as shortened.
 * Classes absent from this table (`tabii`, `munfasil`, `leen`) are not judged because their permitted lengths overlap
 * natural studio variation.
 */
export const MADD_SHORT_RATIO: Readonly<Record<number, number>> = {
  3: 1.6,
  4: 2.5,
  5: 0.82,
  7: 1.6,
};

export type ArticulatoryHead = "tafkheem" | "ghunna" | "qalqalah";

/** `ref-v3` `aux_schema` class names, by head, in the heads' class order. */
export const ARTICULATORY_CLASSES: Readonly<Record<ArticulatoryHead, readonly [string, string, string]>> = {
  tafkheem: ["moraqaq", "low_mofakham", "mofakham"],
  ghunna: ["none", "nasal", "held"],
  qalqalah: ["none", "sughra", "kubra"],
};

const state = (conf: number | undefined, cfg: PronunciationConfig): PronunciationJudgment["state"] =>
  conf !== undefined && conf >= (cfg.minConf ?? 0.75) ? "confirmed" : "uncertain";

export interface SlipInput {
  /** Written and heard phonemes of one aligned word. */
  expected: string;
  heard: string;
  /** `nll(expected) - nll(heard)` over the word's frames, on the final and early heads (null without one). */
  llrFinal: number;
  llrInter1: number | null;
  conf?: number;
}

const VOWEL_CLASSES = new Set<PronunciationErrorClass>(["short_vowel", "long_vowel", "vowel_length"]);

/**
 * One consonant heard as its confusable neighbour, or one vowel (short/long/length) as another — or two vowel slips
 * in the same word. Confirmed only when both heads prefer the heard sound by `slipNeed` (fused) and the early head
 * carries its share, on reliable frames.
 */
export function scorePhonemeSlip(input: SlipInput, cfg: PronunciationConfig = {}): PronunciationJudgment | null {
  const { expected, heard } = input;
  if (expected.length !== heard.length) return null;
  const at = [...expected].flatMap((p, i) => (p !== heard[i] ? [i] : []));
  if (at.length === 0 || at.length > 2) return null;
  const classes = at.map((i) => confusionClass(expected[i], heard[i]));
  if (classes.some((c) => !c)) return null;
  if (at.length === 2 && !classes.every((c) => VOWEL_CLASSES.has(c!))) return null;
  const errorClass = classes[0]!;
  const alpha = cfg.alpha ?? 0.5, need = cfg.slipNeed ?? 5;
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
 * A delayed duration ratio against its rule. Obligatory long madds (`muttasil`, `muttasil_waqf`, `lazim`) and paused
 * `'arid` madds held below their class ratio ({@link MADD_SHORT_RATIO}) are `madd_natural`; `tabii`, `munfasil` and
 * `leen` pass. A written shadda that the `gem` head and the consonant's length both miss is `missing_shadda`. A gem
 * site without the `gem` head is not judged.
 */
export function scoreDurationSlip(r: DurationRatio, conf: number | undefined, cfg: PronunciationConfig = {}): PronunciationJudgment | null {
  if (r.kind === "madd") {
    if (r.maddClass === undefined) return null;
    const band = cfg.maddHarakat?.[r.maddClass] ?? MADD_HARAKAT[r.maddClass];
    if (!band) return null;
    const override = cfg.maddShortByClass?.[r.maddClass];
    let minRatio: number | null;
    if (override !== undefined) {
      minRatio = override;
    } else if (r.maddClass === 5) {
      minRatio = MADD_SHORT_RATIO[5];
    } else if (band.min >= 6) {
      minRatio = MADD_SHORT_RATIO[r.maddClass] ?? MADD_SHORT_RATIO[4];
    } else if (band.min > 2) {
      minRatio = cfg.maddShort ?? MADD_SHORT_RATIO[r.maddClass] ?? MADD_SHORT_RATIO[3];
    } else {
      minRatio = null;
    }
    if (minRatio === null || minRatio <= 0) return null;
    if (!(r.ratio < minRatio)) return null;
    return {
      errorClass: "madd_natural",
      state: state(conf, cfg),
      confidence: conf ?? 0,
      score: r.ratio,
      madd: {
        held: Math.round(r.ratio * 20) / 10,
        expected: { min: band.min, max: band.max },
        direction: "short",
        rule: MADD_HARAKAT[r.maddClass]?.name ?? "madd",
      },
    };
  }
  if (r.kind === "gem" && r.gemProb !== undefined) {
    const dropped = r.gemProb < (cfg.gemProbBelow ?? 0.25) && r.ratio < (cfg.gemRatioBelow ?? 0.85);
    return dropped ? { errorClass: "missing_shadda", state: state(conf, cfg), confidence: conf ?? 0, score: 1 - r.gemProb } : null;
  }
  return null;
}

/** Observed waqf/wasl state at the boundaries of one recited word. */
export interface WordBoundaryState {
  pausedBefore: boolean;
  pausedAfter: boolean;
  /** Short vowel (`a`/`i`/`u`) heard as, or immediately after, the word's final phone (wasl or rawm). */
  waslVowel?: string;
}

const IDGHAM_GHUNNA = "ينمو";
const QALQALAH_LETTERS = "قطبجد";

/** Where a mid-ayah word's last consonant sits when its final short vowel is dropped at a stop; -1 when nothing is dropped. */
function pausalFinal(index: ReferenceIndex, wi: number): number {
  const w = index.words[wi];
  const connected = index.phonemes.slice(w.start, w.end);
  const pausal = index.waqfForms?.[wi]?.[0] ?? connected;
  // A changed ending (ة read as ه, tanween fath read as alif) keeps none of the connected consonant.
  return pausal.length && connected.startsWith(pausal) ? w.start + pausal.length - 1 : -1;
}

/**
 * Tafkheem class of a ra made sakin by a stop, from the sounds before it: 2 heavy, null light, and 0 (not judged) where
 * both are read, i.e. a kasra then a sakin heavy letter (مِصْر, ٱلْقِطْر).
 */
function stoppedRaClass(form: string): number | null {
  const before = form.at(-2) ?? "";
  if ("auAU".includes(before)) return 2;
  if ("iIي".includes(before)) return null;
  const vowel = form.at(-3) ?? "";
  if ("auAU".includes(vowel)) return 2;
  return "خصضغطقظ".includes(before) ? 0 : null;
}

/**
 * Expected `ref-v3` articulatory class for a phoneme given what the reciter actually did at its word boundaries
 * (stopped, joined, or pronounced the case vowel in wasl/rawm), or null when no obligatory rule applies.
 */
export function effectiveArticulatoryClass(
  index: ReferenceIndex,
  head: ArticulatoryHead,
  wi: number,
  refPos: number,
  boundary: WordBoundaryState,
): number | null {
  const aux = index.aux;
  if (!aux) return null;
  const w = index.words[wi];
  if (!w || refPos < w.start || refPos >= w.end) return null;
  const raw = Number(aux[head][refPos]);
  const isWordFirst = refPos === w.start;
  const isWordLast = refPos === w.end - 1;
  const layout = ayahLayout(index);
  const ai = layout.ayahOf[wi];
  const isAyahFirst = wi === layout.ayahFirst[ai];
  const isAyahLast = wi === layout.ayahLast[ai];

  // Stopping inside the ayah: the last consonant loses its vowel and takes its pausal class.
  const stopsMidAyah = !isAyahLast && boundary.pausedAfter && boundary.waslVowel === undefined
    && refPos === pausalFinal(index, wi);

  if (head === "ghunna") {
    if (raw === 2) {
      // Doubled only by joining (مِن مَّا): starting on the word leaves a single letter.
      if (isWordFirst && boundary.pausedBefore && index.isolatedWordForms?.[wi]?.startsWith(index.phonemes[refPos])) return null;
      if (!isAyahLast && isWordLast && aux.gem[refPos] !== "1" && boundary.pausedAfter) return null;
      return 2;
    }
    if (isAyahFirst && isWordFirst && !boundary.pausedBefore && wi > 0) {
      const prev = index.words[wi - 1];
      if (prev.surah === w.surah) {
        const prevForm = index.waslForms?.[wi - 1] ?? index.phonemes.slice(prev.start, prev.end);
        const prevLast = prevForm.at(-1);
        const ch = index.phonemes[refPos];
        if ((prevLast === "ن" && IDGHAM_GHUNNA.includes(ch)) || (prevLast === "م" && ch === "م")) return 2;
      }
    }
    return null;
  }

  if (stopsMidAyah) {
    const ch = index.phonemes[refPos];
    if (head === "qalqalah" && QALQALAH_LETTERS.includes(ch)) return 2;
    if (head === "tafkheem" && ch === "ر") return stoppedRaClass(index.phonemes.slice(w.start, refPos + 1));
  }

  if (!raw) return null;

  if (head === "qalqalah" && raw === 2 && isAyahLast && isWordLast) {
    const wasl = index.waslForms?.[wi];
    const connected = index.phonemes.slice(w.start, w.end);
    const expectedVowel = wasl && wasl.startsWith(connected) ? wasl[connected.length] : undefined;
    if (expectedVowel && boundary.waslVowel === expectedVowel) return null;
    if (!boundary.pausedAfter) return wasl && wasl.length > connected.length ? null : 1;
  }

  if (head === "tafkheem" && raw === 2 && isAyahLast && isWordLast && index.phonemes[refPos] === "ر") {
    const wasl = index.waslForms?.[wi];
    const connected = index.phonemes.slice(w.start, w.end);
    if (wasl && wasl.startsWith(connected) && wasl[connected.length] === "i" && (boundary.waslVowel === "i" || !boundary.pausedAfter)) {
      return null;
    }
  }

  return raw;
}

/** True when `refPos` is the non-word-final long vowel of a mid-ayah word whose class changes on waqf (`wm` 5 or 7). */
export function isPausalMaddSite(index: ReferenceIndex, wi: number, refPos: number): boolean {
  const wm = index.waqfMadd?.[wi];
  if (wm !== 5 && wm !== 7) return false;
  const w = index.words[wi];
  const layout = ayahLayout(index);
  if (!w || wi === layout.ayahLast[layout.ayahOf[wi]]) return false;
  let lastLong = -1;
  for (let i = w.start; i < w.end - 1; i++) if ("AIU".includes(index.phonemes[i])) lastLong = i;
  if (refPos !== lastLong) return false;
  const raw = Number(index.aux?.madd[refPos] ?? 0);
  return (wm === 5 && raw === 1) || (wm === 7 && raw === 3);
}

/**
 * Effective `ref-v3` madd class for `refPos`: promotes mid-ayah `waqfMadd` (`wm` 5 or 7) when stopped in pausal form,
 * and downgrades ayah-final `'arid` (5) to `tabii` (1) when joined into the next ayah in wasl.
 */
export function effectiveMaddClass(
  index: ReferenceIndex, wi: number, refPos: number, pausedAfter: boolean, waslVowel?: string,
): number {
  const raw = Number(index.aux?.madd[refPos] ?? 0);
  if (isPausalMaddSite(index, wi, refPos)) return pausedAfter ? index.waqfMadd![wi] : raw;
  if (raw === 5) {
    const w = index.words[wi];
    const layout = ayahLayout(index);
    if (w && wi === layout.ayahLast[layout.ayahOf[wi]]) {
      const wasl = index.waslForms?.[wi];
      const connected = index.phonemes.slice(w.start, w.end);
      const expectedVowel = wasl && wasl.startsWith(connected) ? wasl[connected.length] : undefined;
      if (!pausedAfter || (expectedVowel && waslVowel === expectedVowel)) return 1;
    }
  }
  return raw;
}

/**
 * A tajweed site (`expected` is its `ref-v3` aux class) over the 20 ms frames `[from20, to20)`: uses the peak
 * probability of the expected class across the span's speech-active frames so trailing vowel/pause frames before the
 * next phoneme do not dilute a real articulation. Null when a row is missing.
 */
export function scoreArticulatorySite(
  heads: HeadFrames, head: ArticulatoryHead, expected: number, from20: number, to20: number, cfg: PronunciationConfig = {},
): PronunciationJudgment | null {
  if (to20 <= from20) return null;
  const at = { tafkheem: heads.tafkheemAt, ghunna: heads.ghunnaAt, qalqalah: heads.qalqalahAt }[head].bind(heads);
  const mean = [0, 0, 0];
  let active = 0;
  let peak = 0;
  for (let f = from20; f < to20; f++) {
    const row = at(f);
    if (!row) return null;
    const ss = heads.speechStateAt(f);
    if (ss && ss[0] >= 0.6 && active > 0) break;
    active++;
    if (row[expected] > peak) peak = row[expected];
    for (let i = 0; i < 3; i++) mean[i] += row[i];
  }
  if (!active) return null;
  for (let i = 0; i < 3; i++) mean[i] /= active;
  if (peak >= (cfg.articulatoryBelow ?? 0.2)) return null;
  const heard = mean.indexOf(Math.max(...mean));
  const conf = heads.stats(from20 >> 1, (from20 + active + 1) >> 1).confMean;
  const names = ARTICULATORY_CLASSES[head];
  return { errorClass: head, state: state(conf, cfg), confidence: conf ?? 0, score: 1 - peak, expected: names[expected], observed: names[heard] };
}
