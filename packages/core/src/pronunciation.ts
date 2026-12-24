import type { MaddDetail, PronunciationErrorClass } from "./events.js";

/**
 * Pronunciation Mode configuration for Tilawa v6.
 */
export interface PronunciationConfig {
  /** Subset of pronunciation error classes to report; when omitted, all pronunciation classes are checked. */
  classes?: readonly PronunciationErrorClass[];
}

export interface PronunciationJudgment {
  errorClass: PronunciationErrorClass;
  state: "confirmed" | "uncertain";
  /** Calibrated confidence score in [0, 1]. */
  confidence: number;
  /** Evidence strength (verifier LLR or duration deficit). */
  score: number;
  expected?: string;
  observed?: string;
  madd?: MaddDetail;
}

/** Classical Arabic articulation-point confusion groups (makharij). */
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
  { sounds: "āīū", errorClass: "long_vowel" },
  { sounds: "āa", errorClass: "vowel_length" },
  { sounds: "īi", errorClass: "vowel_length" },
  { sounds: "ūu", errorClass: "vowel_length" },
];

const CONFUSION = new Map<string, PronunciationErrorClass>();
for (const { sounds, errorClass } of MAKHARIJ_TABLE) {
  for (const a of sounds) {
    for (const b of sounds) {
      if (a !== b && !CONFUSION.has(a + b)) CONFUSION.set(a + b, errorClass);
    }
  }
}

const PRON_ALLOPHONE_BASE: Readonly<Record<string, string>> = {
  "ɫ": "ل", "ʀ": "ر", "ŋ": "ن", "ɱ": "م",
  Q: "ق", T: "ط", B: "ب", J: "ج", D: "د",
};

/** The class of hearing `heard` for `expected`; null for a pair outside the table. */
export const confusionClass = (expected: string, heard: string): PronunciationErrorClass | null => {
  const direct = CONFUSION.get(expected + heard);
  if (direct) return direct;
  const eb = PRON_ALLOPHONE_BASE[expected] ?? expected;
  const hb = PRON_ALLOPHONE_BASE[heard] ?? heard;
  return eb === hb ? null : (CONFUSION.get(eb + hb) ?? null);
};

/** Hafs 'an 'Asim lengths, in harakat, per madd rule class; munfasil includes its permitted qasr. */
export const MADD_HARAKAT: Readonly<Record<number, { name: string; min: number; max: number }>> = {
  1: { name: "tabii", min: 2, max: 2 },
  2: { name: "munfasil", min: 2, max: 5 },
  3: { name: "muttasil", min: 4, max: 5 },
  4: { name: "lazim", min: 6, max: 6 },
  5: { name: "aarid", min: 2, max: 6 },
  6: { name: "leen", min: 2, max: 6 },
  7: { name: "muttasil_waqf", min: 4, max: 6 },
};
