import type { WordRef } from "./events.js";

/** `ref-v2`: one continuous phoneme string per ayah. */
export interface ReferenceAsset {
  version: string;
  text: string;
  profile: Record<string, unknown>;
  inventory: { id: string; tokens: string };
  ayahs: { s: number; a: number; w: string[]; p: string; o: number[]; iso: string[] }[];
}

/** Per-token factorized metadata in `ref-v3`, one digit per character of `p`. See the asset's `aux_schema`. */
export interface AuxStrings {
  gem: string;
  madd: string;
  tafkheem: string;
  ghunna: string;
  qalqalah: string;
}

/**
 * `ref-v3` (`tilawa-atomic-v3`): 38 atomic CTC ids, `1 = "|"` between the words of `p`, legal pausal forms per word
 * (`waqf`), isolated (ibtida + waqf) forms (`iso`), pausal madd classes (`wm`), the ayah-final word joined to the next
 * ayah (`we`), and per-token aux metadata.
 */
export interface ReferenceAssetV3 {
  version: string;
  source?: string;
  profile: Record<string, unknown>;
  inventory: { id: string; size: number; compact_tokens: string; vocab?: { id: number; symbol: string; char: string }[] };
  ayahs: {
    s: number; a: number; w: string[]; p: string; o: number[];
    iso: string[][]; waqf: string[][]; wm: number[]; we: string; aux: AuxStrings;
  }[];
}

/** The `|` word-boundary token of `ref-v3`. */
export const WORD_BOUNDARY = "|";

/** Non-Quran phrases said around a recitation (isti'adha, takbir, amin...), phonemized with the reference profile. */
export interface PhraseAsset {
  version: string;
  phrases: { name: string; text: string; p: string }[];
}

const LEGACY_TO_ATOMIC: Readonly<Record<string, string>> = {
  "َ": "a", "ِ": "i", "ُ": "u", "ا": "A", "ۦ": "I", "ۥ": "U",
  "ٲ": "ء", "۾": "م", "۪": "A", "ـ": "A",
};
const SHORT_FOR_LONG: Readonly<Record<string, string>> = { A: "a", I: "i", U: "u" };

/** Convert legacy labels to the reference inventory. Atomic labels already in that inventory are preserved. */
export function normalizePhonemesForReference(phonemes: string, index: ReferenceIndex): string {
  if (index.inventoryId !== "tilawa-atomic-v3" || [...phonemes].every((p) => index.tokens.has(p))) return phonemes;
  const out: string[] = [];
  for (const raw of phonemes) {
    const p = LEGACY_TO_ATOMIC[raw] ?? raw;
    if (!index.tokens.has(p) || p === index.boundary) continue;
    if (SHORT_FOR_LONG[p] && out.at(-1) === SHORT_FOR_LONG[p]) out.pop();
    if (out.at(-1) !== p) out.push(p);
  }
  return out.join("") || phonemes;
}

export interface AyahRef {
  surah: number;
  ayah: number;
}

/** Madani (Hafs, 604-page) mushaf page boundaries: `pages[n - 1]` is `[fromSurah, fromAyah, toSurah, toAyah]` of page n. */
export interface PageAsset {
  version: string;
  source: string;
  sourceSha256: string;
  pages: [number, number, number, number][];
}

export function pageRange(asset: PageAsset, page: number): { from: AyahRef; to: AyahRef } {
  const p = asset.pages[page - 1];
  if (!Number.isInteger(page) || !p) throw new Error(`No Madani page ${page}`);
  return { from: { surah: p[0], ayah: p[1] }, to: { surah: p[2], ayah: p[3] } };
}

export interface ReferenceWord extends WordRef {
  /** Half-open range in `ReferenceIndex.phonemes`. Empty when fully assimilated into a neighbour. */
  start: number;
  end: number;
}

export interface ReferenceIndex {
  version: string;
  inventoryId: string;
  tokens: ReadonlySet<string>;
  /** Every ayah's continuous phonemes, concatenated in mushaf order. */
  phonemes: string;
  words: ReferenceWord[];
  /** Supported connected and isolated pronunciations, in word order. */
  wordForms?: readonly (readonly string[])[];
  /** Context-free pause pronunciations, kept separate from connected forms. */
  isolatedWordForms?: readonly string[];
  /** Mushaf word text, in word order. Letter identity for parallel phrases; absent on hand-built indexes. */
  wordText?: readonly string[];
  gramSize: number;
  grams: ReadonlyMap<string, readonly number[]>;
  /** Index into `words` of the word covering a phoneme offset. */
  wordAt(offset: number): number;
  /**
   * `ref-v3` only. The word-boundary token: in `tokens` (so CTC ids follow the model) but never in `phonemes`;
   * evidence carries it as a timing signal (see `splitBoundaries`).
   */
  boundary?: string;
  /** `ref-v3` only. Legal pausal (waqf) forms of each word, in word order. */
  waqfForms?: readonly (readonly string[])[];
  /** `ref-v3` only. The ayah-final word as joined to the next ayah (wasl); undefined for other words. */
  waslForms?: readonly (string | undefined)[];
  /** `ref-v3` only. Aux metadata aligned 1:1 with `phonemes`. */
  aux?: AuxStrings;
}

const GRAM_SIZE = 4;

/**
 * The connected form opened the way the word is said after a pause. The previous word's assimilated ending doubles
 * this word's first consonant in connected speech (وجوهٌ يومئذ: يييَومَءِذِن); a reader who stops between the two
 * starts it plainly, with the rest still joined to what follows (يَومَءِذِن). The isolated form keeps the plain onset.
 */
function plainOnset(connected: string, iso: string | undefined): string | undefined {
  if (!connected || !iso || connected[0] !== iso[0]) return undefined;
  const run = (s: string) => { let n = 1; while (s[n] === s[0]) n++; return n; };
  const extra = run(connected) - run(iso);
  return extra > 0 ? connected.slice(extra) : undefined;
}

export function loadReferenceIndex(asset: ReferenceAsset | ReferenceAssetV3): ReferenceIndex {
  if (isV3(asset)) return loadV3(asset);
  const words: ReferenceWord[] = [];
  const wordForms: string[][] = [];
  const isolatedWordForms: string[] = [];
  const wordText: string[] = [];
  let phonemes = "";
  for (const ayah of asset.ayahs) {
    const base = phonemes.length;
    ayah.w.forEach((text, i) => {
      const end = i + 1 < ayah.o.length ? ayah.o[i + 1] : ayah.p.length;
      words.push({ surah: ayah.s, ayah: ayah.a, word: i + 1, start: base + ayah.o[i], end: base + end });
      const connected = ayah.p.slice(ayah.o[i], end);
      wordForms.push([...new Set([connected, ayah.iso[i], plainOnset(connected, ayah.iso[i])].filter((p): p is string => !!p))]);
      isolatedWordForms.push(ayah.iso[i]);
      wordText.push(text);
    });
    phonemes += ayah.p;
  }

  return finish(asset.version, asset.inventory.id, asset.inventory.tokens, phonemes, words, { wordForms, isolatedWordForms, wordText });
}

const isV3 = (a: ReferenceAsset | ReferenceAssetV3): a is ReferenceAssetV3 => "compact_tokens" in a.inventory;

function loadV3(asset: ReferenceAssetV3): ReferenceIndex {
  const words: ReferenceWord[] = [];
  const wordForms: string[][] = [];
  const isolatedWordForms: string[] = [];
  const waqfForms: string[][] = [];
  const waslForms: (string | undefined)[] = [];
  const wordText: string[] = [];
  const aux: AuxStrings = { gem: "", madd: "", tafkheem: "", ghunna: "", qalqalah: "" };
  const keys = Object.keys(aux) as (keyof AuxStrings)[];
  let phonemes = "";
  for (const ayah of asset.ayahs) {
    ayah.w.forEach((text, i) => {
      // `p` puts `|` between words; the word is everything up to it.
      const end = i + 1 < ayah.o.length ? ayah.o[i + 1] - 1 : ayah.p.length;
      const connected = ayah.p.slice(ayah.o[i], end);
      const start = phonemes.length;
      phonemes += connected;
      for (const k of keys) aux[k] += ayah.aux[k].slice(ayah.o[i], end);
      words.push({ surah: ayah.s, ayah: ayah.a, word: i + 1, start, end: phonemes.length });
      const last = i === ayah.w.length - 1;
      const wasl = last && ayah.we && ayah.we !== connected ? ayah.we : undefined;
      wordForms.push([...new Set([connected, ...(ayah.waqf[i] ?? []), ...(ayah.iso[i] ?? []), ...(wasl ? [wasl] : [])].filter(Boolean))]);
      isolatedWordForms.push(ayah.iso[i]?.[0] ?? connected);
      waqfForms.push([...(ayah.waqf[i] ?? [])]);
      waslForms.push(wasl);
      wordText.push(text);
    });
  }
  return finish(asset.version, asset.inventory.id, asset.inventory.compact_tokens, phonemes, words, {
    wordForms, isolatedWordForms, wordText, boundary: WORD_BOUNDARY, waqfForms, waslForms, aux,
  });
}

function finish(
  version: string, inventoryId: string, tokens: string, phonemes: string, words: ReferenceWord[],
  extra: Partial<ReferenceIndex>,
): ReferenceIndex {
  const grams = new Map<string, number[]>();
  for (let i = 0; i + GRAM_SIZE <= phonemes.length; i++) {
    const g = phonemes.slice(i, i + GRAM_SIZE);
    const list = grams.get(g);
    if (list) list.push(i);
    else grams.set(g, [i]);
  }

  const starts = words.map((w) => w.start);
  const wordAt = (offset: number) => {
    let lo = 0;
    let hi = starts.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (starts[mid] <= offset) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  };

  return { version, inventoryId, tokens: new Set(tokens), phonemes, words, ...extra, gramSize: GRAM_SIZE, grams, wordAt };
}
