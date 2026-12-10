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
  /** `ref-v3` only. Pausal madd class (`aux_schema.madd`) for each word when stopped on, in word order. */
  waqfMadd?: readonly number[];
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

const EMPTY_STRINGS: readonly string[] = Object.freeze([]);

function dedupForms(connected: string, waqf?: readonly string[], iso?: readonly string[], wasl?: string): string[] {
  const wLen = waqf ? waqf.length : 0;
  const iLen = iso ? iso.length : 0;
  if (connected && !wasl && wLen <= 1 && iLen <= 1) {
    const w0 = wLen === 1 ? waqf![0] : "";
    const i0 = iLen === 1 ? iso![0] : "";
    if (!w0 || w0 === connected) return !i0 || i0 === connected ? [connected] : [connected, i0];
    return !i0 || i0 === connected || i0 === w0 ? [connected, w0] : [connected, w0, i0];
  }
  const out: string[] = [];
  if (connected) out.push(connected);
  if (waqf) {
    for (let i = 0; i < wLen; i++) {
      const s = waqf[i];
      if (s && out.indexOf(s) < 0) out.push(s);
    }
  }
  if (iso) {
    for (let i = 0; i < iLen; i++) {
      const s = iso[i];
      if (s && out.indexOf(s) < 0) out.push(s);
    }
  }
  if (wasl && out.indexOf(wasl) < 0) out.push(wasl);
  return out;
}

export function loadReferenceIndex(asset: ReferenceAsset | ReferenceAssetV3): ReferenceIndex {
  if (isV3(asset)) return loadV3(asset);
  const words: ReferenceWord[] = [];
  const wordForms: string[][] = [];
  const isolatedWordForms: string[] = [];
  const wordText: string[] = [];
  const pParts: string[] = [];
  let offset = 0;
  for (let ai = 0; ai < asset.ayahs.length; ai++) {
    const ayah = asset.ayahs[ai];
    const base = offset;
    const w = ayah.w;
    const o = ayah.o;
    const p = ayah.p;
    const iso = ayah.iso;
    for (let i = 0; i < w.length; i++) {
      const start = o[i];
      const end = i + 1 < o.length ? o[i + 1] : p.length;
      words.push({ surah: ayah.s, ayah: ayah.a, word: i + 1, start: base + start, end: base + end });
      const connected = p.slice(start, end);
      const isoWord = iso[i];
      const onset = plainOnset(connected, isoWord);
      const forms: string[] = [];
      if (connected) forms.push(connected);
      if (isoWord && forms.indexOf(isoWord) < 0) forms.push(isoWord);
      if (onset && forms.indexOf(onset) < 0) forms.push(onset);
      wordForms.push(forms);
      isolatedWordForms.push(isoWord);
      wordText.push(w[i]);
    }
    pParts.push(p);
    offset += p.length;
  }

  return finish(asset.version, asset.inventory.id, asset.inventory.tokens, pParts.join(""), words, { wordForms, isolatedWordForms, wordText });
}

const isV3 = (a: ReferenceAsset | ReferenceAssetV3): a is ReferenceAssetV3 => "compact_tokens" in a.inventory;

function loadV3(asset: ReferenceAssetV3): ReferenceIndex {
  const words: ReferenceWord[] = [];
  const wordForms: string[][] = [];
  const isolatedWordForms: string[] = [];
  const waqfForms: (readonly string[])[] = [];
  const waslForms: (string | undefined)[] = [];
  const waqfMadd: number[] = [];
  const wordText: string[] = [];
  const pParts: string[] = [];
  const auxGem: string[] = [];
  const auxMadd: string[] = [];
  const auxTafkheem: string[] = [];
  const auxGhunna: string[] = [];
  const auxQalqalah: string[] = [];
  let offset = 0;
  for (let ai = 0; ai < asset.ayahs.length; ai++) {
    const ayah = asset.ayahs[ai];
    const w = ayah.w;
    const o = ayah.o;
    const p = ayah.p;
    const aWaqf = ayah.waqf;
    const aIso = ayah.iso;
    const aWm = ayah.wm;
    const aAux = ayah.aux;
    const wLen = w.length;
    for (let i = 0; i < wLen; i++) {
      // `p` puts `|` between words; the word is everything up to it.
      const oStart = o[i];
      const oEnd = i + 1 < o.length ? o[i + 1] - 1 : p.length;
      const connected = p.slice(oStart, oEnd);
      const start = offset;
      offset += connected.length;
      pParts.push(connected);
      auxGem.push(aAux.gem.slice(oStart, oEnd));
      auxMadd.push(aAux.madd.slice(oStart, oEnd));
      auxTafkheem.push(aAux.tafkheem.slice(oStart, oEnd));
      auxGhunna.push(aAux.ghunna.slice(oStart, oEnd));
      auxQalqalah.push(aAux.qalqalah.slice(oStart, oEnd));
      words.push({ surah: ayah.s, ayah: ayah.a, word: i + 1, start, end: offset });
      const last = i === wLen - 1;
      const wasl = last && ayah.we && ayah.we !== connected ? ayah.we : undefined;
      const wq = aWaqf[i];
      const is = aIso[i];
      wordForms.push(dedupForms(connected, wq, is, wasl));
      isolatedWordForms.push(is?.[0] ?? connected);
      waqfForms.push(wq ?? EMPTY_STRINGS);
      waslForms.push(wasl);
      waqfMadd.push(aWm?.[i] ?? 0);
      wordText.push(w[i]);
    }
  }
  const aux: AuxStrings = {
    gem: auxGem.join(""),
    madd: auxMadd.join(""),
    tafkheem: auxTafkheem.join(""),
    ghunna: auxGhunna.join(""),
    qalqalah: auxQalqalah.join(""),
  };
  return finish(asset.version, asset.inventory.id, asset.inventory.compact_tokens, pParts.join(""), words, {
    wordForms, isolatedWordForms, wordText, boundary: WORD_BOUNDARY, waqfForms, waslForms, waqfMadd, aux,
  });
}

const loaderBuilt = new WeakSet<ReferenceIndex>();

function buildGramsMap(phonemes: string, gramSize: number): Map<string, number[]> {
  const grams = new Map<string, number[]>();
  for (let i = 0; i + gramSize <= phonemes.length; i++) {
    const g = phonemes.slice(i, i + gramSize);
    const list = grams.get(g);
    if (list) list.push(i);
    else grams.set(g, [i]);
  }
  return grams;
}

function finish(
  version: string, inventoryId: string, tokens: string, phonemes: string, words: ReferenceWord[],
  extra: Partial<ReferenceIndex>,
): ReferenceIndex {
  const starts = new Int32Array(words.length);
  for (let i = 0; i < words.length; i++) starts[i] = words[i].start;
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

  let gramsCache: Map<string, number[]> | undefined;
  const index: ReferenceIndex = {
    version,
    inventoryId,
    tokens: new Set(tokens),
    phonemes,
    words,
    ...extra,
    gramSize: GRAM_SIZE,
    get grams(): ReadonlyMap<string, readonly number[]> {
      return (gramsCache ??= buildGramsMap(phonemes, GRAM_SIZE));
    },
    wordAt,
  };
  loaderBuilt.add(index);
  return index;
}

interface CompactGramIndex {
  charToId: Uint8Array;
  mask: number;
  keys: Int32Array;
  heads: Int32Array;
  counts: Int32Array;
  offsets: Int32Array;
}

const compactGramCache = new WeakMap<ReferenceIndex, CompactGramIndex | null>();

function buildCompactGrams(phonemes: string): CompactGramIndex | null {
  const n = phonemes.length;
  if (n < 4) return null;
  const charToId = new Uint8Array(2048);
  const ids = new Uint8Array(n);
  let nextId = 1;
  for (let i = 0; i < n; i++) {
    const c = phonemes.charCodeAt(i);
    if (c >= 2048) return null;
    let id = charToId[c];
    if (id === 0) {
      if (nextId >= 64) return null;
      id = nextId++;
      charToId[c] = id;
    }
    ids[i] = id;
  }
  let cap = 64;
  const target = Math.min(1 << 17, n * 2);
  while (cap < target) cap <<= 1;
  let mask = cap - 1;
  let keys = new Int32Array(cap);
  let counts = new Int32Array(cap);
  let used = 0;
  let limit = (cap * 2) / 3;
  let grew = false;
  const slotOf = new Int32Array(n);

  const grow = () => {
    grew = true;
    const oldKeys = keys;
    const oldCounts = counts;
    cap <<= 1;
    mask = cap - 1;
    limit = (cap * 2) / 3;
    keys = new Int32Array(cap);
    counts = new Int32Array(cap);
    for (let s = 0; s < oldKeys.length; s++) {
      const k = oldKeys[s];
      if (k === 0) continue;
      let slot = Math.imul(k, 0x9e3779b1) & mask;
      while (keys[slot] !== 0) slot = (slot + 1) & mask;
      keys[slot] = k;
      counts[slot] = oldCounts[s];
    }
  };

  let k = (ids[0] << 12) | (ids[1] << 6) | ids[2];
  for (let i = 3; i < n; i++) {
    k = ((k << 6) & 0xffffff) | ids[i];
    let slot = Math.imul(k, 0x9e3779b1) & mask;
    for (;;) {
      const cur = keys[slot];
      if (cur === k) { counts[slot]++; slotOf[i] = slot; break; }
      if (cur === 0) {
        keys[slot] = k;
        counts[slot] = 1;
        slotOf[i] = slot;
        if (++used >= limit) grow();
        break;
      }
      slot = (slot + 1) & mask;
    }
  }

  const heads = new Int32Array(cap);
  const writePos = new Int32Array(cap);
  let total = 0;
  for (let s = 0; s < cap; s++) {
    if (keys[s] !== 0) {
      heads[s] = total;
      writePos[s] = total;
      total += counts[s];
    }
  }
  const offsets = new Int32Array(total);
  if (!grew) {
    for (let i = 3; i < n; i++) offsets[writePos[slotOf[i]]++] = i - 3;
  } else {
    k = (ids[0] << 12) | (ids[1] << 6) | ids[2];
    for (let i = 3; i < n; i++) {
      k = ((k << 6) & 0xffffff) | ids[i];
      let slot = Math.imul(k, 0x9e3779b1) & mask;
      while (keys[slot] !== k) slot = (slot + 1) & mask;
      offsets[writePos[slot]++] = i - 3;
    }
  }
  return { charToId, mask, keys, heads, counts, offsets };
}

/** Fast 4-gram lookup for `loadReferenceIndex` results, falling back to `index.grams.get` for custom indexes. */
export function gramLookup(index: ReferenceIndex): (gram: string) => readonly number[] | Int32Array | undefined {
  if (!loaderBuilt.has(index) || index.gramSize !== 4) return (g) => index.grams.get(g);
  let table = compactGramCache.get(index);
  if (table === undefined) {
    table = buildCompactGrams(index.phonemes);
    compactGramCache.set(index, table);
  }
  if (!table) return (g) => index.grams.get(g);
  const { charToId, mask, keys, heads, counts, offsets } = table;
  return (gram: string) => {
    const c0 = gram.charCodeAt(0), c1 = gram.charCodeAt(1), c2 = gram.charCodeAt(2), c3 = gram.charCodeAt(3);
    if ((c0 | c1 | c2 | c3) >= 2048) return undefined;
    const i0 = charToId[c0], i1 = charToId[c1], i2 = charToId[c2], i3 = charToId[c3];
    if (i0 === 0 || i1 === 0 || i2 === 0 || i3 === 0) return undefined;
    const k = (i0 << 18) | (i1 << 12) | (i2 << 6) | i3;
    let slot = Math.imul(k, 0x9e3779b1) & mask;
    for (;;) {
      const cur = keys[slot];
      if (cur === k) {
        const h = heads[slot];
        return offsets.subarray(h, h + counts[slot]);
      }
      if (cur === 0) return undefined;
      slot = (slot + 1) & mask;
    }
  };
}

const wordStartCache = new WeakMap<ReferenceIndex, (offset: number) => boolean>();

/** Cached O(1) word-start predicate shared across tracker and checker instances. */
export function wordStartFn(index: ReferenceIndex): (offset: number) => boolean {
  let fn = wordStartCache.get(index);
  if (fn) return fn;
  const len = index.phonemes.length;
  let inBounds = true;
  for (let i = 0; i < index.words.length; i++) {
    const s = index.words[i].start;
    if (s < 0 || s > len) { inBounds = false; break; }
  }
  if (inBounds) {
    const mask = new Uint8Array(len + 1);
    for (let i = 0; i < index.words.length; i++) mask[index.words[i].start] = 1;
    fn = (offset: number) => offset >= 0 && offset <= len && mask[offset] === 1;
  } else {
    const set = new Set(index.words.map((w) => w.start));
    fn = (offset: number) => set.has(offset);
  }
  wordStartCache.set(index, fn);
  return fn;
}

export interface AyahLayout {
  ayahOf: Int32Array;
  ayahFirst: Int32Array;
  ayahLast: Int32Array;
}

const ayahLayoutCache = new WeakMap<ReferenceIndex, AyahLayout>();

/** Cached word-to-ayah mapping shared across checker and table builders. */
export function ayahLayout(index: ReferenceIndex): AyahLayout {
  let layout = ayahLayoutCache.get(index);
  if (layout) return layout;
  const words = index.words;
  const n = words.length;
  const ayahOf = new Int32Array(n);
  const first: number[] = [];
  const last: number[] = [];
  let prevSurah = -1;
  let prevAyah = -1;
  let idx = -1;
  for (let i = 0; i < n; i++) {
    const w = words[i];
    if (w.surah !== prevSurah || w.ayah !== prevAyah) {
      prevSurah = w.surah;
      prevAyah = w.ayah;
      idx++;
      first.push(i);
      last.push(i);
    } else {
      last[idx] = i;
    }
    ayahOf[i] = idx;
  }
  layout = { ayahOf, ayahFirst: Int32Array.from(first), ayahLast: Int32Array.from(last) };
  ayahLayoutCache.set(index, layout);
  return layout;
}

export interface FatihaMeta {
  basmala: string;
  ayah1Start: number;
  ayah2Start: number;
  rabbiWord: number;
}

const fatihaCache = new WeakMap<ReferenceIndex, FatihaMeta>();

/** Cached Surah 1 opening metadata shared across tracker and checker instances. */
export function fatihaMeta(index: ReferenceIndex): FatihaMeta {
  let meta = fatihaCache.get(index);
  if (meta) return meta;
  const words = index.words;
  let f1First = -1;
  let f1Last = -1;
  let ayah2Start = -1;
  let rabbiWord = -1;
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    if (w.surah === 1) {
      if (w.ayah === 1) {
        if (f1First < 0) f1First = i;
        f1Last = i;
      } else if (w.ayah === 2) {
        if (ayah2Start < 0) ayah2Start = w.start;
        if (w.word === 3 && rabbiWord < 0) rabbiWord = i;
      }
    } else if (f1First >= 0 && ayah2Start >= 0 && rabbiWord >= 0) {
      break;
    }
  }
  meta = {
    basmala: f1First >= 0 ? index.phonemes.slice(words[f1First].start, words[f1Last].end) : "",
    ayah1Start: f1First >= 0 ? words[f1First].start : -1,
    ayah2Start,
    rabbiWord,
  };
  fatihaCache.set(index, meta);
  return meta;
}
