import type { ReferenceIndex } from "./reference.js";

/**
 * Nats by which an attested parallel phrase must beat the written phrase on the CTC forward sum.
 * Correct unspliced surah-37 recitations by four readers outside the lab held-out set, decoded with the
 * shipped listener, never preferred the parallel (175 phrases, worst −8.0 nats). On phone audio the same
 * contrast moves up: fully clean practice spans stay negative (worst −0.7), and the worst correct span
 * away from a planted mistake is +2.9. Four nats sits above that tail and below the planted swaps.
 * Not a per-edit cost. One switch, per phrase.
 */
export const PHRASE_SWITCH = 4;

/**
 * Mean probability of the best non-blank token, on frames the blank does not own, below which the window is
 * not a heard phrase. A flat inventory sits near 0.02; 0.1 is a few times that.
 */
export const PHRASE_PEAK = 0.1;

/** Four words is the shortest phrase that still enters and leaves on a shared word around one interior difference. */
const PHRASE = 4;

/**
 * Vowels and non-speech tokens in `tilawa-hafs-v6`. Everything else in the inventory is a consonant
 * (including heavy `ɫ/ʀ`, qalqalah `Q/T/B/J/D`, and concealed nasals `ŋ/ɱ`). A parallel that keeps
 * the same consonants is a vowel or waqf ending, which the phrase graph does not switch.
 */
const MARKS = new Set("aiuāīū§");

/** Letter skeleton of a mushaf word: diacritics off, alef and alif maqsura folded. */
export function letterSkeleton(word: string): string {
  const n = word.length;
  let out = "";
  let dirty = false;
  for (let i = 0; i < n; i++) {
    const c = word.charCodeAt(i);
    if (c === 0x0640 || (c >= 0x064b && c <= 0x065f) || c === 0x0670 || (c >= 0x06d6 && c <= 0x06ed)) {
      if (!dirty) { out = word.slice(0, i); dirty = true; }
      continue;
    }
    if (c === 0x0671 || c === 0x0623 || c === 0x0625 || c === 0x0622) {
      if (!dirty) { out = word.slice(0, i); dirty = true; }
      out += "\u0627";
      continue;
    }
    if (c === 0x0649) {
      if (!dirty) { out = word.slice(0, i); dirty = true; }
      out += "\u064a";
      continue;
    }
    if (dirty) out += word[i];
  }
  return dirty ? out : word;
}

export interface WordSkeletons {
  skels: readonly string[];
  ids: Int32Array;
  uniqueCount: number;
  idBySkel: ReadonlyMap<string, number>;
}

const skelCache = new WeakMap<ReferenceIndex, WordSkeletons | null>();

/** Shared per-word letter skeletons and dense integer IDs, built once per ReferenceIndex. */
export function wordSkeletons(index: ReferenceIndex): WordSkeletons | null {
  let hit = skelCache.get(index);
  if (hit !== undefined) return hit;
  const text = index.wordText;
  if (!text || text.length !== index.words.length) {
    skelCache.set(index, null);
    return null;
  }
  const n = text.length;
  const skels = new Array<string>(n);
  const ids = new Int32Array(n);
  const idBySkel = new Map<string, number>();
  const rawCache = new Map<string, { sk: string; id: number }>();
  let nextId = 0;
  for (let i = 0; i < n; i++) {
    const raw = text[i] ?? "";
    let entry = rawCache.get(raw);
    if (entry === undefined) {
      const sk = letterSkeleton(raw);
      let id = idBySkel.get(sk);
      if (id === undefined) {
        id = nextId++;
        idBySkel.set(sk, id);
      }
      entry = { sk, id };
      rawCache.set(raw, entry);
    }
    skels[i] = entry.sk;
    ids[i] = entry.id;
  }
  hit = { skels, ids, uniqueCount: nextId, idBySkel };
  skelCache.set(index, hit);
  return hit;
}

function consonants(phonemes: string): string {
  let out = "";
  for (let i = 0; i < phonemes.length; i++) {
    const ch = phonemes[i];
    if (!MARKS.has(ch)) out += ch;
  }
  return out;
}

/**
 * One attested substitute for the written phrase: the shared words keep the phonemes written here, and the
 * interior word takes the phonemes of a parallel occurrence. No inserted or restarted speech, only that word.
 */
export interface ParallelPath {
  /** Word index of the phrase's first word. */
  start: number;
  /** Word index of the interior word that differs. */
  word: number;
  /** Phonemes of the four written words. */
  written: string;
  /** The same phrase with `word` replaced by the parallel word's phonemes. */
  alt: string;
  /** Phonemes of the parallel word alone. */
  altWord: string;
}

const cache = new WeakMap<ReferenceIndex, ReadonlyMap<number, readonly ParallelPath[]>>();

/**
 * Every 4-word mushaf phrase whose interior word has another attested completion, keyed by that word.
 * Longer phrases with one interior difference contain one of these: the three shared words are a subset.
 * Paths do not cross a surah. Built once per index.
 */
export function parallelPaths(index: ReferenceIndex): ReadonlyMap<number, readonly ParallelPath[]> {
  let hit = cache.get(index);
  if (hit) return hit;
  const map = new Map<number, ParallelPath[]>();
  const ws = wordSkeletons(index);
  if (!ws) {
    cache.set(index, map);
    return map;
  }
  const { ids, uniqueCount } = ws;
  const words = index.words;
  const phonemes = index.phonemes;
  const n = words.length;
  // Pack (j in {1, 2}, s0, s1, s2) into a single safe integer when uniqueCount fits comfortably under 2^17.
  const stride = uniqueCount;
  const useIntKey = stride > 0 && 2 * stride * stride * stride < Number.MAX_SAFE_INTEGER;
  const stride2 = stride * stride;

  // Store the first start index as a scalar number and promote to an array only on collision.
  const groups = new Map<number | string, number | number[]>();
  const multiKeys: { j: number; starts: number[] }[] = [];
  for (let i = 0; i + PHRASE <= n; i++) {
    const w0 = words[i];
    const w3 = words[i + 3];
    if (w0.surah !== w3.surah) continue;
    if (w0.start === w0.end || words[i + 1].start === words[i + 1].end || words[i + 2].start === words[i + 2].end || w3.start === w3.end) continue;
    const id0 = ids[i], id1 = ids[i + 1], id2 = ids[i + 2], id3 = ids[i + 3];
    // j = 1: context is (id0, id2, id3)
    const k1 = useIntKey ? 2 * (id0 + stride * id2 + stride2 * id3) : `1\0${id0}\0|\0${id2}\0${id3}`;
    const v1 = groups.get(k1);
    if (v1 === undefined) groups.set(k1, i);
    else if (typeof v1 === "number") {
      const arr = [v1, i];
      groups.set(k1, arr);
      multiKeys.push({ j: 1, starts: arr });
    } else v1.push(i);
    // j = 2: context is (id0, id1, id3)
    const k2 = useIntKey ? 1 + 2 * (id0 + stride * id1 + stride2 * id3) : `2\0${id0}\0${id1}\0|\0${id3}`;
    const v2 = groups.get(k2);
    if (v2 === undefined) groups.set(k2, i);
    else if (typeof v2 === "number") {
      const arr = [v2, i];
      groups.set(k2, arr);
      multiKeys.push({ j: 2, starts: arr });
    } else v2.push(i);
  }

  const wordPhone = (wi: number) => phonemes.slice(words[wi].start, words[wi].end);
  const seen = new Set<string>();
  // Main's string-keyed groups met each key at its first start, j = 1 before j = 2: keep that order for the paths.
  multiKeys.sort((x, y) => x.starts[0] * 2 + x.j - (y.starts[0] * 2 + y.j));
  for (let g = 0; g < multiKeys.length; g++) {
    const { j, starts } = multiKeys[g];
    const by = new Map<number, Set<string>>();
    for (let si = 0; si < starts.length; si++) {
      const s = starts[si];
      const k = ids[s + j];
      const p = wordPhone(s + j);
      const set = by.get(k);
      if (set) set.add(p);
      else by.set(k, new Set([p]));
    }
    if (by.size < 2) continue;
    for (let si = 0; si < starts.length; si++) {
      const s = starts[si];
      const ownPhone = wordPhone(s + j);
      const mine = consonants(ownPhone);
      const written = wordPhone(s) + wordPhone(s + 1) + wordPhone(s + 2) + wordPhone(s + 3);
      const prefix = j === 1 ? wordPhone(s) : wordPhone(s) + wordPhone(s + 1);
      const suffix = j === 1 ? wordPhone(s + 2) + wordPhone(s + 3) : wordPhone(s + 3);
      const ownId = ids[s + j];
      for (const [k, forms] of by) {
        if (k === ownId) continue;
        for (const altWord of forms) {
          if (consonants(altWord) === mine || altWord === ownPhone) continue;
          const id = `${s}\0${j}\0${altWord}`;
          if (seen.has(id)) continue;
          seen.add(id);
          const alt = prefix + altWord + suffix;
          const path: ParallelPath = { start: s, word: s + j, written, alt, altWord };
          const list = map.get(path.word);
          if (list) list.push(path);
          else map.set(path.word, [path]);
        }
      }
    }
  }
  cache.set(index, map);
  return map;
}
