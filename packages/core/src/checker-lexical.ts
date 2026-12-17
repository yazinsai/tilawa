import { deletionCost, insertionCost, subCost, UNIT } from "./fuzzy.js";
import type { ReferenceIndex } from "./reference.js";

const CONSONANT_CHARS = "ءبتثجحخدذرزسشصضطظعغفقكلمنهوي";
const CONSONANTS = new Set(CONSONANT_CHARS);
const CONSONANT_MASK = new Uint8Array(64);
for (let i = 0; i < CONSONANT_CHARS.length; i++) CONSONANT_MASK[CONSONANT_CHARS.charCodeAt(i) - 0x0620] = 1;

function isConsonantCode(c: number): boolean {
  return c >= 0x0620 && c < 0x0660 && CONSONANT_MASK[c - 0x0620] === 1;
}

function isHeldCode(c: number): boolean {
  return c === 65 || c === 73 || c === 85 || c === 0x0627 || c === 0x06e6 || c === 0x06e5 || c === 0x06ba || c === 0x06fe;
}

function isGhunnaDoubledCode(c: number): boolean {
  return c === 0x0646 || c === 0x0645;
}

function isMarkCode(c: number): boolean {
  return c === 0x0687 || c === 0x06dc || c === 0x0619;
}

/** Zero-allocation string equivalent of `collapseHeld([...s]).join("")` when no held run collapses. */
function form(s: string): string {
  const n = s.length;
  if (n < 2) return s;
  let needs = false;
  for (let i = 0; i < n; ) {
    const c = s.charCodeAt(i);
    let j = i + 1;
    while (j < n && s.charCodeAt(j) === c) j++;
    const run = j - i;
    if (run >= 2 && (isHeldCode(c) || (run >= 3 && isGhunnaDoubledCode(c)))) {
      needs = true;
      break;
    }
    i = j;
  }
  if (!needs) return s;
  let out = "";
  for (let i = 0; i < n; ) {
    const c = s.charCodeAt(i);
    let j = i + 1;
    while (j < n && s.charCodeAt(j) === c) j++;
    const run = j - i;
    const keep = isHeldCode(c) ? 1 : isGhunnaDoubledCode(c) && run >= 3 ? 2 : run;
    if (keep === run) out += s.slice(i, j);
    else out += keep === 1 ? s[i] : s[i] + s[i];
    i = j;
  }
  return out;
}

// Sukun and pause marks. They are not consonants; a spelled word stays the same word without them.
function norm(s: string): string {
  let hasMark = false;
  for (let i = 0; i < s.length; i++) {
    if (isMarkCode(s.charCodeAt(i))) { hasMark = true; break; }
  }
  if (!hasMark) return form(s);
  let stripped = "";
  for (let i = 0; i < s.length; i++) {
    if (!isMarkCode(s.charCodeAt(i))) stripped += s[i];
  }
  return form(stripped);
}

function consonantsOf(s: string): string {
  let out = "";
  for (let i = 0; i < s.length; i++) {
    if (isConsonantCode(s.charCodeAt(i))) out += s[i];
  }
  return out;
}

/**
 * A grammatical ending (ـما, a case vowel on top of it) stays at the tail. Longer than this, the divergence is the
 * stem and the ordinary consonant rules own it.
 */
const END = 4;

/** Common stem, then two short tails. The stem has to outlast either tail, so a short shared prefix is not an ending. */
function residual(a: string, b: string): { stem: string; sa: string; sb: string } | null {
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  const sa = a.slice(i), sb = b.slice(i);
  if (!i || sa.length > END || sb.length > END || i <= sa.length || i <= sb.length) return null;
  return { stem: a.slice(0, i), sa, sb };
}

/** One side adds or drops consonants and the other side is only vowels, madd or a waqf mark. A substitution is neither. */
function endSegment(sa: string, sb: string): string | null {
  const ca = consonantsOf(sa), cb = consonantsOf(sb);
  if ((ca.length === 0) === (cb.length === 0)) return null;
  return ca || cb;
}

/** Cost of the tails only. The matched stem stays put, so a following vowel cannot be rewritten into the consonant. */
function endingCost(stem: string, sa: string, sb: string): number {
  const ref = stem + sa, base = stem.length, n = sa.length, m = sb.length;
  let row = new Float64Array(m + 1);
  for (let j = 1; j <= m; j++) row[j] = row[j - 1] + insertionCost(ref, base, sb[j - 1], ref.length);
  for (let i = 1; i <= n; i++) {
    const next = new Float64Array(m + 1);
    next[0] = row[0] + deletionCost(ref, base + i - 1);
    for (let j = 1; j <= m; j++) {
      next[j] = Math.min(
        row[j - 1] + subCost(sa[i - 1], sb[j - 1]),
        row[j] + deletionCost(ref, base + i - 1),
        next[j - 1] + insertionCost(ref, base + i, sb[j - 1], ref.length),
      );
    }
    row = next;
  }
  return row[m];
}

/**
 * Align individual consonants independently of vowels, using the existing costs. Hard edits sharing an original
 * contiguous run on either side count as one independent change. This keeps a doubled identity change together
 * without inventing edits when vowels split a run, or erasing separate changes on both sides of a vowel.
 */
export function hardConsonantEdits(expected: string, observed: string): number {
  const a = form(expected), b = form(observed);
  const consonants = (s: string) => {
    const out: { at: number; run: number }[] = [];
    let run = -1;
    for (let i = 0; i < s.length; i++) if (CONSONANTS.has(s[i])) {
      if (!i || s[i - 1] !== s[i]) run++;
      out.push({ at: i, run });
    }
    return out;
  };
  const r = consonants(a), o = consonants(b), width = o.length + 1;
  // Only the current reference/observed runs can receive future edits. Preserve five frontier states so a later
  // substitution can join their components before they close: none, R, O, R/O separate, R/O joined.
  const cell = (i: number, j: number, state: number) => (i * width + j) * 5 + state;
  const cost = new Float64Array((r.length + 1) * width * 5).fill(Infinity);
  const closed = new Float64Array(cost.length).fill(Infinity);
  cost[0] = closed[0] = 0;
  for (let i = 0; i <= r.length; i++) for (let j = 0; j <= o.length; j++) for (let state = 0; state < 5; state++) {
    const from = cell(i, j, state);
    if (!Number.isFinite(cost[from])) continue;
    const step = (di: number, dj: number, charge: number) => {
      let activeR = state === 1 || state >= 3, activeO = state === 2 || state >= 3;
      let joined = state === 4;
      if (charge >= UNIT) {
        if (di) activeR = true;
        if (dj) activeO = true;
        if (di && dj) joined = true;
      }
      const ni = i + di, nj = j + dj;
      const keepR = activeR && ni < r.length && r[ni].run === r[i]?.run;
      const keepO = activeO && nj < o.length && o[nj].run === o[j]?.run;
      const finished = joined ? Number(!keepR && !keepO) : Number(activeR && !keepR) + Number(activeO && !keepO);
      const next = keepR && keepO ? (joined ? 4 : 3) : keepR ? 1 : keepO ? 2 : 0;
      const to = cell(ni, nj, next), c = cost[from] + charge, h = closed[from] + finished;
      if (c < cost[to] || (c === cost[to] && h < closed[to])) { cost[to] = c; closed[to] = h; }
    };
    if (i < r.length && j < o.length) step(1, 1, subCost(a[r[i].at], b[o[j].at]));
    if (i < r.length) step(1, 0, deletionCost(a, r[i].at));
    if (j < o.length) step(0, 1, insertionCost(a, r[i]?.at ?? a.length, b[o[j].at]));
  }
  return closed[cell(r.length, o.length, 0)];
}

export interface CaseEndingSwap {
  observed: string;
  forms: readonly string[];
}

export interface CaseEndingSwaps {
  written: readonly string[];
  swaps: readonly CaseEndingSwap[];
}

type EndingKind = "U" | "I" | "A" | "ay";
const N_ENDINGS: readonly EndingKind[] = ["U", "I", "A", "ay"];
const VERB_PREFIXES = ["ي", "ت", "ن", "ء"] as const;
const VERB_PROCLITICS_ATOMIC = ["", "وa", "فa", "لa", "لi", "سa", "وaلa", "فaلa", "وaسa", "فaسa"] as const;
const PROCLITICS_ATOMIC = [
  "ل", "ءaل", "وa", "فa", "بi", "لi", "كa",
  "وaل", "فaل", "بiل", "لiل", "كaل", "وaءaل", "فaءaل",
  "وaبi", "فaبi", "وaلi", "فaلi", "وaبiل", "فaبiل", "وaلiل", "فaلiل",
] as const;
const PROCLITICS_LEGACY = [
  "ل", "ءَل", "وَ", "فَ", "بِ", "لِ", "كَ",
  "وَل", "فَل", "بِل", "لِل", "كَل", "وَءَل", "فَءَل",
  "وَبِ", "فَبِ", "وَلِ", "فَلِ", "وَبِل", "فَبِل", "وَلِل", "فَلِل",
] as const;

const RE_N_ATOMIC = /^(.*?)(U|I|A|aي)\u0646([aiu])?$/;
const RE_N_LEGACY = /^(.*?)(\u064f\u06e5+|\u0650\u06e6+|\u064e\u0627+|\u064e\u064a)\u0646([\u064e\u0650\u064f])?$/;

function endingKind(raw: string, atomic: boolean): EndingKind {
  if (atomic) return raw === "aي" ? "ay" : (raw as EndingKind);
  if (raw === "\u064e\u064a") return "ay";
  return raw[0] === "\u064f" ? "U" : raw[0] === "\u0650" ? "I" : "A";
}

function expectedTrailVowel(kind: EndingKind, atomic: boolean): string {
  return atomic ? (kind === "U" || kind === "I" ? "a" : "i") : (kind === "U" || kind === "I" ? "\u064e" : "\u0650");
}

function matchEnding(s: string, atomic: boolean): { stem: string; kind: EndingKind; trail: boolean; maddLen: number } | null {
  const m = (atomic ? RE_N_ATOMIC : RE_N_LEGACY).exec(s);
  if (!m) return null;
  const kind = endingKind(m[2], atomic);
  // Plural -ūna/-īna takes fatha (or waqf); dual -āni/-ayni takes kasra (or waqf). Rejects non-inflectional -āna/-ayna (كَانَ, بَيْنَ).
  if (m[3] && m[3] !== expectedTrailVowel(kind, atomic)) return null;
  const maddLen = atomic ? 1 : kind === "ay" ? 2 : m[2].length - 1;
  return { stem: m[1], kind, trail: Boolean(m[3]), maddLen };
}

function renderEnding(kind: EndingKind, trail: boolean, maddLen: number, atomic: boolean): string {
  const core = atomic
    ? (kind === "ay" ? "aي" : kind)
    : kind === "ay" ? "\u064e\u064a"
      : kind === "U" ? "\u064f" + "\u06e5".repeat(Math.max(1, maddLen))
        : kind === "I" ? "\u0650" + "\u06e6".repeat(Math.max(1, maddLen))
          : "\u064e" + "\u0627".repeat(Math.max(1, maddLen));
  if (!trail) return `${core}\u0646`;
  return `${core}\u0646${expectedTrailVowel(kind, atomic)}`;
}

function stripTrailVowel(s: string, atomic: boolean): string {
  if (!s.length) return s;
  const last = s[s.length - 1];
  const isTrail = atomic ? (last === "a" || last === "i" || last === "u") : (last === "\u064e" || last === "\u0650" || last === "\u064f");
  return isTrail ? s.slice(0, -1) : s;
}

/** Shared by checker instances; only supported reference pronunciations enter the whole-word vocabulary. */
const cache = new WeakMap<ReferenceIndex, ReturnType<typeof build>>();
function build(index: ReferenceIndex) {
  const words = index.words;
  const phonemes = index.phonemes;
  const wordForms = index.wordForms;
  const isolatedWordForms = index.isolatedWordForms;
  const atomic = index.tokens.has("U") || index.tokens.has("I") || index.tokens.has("A");
  const proclitics = atomic ? PROCLITICS_ATOMIC : PROCLITICS_LEGACY;

  const word = (wi: number) => phonemes.slice(words[wi].start, words[wi].end);
  const formsOf = (wi: number): string[] => {
    const w = words[wi];
    const out: string[] = [];
    const add = (raw: string | undefined) => {
      if (!raw) return;
      const f = form(raw);
      if (f && out.indexOf(f) < 0) out.push(f);
    };
    add(phonemes.slice(w.start, w.end));
    const wf = wordForms?.[wi];
    if (wf) for (let i = 0; i < wf.length; i++) add(wf[i]);
    return out;
  };
  const wordNormsOf = (wi: number, includeIso = false): string[] => {
    const own = formsOf(wi);
    const out: string[] = [];
    for (let i = 0; i < own.length; i++) {
      const n = norm(own[i]);
      if (n && out.indexOf(n) < 0) out.push(n);
    }
    if (includeIso) {
      const iso = norm(isolatedWordForms?.[wi] ?? "");
      if (iso && out.indexOf(iso) < 0) out.push(iso);
    }
    return out;
  };

  // Lazy whole-Quran vocabulary tables: built only when a mismatch triggers the rule that needs them.
  let attestedCache: Set<string> | null = null;
  let attestedBareCache: Set<string> | null = null;
  let attestedWordsBareCache: Set<string> | null = null;
  let stemCache: { byStem: Map<string, string[]>; rawByForm: Map<string, string[]> } | null = null;
  let skelCache: Map<string, string[]> | null = null;
  let altCache: { isolated: Set<string>; connected: Map<string, Set<string>> } | null = null;
  const caseSwapCache = new Map<number, CaseEndingSwaps | null>();
  const prefixSwapCache = new Map<number, CaseEndingSwaps | null>();

  const getAttested = (): Set<string> => {
    if (attestedCache) return attestedCache;
    const seenRaw = new Set<string>();
    const attested = new Set<string>();
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      if (w.end > w.start) {
        const s = phonemes.slice(w.start, w.end);
        if (!seenRaw.has(s)) { seenRaw.add(s); const f = form(s); if (f) attested.add(f); }
      }
      const wf = wordForms?.[i];
      if (wf) {
        for (let j = 0; j < wf.length; j++) {
          const raw = wf[j];
          if (raw && !seenRaw.has(raw)) { seenRaw.add(raw); const f = form(raw); if (f) attested.add(f); }
        }
      }
    }
    attestedCache = attested;
    return attested;
  };

  const getStemTables = () => {
    if (stemCache) return stemCache;
    const attested = getAttested();
    const rawByForm = new Map<string, string[]>();
    const seenRaw = new Set<string>();
    if (wordForms) {
      for (let i = 0; i < wordForms.length; i++) {
        const list = wordForms[i];
        for (let j = 0; j < list.length; j++) {
          const raw = list[j];
          if (!raw || seenRaw.has(raw)) continue;
          seenRaw.add(raw);
          const key = form(raw);
          const have = rawByForm.get(key);
          if (have) have.push(raw);
          else rawByForm.set(key, [raw]);
        }
      }
    }
    // Forms that share a stem and differ by a short tail. Queried from the written word's own tail, never from a verse.
    const byStem = new Map<string, string[]>();
    for (const f of attested) {
      for (let n = 0; n <= END && n < f.length; n++) {
        const stem = f.slice(0, f.length - n);
        if (stem.length <= n) continue;
        const list = byStem.get(stem);
        if (list) list.push(f);
        else byStem.set(stem, [f]);
      }
    }
    stemCache = { byStem, rawByForm };
    return stemCache;
  };

  const getBySkel = () => {
    if (skelCache) return skelCache;
    const bySkel = new Map<string, string[]>();
    const seenNorm = new Set<string>();
    for (const f of getAttested()) {
      const n = norm(f);
      if (!n || seenNorm.has(n)) continue;
      seenNorm.add(n);
      const sk = consonantsOf(n);
      if (sk.length < 2) continue;
      const have = bySkel.get(sk);
      if (have) have.push(n);
      else bySkel.set(sk, [n]);
    }
    skelCache = bySkel;
    return bySkel;
  };

  const boundary = (text: string, before: boolean) => (text.length ? (before ? text[text.length - 1] : text[0]) : undefined);
  const contextKey = (before?: string, after?: string) => `${before ?? "^"}|${after ?? "$"}`;

  const getAltTables = () => {
    if (altCache) return altCache;
    const isolated = new Set<string>();
    if (isolatedWordForms) {
      const seenIso = new Set<string>();
      for (let i = 0; i < isolatedWordForms.length; i++) {
        const raw = isolatedWordForms[i];
        if (!raw || seenIso.has(raw)) continue;
        seenIso.add(raw);
        const f = form(raw);
        if (f) isolated.add(f);
      }
    }
    const connected = new Map<string, Set<string>>();
    const formMemo = new Map<string, string>();
    const nWords = words.length;
    for (let wi = 0; wi < nWords; wi++) {
      const w = words[wi];
      if (w.start === w.end) continue;
      let prevIdx = wi - 1;
      while (prevIdx >= 0 && words[prevIdx].surah === w.surah && words[prevIdx].ayah === w.ayah && words[prevIdx].start === words[prevIdx].end) prevIdx--;
      const before = prevIdx >= 0 && words[prevIdx].surah === w.surah && words[prevIdx].ayah === w.ayah ? phonemes[words[prevIdx].end - 1] : undefined;
      let nextIdx = wi + 1;
      while (nextIdx < nWords && words[nextIdx].surah === w.surah && words[nextIdx].ayah === w.ayah && words[nextIdx].start === words[nextIdx].end) nextIdx++;
      const after = nextIdx < nWords && words[nextIdx].surah === w.surah && words[nextIdx].ayah === w.ayah ? phonemes[words[nextIdx].start] : undefined;
      const key = `${before ?? "^"}|${after ?? "$"}`;
      const raw = phonemes.slice(w.start, w.end);
      let text = formMemo.get(raw);
      if (text === undefined) {
        text = form(raw);
        formMemo.set(raw, text);
      }
      let contexts = connected.get(text);
      if (!contexts) {
        contexts = new Set<string>();
        connected.set(text, contexts);
      }
      contexts.add(key);
    }
    altCache = { isolated, connected };
    return altCache;
  };

  const matches = (wi: number, heard: string) => formsOf(wi).includes(form(heard));
  /**
   * The heard word is another mushaf form that the written word reaches by adding or dropping an ending, and that
   * ending carries a consonant. Waqf and a held vowel change only vowels, tanween or a pause mark, which is one of
   * this word's own forms or has no consonant to anchor.
   */
  /** Plain-nasal realizations of tajweed ikhfaa (`ں` -> `ن`) and iqlab/ikhfaa-shafawi (`۾` -> `ن`/`م`) are the same word. */
  const tajweedVariants = (own: string[]): string[] => {
    const out = new Set(own);
    for (const f of own) {
      if (f.includes("ں") || f.includes("۾")) {
        out.add(f.replace(/[ں۾]/g, "ن"));
        if (f.includes("۾")) out.add(f.replace(/ں/g, "ن").replace(/۾/g, "م"));
      }
    }
    return [...out];
  };
  const ending = (wi: number, heardRaw: string): { observedConsonant: boolean } | null => {
    const heard = form(heardRaw);
    const own = formsOf(wi);
    if (!heard || !own.length) return null;
    const ownAll = tajweedVariants(own);
    if (ownAll.includes(heard)) return null;
    // A vowel-only or pause-mark tail of any own pronunciation (or its plain-nasal realization) is this word, not a different one.
    if (ownAll.some(f => {
      const r = residual(f, heard);
      return !!r && !endSegment(r.sa, r.sb);
    })) return null;
    let written: { f: string; cost: number } | null = null;
    for (const f of own) {
      const r = residual(f, heard);
      if (!r || !endSegment(r.sa, r.sb)) continue;
      const cost = endingCost(r.stem, r.sa, r.sb);
      if (!written || cost < written.cost) written = { f, cost };
    }
    if (!written || written.cost < UNIT) return null;
    const { byStem } = getStemTables();
    let best = Infinity;
    const stems = new Set<string>();
    for (let n = 0; n <= END && n < written.f.length; n++) {
      const stem = written.f.slice(0, written.f.length - n);
      if (stem.length > n) stems.add(stem);
    }
    for (const stem of stems) for (const alt of byStem.get(stem) ?? []) {
      if (own.includes(alt)) continue;
      const fromWritten = residual(written.f, alt);
      if (!fromWritten || !endSegment(fromWritten.sa, fromWritten.sb)) continue;
      const fromHeard = residual(alt, heard);
      if (!fromHeard) continue;
      best = Math.min(best, endingCost(fromHeard.stem, fromHeard.sa, fromHeard.sb));
    }
    // The other form has to beat the written word by a consonant, not by a cheaper way to spell the same tail.
    if (written.cost - best < UNIT) return null;
    const difference = residual(written.f, heard);
    return difference ? { observedConsonant: consonantsOf(difference.sb).length > 0 } : null;
  };
  /**
   * Attested pronunciations reached by dropping a consonant-bearing ending from this word. A pause or a held vowel
   * drops no consonant, so waqf and اذهبا→اذهب are not here. The raw strings keep madd and ghunna runs; the checker
   * aligns them with the next word so one heard consonant cannot pay for both.
   */
  const droppedSuffixes = (wi: number): string[] => {
    const written = form(word(wi));
    const own = formsOf(wi);
    if (!written || !own.length) return [];
    const { byStem, rawByForm } = getStemTables();
    const stems = new Set<string>();
    for (let n = 0; n <= END && n < written.length; n++) {
      const stem = written.slice(0, written.length - n);
      if (stem.length > n) stems.add(stem);
    }
    const out: string[] = [];
    const seen = new Set<string>();
    for (const stem of stems) for (const alt of byStem.get(stem) ?? []) {
      if (own.includes(alt) || alt.length >= written.length) continue;
      const r = residual(written, alt);
      if (!r || !consonantsOf(r.sa).length || consonantsOf(r.sb).length) continue;
      for (const raw of rawByForm.get(alt) ?? []) {
        if (seen.has(raw)) continue;
        seen.add(raw);
        out.push(raw);
      }
    }
    return out;
  };
  // Same consonants, and vowels only where the sounds differ. A shorter string is not that word.
  const same = (a: string, b: string) => {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (a[i] === b[i]) continue;
      if (CONSONANTS.has(a[i]) || CONSONANTS.has(b[i]) || subCost(a[i], b[i]) >= UNIT) return false;
    }
    return true;
  };
  const nearIds = (wi: number) => {
    const before: number[] = [], after: number[] = [];
    for (let i = wi - 1; i >= 0 && before.length < 3; i--) if (words[i].start !== words[i].end) before.push(i);
    for (let i = wi + 1; i < words.length && after.length < 3; i++) if (words[i].start !== words[i].end) after.push(i);
    const ids = [...before.reverse(), wi, ...after];
    return words[wi].start === words[wi].end ? ids.filter(i => i !== wi) : ids;
  };
  /**
   * The span is a word, a prefix, or a contiguous run of words within ±3 of `wi`. Restarts and false starts
   * spell that neighbourhood; an added word does not.
   */
  const explainsSeam = (wi: number, heard: string, fragments = false) => {
    const n = norm(heard);
    if (!n) return true;
    const ids = nearIds(wi);
    const lists = ids.map(i => wordNormsOf(i, fragments));
    const matchesSeam = (f: string) => {
      if (fragments) {
        for (let a = 0; a + n.length <= f.length; a++) if (same(n, f.slice(a, a + n.length))) return true;
        return false;
      }
      return same(n, f) || (n.length < f.length && same(n, f.slice(0, n.length)));
    };
    for (const list of lists) for (const f of list) if (matchesSeam(f)) return true;
    for (let a = 0; a < ids.length; a++) {
      let combos = [""];
      for (let b = a; b < ids.length && b < a + 4; b++) {
        const next: string[] = [];
        for (const c of combos) for (const f of lists[b]) next.push(c + f);
        const uniq = [...new Set(next)];
        if (b > a) for (const acc of uniq) {
          if (matchesSeam(acc)) return true;
        }
        combos = uniq.slice(0, 8);
      }
    }
    return false;
  };
  /**
   * A whole mushaf word of at least two consonants, equal under soft costs only: no hard consonant edit and no
   * dropped or added phone. Null when the span is a neighbour, a neighbour prefix, or a run within ±3.
   */
  const surplusWord = (wi: number, heard: string): string | null => {
    const n = norm(heard);
    const sk = consonantsOf(n);
    if (sk.length < 2) return null;
    for (const f of getBySkel().get(sk) ?? []) if (same(n, f)) return explainsSeam(wi, heard) ? null : f;
    return null;
  };
  const hasMismatchedTrail = (raw: string): boolean => {
    const m = (atomic ? RE_N_ATOMIC : RE_N_LEGACY).exec(raw);
    return Boolean(m?.[3]) && matchEnding(raw, atomic) === null;
  };

  const getAttestedBare = (): Set<string> => {
    if (attestedBareCache) return attestedBareCache;
    const out = new Set<string>();
    // Only record -ن forms whose own trailing vowel (if present) agrees with plural -ūna/-īna or dual -āni/-ayni.
    // A word like كَانَ / مَكَانَ (primary -āna) must not attest a dual -āni form via its waqf spelling.
    for (let i = 0; i < words.length; i++) {
      const own = ownRawOf(i);
      if (!own.length) continue;
      if (!own.some((raw) => matchEnding(form(raw), atomic) !== null)) continue;
      if (own.some((raw) => hasMismatchedTrail(form(raw)))) continue;
      for (const raw of own) {
        const m = matchEnding(form(raw), atomic);
        if (m) out.add(m.stem + renderEnding(m.kind, false, 1, atomic));
      }
    }
    attestedBareCache = out;
    return out;
  };

  const ownRawOf = (wi: number): string[] => {
    const w = words[wi];
    const out: string[] = [];
    const add = (raw: string | undefined) => {
      if (raw && out.indexOf(raw) < 0) out.push(raw);
    };
    add(phonemes.slice(w.start, w.end));
    for (const raw of index.waqfForms?.[wi] ?? []) add(raw);
    add(index.waslForms?.[wi]);
    for (const raw of wordForms?.[wi] ?? []) add(raw);
    return out;
  };

  const isCaseAttested = (stem: string, kind: EndingKind): boolean => {
    const bare = getAttestedBare();
    const fStem = form(stem);
    const tail = renderEnding(kind, false, 1, atomic);
    if (consonantsOf(fStem).length >= 2 && bare.has(fStem + tail)) return true;
    for (const prefix of proclitics) {
      if (!fStem.startsWith(prefix)) continue;
      const rest = fStem.slice(prefix.length);
      if (consonantsOf(rest).length >= 2 && bare.has(rest + tail)) return true;
    }
    return false;
  };

  /**
   * Attested -ن case-ending swaps for `wi` (-ūna/-īna/-āni/-ayni), where the long vowel is medial before final ن.
   * Excludes any variant already in the word's own legal forms (connected, waqf, wasl, isolated).
   */
  const caseEndingSwaps = (wi: number): CaseEndingSwaps | null => {
    if (caseSwapCache.has(wi)) return caseSwapCache.get(wi)!;
    const ownRaw = ownRawOf(wi);
    if (!ownRaw.length) { caseSwapCache.set(wi, null); return null; }
    const primary = matchEnding(ownRaw[0], atomic);
    if (!primary || consonantsOf(primary.stem).length < 2) { caseSwapCache.set(wi, null); return null; }
    // If another legal form of this word has a mismatched trailing vowel (e.g. waqf مَكَان with connected مَكَانَ), skip it.
    if (ownRaw.some(hasMismatchedTrail)) { caseSwapCache.set(wi, null); return null; }
    const ownBare = new Set(ownRaw.map((raw) => stripTrailVowel(norm(raw), atomic)));
    const swaps: CaseEndingSwap[] = [];
    for (const alt of N_ENDINGS) {
      if (alt === primary.kind) continue;
      const altBare = form(primary.stem) + renderEnding(alt, false, 1, atomic);
      if (ownBare.has(altBare) || !isCaseAttested(primary.stem, alt)) continue;
      const forms: string[] = [];
      for (const raw of ownRaw) {
        const m = matchEnding(raw, atomic);
        if (!m || m.kind !== primary.kind) continue;
        const swapped = m.stem + renderEnding(alt, m.trail, m.maddLen, atomic);
        if (forms.indexOf(swapped) < 0) forms.push(swapped);
      }
      if (forms.length) swaps.push({ observed: forms[0], forms });
    }
    const result = swaps.length ? { written: ownRaw, swaps } : null;
    caseSwapCache.set(wi, result);
    return result;
  };

  /**
   * Short case-vowel swaps for a mid-ayah word: its connected (wasl) form ends in a short vowel, or that vowel before a
   * tanwin's ن, and the reciter said either other short vowel there (ٱلْكِتَـٰبُ as ٱلْكِتَـٰبَ). The written side keeps every
   * legal form, so a pause that drops the vowel is the word. An ayah-final word is written in its pausal form, where
   * dropping the vowel is the rule, so it has none.
   */
  const caseVowelSwaps = (wi: number): CaseEndingSwaps | null => {
    const w = words[wi], next = words[wi + 1];
    if (!atomic || !next || next.surah !== w.surah || next.ayah !== w.ayah) return null;
    const raw = word(wi);
    const tanwin = /[\u064b-\u064d\u08f0-\u08f2]/.test(index.wordText?.[wi] ?? "");
    const pos = "aiu".includes(raw.at(-1) ?? "") ? raw.length - 1
      : tanwin && raw.length > 2 && "نں".includes(raw.at(-1)!) && "aiu".includes(raw.at(-2)!) ? raw.length - 2 : -1;
    if (pos < 0 || consonantsOf(form(raw)).length < 2) return null;
    const written = ownRawOf(wi);
    const swaps = [..."aiu"].filter((v) => v !== raw[pos]).map((v) => raw.slice(0, pos) + v + raw.slice(pos + 1))
      .filter((f) => !written.includes(f)).map((f) => ({ observed: f, forms: [f] }));
    return swaps.length ? { written, swaps } : null;
  };

  const isExactForm = (wi: number, heard: string): boolean => ownRawOf(wi).includes(heard);

  const getAttestedWordsBare = (): Set<string> => {
    if (attestedWordsBareCache) return attestedWordsBareCache;
    const out = new Set<string>();
    for (const f of getAttested()) {
      const bare = stripTrailVowel(norm(f), atomic);
      if (bare) out.add(bare);
    }
    attestedWordsBareCache = out;
    return out;
  };

  /**
   * Attested imperfect-verb prefix swaps (ي/ت/ن/ء, optionally after a proclitic like و/ف/ل/س), such as تَسْتَوِي ↔ يَسْتَوِي.
   * Atomic (`ref-v3`) only; excludes any form already among the word's own legal readings.
   */
  const prefixSwaps = (wi: number): CaseEndingSwaps | null => {
    if (!atomic) return null;
    if (prefixSwapCache.has(wi)) return prefixSwapCache.get(wi)!;
    const ownRaw = ownRawOf(wi);
    if (!ownRaw.length) { prefixSwapCache.set(wi, null); return null; }
    const primary = form(ownRaw[0]);
    let proclitic = "";
    let prefix = "";
    let tail = "";
    for (const p of VERB_PROCLITICS_ATOMIC) {
      if (!primary.startsWith(p)) continue;
      const rest = primary.slice(p.length);
      if (rest.length < 4 || !VERB_PREFIXES.includes(rest[0] as (typeof VERB_PREFIXES)[number])) continue;
      const t = rest.slice(1);
      if (!"aiu".includes(t[0]!) || consonantsOf(t).length < 2) continue;
      proclitic = p;
      prefix = rest[0]!;
      tail = t;
      break;
    }
    if (!prefix) { prefixSwapCache.set(wi, null); return null; }
    const ownBare = new Set(ownRaw.map((raw) => stripTrailVowel(norm(raw), true)));
    const attestedBare = getAttestedWordsBare();
    const tailBare = stripTrailVowel(norm(tail), true);
    const swaps: CaseEndingSwap[] = [];
    for (const alt of VERB_PREFIXES) {
      if (alt === prefix) continue;
      const altBareWithProc = proclitic + alt + tailBare;
      const altBareStem = alt + tailBare;
      if (ownBare.has(altBareWithProc)) continue;
      if (!attestedBare.has(altBareWithProc) && !attestedBare.has(altBareStem)) continue;
      const forms: string[] = [];
      for (const raw of ownRaw) {
        if (!raw.startsWith(proclitic + prefix)) continue;
        const swapped = proclitic + alt + raw.slice(proclitic.length + 1);
        if (forms.indexOf(swapped) < 0) forms.push(swapped);
      }
      if (forms.length) swaps.push({ observed: forms[0], forms });
    }
    const result = swaps.length ? { written: ownRaw, swaps } : null;
    prefixSwapCache.set(wi, result);
    return result;
  };
  return {
    matches,
    ending,
    caseEndingSwaps,
    caseVowelSwaps,
    isExactForm,
    prefixSwaps,
    droppedSuffixes,
    surplusWord,
    /** A substring of the nearby text can leave enough of its word to beat total omission.
     * Excision must not call that fragment surplus, even when it is itself an attested word. */
    fragmentOfSeam: (wi: number, heard: string) => explainsSeam(wi, heard, true),
    alternative(wi: number, heard: string, context?: { before?: string; after?: string }): boolean {
      const normalized = form(heard);
      const { isolated, connected } = getAltTables();
      const key = context && contextKey(context.before === undefined ? undefined : boundary(context.before, true),
        context.after === undefined ? undefined : boundary(context.after, false));
      const known = isolated.has(normalized) || (key !== undefined && connected.get(normalized)?.has(key));
      if (!known || matches(wi, heard)) return false;
      const own = formsOf(wi);
      return own.length > 0 && own.every(expected => hardConsonantEdits(expected, normalized) >= 2);
    },
  };
}

export function lexicalWords(index: ReferenceIndex) {
  let words = cache.get(index);
  if (!words) { words = build(index); cache.set(index, words); }
  return words;
}
