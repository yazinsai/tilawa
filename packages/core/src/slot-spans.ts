import { deletionCost, insertionCost, subCost, UNIT } from "./fuzzy.js";
import { wordSkeletons } from "./parallel-phrases.js";
import { ayahLayout } from "./reference.js";
import type { ReferenceIndex } from "./reference.js";
import type { WordSupport } from "./events.js";

/**
 * A run of ayahs, four words or longer, copied elsewhere in the mushaf with at most one different word in each
 * ayah and at least one such slot. Exact copies are not spans: nothing differs, so nothing is held. Built from
 * letter skeletons only.
 */
export interface SlotSpan {
  /** Word index of each member's first word. */
  starts: readonly number[];
  /** Words in the run. The same for every member. */
  length: number;
  /** Word offsets that differ between members. */
  slots: readonly number[];
}

const cache = new WeakMap<ReferenceIndex, readonly SlotSpan[]>();

interface Ayah {
  surah: number;
  ayah: number;
  lo: number;
  n: number;
}

/** Ayahs of equal length whose skeletons differ in at most one word. The differing offsets, or null. */
function compat(ayahs: Ayah[], ids: Int32Array, i: number, j: number): number[] | null {
  const a = ayahs[i];
  const b = ayahs[j];
  if (!a || !b || a.n !== b.n || a.n === 0) return null;
  const al = a.lo;
  const bl = b.lo;
  let diff = -1;
  for (let k = 0; k < a.n; k++) {
    if (ids[al + k] !== ids[bl + k]) {
      if (diff >= 0) return null;
      diff = k;
    }
  }
  return diff >= 0 ? [diff] : [];
}

function consecutive(ayahs: Ayah[], prev: number, next: number): boolean {
  const a = ayahs[prev];
  const b = ayahs[next];
  return !!a && !!b && a.surah === b.surah && b.ayah === a.ayah + 1;
}

export function spanId(span: SlotSpan): string {
  return `${span.starts.join(",")}:${span.length}`;
}

/** The longest span that contains `word`, if several copies of a refrain cover it. */
export function longestSpanAt(spans: readonly SlotSpan[], word: number): SlotSpan | null {
  let best: SlotSpan | null = null;
  for (const span of spans) {
    if (!span.starts.some((st) => word >= st && word < st + span.length)) continue;
    if (!best || span.length > best.length) best = span;
  }
  return best;
}

export function slotSpans(index: ReferenceIndex): readonly SlotSpan[] {
  const hit = cache.get(index);
  if (hit) return hit;
  const ws = wordSkeletons(index);
  if (!ws) {
    cache.set(index, []);
    return [];
  }
  const { ids } = ws;
  const { ayahFirst, ayahLast } = ayahLayout(index);
  const words = index.words;
  const ayahs: Ayah[] = new Array(ayahFirst.length);
  const lenCounts = new Map<number, number>();
  for (let i = 0; i < ayahFirst.length; i++) {
    const lo = ayahFirst[i];
    const n = ayahLast[i] - lo + 1;
    const w = words[lo];
    ayahs[i] = { surah: w.surah, ayah: w.ayah, lo, n };
    lenCounts.set(n, (lenCounts.get(n) ?? 0) + 1);
  }

  // Two length-n ayahs differing in <= 1 word must match on either their first half [0, mid) or second half [mid, n).
  const groups = new Map<string, number[]>();
  const addGroup = (key: string, idx: number) => {
    const list = groups.get(key);
    if (list) list.push(idx);
    else groups.set(key, [idx]);
  };
  for (let i = 0; i < ayahs.length; i++) {
    const a = ayahs[i];
    if ((lenCounts.get(a.n) ?? 0) < 2) continue;
    if (a.n === 1) {
      addGroup("1", i);
      continue;
    }
    const mid = a.n >> 1;
    let left = `${a.n}L`;
    for (let k = 0; k < mid; k++) left += `,${ids[a.lo + k]}`;
    addGroup(left, i);
    let right = `${a.n}R`;
    for (let k = mid; k < a.n; k++) right += `,${ids[a.lo + k]}`;
    addGroup(right, i);
  }

  // The list keeps the order in which grouping by every word but the differing one met each span: groups in order
  // of (first member, differing offset), then pairs in index order. Every member of that group shares this
  // half-group, so its first member is the first one here compatible with the pair at most at that offset.
  const runs = new Map<string, { span: SlotSpan; rank: number }>();
  const N = ayahs.length;
  let maxN = 1;
  for (let i = 0; i < N; i++) if (ayahs[i].n > maxN) maxN = ayahs[i].n;
  const firstMember = new Map<number, number>();
  for (const idxs of groups.values()) {
    if (idxs.length < 2) continue;
    for (let a = 0; a < idxs.length; a++) {
      for (let b = a + 1; b < idxs.length; b++) {
        const diff = compat(ayahs, ids, idxs[a], idxs[b]);
        if (!diff || diff.length !== 1) continue;
        let i = idxs[a];
        let j = idxs[b];
        while (i > 0 && j > 0 && consecutive(ayahs, i - 1, i) && consecutive(ayahs, j - 1, j) && compat(ayahs, ids, i - 1, j - 1)) {
          i--;
          j--;
        }
        const slots: number[] = [];
        let wordsN = 0;
        let ii = i;
        let jj = j;
        let ayahsN = 0;
        while (ii < ayahs.length && jj < ayahs.length) {
          if (ayahsN && (!consecutive(ayahs, ii - 1, ii) || !consecutive(ayahs, jj - 1, jj))) break;
          const d = compat(ayahs, ids, ii, jj);
          if (!d) break;
          for (let k = 0; k < d.length; k++) slots.push(wordsN + d[k]);
          wordsN += ayahs[ii].n;
          ayahsN++;
          ii++;
          jj++;
        }
        if (wordsN < 4 || !slots.length) continue;
        const starts = ayahs[i].lo < ayahs[j].lo ? [ayahs[i].lo, ayahs[j].lo] : [ayahs[j].lo, ayahs[i].lo];
        const span: SlotSpan = { starts, length: wordsN, slots };
        const p = idxs[a];
        const d0 = diff[0];
        let first = firstMember.get(p * maxN + d0);
        if (first === undefined) {
          first = p;
          for (let c = 0; c < a; c++) {
            const dc = compat(ayahs, ids, idxs[c], p);
            if (dc && (dc.length === 0 || dc[0] === d0)) {
              first = idxs[c];
              break;
            }
          }
          firstMember.set(p * maxN + d0, first);
        }
        const rank = ((first * maxN + d0) * N + p) * N + idxs[b];
        const id = spanId(span);
        const had = runs.get(id);
        runs.set(id, { span, rank: had && had.rank < rank ? had.rank : rank });
      }
    }
  }
  const out = [...runs.values()].sort((x, y) => x.rank - y.rank).map((r) => r.span);
  cache.set(index, out);
  return out;
}

/**
 * Min plain-edit cost of aligning the whole of `word` to any substring of `heard`, using the tracker's word costs.
 * `phones` is how much of `heard` that alignment consumed. `end` is the exclusive index in `heard` where it finished.
 */
export function wordSubstringCost(word: string, heard: string, tail = false): { edits: number; phones: number; end: number } | null {
  if (!word || !heard) return null;
  const n = word.length;
  const m = heard.length;
  let best = Infinity;
  let phones = 0;
  let end = 0;
  for (let s = 0; s < m; s++) {
    const len = m - s;
    let prev = new Float64Array(len + 1).fill(Infinity);
    prev[0] = 0;
    for (let i = 1; i <= n; i++) {
      const cur = new Float64Array(len + 1).fill(Infinity);
      cur[0] = prev[0] + deletionCost(word, i - 1);
      for (let j = 1; j <= len; j++) {
        const h = heard[s + j - 1];
        const sub = prev[j - 1] + subCost(word[i - 1], h);
        const del = prev[j] + deletionCost(word, i - 1);
        const ins = cur[j - 1] + insertionCost(word, i, h, n);
        cur[j] = Math.min(sub, del, ins);
      }
      prev = cur;
    }
    for (let j = 1; j <= len; j++) {
      if ((!tail || s + j >= m - 2) && prev[j] < best) {
        best = prev[j];
        phones = j;
        end = s + j;
      }
    }
  }
  if (!Number.isFinite(best)) return null;
  return { edits: best / UNIT, phones, end };
}

export interface ContinuationPick {
  id: number;
  edits: number;
  phones: number;
  support?: WordSupport;
}

/** Count a minimum-cost path through the continuation's already selected speech slice. */
function continuationSupport(word: string, heard: string): WordSupport {
  const width = heard.length + 1;
  const cost = new Float64Array((word.length + 1) * width).fill(Infinity);
  cost[0] = 0;
  for (let i = 1; i <= word.length; i++) {
    const row = i * width;
    cost[row] = cost[row - width] + deletionCost(word, i - 1);
    for (let j = 1; j < width; j++) {
      const h = heard[j - 1];
      cost[row + j] = Math.min(
        cost[row - width + j - 1] + subCost(word[i - 1], h),
        cost[row - width + j] + deletionCost(word, i - 1),
        cost[row + j - 1] + insertionCost(word, i, h, word.length),
      );
    }
  }
  let matched = 0;
  let covered = 0;
  let i = word.length;
  let j = heard.length;
  while (i > 0 && j > 0) {
    const at = i * width + j;
    if (cost[at] === cost[at - width - 1] + subCost(word[i - 1], heard[j - 1])) {
      if (word[i - 1] === heard[j - 1]) matched++;
      covered++;
      i--;
      j--;
    } else if (cost[at] === cost[at - width] + deletionCost(word, i - 1)) {
      i--;
    } else {
      j--;
    }
  }
  return { matched, covered, length: word.length };
}

/**
 * Which member's next word the heard phones are. The current member wins when it fits and nobody beats it by
 * `margin`. Another member wins only when the current word does not fit and that one member does, ahead by the
 * margin. Otherwise wait: the word is not finished, or the copies still tie.
 */
export function continuationDecision(
  heard: string,
  candidates: readonly { id: number; phonemes: string }[],
  current: number,
  margin: (n: number) => number,
  maxCost: number,
): ContinuationPick | null {
  if (heard.length < 4 || candidates.length < 2) return null;
  const scored: { id: number; edits: number; phones: number; per: number; end: number; word: string }[] = [];
  for (const c of candidates) {
    if (!c.phonemes) return null;
    const fit = wordSubstringCost(c.phonemes, heard, true);
    if (!fit) return null;
    scored.push({ id: c.id, edits: fit.edits, phones: fit.phones, per: fit.edits / c.phonemes.length, end: fit.end, word: c.phonemes });
  }
  const cur = scored.find((s) => s.id === current);
  if (!cur) return null;
  const beats = (a: (typeof scored)[number], b: (typeof scored)[number]) => a.edits + margin(Math.max(1, a.phones)) <= b.edits;
  if (cur.per <= maxCost && scored.every((s) => s.id === current || !beats(s, cur))) {
    return { id: current, edits: cur.edits, phones: cur.phones };
  }
  const winners = scored.filter((s) => s.id !== current && s.per <= maxCost && beats(s, cur) && scored.every((o) => o.id === s.id || beats(s, o)));
  if (cur.per > maxCost && winners.length === 1) {
    const { id, edits, phones, end, word } = winners[0];
    return { id, edits, phones, support: continuationSupport(word, heard.slice(end - phones, end)) };
  }
  return null;
}
