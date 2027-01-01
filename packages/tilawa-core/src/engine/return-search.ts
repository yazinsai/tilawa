import { deletionCost, insertionCost, subCost, UNIT } from "./fuzzy.js";
import type { ReferenceIndex } from "./reference.js";

/** Ayahs before the place left that a reader may come back to the start of. */
const BACK_AYAHS = 2;
/** Spoken words past the place left that they may come back to: the next one, or the one after it. */
const AHEAD_WORDS = 2;
/** A return needs this many phonemes, at no more than this cost each, in plain edits. */
const MIN_HEARD = 8;
const MAX_COST = 0.25;
/** Or the last words of the passage, when they are all that is left to read and fewer, read exactly. */
const MIN_LAST = 4;
const LAST_LEAD = 2;
/** And it must fit them better than the place the reader strayed to, by this many plain edits. */
const MIN_LEAD = 2.5;

export interface ReturnSearch {
  /**
   * One phoneme heard, and its cost where the reader strayed to, in plain edits. Returns the run that came back, as
   * the reference offset it started at and the phonemes heard since, or null.
   */
  step(p: string, strayCost: number): { offset: number; heard: number } | null;
}

interface State {
  cost: number;
  heard: number;
  /** Cost of the same phonemes where the reader strayed to. */
  stray: number;
  offset: number;
}

/**
 * Listens for a reader who strayed from word `home` to come back to it. They are expected there, so a few phonemes
 * from a word start near it are enough, as long as the place they strayed to does not explain them too.
 */
export function createReturnSearch(index: ReferenceIndex, home: number, last = -1): ReturnSearch {
  const { words, phonemes: ref } = index;
  const opens = (i: number) => i === 0 || words[i].ayah !== words[i - 1].ayah || words[i].surah !== words[i - 1].surah;
  const starts = new Set<number>();
  let i = home;
  for (; i > 0 && !opens(i); i--) starts.add(words[i].start);
  starts.add(words[i].start);
  for (let back = 0; back < BACK_AYAHS && i > 0; back++) {
    for (i--; !opens(i); ) i--;
    starts.add(words[i].start);
  }
  const lo = words[i].start;
  let ahead = home;
  for (let n = 0; n < AHEAD_WORDS && ahead + 1 < words.length; ) {
    if (words[++ahead].end === words[ahead].start) continue;
    starts.add(words[ahead].start);
    n++;
  }
  let next = home + 1;
  while (next < last && words[next].end === words[next].start) next++;
  const rest = next <= last ? { from: words[next].start, to: words[last].end } : null;
  const hi = Math.min(ref.length, words[ahead].end + 48);
  /** How much better than `MAX_COST` a run fits: the best run to a state is the one that fits most speech well. */
  const gain = (s: State) => s.heard * MAX_COST * UNIT - s.cost;
  let row: (State | null)[] = new Array(hi - lo + 1).fill(null);

  return {
    step(p, strayCost) {
      const next: (State | null)[] = new Array(row.length).fill(null);
      let found: State | null = null;
      for (let k = 0; k < row.length; k++) {
        const at = lo + k;
        let best: State | null = null;
        const offer = (from: State, cost: number, heard: number) => {
          const s = { cost: from.cost + cost, heard: from.heard + heard, stray: from.stray + heard * strayCost, offset: from.offset };
          if (gain(s) > -2 * UNIT && (!best || gain(s) > gain(best))) best = s;
        };
        if (row[k]) offer(row[k]!, insertionCost(ref, at, p), 1);
        if (k > 0) {
          const sub = subCost(ref[at - 1], p);
          if (row[k - 1]) offer(row[k - 1]!, sub, 1);
          if (starts.has(at - 1)) offer({ cost: 0, heard: 0, stray: 0, offset: at - 1 }, sub, 1);
          if (next[k - 1]) offer(next[k - 1]!, deletionCost(ref, at - 1), 0);
        }
        next[k] = best;
        const s = best as State | null;
        // Ayahs in a row can open alike: they go on from the place left before they repeat.
        const ending = s && at === rest?.to && s.offset === rest.from && s.cost === 0 && s.heard >= MIN_LAST;
        if (s && (ending || s.heard >= MIN_HEARD) && gain(s) >= 0 && s.stray - s.cost / UNIT >= (ending ? LAST_LEAD : MIN_LEAD) && (!found || gain(s) >= gain(found))) found = s;
      }
      row = next;
      return found && { offset: found.offset, heard: found.heard };
    },
  };
}
