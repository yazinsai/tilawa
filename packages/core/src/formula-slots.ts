import { ayahLayout } from "./reference.js";
import type { ReferenceIndex } from "./reference.js";
import { wordSkeletons } from "./parallel-phrases.js";

const cache = new WeakMap<ReferenceIndex, ReadonlyMap<number, readonly string[]>>();

/**
 * Pausal fillers of an ayah's final word after the identical two-word lead. The ayah boundary closes
 * the choice. Phones come from final occurrences, where the reference already has the pausal ending.
 * Mid-ayah words and indexes without mushaf text have no slots.
 */
export function formulaSlots(index: ReferenceIndex): ReadonlyMap<number, readonly string[]> {
  const hit = cache.get(index);
  if (hit) return hit;
  const slots = new Map<number, string[]>();
  const ws = wordSkeletons(index);
  if (!ws) {
    cache.set(index, slots);
    return slots;
  }
  const { ids, uniqueCount } = ws;
  const { ayahFirst, ayahLast } = ayahLayout(index);
  const words = index.words;
  const phonemes = index.phonemes;
  const stride = uniqueCount;
  const useIntKey = stride > 0 && stride * stride < Number.MAX_SAFE_INTEGER;
  const groups = new Map<number | string, number | number[]>();
  const multi: number[][] = [];
  for (let a = 0; a < ayahLast.length; a++) {
    const first = ayahFirst[a];
    const i = ayahLast[a];
    if (i - first < 2) continue;
    if (words[i - 2]!.start === words[i - 2]!.end || words[i - 1]!.start === words[i - 1]!.end || words[i]!.start === words[i]!.end) continue;
    const key = useIntKey ? ids[i - 2] * stride + ids[i - 1] : `${ids[i - 2]}\0${ids[i - 1]}`;
    const v = groups.get(key);
    if (v === undefined) groups.set(key, i);
    else if (typeof v === "number") {
      const arr = [v, i];
      groups.set(key, arr);
      multi.push(arr);
    } else v.push(i);
  }
  // In order of each group's first member, as the string-keyed groups were.
  multi.sort((x, y) => x[0] - y[0]);
  for (let g = 0; g < multi.length; g++) {
    const group = multi[g];
    for (let a = 0; a < group.length; a++) {
      const i = group[a];
      const ownId = ids[i];
      const forms = new Set<string>();
      for (let b = 0; b < group.length; b++) {
        const j = group[b];
        if (ownId === ids[j]) continue;
        const w = words[j]!;
        forms.add(phonemes.slice(w.start, w.end));
      }
      if (forms.size) slots.set(i, [...forms]);
    }
  }
  cache.set(index, slots);
  return slots;
}
