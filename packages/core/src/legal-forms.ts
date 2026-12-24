import type { ReferenceIndex } from "./reference.js";

/** Legal pronunciations of one word: connected, then pausal (waqf), joined across ayah (wasl), and isolated. */
export function legalForms(index: ReferenceIndex, wi: number): string[] {
  const own = index.phonemes.slice(index.words[wi].start, index.words[wi].end);
  if (!index.capabilities?.legalVariants) return [own];
  const wasl = index.waslForms?.[wi];
  return [...new Set([own, ...(index.waqfForms?.[wi] ?? []), ...(wasl ? [wasl] : []), ...(index.wordForms?.[wi] ?? [])])];
}

/**
 * Readings of the words `ws` in order: the canonical one, each word in `vary` swapped to each of its legal forms, and
 * the first and last swapped together (a stop before the span and one after it). At most `cap`, canonical first.
 */
export function legalReadings(index: ReferenceIndex, ws: readonly number[], vary: ReadonlySet<number>, cap = 12): string[] {
  const base = ws.map((wi) => index.phonemes.slice(index.words[wi].start, index.words[wi].end));
  const out = new Set([base.join("")]);
  ws.forEach((wi, i) => {
    if (vary.has(wi)) for (const f of legalForms(index, wi)) out.add(base.map((b, j) => (j === i ? f : b)).join(""));
  });
  if (ws.length > 1 && vary.has(ws[0]) && vary.has(ws[ws.length - 1])) {
    for (const f of legalForms(index, ws[0])) for (const g of legalForms(index, ws[ws.length - 1])) {
      out.add(base.map((b, j) => (j === 0 ? f : j === ws.length - 1 ? g : b)).join(""));
    }
  }
  return [...out].slice(0, cap);
}
