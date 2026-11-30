import type { ReferenceIndex } from "./reference.js";

/** Legal pronunciations of one word: connected, then (`ref-v3`) pausal, wasl into the next ayah, and isolated. */
export function legalForms(index: ReferenceIndex, wi: number): string[] {
  const own = index.phonemes.slice(index.words[wi].start, index.words[wi].end);
  if (!index.boundary) return [own];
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

/**
 * Flank windows to score an error over: the decoded `[f0, f1)`, the same with each edge snapped to the nearest heard
 * `|` boundary within `snap` frames, and their intersection. Distinct, at least 2 frames, inside `[lo, hi)`; at most `max`.
 */
export function boundaryWindows(f0: number, f1: number, boundaries: readonly number[], snap: number, max: number, lo: number, hi: number): [number, number][] {
  const to = (f: number) => {
    let best = f, gap = snap + 1;
    for (const b of boundaries) if (Math.abs(b - f) < gap) (gap = Math.abs(b - f), (best = b));
    return best;
  };
  const s0 = to(f0), s1 = to(f1);
  const out: [number, number][] = [[f0, f1]];
  for (const w of [[s0, s1], [Math.max(f0, s0), Math.min(f1, s1)]] as [number, number][]) {
    if (out.length >= max) break;
    if (w[1] - w[0] < 2 || w[0] < lo || w[1] > hi) continue;
    if (!out.some(([a, b]) => a === w[0] && b === w[1])) out.push(w);
  }
  return out;
}
