import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PosteriorFrames, loadReferenceIndex } from "@tilawa/core";
import type { ReferenceAssetV6 } from "@tilawa/core";
import { refineV6TimelineFromPosteriorFrames } from "../src/v6-session.js";
import type { V6TimelineNode } from "../src/v6-session.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../../core/assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const tokenToId = new Map([...index.tokens].map((t, i) => [t, i + 1]));
const at = (s: number, a: number, w: number) => index.words.findIndex((x) => x.surah === s && x.ayah === a && x.word === w);

/**
 * The words `wis` recited one after the other, a phoneme every 120 ms, each word locked on its second phoneme. `ghost` is
 * a word the tracker locks for a moment, 40 ms before the word in that place, though nobody says it.
 */
function recite(wis: number[], ghost?: { before: number; wi: number }) {
  const pf = new PosteriorFrames(index.tokens.size + 1);
  const ids: number[] = [0, 0], said: [number, number][] = [], raw: V6TimelineNode[] = [];
  const lock = (wi: number, t10: number) => {
    const { surah, ayah, word } = index.words[wi];
    raw.push({ wi, t10, start10: t10 - 60, end10: t10 + 10, ref: { surah, ayah, word }, aligned: false });
  };
  for (const [i, wi] of wis.entries()) {
    const w = index.words[wi], from = ids.length;
    for (const p of index.phonemes.slice(w.start, w.end)) ids.push(tokenToId.get(p)!, 0, 0);
    said.push([from * 4, (ids.length - 2) * 4]);
    if (ghost?.before === i) lock(ghost.wi, (from + 2) * 4);
    lock(wi, (from + 3) * 4);
  }
  ids.push(0, 0);
  pf.append({ k: 1, startFrame: 0, nFrames: ids.length, ids, probs: ids.map(() => 0.98) });
  return { said, aligned: refineV6TimelineFromPosteriorFrames(pf, raw, index, tokenToId, { shift10ms: 0 }) };
}

/** Every word is found where it was said, to 40 ms. */
function expectInPlace({ said, aligned }: ReturnType<typeof recite>) {
  expect(aligned).toHaveLength(said.length);
  aligned.forEach((n, i) => {
    expect(Math.abs(n.start10 - said[i][0]), `start of word ${i + 1}`).toBeLessThanOrEqual(4);
    expect(Math.abs(n.end10 - said[i][1]), `end of word ${i + 1}`).toBeLessThanOrEqual(4);
  });
}

describe("words on both sides of a chunk seam", () => {
  // The first word past the 25th shares a sound with the word before it.
  it.each([[2, 1, 1], [2, 5, 8], [2, 9, 1]])("keep their own audio past the 25th word (from %i:%i:%i)", (s, a, w) => {
    expectInPlace(recite(Array.from({ length: 32 }, (_, i) => at(s, a, w) + i)));
  });

  it.each([[2, 6, 5], [2, 10, 1], [2, 13, 1]])("keep their own audio when the reciter goes back three words (from %i:%i:%i)", (s, a, w) => {
    expectInPlace(recite([0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7].map((i) => at(s, a, w) + i)));
  });

  it.each([[2, 6, 5], [2, 10, 1], [2, 13, 1]])("do not include a word the tracker locked for a moment (from %i:%i:%i)", (s, a, w) => {
    const first = at(s, a, w);
    expectInPlace(recite(Array.from({ length: 12 }, (_, i) => first + i), { before: 5, wi: first + 7 }));
  });

  it("are left alone inside a chunk", () => {
    expectInPlace(recite(Array.from({ length: 12 }, (_, i) => at(2, 255, 1) + i)));
  });
});
