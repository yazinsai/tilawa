import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { loadReferenceIndex } from "@tilawa/core";
import type { EngineEvent, PositionEvent, ReferenceAssetV6, WordRef } from "@tilawa/core";
import { extractRawV6Timeline, resolveSkipEndWi } from "../src/v6-session.js";
import type { V6TimelineNode } from "../src/v6-session.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../../core/assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const ref = (wi: number): WordRef => ({ surah: index.words[wi].surah, ayah: index.words[wi].ayah, word: index.words[wi].word });
const at = (s: number, a: number, w: number) => index.words.findIndex((x) => x.surah === s && x.ayah === a && x.word === w);
const wordMap = new Map(index.words.map((w, i) => [`${w.surah}:${w.ayah}:${w.word}`, i]));

const locked = (heard: number, expected: number, timeMs: number): PositionEvent => ({
  type: "position",
  v: 1,
  timeMs,
  referenceVersion: index.version,
  state: "locked",
  expected: ref(expected),
  observed: [{ word: ref(heard), span: { start: ref(heard), end: ref(heard) }, confidence: 1, cost: 0, per: 0 }],
});
const nodes = (...wis: number[]): V6TimelineNode[] =>
  wis.map((wi, i) => ({ wi, t10: i * 50, start10: i * 50, end10: i * 50 + 40, ref: ref(wi), aligned: true }));

describe("the words heard after a skip", () => {
  it("are on the timeline while the expected word waits where the reader left", () => {
    const left = at(67, 3, 18), landing = at(67, 8, 1);
    const events: EngineEvent[] = [
      locked(left - 1, left - 1, 1000),
      locked(left, left, 1500),
      ...[0, 1, 2].map((k) => locked(landing + k, left, 3000 + 500 * k)),
    ];
    expect(extractRawV6Timeline(events, wordMap).map((n) => n.wi)).toEqual([left - 1, left, landing, landing + 1, landing + 2]);
  });
});

describe("the end of a skipped passage", () => {
  const first = at(67, 4, 1), named = at(67, 5, 9), landing = at(67, 12, 1);

  it("is the word before the reader went on, past the part the checker named", () => {
    expect(resolveSkipEndWi(nodes(first - 2, first - 1, landing, landing + 1, landing + 2), first, named)).toBe(landing - 1);
  });

  it("stays as named when the reader went on right after it", () => {
    expect(resolveSkipEndWi(nodes(first - 2, first - 1, named + 1, named + 2, named + 3), first, named)).toBe(named);
  });

  it("is not moved by a word or two matched for a moment", () => {
    expect(resolveSkipEndWi(nodes(first - 2, first - 1, landing, landing + 1), first, named)).toBe(named);
    expect(resolveSkipEndWi(nodes(first - 2, first - 1, landing, landing + 9, landing + 4), first, named)).toBe(named);
  });

  it("is not looked for before the gap, or without the words before it", () => {
    expect(resolveSkipEndWi(nodes(landing, landing + 1, landing + 2, first - 1), first, named)).toBe(named);
    expect(resolveSkipEndWi(nodes(landing, landing + 1, landing + 2), first, named)).toBe(named);
  });
});
