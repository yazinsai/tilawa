import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createTracker, loadReferenceIndex } from "../src/index.js";
import type { PositionEvent, ReferenceAssetV6 } from "../src/index.js";
import { syntheticFixture } from "../src/fixtures/index.js";
import { createLocalSearch } from "../src/local.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const from = { surah: 1, ayah: 1, word: 1 };
const to = { surah: 1, ayah: 2, word: 4 };
const evidence = syntheticFixture(index, { id: "word-support", from, to, chunkSize: 2 }).evidence;
const locked = (events: { type: string }[]) =>
  events.filter((e): e is PositionEvent => e.type === "position" && (e as PositionEvent).state === "locked");

describe("word support on position events", () => {
  it("gives the named word's exact support on a declared opening and its end re-report", () => {
    const tracker = createTracker(index, { mode: "memorization", passage: { from, to } });
    const openingEvidence = { ...evidence[0], phonemes: evidence.flatMap((e) => e.phonemes).slice(0, 5) };
    const first = locked(tracker.push(openingEvidence))[0];
    expect(first?.observed[0]).toMatchObject({ word: from, support: { matched: 5, covered: 5, length: 5 } });
    expect(locked(tracker.end())[0]?.observed[0]).toEqual(first.observed[0]);
  });

  it("attaches global support to the named word, not the number of phones across its span", () => {
    const tracker = createTracker(index);
    const all = { ...evidence[0], phonemes: evidence.flatMap((e) => e.phonemes) };
    const first = locked(tracker.push(all))[0];
    const word = index.words.find((w) => w.surah === to.surah && w.ayah === to.ayah && w.word === to.word)!;
    const length = word.end - word.start;
    expect(first?.observed[0]).toMatchObject({
      word: to, span: { start: from, end: to }, support: { matched: length, covered: length, length },
    });
  });

  it("updates a preceding word on advance and distinguishes a complete final word from a cut word", () => {
    const from = { surah: 112, ayah: 1, word: 1 };
    const to = { surah: 112, ayah: 1, word: 4 };
    const [speech] = syntheticFixture(index, { id: "word-tail", from, to }).evidence;
    const evidence = (cut: number) => ({ ...speech, phonemes: speech.phonemes.slice(0, speech.phonemes.length - cut) });
    const read = (cut: number) => {
      const tracker = createTracker(index, { mode: "memorization", passage: { from, to } });
      const positions = locked(tracker.push(evidence(cut)));
      const decodedTo = speech.phonemes.at(-1)!.end + 500;
      expect(tracker.push({ ...speech, phonemes: [], decodedTo })).toEqual([]);
      const [terminal] = locked(tracker.end());
      return { positions, terminal };
    };
    const full = read(0);
    const cut = read(3);
    expect(full.positions).toEqual(cut.positions);
    expect(full.positions.at(-1)).toMatchObject({
      observed: [{ word: to, support: { matched: 1, covered: 1, length: 5 } }],
      previousWordSupport: {
        word: { ...to, word: 3 },
        support: { matched: 4, covered: 4, length: 4 },
      },
    });
    expect(full.terminal).toMatchObject({
      freeRun: true,
      observed: [{ word: to, support: { matched: 5, covered: 5, length: 5 } }],
    });
    expect(cut.terminal).toMatchObject({
      freeRun: true,
      observed: [{ word: to, support: { matched: 2, covered: 2, length: 5 } }],
    });
    expect(full.terminal.previousWordSupport).toBeUndefined();
  });
});

describe("local word support", () => {
  const localIndex = loadReferenceIndex({
    version: "test",
    text: "",
    profile: {},
    inventory: { id: "test", tokens: "بتمaقرزنشدذصغ" },
    ayahs: [{ s: 1, a: 1, w: ["بتم", "قبر", "نشد", "ذصغ"], p: "بتمaقبرنشدذصغ", o: [0, 3, 7, 10], iso: ["بتم", "aقبر", "نشد", "ذصغ"] }],
  });
  const full = { matched: 3, covered: 3, length: 3 };

  it("preserves the previous word when the next opens with a deletion, and counts a substitution only as covered", () => {
    const search = createLocalSearch(localIndex, { offset: 0, origin: 0, edits: 0 }, { countMatches: false });
    for (const phone of "بتم") search.step(phone);
    search.step("ق");
    expect(search.support(0)).toEqual(full);
    expect(search.support(1)).toEqual({ matched: 1, covered: 1, length: 4 });
    search.step("ب");
    search.step("ز");
    expect(search.support(1)).toEqual({ matched: 2, covered: 3, length: 4 });
    expect(search.position().wordMatches).toBe(0);
  });

  it("keeps exact earlier support during an opening contest and restores the saved path", () => {
    const search = createLocalSearch(localIndex, { offset: 3, origin: 0, edits: 0, support: new Map([[0, full]]) }, { openingContest: true });
    const before = search.save();
    for (const phone of "aقبرنشدذصغ") search.step(phone);
    expect(search.support(0)).toEqual(full);
    expect(search.support(1)).toEqual({ matched: 4, covered: 4, length: 4 });
    search.restore(before);
    expect(search.support(0)).toEqual(full);
    expect(search.support(1)).toBeUndefined();
  });
});
