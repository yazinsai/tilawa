import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createChecker, loadReferenceIndex } from "../src/index.js";
import type { ReferenceAssetV6, WordRef } from "../src/index.js";
import { syntheticFixture } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;

/** One ayah declared alone and read without `missing`; the errors that did not end `resolved`. */
function run(from: WordRef, to: WordRef, missing?: WordRef): string[] {
  const edits = missing ? [{ kind: "del" as const, at: find(missing).start - find(from).start, count: find(missing).end - find(missing).start }] : [];
  const checker = createChecker(index, { passage: { from, to }, policy: { localWindow: false } });
  const events = syntheticFixture(index, { id: "copy", from, to, edits, chunkSize: 4 }).evidence.flatMap((e) => checker.push(e, []));
  events.push(...checker.end());
  return events.filter((e) => e.state === "confirmed").map((e) => `${e.errorClass} ${e.location.ayah}:${e.location.word}`);
}

describe("a word left out before a word that also ends the previous ayah", () => {
  it.each([
    ["55:9 وَلَا [تُخْسِرُوا۟] ٱلْمِيزَانَ, after 55:8 فِى ٱلْمِيزَانِ", w(55, 9, 1), w(55, 9, 6), w(55, 9, 5)],
    ["78:5 ثُمَّ [كَلَّا] سَيَعْلَمُونَ, after 78:4 كَلَّا سَيَعْلَمُونَ", w(78, 5, 1), w(78, 5, 3), w(78, 5, 2)],
    ["97:2 وَمَآ أَدْرَىٰكَ مَا [لَيْلَةُ] ٱلْقَدْرِ, after 97:1 لَيْلَةِ ٱلْقَدْرِ", w(97, 2, 1), w(97, 2, 5), w(97, 2, 4)],
  ])("is an omission, not a step back out of the passage: %s", (_, from, to, missing) => {
    expect(run(from, to, missing)).toEqual([`omitted_word ${missing.ayah}:${missing.word}`]);
  });

  it("says nothing of the same ayahs read whole", () => {
    expect(run(w(55, 9, 1), w(55, 9, 6))).toEqual([]);
    expect(run(w(78, 5, 1), w(78, 5, 3))).toEqual([]);
    expect(run(w(97, 2, 1), w(97, 2, 5))).toEqual([]);
  });

  it("still takes a step back within the passage for a repeat", () => {
    // 55:8-9 declared, read up to 55:8's end, then its last word again.
    const from = w(55, 8, 1), to = w(55, 9, 6), end = w(55, 8, 4), text = index.phonemes.slice(find(end).start, find(end).end);
    const checker = createChecker(index, { passage: { from, to }, policy: { localWindow: false } });
    const f = syntheticFixture(index, { id: "again", from, to: end, edits: [{ kind: "ins", at: find(end).end - find(from).start, text }], chunkSize: 4 });
    const events = [...f.evidence.flatMap((e) => checker.push(e, [])), ...checker.end()];
    expect(events.filter((e) => e.state === "confirmed")).toEqual([]);
  });
});
