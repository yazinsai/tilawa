import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createChecker, loadReferenceIndex } from "../src/index.js";
import type { ReferenceAssetV6, WordRef } from "../src/index.js";
import { syntheticFixture } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;
const text = (r: WordRef) => index.phonemes.slice(find(r).start, find(r).end);

type Edit = NonNullable<Parameters<typeof syntheticFixture>[1]["edits"]>[number];

/** The passage read with `edits`; the errors confirmed, with what was heard. */
function run(from: WordRef, to: WordRef, edits: Edit[]): string[] {
  const checker = createChecker(index, { passage: { from, to }, policy: { localWindow: false } });
  const events = syntheticFixture(index, { id: "swap", from, to, edits, chunkSize: 4 }).evidence.flatMap((e) => checker.push(e, []));
  events.push(...checker.end());
  return events.filter((e) => e.state === "confirmed").map((e) => `${e.errorClass} ${e.location.ayah}:${e.location.word} ${e.observed ?? ""}`.trim());
}
const swap = (from: WordRef, at: WordRef, said: WordRef): Edit[] => [
  { kind: "ins", at: find(at).start - find(from).start, text: text(said) },
  { kind: "del", at: find(at).start - find(from).start, count: find(at).end - find(at).start },
];

describe("a word replaced by a word from earlier in the passage", () => {
  it.each([
    ["19:41:4 said as 19:39:7", w(19, 39, 1), w(19, 41, 8), w(19, 41, 4), w(19, 39, 7)],
    ["36:77:3 said as 36:76:2", w(36, 75, 1), w(36, 77, 10), w(36, 77, 3), w(36, 76, 2)],
    ["36:39:2 said as 36:38:3", w(36, 38, 1), w(36, 39, 7), w(36, 39, 2), w(36, 38, 3)],
  ])("is a wrong word with the sound that was heard, not an omission: %s", (_, from, to, at, said) => {
    const got = run(from, to, swap(from, at, said));
    expect(got).toHaveLength(1);
    expect(got[0]).toMatch(new RegExp(`^wrong_word ${at.ayah}:${at.word} .{3}`));
  });

  it("is still an omission when nothing was said there", () => {
    const from = w(36, 75, 1), at = find(w(36, 77, 3));
    expect(run(from, w(36, 77, 10), [{ kind: "del", at: at.start - find(from).start, count: at.end - at.start }])).toEqual(["omitted_word 77:3"]);
  });

  it("says nothing when the reciter goes back a word and reads on", () => {
    const from = w(36, 75, 1), a = w(36, 77, 2), b = w(36, 77, 3);
    expect(run(from, w(36, 77, 10), [{ kind: "ins", at: find(b).end - find(from).start, text: text(a) + text(b) }])).toEqual([]);
  });
});
