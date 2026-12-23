import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { loadReferenceIndex } from "../src/index.js";
import type { ReferenceAssetV3, WordRef } from "../src/index.js";
import { replayChecked, syntheticFixture } from "../src/fixtures/index.js";
import type { Edit } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3);
const key = (r: WordRef) => `${r.surah}:${r.ayah}:${r.word}`;
const word = (k: string) => index.words.find((x) => key(x) === k)!;
const text = (k: string) => index.phonemes.slice(word(k).start, word(k).end);
const passage = { from: word("1:1:1"), to: word("1:7:9") };

/** Al-Fatiha with `omitted` left out and `insert` said before `at`. */
function run(omitted: string | null, at: string, insert: string, o: { chunkSize?: number; returnedWord?: boolean; edits?: Edit[] } = {}) {
  const base = passage.from.start;
  const edits: Edit[] = [
    ...(omitted ? [{ kind: "del" as const, at: word(omitted).start - base, count: text(omitted).length }] : []),
    ...(o.edits ?? []),
    { kind: "ins", at: word(at).start - base, text: insert },
  ];
  const fixture = syntheticFixture(index, { id: "returned", ...passage, chunkSize: o.chunkSize ?? 4, edits });
  return replayChecked(index, fixture, { mode: "memorization", passage }, { passage, policy: { returnedWord: o.returnedWord ?? true } });
}
const confirmed = (events: ReturnType<typeof run>) => events.filter((e) => e.state === "confirmed").map((e) => `${e.errorClass} ${key(e.location)}`);

// Issue 72: لِلَّهِ (1:2:2) left out, then said after 1:3:2. The cases and their chunk sizes are those of #77, by
// Mohamedd-Ashraf.
describe("policy.returnedWord", () => {
  it.each([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 64, 128, 256])("a word left out and said two ayahs on is no mistake (chunk %i)", (chunkSize) => {
    const events = run("1:2:2", "1:4:1", text("1:2:2"), { chunkSize });
    expect(confirmed(events)).toEqual([]);
    if (chunkSize <= 24) {
      expect(events[0]).toMatchObject({ state: "suspected", errorClass: "omitted_word", location: { surah: 1, ayah: 2, word: 2 } });
      expect(events.filter((e) => e.id === events[0].id).at(-1)!.state).toBe("resolved");
    }
  });

  it("is off by default: the word is reported omitted, and added where it was said", () => {
    expect(confirmed(run("1:2:2", "1:4:1", text("1:2:2"), { returnedWord: false }))).toContain("added_word 1:4:1");
  });

  it.each([1, 4, 8])("a real omission and an unrelated addition both stand (chunk %i)", (chunkSize) => {
    expect(confirmed(run("1:2:2", "1:4:1", text("1:5:4"), { chunkSize })).map((m) => m.split(" ")[0])).toEqual(["omitted_word", "added_word"]);
  });

  it.each([1, 4, 8])("nothing, or only the start of the word, does not excuse it (chunk %i)", (chunkSize) => {
    for (const insert of ["", text("1:2:2").slice(0, 2)]) expect(confirmed(run("1:2:2", "1:4:1", insert, { chunkSize }))).toContain("omitted_word 1:2:2");
  });

  it("the word is heard between the decoder's boundaries, after an ayah's other ending", () => {
    const events = run("1:2:2", "1:4:1", `${index.boundary}${text("1:2:2")}${index.boundary}`, {
      chunkSize: 1, edits: [{ kind: "sub", at: word("1:4:1").start - passage.from.start - 1, to: "i" }],
    });
    expect(events.filter((e) => key(e.location) === "1:2:2").at(-1)!.state).toBe("resolved");
  });

  it("a word said once in its place and again later is still an addition", () => {
    expect(confirmed(run(null, "1:4:1", text("1:2:2")))).toContain("added_word 1:4:1");
  });

  it("the word before it or after it said twice does not stand for the missing one", () => {
    // رَبِّ left out: neither ٱلرَّحِيمِ repeated nor مَـٰلِكِ begun twice is it.
    for (const said of [text("1:3:2"), text("1:4:1")]) expect(confirmed(run("1:2:3", "1:4:1", said))).toContain("omitted_word 1:2:3");
  });
});
