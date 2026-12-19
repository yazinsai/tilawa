import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { loadReferenceIndex } from "../src/index.js";
import { replayChecked, syntheticFixture } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")));
const word = (ayah: number, word: number) => ({ surah: 1, ayah, word });
const passage = { from: word(1, 1), to: word(7, 9) };
const omitted = index.words[5];
const resume = index.words[10];
const text = index.phonemes.slice(omitted.start, omitted.end);

function run(insert: string, chunkSize = 4) {
  const f = syntheticFixture(index, { id: "resume", ...passage, chunkSize, edits: [
    { kind: "del", at: omitted.start, count: text.length },
    { kind: "ins", at: resume.start, text: insert },
  ] });
  return replayChecked(index, f, { mode: "memorization", passage }, { passage });
}

// The forward path briefly borrows the last consonant of 1:3:2
// for 1:4:1. Vary chunking across both that onset and the recovery.
it.each([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 64, 128, 256])(
  "does not charge the resumed word as an omission or addition (chunk %i)", chunk => {
    const events = run(text, chunk);
    expect(events.filter(e => e.state === "confirmed")).toEqual([]);
    if (chunk <= 24) {
      expect(events[0]).toMatchObject({ state: "suspected", errorClass: "omitted_word", location: word(2, 2) });
      expect(events.at(-1)).toMatchObject({ state: "resolved", id: events[0].id });
    }
  },
);

it.each([1, 4, 8])("keeps a real omission and an unrelated addition (chunk %i)", chunk => {
  const other = index.words[17];
  const events = run(index.phonemes.slice(other.start, other.end), chunk);
  expect(events.filter(e => e.state === "confirmed").map(e => e.errorClass)).toEqual(["omitted_word", "added_word"]);
});

it.each([1, 4, 8])("does not forgive a skip on a partial prefix (chunk %i)", chunk => {
  for (const insert of ["", text.slice(0, 2)]) {
    expect(run(insert, chunk)).toContainEqual(expect.objectContaining({
      state: "confirmed", errorClass: "omitted_word", location: word(2, 2),
    }));
  }
});

it("waits across an explicit decoder boundary after a variant ending", () => {
  const f = syntheticFixture(index, { id: "boundary", ...passage, chunkSize: 1, edits: [
    { kind: "del", at: omitted.start, count: text.length },
    { kind: "sub", at: resume.start - 1, to: "i" },
    { kind: "ins", at: resume.start, text: index.boundary! + text + index.boundary! },
  ] });
  const events = replayChecked(index, f, { mode: "memorization", passage }, { passage });
  expect(events.filter(e => e.location.ayah === 2 && e.location.word === 2).at(-1)?.state).toBe("resolved");
});

it("does not hide an addition when the original word was already spoken", () => {
  const f = syntheticFixture(index, { id: "extra", ...passage, chunkSize: 4,
    edits: [{ kind: "ins", at: resume.start, text }],
  });
  const events = replayChecked(index, f, { mode: "memorization", passage }, { passage });
  expect(events).toContainEqual(expect.objectContaining({
    state: "confirmed", errorClass: "added_word", location: word(4, 1),
  }));
});
