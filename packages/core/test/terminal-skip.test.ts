import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { loadReferenceIndex, type PositionEvent } from "../src/index.js";
import { replay, syntheticFixture } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")));
const passage = { from: index.words[0], to: index.words[28] };
const penultimate = index.words[11];
const final = index.words[12];

function finish(keep: number, terminalSkip?: boolean, boundary = true, trim = 0) {
  const fixture = syntheticFixture(index, {
    id: "terminal-skip", from: passage.from, to: final, chunkSize: 1,
    edits: [
      { kind: "ins", at: penultimate.start, text: boundary ? "|" : "" },
      { kind: "del", at: penultimate.start + keep, count: penultimate.end - penultimate.start - keep },
      { kind: "del", at: final.end - trim, count: trim },
    ],
  });
  return replay(index, fixture, { mode: "memorization", passage, refinements: { terminalSkip } })
    .filter((e): e is PositionEvent => e.type === "position").at(-1)!;
}

it("withdraws only the premature lock and reports an isolated final word", () => {
  expect(finish(1).observed[0].word.word).toBe(2);
  const corrected = finish(1, true);
  expect(corrected.withdrawn).toEqual([{ surah: 1, ayah: 4, word: 2 }]);
  const word = { surah: 1, ayah: 4, word: 3 };
  expect(corrected.observed).toMatchObject([{ word, span: { start: word, end: word } }]);
});

it("preserves clean, truncated and unsegmented endings", () => {
  for (const [keep, boundary, trim] of [[penultimate.end - penultimate.start, true, 0], [1, true, 2], [1, false, 0]] as const) {
    expect(finish(keep, true, boundary, trim)).toEqual(finish(keep, false, boundary, trim));
  }
});
