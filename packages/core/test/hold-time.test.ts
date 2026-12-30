import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createTracker, loadReferenceIndex } from "../src/index.js";
import type { PhraseAsset, PositionEvent, ReferenceAssetV6, WordRef } from "../src/index.js";
import { syntheticFixture } from "../src/fixtures/index.js";

const asset: ReferenceAssetV6 = JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8"));
const phrases: PhraseAsset = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8"));
const index = loadReferenceIndex(asset);
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;

/** Ayat al-Kursi with 60 phonemes of noise after its 14th word: the lock on the passage is held, then found again. */
const read = (mode: "free" | "memorization", chunkSize: number) => {
  const from = w(2, 255, 1);
  const at = find(w(2, 255, 15)).start - find(from).start;
  const f = syntheticFixture(index, { id: "hold", from, to: w(2, 255, 30), chunkSize, edits: [{ kind: "noise", at, length: 60, seed: 3 }] });
  const tracker = createTracker(index, { phrases, mode, ...(mode === "memorization" && { passage: { from, to: w(2, 255, 50) } }) });
  return [...f.evidence.flatMap((e) => tracker.push(e)), ...tracker.end()].filter((e): e is PositionEvent => e.type === "position");
};

describe("a hold's time", () => {
  for (const mode of ["free", "memorization"] as const) {
    for (const chunkSize of [1, 8]) {
      it(`is the held word's own time (${mode}, ${chunkSize} phonemes per push)`, () => {
        const events = read(mode, chunkSize);
        const at = events.findIndex((e) => e.hold === "start");
        expect(at).toBeGreaterThan(0);
        const held = events[at];
        const anchor = events[at - 1];
        expect(held.observed[0].word).toEqual(anchor.observed[0].word);
        expect(held.timeMs).toBe(anchor.timeMs);
        expect(held.freeRun).toBe(true);
        expect(held.speechMs).toBeGreaterThan(held.timeMs);
      });
    }
  }
});
