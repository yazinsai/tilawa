import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { createTracker, loadReferenceIndex } from "../src/index.js";
import type { PositionEvent, ReferenceAssetV6 } from "../src/index.js";
import { syntheticFixture } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const passage = { from: { surah: 1, ayah: 1, word: 1 }, to: { surah: 1, ayah: 1, word: 4 } };

it("distinguishes locks sharing an audio watermark from a repeat after silence and a faint breath", () => {
  const tracker = createTracker(index, { mode: "memorization", passage });
  const [speech] = syntheticFixture(index, { id: "opening", ...passage }).evidence;
  const speechFrame = speech.phonemes.at(-1)!.end + 1;
  const speechMs = speechFrame * speech.frameMs;
  const positions = tracker.push({ ...speech, decodedTo: speechFrame })
    .filter((e): e is PositionEvent => e.type === "position" && e.state === "locked");
  expect(new Set(positions.map(e => e.observed[0].word.word)).size).toBeGreaterThan(1);
  for (const position of positions) {
    expect(position).toMatchObject({ audioMs: speechMs, speechMs: position.timeMs });
    expect(position.freeRun).toBeUndefined();
  }

  const quietFrame = speechFrame + 500;
  expect(tracker.push({ ...speech, phonemes: [], decodedTo: quietFrame })).toEqual([]);
  tracker.push({ ...speech, phonemes: [{ p: speech.phonemes[0].p, start: quietFrame, end: quietFrame, conf: 0.1 }], decodedTo: quietFrame + 1 });
  expect(tracker.end().at(-1)).toMatchObject({ audioMs: (quietFrame + 1) * speech.frameMs, speechMs, freeRun: true });
});

it("marks the terminal repeat of ambiguous candidates after silence", () => {
  const tracker = createTracker(index);
  const [speech] = syntheticFixture(index, { id: "basmala", ...passage }).evidence;
  const decodedTo = speech.phonemes.at(-1)!.end + 1;
  const [initial] = tracker.push({ ...speech, decodedTo }) as PositionEvent[];
  expect(initial?.state).toBe("ambiguous");
  expect(initial.freeRun).toBeUndefined();

  const quietFrame = decodedTo + 500;
  expect(tracker.push({ ...speech, phonemes: [], decodedTo: quietFrame })).toEqual([]);
  const [terminal] = tracker.end() as PositionEvent[];
  expect(terminal).toMatchObject({
    state: "ambiguous", observed: initial.observed, freeRun: true,
    speechMs: initial.speechMs, audioMs: quietFrame * speech.frameMs,
  });
});

it("keeps a fresh lock from the final acquisition cell distinct from its terminal repeat", () => {
  const tracker = createTracker(index, { acquireMs: 5000 });
  const from = { surah: 2, ayah: 255, word: 1 };
  const to = { surah: 2, ayah: 255, word: 8 };
  const [speech] = syntheticFixture(index, { id: "buffered-lock", from, to }).evidence;
  const decodedTo = speech.phonemes.at(-1)!.end + 1;
  expect(tracker.push({ ...speech, decodedTo })).toEqual([]);
  const [fresh, terminal] = tracker.end() as PositionEvent[];
  expect(fresh).toMatchObject({ state: "locked", audioMs: decodedTo * speech.frameMs });
  expect(fresh.freeRun).toBeUndefined();
  expect(terminal).toMatchObject({ state: "locked", observed: fresh.observed, freeRun: true, audioMs: fresh.audioMs });
});
