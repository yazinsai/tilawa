import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createChecker, loadReferenceIndex } from "../src/index.js";
import type { CheckerEvent, EngineEvent, PhraseAsset, ReferenceAssetV6, WordRef } from "../src/index.js";
import { replayChecked, syntheticFixture } from "../src/fixtures/index.js";
import type { Edit } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const phrases: PhraseAsset = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8"));
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;
const last = (surah: number, ayah: number) => index.words.filter((x) => x.surah === surah && x.ayah === ayah).at(-1)!;
const text = (from: WordRef, to: WordRef) => index.phonemes.slice(find(from).start, find(to).end);
const lock = (start: WordRef, end: WordRef): EngineEvent => ({
  type: "position", v: 1, timeMs: 0, referenceVersion: index.version, expected: end,
  observed: [{ word: end, span: { start, end }, confidence: 1, cost: 0, per: 0 }], state: "locked",
});
const lost: EngineEvent = { type: "position", v: 1, timeMs: 0, referenceVersion: index.version, expected: null, observed: [], state: "lost" };

/** Feeds audio segments and tracker events; returns the confirmed jump events. */
function run(segments: string[], eventsFor: (segment: number) => EngineEvent[] = () => []) {
  const checker = createChecker(index, { phrases, policy: { continuousReading: true } });
  const out: CheckerEvent[] = [];
  let frame = 0;
  segments.forEach((segment, s) => {
    const events = eventsFor(s);
    const phonemes = [...segment].map((p) => {
      const start = frame;
      frame += 2;
      return { p, start, end: start + 1, conf: 0.95 };
    });
    for (let i = 0; i < phonemes.length; i += 8) {
      const chunk = phonemes.slice(i, i + 8);
      out.push(...checker.push({ frameMs: 20, inventory: index.inventoryId, phonemes: chunk }, i === 0 ? events : []));
    }
  });
  out.push(...checker.end([]));
  return out.filter((e) => e.state === "confirmed" && e.errorClass === "jumped_passage");
}

// Audio of 26:163-164-163, which is word-for-word the same as 26:108-110.
const repeating = text(w(26, 163, 1), last(26, 164)) + text(w(26, 163, 1), last(26, 163));
const next = text(w(26, 165, 1), last(26, 166));

describe("continuous reading in a repeated passage", () => {
  it("does not report a jump when a settled repeated passage re-locks at the next ayah", () => {
    const jumps = run([repeating, next], (s) =>
      s === 0 ? [lock(w(26, 108, 1), last(26, 110))] : [lost, lock(w(26, 165, 1), last(26, 166))]);
    expect(jumps).toEqual([]);
  });

  it("does not report a jump when the lock moves straight to the next ayah of the right copy", () => {
    const jumps = run([repeating, next], (s) =>
      s === 0 ? [lock(w(26, 108, 1), last(26, 110))] : [lock(w(26, 165, 1), last(26, 166))]);
    expect(jumps).toEqual([]);
  });

  it("does not report a jump when the right copy starts one ayah after the repeated passage", () => {
    // Audio 26:163, 164, 163, 165, 166; the tracker first locks at 26:132 during 165, then at 26:166.
    const ayah165 = text(w(26, 165, 1), last(26, 165));
    const ayah166 = text(w(26, 166, 1), last(26, 166));
    const jumps = run([repeating, ayah165, ayah166], (s) =>
      s === 1 ? [lock(w(26, 131, 1), last(26, 132))] : s === 2 ? [lock(w(26, 166, 1), last(26, 166))] : []);
    expect(jumps).toEqual([]);
  });

  it("still reports a genuine jump after a settled repeated passage", () => {
    const away = text(w(79, 1, 1), last(79, 2));
    const jumps = run([repeating, away], (s) =>
      s === 0 ? [lock(w(26, 108, 1), last(26, 110))] : [lost, lock(w(79, 1, 1), last(79, 2))]);
    expect(jumps).toMatchObject([{
      state: "confirmed", errorClass: "jumped_passage", location: w(79, 1, 1),
      jump: { from: w(26, 110, 3), to: w(79, 1, 1) },
    }]);
  });

  it("does not report a jump when a place touches the next ayah's first word and goes back two ayahs", () => {
    // Audio 26:73 then 26:71; 26:71 starts with the same word (قالوا) as 26:74, so the alignment can reach 26:74:1.
    const from = w(26, 73, 1);
    const to = w(26, 74, 1);
    const tail = find(to).end - find(from).start;
    const back = text(w(26, 71, 1), last(26, 71));
    const edits: Edit[] = [{ kind: "gap", at: tail, frames: 100 }, { kind: "ins", at: tail, text: back }];
    const events = replayChecked(index, syntheticFixture(index, { id: "back-26-73", from, to, edits, chunkSize: 8 }),
      { phrases }, { phrases, policy: { continuousReading: true } });
    expect(events.filter((e) => e.state === "confirmed" && e.errorClass === "jumped_passage")).toEqual([]);
  });

  it("does not report a jump back two ayahs from a lookalike lock on another surah", () => {
    // Audio 20:24 then 20:22; 79:17 has the same text as 20:24 and is locked first.
    const ayah2024 = text(w(20, 24, 1), last(20, 24));
    const ayah2022 = text(w(20, 22, 1), last(20, 22));
    const jumps = run([ayah2024, ayah2022], (s) =>
      s === 0 ? [lock(w(79, 17, 1), last(79, 17))] : [lock(w(20, 22, 1), last(20, 22))]);
    expect(jumps).toEqual([]);
  });
});
