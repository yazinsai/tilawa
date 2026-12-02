import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createTracker, loadReferenceIndex } from "../src/index.js";
import type { PhraseAsset, PositionEvent, ReferenceAssetV3, ReferenceIndex, TrackerOptions, WordRef } from "../src/index.js";
import { syntheticFixture, withPosteriors } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3);
const phrases = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8")) as PhraseAsset;
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const last = (i: ReferenceIndex, s: number, a: number) => w(s, a, Math.max(...i.words.filter((x) => x.surah === s && x.ayah === a).map((x) => x.word)));
const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;

/** A clean recitation of `from`..`to` as a v2 listener decodes it (`|` between words), in 8-phoneme chunks. */
function positions(from: WordRef, to: WordRef, t: TrackerOptions): PositionEvent[] {
  const base = find(from).start, end = find(to).end;
  const edits = index.words.filter((x) => x.start > base && x.start < end).map((x) => ({ kind: "ins" as const, at: x.start - base, text: "|" }));
  const f = syntheticFixture(index, { id: "p", from, to, edits, chunkSize: 8 });
  const tracker = createTracker(index, { mode: "memorization", phrases, ...t });
  const out = [...f.evidence.flatMap((e) => tracker.push(withPosteriors(index, e))), ...tracker.end()];
  return out.filter((e): e is PositionEvent => e.type === "position");
}
const firstLock = (p: PositionEvent[]) => p.find((e) => e.state === "locked")?.expected;
const outside = (p: PositionEvent[], surah: number) => p.flatMap((e) => e.observed).filter((c) => c.word.surah !== surah).length;

describe("declared passage", () => {
  const fatiha = { from: w(1, 1, 1), to: last(index, 1, 7) };

  it("locks al-Fatiha in its basmala, never showing 27:30, 10:10 or 39:75", () => {
    const free = positions(fatiha.from, fatiha.to, {});
    const declared = positions(fatiha.from, fatiha.to, { passage: fatiha });
    expect(outside(free, 1)).toBeGreaterThan(0);
    expect(outside(declared, 1)).toBe(0);
    expect(firstLock(declared)).toMatchObject({ surah: 1, ayah: 1 });
    expect(firstLock(declared)!.ayah).toBeLessThan(firstLock(free)!.ayah);
  });

  it("keeps the declared-passage tie rule when all tracker refinements are off", () => {
    const off = {
      declaredStart: false, declaredLeadIn: false, declaredMove: false, noLostBeforeLock: false,
      passageWindow: false, consonantConfirm: false, rivalHold: false, restartNoEntry: false,
      confirmAdvance: false, onsetRun: false, withdrawBegun: false, leftOnNewAudio: false,
      begunByConsonants: false, showSaid: false,
    };
    const declared = positions(fatiha.from, fatiha.to, { passage: fatiha, refinements: off });
    expect(outside(declared, 1)).toBe(0);
    expect(firstLock(declared)).toMatchObject({ surah: 1, ayah: 1 });
    const other = positions(w(2, 255, 1), w(2, 255, 12), { passage: { from: w(2, 1, 1), to: last(index, 2, 5) }, refinements: off });
    expect(firstLock(other)).toMatchObject({ surah: 2, ayah: 255 });
  });

  it("still follows a reciter who clearly recites outside the passage", () => {
    const p = positions(w(2, 255, 1), w(2, 255, 12), { passage: { from: w(2, 1, 1), to: last(index, 2, 5) } });
    expect(firstLock(p)).toMatchObject({ surah: 2, ayah: 255 });
  });
});
