import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createChecker, createTracker, loadReferenceIndex } from "../src/index.js";
import type { CheckerEvent, PhraseAsset, ReferenceAssetV3, ReferenceIndex, WordRef } from "../src/index.js";
import { syntheticFixture, withPosteriors } from "../src/fixtures/index.js";
import type { Edit } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3);
const phrases: PhraseAsset = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8"));
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;
const last = (s: number, a: number) => w(s, a, Math.max(...index.words.filter((x) => x.surah === s && x.ayah === a).map((x) => x.word)));

/** The Basmala as Tilawa-v2-lite heard it on Juz 1-13 before 10:1: its opening بِ lost after the pause. */
const basmala = "سمi|لAهi|رaحمAنi|رaحIم|";

/**
 * Recite `from`..`to` on ref-v3 with `|` between words, as a Tilawa-v2 listener decodes it, but with `opening`
 * (word 1 of the next surah) heard as `said`. Returns the confirmed warnings.
 */
const recite = (from: WordRef, to: WordRef, opening: WordRef, said: string) => {
  const base = find(from).start;
  const end = find(to).end;
  const at = find(opening);
  const edits: Edit[] = index.words.filter((x) => x.start > base && x.start < end).map((x) => ({ kind: "ins" as const, at: x.start - base, text: "|" }));
  edits.push({ kind: "del", at: at.start - base, count: at.end - at.start }, { kind: "ins", at: at.start - base, text: said });
  const f = syntheticFixture(index, { id: "basmala-opening", from, to, edits, chunkSize: 8 });
  const whole = withPosteriors(index, { ...f.evidence[0], phonemes: f.evidence.flatMap((x) => x.phonemes) }).posteriors!;
  const { k, startFrame, nFrames } = whole;
  const tracker = createTracker(index, { phrases });
  const checker = createChecker(index, { phrases });
  const events: CheckerEvent[] = [];
  f.evidence.forEach((e, i) => {
    const a = e.phonemes[0].start;
    const b = i + 1 < f.evidence.length ? f.evidence[i + 1].phonemes[0].start : startFrame + nFrames;
    const cut = (xs: ArrayLike<number>) => Array.from(xs).slice((a - startFrame) * k, (b - startFrame) * k);
    const chunk = { ...e, posteriors: { k, startFrame: a, nFrames: b - a, ids: cut(whole.ids), probs: cut(whole.probs) } };
    events.push(...checker.push(chunk, tracker.push(chunk)));
  });
  events.push(...checker.end(tracker.end()));
  return events.filter((e) => e.state === "confirmed").map((e) => `${e.errorClass} ${e.location.surah}:${e.location.ayah}:${e.location.word}`);
};

describe("a Basmala before a surah that opens with disconnected letters", () => {
  // A stray start, the Basmala, then the letters with their onset clipped: the heard phrase sits between the
  // false start and the retake, and neither half nor the phrase is word 1.
  it("is not absorbed into الٓر (10:1), the Juz 1-13 false alarm", () => {
    expect(recite(w(9, 128, 1), last(10, 2), w(10, 1, 1), "لiفلA" + basmala + "لiفلAرA")).toEqual([]);
  });

  it("is not absorbed into الٓمٓ (2:1) or الٓمٓصٓ (7:1)", () => {
    expect(recite(w(1, 6, 1), last(2, 3), w(2, 1, 1), "لiفلA" + basmala + "لiفلAIم")).toEqual([]);
    expect(recite(w(6, 164, 1), last(7, 3), w(7, 1, 1), "لiفلA" + basmala + "لiفلAمصAد")).toEqual([]);
  });

  it("still flags a wrong word said in place of the letters", () => {
    expect(recite(w(9, 128, 1), last(10, 2), w(10, 1, 1), "بi" + basmala + "قAلa")).toEqual(["wrong_word 10:1:1"]);
    expect(recite(w(1, 6, 1), last(2, 3), w(2, 1, 1), "بi" + basmala + "قAلa")).toEqual(["wrong_word 2:1:1"]);
  });
});
