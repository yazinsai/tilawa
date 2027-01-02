import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createTracker, istiadhaEnd, loadReferenceIndex } from "../src/index.js";
import { normalizePhonemesForReference } from "../src/reference.js";
import type { PhraseAsset, ReferenceAsset } from "../src/index.js";

const asset = (name: string) => JSON.parse(readFileSync(new URL(`../assets/${name}`, import.meta.url), "utf8"));
const index = loadReferenceIndex(asset("ref-v6-45.json") as ReferenceAsset);
const phrases = asset("phrases-v1.json") as PhraseAsset;

const ayah = (surah: number, n: number) => {
  const words = index.words.filter((w) => w.surah === surah && w.ayah === n);
  return index.phonemes.slice(words[0].start, words.at(-1)!.end);
};
const opening = normalizePhonemesForReference(phrases.phrases.find((p) => p.name === "istiadha")!.p, index);
const verse = ayah(2, 177);
/** What `istiadhaEnd` says as the sounds arrive: the first non-zero answer. */
const settle = (text: string) => {
  for (let i = 1; i <= text.length; i++) {
    const end = istiadhaEnd(text.slice(0, i), index, phrases);
    if (end !== 0) return end;
  }
  return 0;
};

describe("the isti'adha before a recitation", () => {
  it("is found where it ends", () => {
    expect(Math.abs(settle(opening + verse)! - opening.length)).toBeLessThanOrEqual(1);
  });

  it("is found after a stray first sound and with a slip inside it", () => {
    const slipped = verse[0] + verse[1] + opening.slice(0, 5) + opening.slice(6);
    expect(Math.abs(settle(slipped + verse)! - (opening.length + 1))).toBeLessThanOrEqual(1);
  });

  it.each([[2, 177], [2, 255], [16, 98], [18, 10], [36, 12]])("is not heard in %i:%i", (s, a) => {
    expect(settle(ayah(s, a) + verse)).toBeNull();
  });
});

describe("nothing waits for it", () => {
  // The first lock comes no later with the phrases loaded than without.
  const firstLockAt = (text: string, withPhrases: boolean) => {
    const t = createTracker(index, { mode: "free", acquireMs: 250, ...(withPhrases && { phrases }) });
    for (const [i, p] of [...text].entries()) {
      const events = t.push({ inventory: index.inventoryId, frameMs: 40, phonemes: [{ p, start: i * 3, end: i * 3 + 1, conf: 0.95 }] });
      if (events.some((e) => e.type === "position" && e.state === "locked")) return i;
    }
    return null;
  };
  it.each([[2, 177], [2, 255], [18, 10], [36, 12], [67, 3]])("locks %i:%i as soon as without the phrases", (s, a) => {
    expect(firstLockAt(ayah(s, a), true)).toBe(firstLockAt(ayah(s, a), false));
  });
});
