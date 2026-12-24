import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createTracker, loadReferenceIndex } from "../src/index.js";
import type { DecodedPhoneme, PhraseAsset, PositionEvent, ReferenceAssetV6, WordRef } from "../src/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const phrases = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8")) as PhraseAsset;
const key = (r: WordRef) => `${r.surah}:${r.ayah}:${r.word}`;
const word = (k: string) => index.words.find((x) => key(x) === k)!;
const text = (k: string) => index.phonemes.slice(word(k).start, word(k).end);
const surah = (s: number) => index.words.filter((x) => x.surah === s && x.end > x.start).map(key);

/** The locked events of a declared take of `passage` in which `said` is heard, word by word. */
function locks(passage: string[], said: string[], heardOpening: boolean, chunk = 1) {
  const tracker = createTracker(index, {
    mode: "memorization", phrases, acquireMs: 1000, passage: { from: word(passage[0]), to: word(passage.at(-1)!) }, refinements: { heardOpening },
  });
  const phonemes: DecodedPhoneme[] = [...said.join("")].map((p, i) => ({ p, start: i * 3, end: i * 3 + 1, conf: 0.99 }));
  const events = [];
  for (let i = 0; i < phonemes.length; i += chunk) events.push(...tracker.push({ inventory: index.inventoryId, frameMs: 40, phonemes: phonemes.slice(i, i + chunk) }));
  events.push(...tracker.end());
  return events.filter((e): e is PositionEvent => e.type === "position" && e.state === "locked");
}
const words = (events: PositionEvent[]) => events.map((e) => key(e.observed[0].word));
const without = (all: string[], k: string) => all.filter((x) => x !== k).map(text);

describe("refinements.heardOpening", () => {
  // Issue 68: وَمِن left out, and the page shows it on the ش of شَرِّ.
  it.each([["113:3:1", "113:3:2"], ["113:4:1", "113:4:2"], ["113:5:1", "113:5:2"], ["112:4:1", "112:4:2"]])("does not show %s, left out, on the first sounds of %s", (skipped) => {
    const all = surah(word(skipped).surah);
    for (const chunk of [1, 8]) {
      const off = words(locks(all, without(all, skipped), false, chunk));
      expect(off).toContain(skipped);
      // Every other word shows as it did.
      expect(words(locks(all, without(all, skipped), true, chunk))).toEqual(off.filter((k) => k !== skipped));
    }
  });

  it("does not show a word another one was said in place of, when none of its sounds was heard", () => {
    const all = surah(112).filter((k) => k.startsWith("112:1:"));
    const said = [...all.slice(0, 3).map(text), "بiسمi"];
    expect(words(locks(all, said, false))).toContain("112:1:4");
    expect(words(locks(all, said, true))).not.toContain("112:1:4");
  });

  it.each([1, 112, 113, 114])("changes nothing in surah %i heard as written", (s) => {
    const all = surah(s);
    expect(locks(all, all.map(text), true)).toEqual(locks(all, all.map(text), false));
  });

  it("shows a word whose first consonant was misheard on the first one heard", () => {
    const all = surah(113);
    const said = all.map(text);
    const at = all.indexOf("113:4:1");
    said[at] = `ف${said[at].slice(1)}`;
    const time = (on: boolean) => locks(all, said, on).find((e) => key(e.observed[0].word) === "113:4:1")!.timeMs;
    // وَمِن heard as فَمِن: on the م, two phonemes after the ف.
    expect(time(true)).toBe(time(false) + 2 * 3 * 40);
    expect(words(locks(all, said, true))).toEqual(words(locks(all, said, false)));
  });
});
