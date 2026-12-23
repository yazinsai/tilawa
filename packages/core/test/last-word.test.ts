import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createChecker, createTracker, loadReferenceIndex } from "../src/index.js";
import type { CheckerEvent, CheckerPolicy, DecodedPhoneme, PhraseAsset, PositionEvent, ReferenceAssetV3, WordRef } from "../src/index.js";
import { withPosteriors } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3);
const phrases = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8")) as PhraseAsset;
const key = (r: WordRef) => `${r.surah}:${r.ayah}:${r.word}`;
const word = (k: string) => index.words.find((x) => key(x) === k)!;
const text = (k: string) => index.phonemes.slice(word(k).start, word(k).end);
const ayah = (surah: number, a: number) => index.words.filter((x) => x.surah === surah && x.ayah === a).map(key);

/** A declared take of `from`..`to` in which `said` is heard, word by word, as a v3 listener decodes it. */
function take(from: string, to: string, said: string[], o: { policy?: CheckerPolicy; chunk?: number; conf?: number } = {}) {
  const passage = { from: word(from), to: word(to) };
  const tracker = createTracker(index, { mode: "memorization", phrases, acquireMs: 1000, passage });
  const checker = createChecker(index, { phrases, passage, policy: { judgeLastWord: true, ...o.policy } });
  const phonemes: DecodedPhoneme[] = [];
  said.forEach((w, i) => {
    // The last word at `conf`, the rest heard surely.
    for (const p of w) phonemes.push({ p, start: phonemes.length * 3, end: phonemes.length * 3 + 1, conf: i === said.length - 1 ? (o.conf ?? 0.99) : 0.99 });
    if (i + 1 < said.length) phonemes.push({ p: "|", start: phonemes.length * 3, end: phonemes.length * 3 + 1, conf: 0.99 });
  });
  const events: CheckerEvent[] = [];
  const locked: string[] = [];
  const note = (p: ReturnType<typeof tracker.push>) => {
    for (const e of p) if (e.type === "position" && e.state === "locked") locked.push(key((e as PositionEvent).observed[0].word));
    return p;
  };
  const size = o.chunk ?? 1;
  for (let i = 0; i < phonemes.length; i += size) {
    const e = withPosteriors(index, { inventory: index.inventoryId, frameMs: 40, phonemes: phonemes.slice(i, i + size) });
    events.push(...checker.push(e, note(tracker.push({ ...e, posteriors: undefined }))));
  }
  const end = tracker.end();
  events.push(...checker.end(note(end)));
  return { events, locked, mistakes: checker.mistakes().map((m) => `${m.errorClass} ${key(m.location)}`) };
}

const basmala = ayah(1, 1).map(text);
const fatiha = [1, 2, 3, 4, 5, 6, 7].flatMap((a) => ayah(1, a));

describe("the last word of a declared passage", () => {
  // Issue 87: the tracker locks 1:1:4 on the opening it shares with the word said, and no word follows to judge it.
  it.each([["1:1:3", "ar-rahman"], ["1:1:2", "Allah"], ["1:1:1", "bismi"]])("is a wrong word when %s (%s) is said in its place", (said) => {
    for (const chunk of [1, 3, 8]) {
      const off = take("1:1:1", "1:1:4", [...basmala.slice(0, 3), text(said)], { chunk, policy: { judgeLastWord: false } });
      expect(off.locked).toContain("1:1:4");
      expect(off.mistakes).toEqual([]);
      const on = take("1:1:1", "1:1:4", [...basmala.slice(0, 3), text(said)], { chunk });
      expect(on.mistakes).toEqual(["wrong_word 1:1:4"]);
      expect(on.events.at(-1)).toMatchObject({ state: "confirmed", observed: text(said) });
    }
  });

  it("ends uncertain when the word heard there is unclear", () => {
    const { events, mistakes } = take("1:1:1", "1:1:4", [...basmala.slice(0, 3), text("1:1:2")], { conf: 0.4 });
    expect(mistakes).toEqual([]);
    expect(events.at(-1)).toMatchObject({ state: "uncertain", errorClass: "wrong_word" });
  });

  it("is not judged when the end cuts it short, nor when it is said right after a repeat or a slip", () => {
    const last = basmala[3];
    for (let n = 0; n <= last.length; n++) expect(take("1:1:1", "1:1:4", [...basmala.slice(0, 3), last.slice(0, n)].filter(Boolean)).mistakes).toEqual([]);
    expect(take("1:1:1", "1:1:4", [...basmala.slice(0, 3), basmala[2], last]).mistakes).toEqual([]);
    expect(take("1:1:1", "1:1:4", [...basmala.slice(0, 3), basmala[2], last.slice(0, 4)]).mistakes).toEqual([]);
    expect(take("1:1:1", "1:1:4", [...basmala.slice(0, 3), text("1:1:2"), last]).mistakes).toEqual([]);
  });
});

describe("a take that ends just after a word left out", () => {
  const upTo = (surah: number, ayahs: number, skipped: string, next: string) => {
    const all = Array.from({ length: ayahs }, (_, i) => ayah(surah, i + 1)).flat();
    return { from: all[0], to: all.at(-1)!, said: [...all.slice(0, all.indexOf(skipped)), next].map(text) };
  };

  // Issue 68: the tracker locks the word left out on a sound of the word after it, and the take ends there.
  it.each([["112:1:4", "112:2:1", 112, 4], ["113:4:1", "113:4:2", 113, 5], ["114:3:1", "114:3:2", 114, 6]] as const)("reports %s left out before %s", (skipped, next, surah, ayahs) => {
    const { from, to, said } = upTo(surah, ayahs, skipped, next);
    for (const chunk of [1, 8]) {
      const off = take(from, to, said, { chunk, policy: { judgeLastWord: false } });
      expect(off.locked).toContain(skipped);
      expect(off.mistakes).toEqual([]);
      expect(take(from, to, said, { chunk }).mistakes).toEqual([`omitted_word ${skipped}`]);
    }
  });
});

describe("a take that ends early, recited right", () => {
  it("has no mistake wherever it stops", { timeout: 60_000 }, () => {
    for (let n = 2; n <= fatiha.length; n++) {
      const said = fatiha.slice(0, n).map(text);
      expect([n, take("1:1:1", "1:7:9", said, { chunk: 8 }).mistakes]).toEqual([n, []]);
      said.push(said.pop()!.slice(0, 3));
      expect([n, "cut", take("1:1:1", "1:7:9", said, { chunk: 8 }).mistakes]).toEqual([n, "cut", []]);
    }
  });

  it("does not judge other speech after an ayah's end as the next ayah's first word", () => {
    // صدق الله العظيم, said to close the recitation.
    const said = [...ayah(1, 1), ...ayah(1, 2)].map(text);
    expect(take("1:1:1", "1:7:9", [...said, "صaدaقa", "لAهu", "لعaظIم"]).mistakes).toEqual([]);
  });
});
