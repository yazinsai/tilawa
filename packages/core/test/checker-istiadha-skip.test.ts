import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { TRACKER_ACQUIRE_MS, createChecker, createTracker, loadReferenceIndex } from "../src/index.js";
import type { CheckerPolicy, PhraseAsset, ReferenceAssetV6, WordRef } from "../src/index.js";
import { fatihaMeta } from "../src/reference.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const phrases: PhraseAsset = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8"));
const spoken = (surah: number, ayah: number) => index.words.filter((x) => x.surah === surah && x.ayah === ayah && x.end > x.start);
const text = (surah: number, ayah: number) => index.phonemes.slice(spoken(surah, ayah)[0].start, spoken(surah, ayah).at(-1)!.end);

/** Isti'adha as Tilawa-v3 full decoded it before 72:1, after a few stray sounds, rewritten in the v6 alphabet. */
const STRAY = "مaʀaم";
const ISTIADHA = "ءaعūذuبiلāهiمiنaشaيطāنiʀaجīمi";
const { basmala } = fatihaMeta(index);

/** Says each part, a pause after it, in a session that declared the passage. One phoneme per push. */
const say = (surah: number, from: number, to: number, parts: string[], policy: CheckerPolicy = {}) => {
  const ref = ({ surah, ayah, word }: WordRef): WordRef => ({ surah, ayah, word });
  const passage = { from: ref(spoken(surah, from)[0]), to: ref(spoken(surah, to).at(-1)!) };
  const tracker = createTracker(index, { mode: "memorization", phrases, acquireMs: TRACKER_ACQUIRE_MS, passage });
  const checker = createChecker(index, { phrases, passage, policy });
  const live: string[] = [];
  const all: string[] = [];
  const read = (events: ReturnType<typeof checker.push>, ...into: string[][]) => {
    for (const e of events) if (e.state === "confirmed") for (const xs of into) xs.push(`${e.errorClass} ${e.location.surah}:${e.location.ayah}:${e.location.word}`);
  };
  let frame = 10;
  for (const part of parts) {
    for (const p of part) {
      const chunk = { frameMs: 40, inventory: index.inventoryId, phonemes: [{ p, start: frame, end: frame + 1, conf: 0.95 }] };
      read(checker.push(chunk, tracker.push(chunk)), live, all);
      frame += 3;
    }
    frame += 25;
  }
  read(checker.end(tracker.end()), all);
  return { live, all };
};

describe("isti'adha before a declared passage", () => {
  const ayahs = (surah: number, ...xs: number[]) => xs.map((a) => text(surah, a));

  // أعوذ بالله من fits 72:1 and then 72:3, two ayahs on, long before the tracker locks.
  it("is not confirmed as a skipped passage", () => {
    expect(say(72, 1, 3, [STRAY, ISTIADHA, basmala, ...ayahs(72, 1, 2, 3)]).all).toEqual([]);
    expect(say(58, 1, 4, [STRAY, ISTIADHA, basmala, ...ayahs(58, 1, 2)]).all).toEqual([]);
    expect(say(27, 90, 93, [ISTIADHA, ...ayahs(27, 90, 91)]).all).toEqual([]);
  });

  it("still lets a real skip after it be confirmed two ayahs later", () => {
    expect(say(72, 1, 6, [STRAY, ISTIADHA, basmala, ...ayahs(72, 1, 3, 4, 5, 6)]).live).toEqual(["skipped_passage 72:2:1"]);
  });
});
