import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createChecker, createTracker, loadReferenceIndex } from "../src/index.js";
import type { CheckerEvent, CheckerPolicy, DecodedPhoneme, PhraseAsset, ReferenceAssetV6 } from "../src/index.js";

const asset: ReferenceAssetV6 = JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8"));
const phrases: PhraseAsset = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8"));
const index = loadReferenceIndex(asset);
const spoken = (surah: number, ayah: number) => index.words.filter((w) => w.surah === surah && w.ayah === ayah && w.end > w.start);
const ref = ({ surah, ayah, word }: { surah: number; ayah: number; word: number }) => ({ surah, ayah, word });

/** Ayahs of `surah` recited in the order given, in a session declared for ayahs 1 to `to`. */
const recite = (surah: number, to: number, order: number[], policy: CheckerPolicy = { outOfOrder: true }, mode: "memorization" | "free" = "memorization") => {
  const passage = { from: ref(spoken(surah, 1)[0]), to: ref(spoken(surah, to).at(-1)!) };
  const declared = mode === "memorization" ? { passage } : {};
  const tracker = createTracker(index, { phrases, mode, ...declared });
  const checker = createChecker(index, { phrases, policy, ...declared });
  const phonemes: DecodedPhoneme[] = [];
  let frame = 0;
  for (const ayah of order) {
    const words = spoken(surah, ayah);
    for (const p of index.phonemes.slice(words[0].start, words.at(-1)!.end)) {
      phonemes.push({ p, start: frame, end: frame + 1, conf: 1 });
      frame += 3;
    }
    frame += 20;
  }
  const events: CheckerEvent[] = [];
  for (let i = 0; i < phonemes.length; i += 4) {
    const chunk = { inventory: index.inventoryId, frameMs: 20, phonemes: phonemes.slice(i, i + 4) };
    events.push(...checker.push(chunk, tracker.push(chunk)));
  }
  events.push(...checker.end(tracker.end()));
  return { events, mistakes: checker.mistakes() };
};
const flagged = (events: CheckerEvent[]) => events.filter((e) => e.outOfOrder);
const summary = (events: CheckerEvent[]) =>
  events.map((e) => `${e.state} ${e.errorClass} ${e.location.surah}:${e.location.ayah}:${e.location.word}${e.outOfOrder ? " out of order" : ""}`);

describe("ayahs recited in the wrong order", () => {
  for (const mode of ["memorization", "free"] as const) {
    it(`are told apart from a skip the reciter went back to fix (${mode})`, () => {
      const swapped = recite(1, 7, [1, 2, 3, 4, 6, 5, 7], undefined, mode).events;
      const fixed = recite(1, 7, [1, 2, 3, 4, 6, 5, 6, 7], undefined, mode).events;
      expect(summary(swapped).at(-1)).toBe("resolved skipped_passage 1:5:1 out of order");
      expect(new Set(swapped.map((e) => e.id)).size).toBe(1);
      expect(summary(fixed).at(-1)).toBe("resolved skipped_passage 1:5:1");
      expect(flagged(fixed)).toEqual([]);
    });
  }

  it("are found when several ayahs move", () => {
    expect(summary(flagged(recite(93, 11, [1, 2, 3, 6, 4, 5, 7, 8, 9]).events))).toEqual(["resolved skipped_passage 93:4:1 out of order"]);
    expect(flagged(recite(93, 11, [1, 2, 3, 6, 4, 5, 6, 7, 8, 9]).events)).toEqual([]);
  });

  it("are not claimed when the take ends before the reciter reads on", () => {
    expect(flagged(recite(1, 7, [1, 2, 3, 4, 6, 5]).events)).toEqual([]);
  });

  it("are listed once by mistakes(), and only when resolved mistakes count", () => {
    const order = [1, 2, 3, 4, 6, 5, 7];
    expect(recite(1, 7, order).mistakes).toEqual([]);
    expect(summary(recite(1, 7, order, { outOfOrder: true, countResolved: true }).mistakes)).toEqual(["resolved skipped_passage 1:5:1 out of order"]);
  });

  it("send nothing new without the option", () => {
    const { events } = recite(1, 7, [1, 2, 3, 4, 6, 5, 7], {});
    expect(events.at(-1)!.state).toBe("resolved");
    expect(events).toEqual(recite(1, 7, [1, 2, 3, 4, 6, 5, 7]).events.slice(0, -1));
  });
});

describe("a passage recited in order", () => {
  it("sends nothing", () => {
    for (const [surah, to] of [[1, 7], [93, 11], [112, 4]]) {
      expect(recite(surah, to, Array.from({ length: to }, (_, i) => i + 1)).events).toEqual([]);
    }
  });
});
