import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createTracker, loadReferenceIndex } from "../src/index.js";
import type { DecodedPhoneme, PositionEvent, ReferenceAsset, TrackerOptions } from "../src/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAsset);

/** An ayah's phonemes as recited cleanly. */
const ayah = (surah: number, n: number) => {
  const words = index.words.filter((w) => w.surah === surah && w.ayah === n);
  return [...index.phonemes.slice(words[0].start, words.at(-1)!.end)];
};
const recite = (text: string[], priorRange?: TrackerOptions["priorRange"]) => {
  const t = createTracker(index, { mode: "free", acquireMs: 250, priorRange });
  const phonemes: DecodedPhoneme[] = text.map((p, i) => ({ p, start: i * 3, end: i * 3 + 1, conf: 0.95 }));
  const events = phonemes.flatMap((ph) => t.push({ inventory: index.inventoryId, frameMs: 40, phonemes: [ph] }));
  return [...events, ...t.end()].filter((e): e is PositionEvent => e.type === "position");
};
const range = (surah: number, from: number, to: number) => ({ ranges: [{ from: { surah, ayah: from }, to: { surah, ayah: to } }], weight: 1 });
const at = (e: PositionEvent) => `${e.observed[0].word.surah}:${e.observed[0].word.ayah}`;

// 23:5-8 is 70:29-32 word for word. 23:9 and 70:33 go on differently.
describe("identical ayahs with a page open", () => {
  const shared = ayah(23, 8);

  it("locks on the copy on the open page", () => {
    const locks = recite(shared, range(70, 11, 39)).filter((e) => e.state === "locked");
    expect(locks.length).toBeGreaterThan(0);
    expect(new Set(locks.map(at))).toEqual(new Set(["70:32"]));
  });

  it("stays when the reader goes on as the open page does", () => {
    const locks = recite([...shared, ...ayah(70, 33)], range(70, 11, 39)).filter((e) => e.state === "locked");
    expect(at(locks.at(-1)!)).toBe("70:33");
    expect(locks.some((e) => e.relocated?.copy)).toBe(false);
  });

  it("moves to the other copy once the reader goes on as it does", () => {
    const events = recite([...shared, ...ayah(23, 9)], range(70, 11, 39));
    const move = events.find((e) => e.relocated?.copy);
    expect(move && at(move)).toBe("23:9");
    expect(at(events.filter((e) => e.state === "locked").at(-1)!)).toBe("23:9");
  });

  it("still waits without a page", () => {
    expect(recite(shared).some((e) => e.state === "locked")).toBe(false);
  });
});
