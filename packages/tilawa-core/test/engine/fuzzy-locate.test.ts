import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createTracker, loadReferenceIndex } from "../../src/engine/index.js";
import type { PhonemeEvidence, PositionEvent, ReferenceAssetV6, WordRef } from "../../src/engine/index.js";
import { finalPosition, replay, syntheticFixture } from "../fixtures/synthetic.js";
import type { Edit } from "../fixtures/synthetic.js";

const asset: ReferenceAssetV6 = JSON.parse(readFileSync(new URL("../../assets/ref-v6-45.json", import.meta.url), "utf8"));
const index = loadReferenceIndex(asset);
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const ayah = (s: number, a: number) => {
  const ws = index.words.filter((x) => x.surah === s && x.ayah === a);
  return { p: index.phonemes.slice(ws[0].start, ws.at(-1)!.end) };
};

function locate(from: WordRef, to: WordRef, edits: Edit[]) {
  const final = finalPosition(replay(index, syntheticFixture(index, { id: "t", from, to, edits }), { trace: true }))!;
  return { final, top: final.observed[0], path: final.trace!.path! };
}

describe("fuzzy locate", () => {
  // 100:6 in ref-v6-45 ends "لaكaنūD"; shortening ū→u costs half a plain consonant deletion.
  const madd = ayah(100, 6).p.lastIndexOf("ū");
  const consonant = ayah(100, 6).p.lastIndexOf("ك");
  const whole = [w(100, 6, 1), w(100, 6, 4)] as const;

  it("charges a vowel-length change less than a consonant deletion but counts both in the PER", () => {
    const shortened = locate(...whole, [{ kind: "sub", at: madd, to: "u" }]);
    const dropped = locate(...whole, [{ kind: "del", at: consonant, count: 1 }]);
    for (const r of [shortened, dropped]) {
      expect(r.final.state).toBe("locked");
      expect(r.top.span).toEqual({ start: whole[0], end: whole[1] });
    }
    expect(shortened.top.cost).toBeGreaterThan(0);
    expect(shortened.top.cost).toBeLessThan(dropped.top.cost);
    expect(shortened.top.per).toBeGreaterThan(0);
    for (const r of [shortened, dropped]) expect(r.path.filter((o) => o.op !== "match")).toHaveLength(1);
  });

  it("charges a madd extension cheaply but still counts it in the PER", () => {
    const extended = locate(...whole, [{ kind: "ins", at: madd, text: "ū" }]);
    const inserted = locate(...whole, [{ kind: "ins", at: madd, text: "ك" }]);
    expect(extended.top.cost).toBeLessThan(inserted.top.cost);
    expect(extended.top.per).toBe(inserted.top.per);
    expect(extended.path.filter((o) => o.op === "ins")).toEqual([expect.objectContaining({ obs: "ū" })]);
  });

  it("treats concealed nasal allophone ŋ and plain ن as equivalent in tracking cost", () => {
    const ghunna = ayah(100, 6).p.indexOf("ŋ");
    const replaced = locate(...whole, [{ kind: "sub", at: ghunna, to: "ن" }]);
    const dropped = locate(...whole, [{ kind: "del", at: consonant, count: 1 }]);
    expect(replaced.top.cost).toBeLessThan(dropped.top.cost);
  });

  it("locates 100:1 with ض→د, reporting a nonzero PER and the substitution in the edit path", () => {
    const at = ayah(100, 1).p.indexOf("ض");
    const r = locate(w(100, 1, 1), w(100, 1, 2), [{ kind: "sub", at, to: "د" }]);
    expect(r.final.state).toBe("locked");
    expect(r.top.span).toEqual({ start: w(100, 1, 1), end: w(100, 1, 2) });
    expect(r.top.per).toBeGreaterThan(0);
    expect(r.path.filter((o) => o.op !== "match")).toEqual([{ op: "sub", ref: "ض", obs: "د", refAt: at, obsAt: at }]);
  });

  it("exposes alignment cost and PER as separate fields", () => {
    const { top } = locate(w(100, 1, 1), w(100, 1, 2), [{ kind: "sub", at: ayah(100, 1).p.indexOf("ض"), to: "د" }]);
    expect(top).toHaveProperty("cost");
    expect(top).toHaveProperty("per");
    expect(top.cost).not.toBe(top.per);
  });

  it("locates a clip cut mid-word to the word it starts inside", () => {
    const { final, top } = locate(w(2, 255, 3), w(2, 255, 12), [{ kind: "del", at: 0, count: 2 }]);
    expect(final.state).toBe("locked");
    expect(top.span).toEqual({ start: w(2, 255, 3), end: w(2, 255, 12) });
    expect(top.per).toBe(0);
  });
});

const evidence = (text: string, conf: (i: number) => number = () => 0.99): PhonemeEvidence => ({
  inventory: index.inventoryId,
  frameMs: 20,
  phonemes: [...text].map((p, i) => ({ p, start: i * 3, end: i * 3 + 1, conf: conf(i) })),
});
const textOf = (from: WordRef, to: WordRef) => {
  const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;
  return index.phonemes.slice(find(from).start, find(to).end);
};
const run = (e: PhonemeEvidence) => {
  const t = createTracker(index, { trace: true });
  t.push(e);
  return t.end().at(-1) as PositionEvent;
};

describe("clip edges", () => {
  it("drops low-confidence leading phonemes instead of stretching the span backwards", () => {
    const junk = "قuزiغ";
    const e = run(evidence(junk + textOf(w(100, 1, 1), w(100, 1, 2)), (i) => (i < junk.length ? 0.2 : 0.99)));
    expect(e.state).toBe("locked");
    expect(e.observed[0].span).toEqual({ start: w(100, 1, 1), end: w(100, 1, 2) });
    expect(e.observed[0].per).toBeGreaterThan(0);
    expect(e.trace!.path!.slice(0, junk.length).every((o) => o.op === "ins")).toBe(true);
  });

  it("keeps confident leading speech as part of the span", () => {
    const e = run(evidence(textOf(w(99, 8, 6), w(100, 1, 2))));
    expect(e.observed[0].span).toEqual({ start: w(99, 8, 6), end: w(100, 1, 2) });
  });

  it("locates the passage after a leading basmala and flags the prefix", () => {
    const e = run(evidence(textOf(w(1, 1, 1), w(1, 1, 4)) + textOf(w(100, 1, 1), w(100, 2, 2))));
    expect(e.state).toBe("locked");
    expect(e.observed[0]).toMatchObject({ span: { start: w(100, 1, 1), end: w(100, 2, 2) }, per: 0, prefix: "basmala" });
  });

  it("still reads the basmala of al-Fatiha as 1:1", () => {
    const e = run(evidence(textOf(w(1, 1, 1), w(1, 2, 4))));
    expect(e.state).toBe("locked");
    expect(e.observed[0].span).toEqual({ start: w(1, 1, 1), end: w(1, 2, 4) });
    expect(e.observed[0].prefix).toBeUndefined();
  });
});
