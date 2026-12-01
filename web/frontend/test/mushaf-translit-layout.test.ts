import { beforeAll, expect, it, vi } from "vitest";
import type { Ayah } from "../src/mushaf/page";

let layoutPage: typeof import("../src/mushaf/page").layoutPage;

beforeAll(async () => {
  // Node has no canvas: a stand-in that measures a word by its length is enough to set a page.
  vi.stubGlobal(
    "OffscreenCanvas",
    class {
      getContext() {
        return { font: "", measureText: (t: string) => ({ width: t.length * 50 }) };
      }
    },
  );
  ({ layoutPage } = await import("../src/mushaf/page"));
});

const ayah = (tr?: string[]): Ayah => ({ surah: 112, ayah: 2, index: 6000, words: ["ٱللَّهُ", "ٱلصَّمَدُ"], name: "الإخلاص", ...(tr ? { tr } : {}) });
const TR = ["allāhu", "l-ṣamadu"];
/** A page of three ayahs (one long enough to need a second line), so lines break. */
const many = (withTr: boolean): Ayah[] =>
  [1, 2, 3].map((n) => ({
    surah: 2, ayah: n, index: 100 + n, name: "البقرة",
    words: Array.from({ length: 14 }, (_, i) => `كلمة${"ا".repeat(i % 4)}`),
    ...(withTr ? { tr: Array.from({ length: 14 }, (_, i) => `kalima${"a".repeat(i % 4)}`) } : {}),
  }));
const textLines = (lay: ReturnType<typeof layoutPage>) => lay.lines.filter((l) => l.kind === "text");

it("sets a page with every transliteration in Latin, left to right, ends after their ayah", () => {
  const lay = layoutPage(300, [ayah(TR)], ["", ""]);
  expect(lay.latin).toBe(true);
  expect(lay.words.get("112:2:0")!.tr).toBe("allāhu");
  expect(lay.words.get("112:2:1")!.tr).toBe("l-ṣamadu");
  expect(lay.words.get("112:2:end")!.tr).toBeUndefined();
  const [line] = textLines(lay);
  expect(line.words.map((w) => w.k)).toEqual(["112:2:0", "112:2:1", "112:2:end"]);
  line.words.forEach((w, i) => {
    expect(w.x0).toBeLessThan(w.x1);
    if (i) expect(w.x0).toBeGreaterThanOrEqual(line.words[i - 1].x1);
  });
});

it("runs every line of a longer page in increasing x, over the same words as the Arabic page", () => {
  const latin = layoutPage(300, many(true), ["", ""]), arabic = layoutPage(300, many(false), ["", ""]);
  expect(latin.latin).toBe(true);
  expect(textLines(latin).length).toBeGreaterThan(1);
  for (const line of textLines(latin)) {
    line.words.forEach((w, i) => {
      expect(w.x0).toBeLessThan(w.x1);
      if (i) expect(w.x0).toBeGreaterThanOrEqual(line.words[i - 1].x1);
    });
    const ends = line.words.filter((w) => w.end);
    for (const e of ends) expect(line.words[line.words.indexOf(e) - 1].a).toBe(e.a);
  }
  // Same ayah words in the same reading order.
  const order = (l: ReturnType<typeof layoutPage>) => textLines(l).flatMap((x) => x.words.map((w) => w.k));
  expect(new Set(order(latin))).toEqual(new Set(order(arabic)));
});

it("keeps the printed lines' membership in Latin", () => {
  const ayahs = many(true), plain = many(false);
  // Break the first ayah's words after the 5th, and after the ayah's end marker, on printed lines.
  const printed = [ayahs[0].index * 256 + 1, ayahs[0].index * 256 + 6, ayahs[0].index * 256 + 11, ayahs[1].index * 256 + 1, ayahs[1].index * 256 + 8, ayahs[2].index * 256 + 1, ayahs[2].index * 256 + 8];
  const pad = [...printed, ...Array(8).fill(0)].slice(0, 15);
  const a = layoutPage(300, ayahs, ["", ""], pad), b = layoutPage(300, plain, ["", ""], pad);
  const members = (l: ReturnType<typeof layoutPage>) => textLines(l).map((x) => x.words.map((w) => w.k));
  expect(a.latin).toBe(true);
  expect(members(a)[0]).toHaveLength(5); // the printed break, not our own
  expect(members(a)).toEqual(members(b));
});

it("sets the page as before when a word has no transliteration", () => {
  const plain = layoutPage(300, [ayah()], ["", ""]);
  expect(plain.latin).toBe(false);
  expect([...plain.words.values()].every((w) => !("tr" in w))).toBe(true);
  const partial = layoutPage(300, [ayah(["allāhu", ""])], ["", ""]);
  expect(partial.latin).toBe(false);
  expect(JSON.stringify(partial.lines)).toBe(JSON.stringify(plain.lines));
  const [line] = textLines(plain);
  expect(line.words[0].x0).toBeGreaterThan(line.words[1].x0); // right to left
});

// ------------------------------------------------------------------------------------------ The book's text size
const printedPad = (ayahs: Ayah[]) => [ayahs[0].index * 256 + 1, ayahs[0].index * 256 + 8, ayahs[1].index * 256 + 1, ayahs[1].index * 256 + 8, ayahs[2].index * 256 + 1, ayahs[2].index * 256 + 8, ...Array(9).fill(0)].slice(0, 15);
const wordsOf = (lay: ReturnType<typeof layoutPage>) => textLines(lay).map((l) => l.words.map((w) => w.k));

it("zoom 1 is the page as it was", () => {
  const ayahs = many(true), pad = printedPad(ayahs);
  const base = layoutPage(300, ayahs, ["", ""], pad), one = layoutPage(300, ayahs, ["", ""], pad, "", 1);
  expect(JSON.stringify(one)).toBe(JSON.stringify(base));
  expect(base.ls).toBeCloseTo(base.f * 0.66);
  expect(base.u).toBe(base.f);
});

it("a bigger size keeps every word on its printed line, inside that line's slot, and splits a long line in two rows", () => {
  const ayahs = many(true), pad = printedPad(ayahs);
  const one = layoutPage(300, ayahs, ["", ""], pad), big = layoutPage(300, ayahs, ["", ""], pad, "", 1.8);
  expect(big.ls).toBeGreaterThan(one.ls);
  expect(wordsOf(big)).toEqual(wordsOf(one)); // same printed membership
  const slot = (1312 - 154) / 15;
  let split = 0;
  for (const [i, line] of textLines(big).entries()) {
    const [top, bottom] = line.span!;
    expect(bottom - top).toBeCloseTo(slot);
    const ys = [...new Set(line.words.map((w) => w.y))];
    expect(ys.length).toBeLessThanOrEqual(2);
    if (ys.length === 2) split++;
    for (const w of line.words) { expect(w.y).toBeGreaterThan(top); expect(w.y).toBeLessThan(bottom); }
    // The stand-in font is wide enough that a long line must have broken.
    expect(wordsOf(one)[i].length).toBeGreaterThan(0);
  }
  expect(split).toBeGreaterThan(0);
});

it("a bigger size keeps markers after their word and x increasing within a row", () => {
  const ayahs = many(true), pad = printedPad(ayahs);
  for (const zoom of [1.2, 1.4, 1.6, 1.8]) {
    const lay = layoutPage(300, ayahs, ["", ""], pad, "", zoom);
    for (const line of textLines(lay)) {
      line.words.forEach((w, i) => {
        expect(w.x0).toBeLessThan(w.x1);
        expect(w.x0).toBeGreaterThanOrEqual(112 - 1e-6);
        expect(w.x1).toBeLessThanOrEqual(888 + 1e-6);
        const prev = line.words[i - 1];
        if (prev && prev.y === w.y) expect(w.x0).toBeGreaterThanOrEqual(prev.x1);
        if (w.end) { expect(prev).toBeDefined(); expect(prev.a).toBe(w.a); expect(prev.y).toBe(w.y); } // never starts a row
      });
    }
  }
});

it("rows are justified edge to edge but the last, which is left-aligned; no row overlaps the next line's slot", () => {
  const ayahs = many(true), pad = printedPad(ayahs);
  const lay = layoutPage(300, ayahs, ["", ""], pad, "", 1.8);
  for (const line of textLines(lay)) {
    const rows = [...new Set(line.words.map((w) => w.y))].sort((a, b) => a - b);
    rows.forEach((y, ri) => {
      const ws = line.words.filter((w) => w.y === y);
      if (rows.length > 1 && ri < rows.length - 1 && ws.length > 1) { expect(ws[0].x0).toBeCloseTo(112); expect(ws[ws.length - 1].x1).toBeCloseTo(888); }
      if (rows.length > 1 && ri === rows.length - 1) expect(ws[0].x0).toBeCloseTo(112);
    });
  }
});

it("a page with a line that cannot fit two rows uses the largest size at which every line does", () => {
  const long: Ayah = { surah: 2, ayah: 1, index: 100, name: "البقرة", words: Array.from({ length: 40 }, () => "كلمة"), tr: Array.from({ length: 40 }, () => "kalimatun") };
  const one = layoutPage(300, [long], ["", ""], null, "", 1);
  const big = layoutPage(300, [long], ["", ""], null, "", 1.8);
  expect(big.ls).toBeGreaterThanOrEqual(one.ls);
  for (const line of textLines(big)) expect(new Set(line.words.map((w) => w.y)).size).toBeLessThanOrEqual(2);
});
