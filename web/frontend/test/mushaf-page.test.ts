// The mushaf's lines: the printed page's breaks (public/mushaf.json), filled edge to edge without drawing letters out.
import { readFileSync } from "node:fs";
import { expect, test, vi } from "vitest";

vi.stubGlobal("document", { createElement: () => ({ getContext: () => ({}) }) });
const { fitLine } = await import("../src/mushaf/page");
const { splitDisplayWords } = await import("../src/lib/quran-words");
const json = (path: string) => JSON.parse(readFileSync(new URL(`../public/${path}`, import.meta.url), "utf8"));

test("a line is filled exactly, whether its words run short or long", () => {
  for (const words of [400, 600, 700, 900]) {
    const { sx, gap } = fitLine(words, 9, 46.5, 744);
    expect(words * sx + gap * 9).toBeCloseTo(744);
    expect(sx).toBeLessThanOrEqual(1.05);
    expect(gap).toBeGreaterThanOrEqual(0.12 * 46.5 - 1e-9);
  }
});

test("every printed line starts on one of our words, in order, and every page on an ayah", () => {
  const { pages, lines } = json("mushaf.json") as { pages: number[]; lines: number[][] }, quran = json("quran.json");
  let last = 0;
  lines.forEach((page, p) => {
    const codes = page.filter(Boolean).map(Math.abs);
    expect(codes[0]).toBe(pages[p] * 256 + 1);
    for (const c of codes) {
      expect(c).toBeGreaterThan(last);
      last = c;
      const v = quran[Math.floor(c / 256)], word = c % 256;
      if (word !== 255) expect(word).toBeLessThanOrEqual(splitDisplayWords(v.text_uthmani, v.surah, v.ayah).length);
    }
  });
});
