import { afterEach, expect, it, vi } from "vitest";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

it.each(["en", "ar"])("distinguishes missing vowels from swaps in %s", async (lang) => {
  vi.stubGlobal("document", { documentElement: { lang } });
  const { EXPLAIN, noteText } = await import("../src/lib/explain");
  const word = { errorClass: "short_vowel", expected: "كaتaبa" } as const;
  expect(noteText({ ...word, observed: "كaتبa" })).toContain(lang === "ar" ? "سقطت" : "missing");
  expect(noteText({ ...word, observed: "كaتiبa" })).toBe(EXPLAIN.short_vowel.text);
  expect(noteText(word)).toBe(EXPLAIN.short_vowel.text);
});

it.each(["en", "ar"])("gives the madd target in the direction of the correction in %s", async (lang) => {
  vi.stubGlobal("document", { documentElement: { lang } });
  const { EXPLAIN, noteText } = await import("../src/lib/explain");
  const word = { errorClass: "madd_natural" } as const;
  const madd = { rule: "muttasil", held: 1.3, direction: "short", expected: { min: 4, max: 5 } } as const;
  const short = noteText({ ...word, madd });
  expect(short).toContain(lang === "ar" ? "على الأقل" : "at least");
  expect(short).toContain("4");
  expect(short).not.toContain("1.3");
  const long = noteText({ ...word, madd: { ...madd, direction: "long", held: 7 } });
  expect(long).toContain(lang === "ar" ? "على الأكثر" : "at most");
  expect(long).toContain("5");
  const fixed = noteText({ ...word, madd: { ...madd, rule: "lazim", expected: { min: 6, max: 6 } } });
  expect(fixed).toContain("6");
  expect(fixed).not.toContain(lang === "ar" ? "على الأقل" : "at least");
  const paused = noteText({ ...word, madd: { ...madd, rule: "aarid", expected: { min: 2, max: 6 } } });
  expect(paused).toContain(lang === "ar" ? "حركتين" : "2 counts");
  expect(noteText(word)).toBe(EXPLAIN.madd_natural.text);
});
