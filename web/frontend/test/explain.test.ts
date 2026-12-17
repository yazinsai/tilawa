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
