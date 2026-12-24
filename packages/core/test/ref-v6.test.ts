import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createChecker, createTracker, loadReferenceIndex, normalizePhonemesForReference } from "../src/index.js";
import type { PhraseAsset, ReferenceAssetV6 } from "../src/index.js";
import { subCost } from "../src/fuzzy.js";

const v6_45: ReferenceAssetV6 = JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8"));
const phrasesV1: PhraseAsset = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8"));
const idx45 = loadReferenceIndex(v6_45);

describe("ref-v6 clean-room loader", () => {
  it("loads tilawa-hafs-v6-45 without any `|` boundary token", () => {
    expect(idx45.version).toBe(v6_45.version);
    expect(idx45.inventoryId).toBe("tilawa-hafs-v6-45");
    expect(idx45.tokens.size + 1).toBe(45);
    expect(idx45.tokens.has("|")).toBe(false);
    expect(idx45.phonemes.includes("|")).toBe(false);
    expect([...idx45.tokens][0]).toBe("ء");
    for (const ch of idx45.tokens) {
      expect(ch.length).toBe(1);
      expect(ch.charCodeAt(0)).toBeLessThan(2048);
    }
    expect(idx45.capabilities).toEqual({
      legalVariants: true,
      occurrences: true,
      competingHypotheses: true,
      declaredFlankAnchor: true,
      prosodyHolds: true,
      boundaryToken: false,
    });
    expect(idx45.words.length).toBe(77_433);
    expect(idx45.holds).toBeDefined();
    expect(idx45.holds!.gem.length).toBe(idx45.phonemes.length);
    expect(idx45.holds!.nasal.length).toBe(idx45.phonemes.length);
    expect(idx45.holds!.madd.length).toBe(idx45.phonemes.length);
    expect(idx45.holds!.qalqalah_ctx.length).toBe(idx45.phonemes.length);
    expect(idx45.holds!.tafkheem_ctx.length).toBe(idx45.phonemes.length);
  });

  it("encodes simultaneous gemination and held ghunna on mushaddad nun/mim", () => {
    let overlapCount = 0;
    const { gem, nasal } = idx45.holds!;
    for (let i = 0; i < gem.length; i++) {
      if (gem[i] === "1" && nasal[i] === "1") overlapCount++;
    }
    expect(overlapCount).toBeGreaterThan(9_000);
  });

  it("folds v6 allophones at zero cost while penalizing true letter swaps", () => {
    expect(subCost("ɫ", "ل")).toBe(0);
    expect(subCost("ʀ", "ر")).toBe(0);
    expect(subCost("Q", "ق")).toBe(0);
    expect(subCost("T", "ط")).toBe(0);
    expect(subCost("B", "ب")).toBe(0);
    expect(subCost("J", "ج")).toBe(0);
    expect(subCost("D", "د")).toBe(0);
    expect(subCost("ق", "ك")).toBeGreaterThan(0);
    expect(subCost("ص", "س")).toBeGreaterThan(0);
    expect(subCost("ā", "a")).toBeLessThan(subCost("ā", "i"));
  });

  it("tracks and checks Al-Fatihah 1:1-1:3 on ref-v6-45 without any boundary token", () => {
    const tracker = createTracker(idx45);
    const checker = createChecker(idx45, { passage: { from: { surah: 1, ayah: 1, word: 1 }, to: { surah: 1, ayah: 7, word: 9 } } });
    const words1to3 = idx45.words.filter((w) => w.surah === 1 && w.ayah >= 1 && w.ayah <= 3);
    const phonemes = words1to3.flatMap((w) => [...idx45.phonemes.slice(w.start, w.end)]);
    const events: { type: string; state?: string }[] = [];
    let frame = 0;
    const step = 4;
    for (let i = 0; i < phonemes.length; i += step) {
      const slice = phonemes.slice(i, i + step).map((p, k) => ({ p, start: frame + k * 2, end: frame + k * 2 + 1, conf: 0.95 }));
      frame += slice.length * 2;
      const ev = { inventory: idx45.inventoryId, frameMs: 40, phonemes: slice };
      const tEvents = tracker.push(ev);
      const cEvents = checker.push(ev, tEvents);
      events.push(...tEvents, ...cEvents);
    }
    const locked = events.some((e) => e.type === "position" && e.state === "locked");
    const mistakes = events.filter((e) => e.type === "checker" && e.state === "confirmed");
    expect(locked).toBe(true);
    expect(mistakes.length).toBe(0);
  });

  it("normalizes phrases-v1 diacritics cleanly into ref-v6 tokens", () => {
    for (const ph of phrasesV1.phrases) {
      const norm = normalizePhonemesForReference(ph.p, idx45);
      expect(norm.length).toBeGreaterThan(2);
      for (const ch of norm) {
        expect(idx45.tokens.has(ch)).toBe(true);
      }
    }
    expect(normalizePhonemesForReference("ءَاامِۦۦن", idx45)).toBe("ءāمīن");
  });
});
