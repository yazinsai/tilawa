import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { HeadFrames, HeadsBuffer, PosteriorFrames, WORD_BOUNDARY, collapseHeld, ctcNll, loadReferenceIndex, mergeBoundaryIntoBlank, splitBoundaries } from "../src/index.js";
import type { ReferenceAsset, ReferenceAssetV3 } from "../src/index.js";
import { logAdd } from "../src/ctc.js";
import { UNIT, deletionCost, insertionCost, isHeld, subCost } from "../src/fuzzy.js";
import { isMaddLetter } from "../src/madd-drops.js";

const v2: ReferenceAsset = JSON.parse(readFileSync(new URL("../assets/ref-v2.json", import.meta.url), "utf8"));
const v3: ReferenceAssetV3 = JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8"));
const i2 = loadReferenceIndex(v2);
const i3 = loadReferenceIndex(v3);

describe("ref-v3 loader", () => {
  it("indexes the 38-id atomic inventory with `|` as id 1, outside the phonemes", () => {
    expect(i3.version).toBe("ref-v3");
    expect(i3.inventoryId).toBe("tilawa-atomic-v3");
    expect(i3.tokens.size + 1).toBe(38);
    expect([...i3.tokens][0]).toBe(WORD_BOUNDARY);
    expect(i3.boundary).toBe("|");
    expect(i3.phonemes.includes("|")).toBe(false);
    // 542,277 tokens in `p` (after 6-ayah ref-v3 fixes), 71,197 of them `|`.
    expect(i3.phonemes.length).toBe(542_277 - 71_197);
  });

  it("aligns 1:1 with ref-v2 words, with the per-word forms and aux metadata", () => {
    expect(i3.words.length).toBe(77_433);
    expect(i3.words.map((w) => [w.surah, w.ayah, w.word])).toEqual(i2.words.map((w) => [w.surah, w.ayah, w.word]));
    expect(i3.aux!.gem.length).toBe(i3.phonemes.length);
    expect(i3.aux!.madd.length).toBe(i3.phonemes.length);
    const word = (s: number, a: number, k: number) => i3.words.findIndex((w) => w.surah === s && w.ayah === a && w.word === k);
    const last = word(1, 1, 4);
    expect(i3.phonemes.slice(i3.words[last].start, i3.words[last].end)).toBe("رaحIم");
    // The ayah-final word joined to 1:2 (wasl), and its isolated form after a pause.
    expect(i3.waslForms![last]).toBe("رaحIمi");
    expect(i3.wordForms![last]).toEqual(expect.arrayContaining(["رaحIم", "رaحIمi", "ءaرaحIم"]));
    expect(i3.isolatedWordForms![last]).toBe("ءaرaحIم");
    // A mid-ayah word has a pausal form, a pausal madd class, and no wasl form.
    const mid = word(1, 2, 1);
    expect(i3.waqfForms![mid]).toEqual(["ءaلحaمد"]);
    expect(i3.waslForms![mid]).toBeUndefined();
    expect(i3.waqfMadd!.length).toBe(i3.words.length);
    expect(i3.waqfMadd![word(1, 1, 3)]).toBe(5);
    expect(i3.waqfMadd![word(2, 6, 4)]).toBe(7);
    // Shadda is factored into `gem`: لّ in ٱللَّهِ is one ل with gem=1.
    const allah = word(1, 1, 2);
    const at = i3.words[allah].start + [...i3.phonemes.slice(i3.words[allah].start)].indexOf("ل");
    expect(i3.aux!.gem[at]).toBe("1");
  });

  it("leaves ref-v2 exactly as before", () => {
    expect(i2.boundary).toBeUndefined();
    expect(i2.waqfForms).toBeUndefined();
    expect(i2.waqfMadd).toBeUndefined();
    expect(i2.aux).toBeUndefined();
    expect(Object.keys(i2)).toEqual(["version", "inventoryId", "tokens", "phonemes", "words", "wordForms", "isolatedWordForms", "wordText", "gramSize", "grams", "wordAt"]);
  });
});

describe("`|` -> blank merge", () => {
  it("is exact in log space, even where exp underflows", () => {
    // p_blank = e^-1000, p_| = e^-1001: a linear-space sum underflows to 0.
    const row = [-1000, -1001, Math.log(0.5), Math.log(0.5)];
    const m = mergeBoundaryIntoBlank(row, 1);
    expect(m[1]).toBe(-Infinity);
    expect(m[0]).toBeCloseTo(-1000 + Math.log1p(Math.exp(-1)), 12);
    expect(Math.log(Math.exp(-1000) + Math.exp(-1001))).toBe(-Infinity);
    expect(m[2]).toBeCloseTo(Math.log(0.5), 12);
  });

  it("renormalizes so a row sums to 1 in float64", () => {
    const raw = [0.3, 0.25, 0.2, 0.15, 0.1].map(Math.log).map((x) => Math.fround(x));
    const m = mergeBoundaryIntoBlank(raw, 1);
    let lse = -Infinity;
    for (const v of m) lse = logAdd(lse, v);
    expect(Math.abs(lse)).toBeLessThan(1e-15);
    expect(Math.exp(m[0])).toBeCloseTo(0.55, 6);
  });

  it("scores a label sequence without `|` as if every `|` frame were blank", () => {
    const rows = [[0.1, 0.6, 0.2, 0.1], [0.2, 0.1, 0.6, 0.1], [0.5, 0.4, 0.05, 0.05]].map((r) => r.map(Math.log));
    const merged = rows.map((r) => mergeBoundaryIntoBlank(r, 1));
    const after = ctcNll((f) => merged[f], [2], 0, 3);
    expect(after).toBeLessThan(ctcNll((f) => rows[f], [2], 0, 3));
    // Brute force over the 3-frame paths that collapse to [2], blank = blank + `|`.
    const b = [0.7, 0.3, 0.9], two = [0.2, 0.6, 0.05];
    const paths = ["2bb", "b2b", "bb2", "22b", "b22", "222"];
    const p = paths.reduce((sum, path) => sum + [...path].reduce((x, c, f) => x * (c === "b" ? b[f] : two[f]), 1), 0);
    expect(after).toBeCloseTo(-Math.log(p), 12);
  });

  it("applies to top-k rows when PosteriorFrames is given the boundary id, and only then", () => {
    const p = { k: 3, startFrame: 0, nFrames: 1, ids: [1, 0, 2], probs: [0.5, 0.3, 0.2] };
    const plain = new PosteriorFrames(3);
    plain.append(p);
    const merged = new PosteriorFrames(3, 1);
    merged.append(p);
    expect(plain.row(0)[0]).toBeCloseTo(Math.log(0.3), 12);
    expect(merged.row(0)[0]).toBeCloseTo(Math.log(0.8), 12);
    expect(merged.row(0)[1]).toBeCloseTo(Math.log(1e-6), 12);
  });
});

describe("boundary split and head buffers", () => {
  it("splits `|` out of decoded phonemes as boundary frames, and is a no-op without a boundary token", () => {
    const e = { inventory: "x", frameMs: 40, phonemes: [{ p: "ب", start: 0, end: 1, conf: 1 }, { p: "|", start: 3, end: 3, conf: 1 }, { p: "i", start: 5, end: 5, conf: 1 }] };
    const s = splitBoundaries(e, "|");
    expect(s.evidence.phonemes.map((p) => p.p)).toEqual(["ب", "i"]);
    expect(s.boundaries).toEqual([3]);
    expect(splitBoundaries(e, undefined).evidence).toBe(e);
  });

  it("rechunks multi-head rows by whole 40 ms frames, keeping their 20 ms rows", () => {
    const b = new HeadsBuffer();
    b.add({ startFrame: 10, nFrames: 3, vocab: 2, inter1: [0, 1, 2, 3, 4, 5], snr: [7, 8, 9], aux: { startFrame: 20, nFrames: 6, conf: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] } });
    const a = b.take(2)!;
    expect(a).toMatchObject({ startFrame: 10, nFrames: 2, inter1: [0, 1, 2, 3], snr: [7, 8], aux: { startFrame: 20, nFrames: 4, conf: [0.1, 0.2, 0.3, 0.4] } });
    const c = b.take(5)!;
    expect(c).toMatchObject({ startFrame: 12, nFrames: 1, inter1: [4, 5], snr: [9], aux: { startFrame: 24, nFrames: 2, conf: [0.5, 0.6] } });
    expect(b.take(1)).toBeNull();
  });

  it("reads conf / SNR stats over 40 ms spans and merges `|` in inter1 rows", () => {
    const h = new HeadFrames(1);
    h.append({ startFrame: 0, nFrames: 2, vocab: 3, inter1: [Math.log(0.2), Math.log(0.5), Math.log(0.3), Math.log(0.6), Math.log(0.1), Math.log(0.3)], snr: [10, 20], aux: { startFrame: 0, nFrames: 4, conf: [0.9, 0.8, 0.4, 0.5] } });
    expect(h.stats(0, 2)).toEqual({ confMean: 0.65, confMin: 0.4, snr: 15 });
    expect(Math.exp(h.inter1Row(0)![0])).toBeCloseTo(0.7, 12);
    expect(h.inter1Nll([2], 0, 2)).toBeCloseTo(ctcNll((f) => h.inter1Row(f)!, [2], 0, 2), 12);
    expect(h.inter1Nll([2], 0, 3)).toBeNull();
  });
});

describe("ref-v3 fuzzy alignment costs", () => {
  it("gives ref-v3 Latin vowels, madds and `|` boundary appropriate costs without altering ref-v2", () => {
    // ref-v3 short vowels (a/i/u) behave like ref-v2 short vowels (َ/ِ/ُ)
    expect(subCost("a", "i")).toBe(5);
    expect(subCost("i", "u")).toBe(5);
    expect(insertionCost("بa", 1, "i")).toBe(5);
    expect(deletionCost("بa", 1)).toBe(5);
    // ref-v3 long vowels are distinct from short vowels & each other (matching ref-v2 َ vs ا)
    expect(subCost("a", "A")).toBe(UNIT);
    expect(subCost("A", "I")).toBe(UNIT);
    // ref-v3 long vowels (A/I/U and symbol names aa/ii/uu) are held/madd tokens
    for (const m of ["A", "I", "U", "aa", "ii", "uu"]) {
      expect(isHeld(m)).toBe(true);
      expect(collapseHeld([m, m])).toEqual([m]);
    }
    for (const m of ["A", "I", "U"]) expect(isMaddLetter(m)).toBe(true);
    expect(insertionCost("لAه", 2, "A")).toBe(2);
    // Word boundary `|` has low indel cost and full sub cost against real phonemes
    expect(insertionCost("بa", 1, "|")).toBe(2);
    expect(deletionCost("ب|ل", 1)).toBe(2);
    expect(subCost("|", "|")).toBe(0);
    expect(subCost("|", "ب")).toBe(UNIT);
    // ref-v2 unchanged
    expect(subCost("َ", "ِ")).toBe(5);
    expect(subCost("ا", "ۦ")).toBe(UNIT);
    expect(subCost("ح", "ه")).toBe(5);
    expect(subCost("ب", "ت")).toBe(UNIT);
  });
});
