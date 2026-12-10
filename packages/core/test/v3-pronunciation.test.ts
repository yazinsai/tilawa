import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  HeadFrames, MAKHARIJ_TABLE, createChecker, createTracker, loadReferenceIndex, scoreArticulatorySite, scoreDurationSlip,
  scorePhonemeSlip,
} from "../src/index.js";
import type { CheckerEvent, CheckerOptions, DecodedPhoneme, DurationRatio, MultiHeadPosteriors, PhonemeEvidence, ReferenceAssetV3, WordRef } from "../src/index.js";
import { syntheticFixture, withPosteriors } from "../src/fixtures/index.js";
import type { Edit } from "../src/fixtures/index.js";

const i3 = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3);
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => i3.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;
const text = (r: WordRef) => i3.phonemes.slice(find(r).start, find(r).end);

/** 20 ms rows of one 3-class head, the same row on every frame. */
const rows3 = (n: number, row: [number, number, number]) => Array.from({ length: n }, () => row).flat();

describe("pronunciation scorers", () => {
  const slip = (expected: string, heard: string, llr = 8, conf = 0.9) => scorePhonemeSlip({ expected, heard, llrFinal: llr, llrInter1: llr, conf });

  it("names every makharij pair both ways, and short-vowel swaps", () => {
    const cases: [string, string, string][] = [
      ["ق", "ك", "consonant_qaf_kaf"], ["ص", "س", "consonant_sad_sin"], ["ض", "د", "consonant_dad_dal"],
      ["ط", "ت", "consonant_ta_ta"], ["ح", "ه", "consonant_h_ha"], ["ع", "ء", "consonant_ain_hamza"],
      ["ذ", "ز", "consonant_dhal_zay"], ["ذ", "د", "consonant_dhal_zay"], ["ز", "د", "consonant_dhal_zay"],
      ["ث", "س", "consonant_tha_sin"], ["ث", "ت", "consonant_tha_sin"], ["س", "ت", "consonant_tha_sin"],
      ["a", "i", "short_vowel"], ["u", "a", "short_vowel"],
    ];
    for (const [a, b, cls] of cases) {
      expect(slip(`ب${a}ل`, `ب${b}ل`)).toMatchObject({ errorClass: cls, state: "confirmed", expected: `ب${a}ل`, observed: `ب${b}ل` });
      expect(slip(`ب${b}ل`, `ب${a}ل`)?.errorClass).toBe(cls);
    }
    expect(MAKHARIJ_TABLE.length).toBe(9);
  });

  it("ignores pairs outside the table, two slips in a word, and changes in length", () => {
    expect(slip("بقل", "بمل")).toBeNull();
    expect(slip("قaل", "كiل")).toBeNull();
    expect(slip("قAل", "قaل")).toBeNull();
    expect(slip("قال", "قل")).toBeNull();
  });

  it("needs both heads to hear the slip, and the written sound to fit worse", () => {
    expect(slip("قal", "كal", -3)).toBeNull();
    expect(scorePhonemeSlip({ expected: "قa", heard: "كa", llrFinal: 12, llrInter1: 0.5, conf: 0.9 })).toMatchObject({ state: "uncertain" });
    expect(scorePhonemeSlip({ expected: "قa", heard: "كa", llrFinal: 5, llrInter1: null, conf: 0.9 })).toMatchObject({ state: "confirmed", score: 5 });
    expect(scorePhonemeSlip({ expected: "قa", heard: "كa", llrFinal: 3, llrInter1: null, conf: 0.9 })).toMatchObject({ state: "uncertain" });
  });

  it("downgrades every finding on noisy frames to uncertain", () => {
    expect(slip("قa", "كa", 20, 0.3)).toMatchObject({ errorClass: "consonant_qaf_kaf", state: "uncertain", confidence: 0.3 });
    expect(scorePhonemeSlip({ expected: "قa", heard: "كa", llrFinal: 20, llrInter1: 20 })?.state).toBe("uncertain");
    const madd: DurationRatio = { kind: "madd", ref: 0, token: 1, from: 0, to: 2, frames: 2, ratio: 1, maddClass: 3 };
    expect(scoreDurationSlip(madd, 0.9)?.state).toBe("confirmed");
    expect(scoreDurationSlip(madd, 0.2)?.state).toBe("uncertain");
    expect(scoreDurationSlip(madd, undefined)?.state).toBe("uncertain");
  });

  it("flags only an obligatory long madd held no longer than a madd tabii", () => {
    const madd = (maddClass: number, ratio: number, cfg = {}) =>
      scoreDurationSlip({ kind: "madd", ref: 0, token: 1, from: 0, to: 2, frames: 2, ratio, maddClass }, 0.9, cfg);
    expect(madd(3, 1)).toMatchObject({ errorClass: "madd_natural", state: "confirmed", score: 1 });
    expect(madd(3, 2)).toBeNull();
    expect(madd(4, 1.2)?.errorClass).toBe("madd_natural");
    expect(madd(4, 3)).toBeNull();
    expect(madd(7, 1)?.errorClass).toBe("madd_natural");
    // Every length an optional madd permits passes, and no madd is judged too long.
    for (const c of [1, 2, 5, 6]) for (const r of [0.2, 1, 9]) expect(madd(c, r)).toBeNull();
    expect(madd(3, 20)).toBeNull();
    expect(madd(0, 1)).toBeNull();
    expect(madd(3, 1.4, { maddShort: 1.5 })?.errorClass).toBe("madd_natural");
    expect(madd(2, 1, { maddHarakat: { 2: { min: 4, max: 5 } } })?.errorClass).toBe("madd_natural");
  });

  it("finds a dropped shadda only where the gem head and the length both miss it", () => {
    const gem = (gemProb: number | undefined, ratio: number) => scoreDurationSlip({ kind: "gem", ref: 0, token: 1, from: 0, to: 2, frames: 2, ratio, gemProb }, 0.9);
    expect(gem(0.1, 0.6)).toMatchObject({ errorClass: "missing_shadda", state: "confirmed" });
    expect(gem(0.1, 1.6)).toBeNull();
    expect(gem(0.8, 0.6)).toBeNull();
    expect(gem(undefined, 0.6)).toBeNull();
    expect(scoreDurationSlip({ kind: "short", ref: 0, token: 1, from: 0, to: 2, frames: 2, ratio: 0.1 }, 0.9)).toBeNull();
  });

  it("scores tafkheem, ghunna and qalqalah sites against their expected class", () => {
    const h = new HeadFrames();
    h.append({
      startFrame: 0, nFrames: 4, vocab: 2,
      aux: {
        startFrame: 0, nFrames: 8, conf: [...Array(4).fill(0.9), ...Array(4).fill(0.2)],
        tafkheem: [...rows3(4, [0.8, 0.1, 0.1]), ...rows3(4, [0.1, 0.1, 0.8])],
        ghunna: rows3(8, [0.85, 0.1, 0.05]),
        qalqalah: rows3(8, [0.05, 0.9, 0.05]),
      },
    });
    expect(scoreArticulatorySite(h, "tafkheem", 2, 0, 4)).toMatchObject({ errorClass: "tafkheem", state: "confirmed", expected: "mofakham", observed: "moraqaq" });
    expect(scoreArticulatorySite(h, "tafkheem", 0, 0, 4)).toBeNull();
    // Heavy where it should be, on noisy frames: nothing to report.
    expect(scoreArticulatorySite(h, "tafkheem", 2, 4, 8)).toBeNull();
    expect(scoreArticulatorySite(h, "tafkheem", 0, 4, 8)).toMatchObject({ state: "uncertain", observed: "mofakham" });
    expect(scoreArticulatorySite(h, "ghunna", 2, 0, 4)).toMatchObject({ errorClass: "ghunna", expected: "held", observed: "none" });
    expect(scoreArticulatorySite(h, "qalqalah", 1, 0, 4)).toBeNull();
    expect(scoreArticulatorySite(h, "qalqalah", 2, 0, 4)).toMatchObject({ errorClass: "qalqalah", expected: "kubra", observed: "sughra" });
    expect(scoreArticulatorySite(h, "qalqalah", 2, 6, 12)).toBeNull();
  });
});

describe("the checker's Pronunciation Mode", () => {
  const from = w(2, 255, 1), to = w(2, 255, 12);
  const base = find(from).start;
  /** `|` before every word after the first, as a v3 listener decodes it. */
  const boundaries: Edit[] = i3.words.filter((x) => x.start > base && x.start < find(to).end).map((x) => ({ kind: "ins" as const, at: x.start - base, text: "|" }));
  const qayyum = w(2, 255, 7);
  const qaf = find(qayyum).start + text(qayyum).indexOf("ق") - base;
  const run = (edits: Edit[], o: CheckerOptions = {}, aux?: (n: number) => NonNullable<MultiHeadPosteriors["aux"]>) => {
    const f = syntheticFixture(i3, { id: "p", from, to, edits: [...boundaries, ...edits] });
    let e: PhonemeEvidence = withPosteriors(i3, f.evidence[0]);
    if (aux) {
      const n = e.posteriors!.nFrames;
      e = { ...e, heads: { startFrame: e.posteriors!.startFrame, nFrames: n, vocab: i3.tokens.size + 1, aux: aux(2 * n) } };
    }
    const tracker = createTracker(i3);
    const checker = createChecker(i3, o);
    const events: CheckerEvent[] = [...checker.push(e, tracker.push(e)), ...checker.end(tracker.end())];
    return events.map(({ id: _, ...rest }) => rest);
  };
  const qafKaf: Edit[] = [{ kind: "sub", at: qaf, to: "ك" }];

  it("reports a qaf heard as kaf that Memorization Mode lets pass", () => {
    expect(text(qayyum)).toContain("ق");
    expect(run(qafKaf)).toEqual([]);
    expect(run(qafKaf, { mode: "pronunciation" })).toEqual([
      expect.objectContaining({ state: "confirmed", errorClass: "consonant_qaf_kaf", location: qayyum, expected: text(qayyum), observed: text(qayyum).replace("ق", "ك") }),
    ]);
  });

  it("reports nothing on a clean recitation", () => {
    expect(run([], { mode: "pronunciation" })).toEqual([]);
  });

  it("ends the slip uncertain when the conf head marks the audio unreliable", () => {
    const noisy = run(qafKaf, { mode: "pronunciation" }, (n) => ({ startFrame: 0, nFrames: n, conf: Array(n).fill(0.3) }));
    expect(noisy.filter((e) => e.errorClass === "consonant_qaf_kaf").map((e) => e.state)).toEqual(["uncertain"]);
    expect(noisy.some((e) => e.state === "confirmed")).toBe(false);
  });

  it("flags tajweed sites the articulatory heads hear as plain", () => {
    const thin = (n: number) => ({ startFrame: 0, nFrames: n, conf: Array(n).fill(0.95), tafkheem: rows3(n, [0.9, 0.05, 0.05]) });
    expect(run([], {}, thin)).toEqual([]);
    const flagged = run([], { mode: "pronunciation" }, thin);
    expect(flagged.length).toBeGreaterThan(0);
    for (const e of flagged) expect(e).toMatchObject({ state: "confirmed", errorClass: "tafkheem", expected: expect.stringMatching(/mofakham/), observed: "moraqaq" });
    expect(flagged.some((e) => e.location.word === 7)).toBe(true);
  });

  it("leaves Memorization Mode events identical, whether the mode is omitted or named", () => {
    const wrong: Edit[] = [{ kind: "del", at: find(w(2, 255, 9)).start - base, count: text(w(2, 255, 9)).length }, { kind: "ins", at: find(w(2, 255, 9)).start - base, text: text(w(108, 1, 3)) }];
    for (const edits of [[], qafKaf, wrong]) {
      const plain = run(edits);
      expect(run(edits, { mode: "memorization" })).toEqual(plain);
      expect(run(edits, { mode: "pronunciation" }).filter((e) => ["wrong_word", "omitted_word", "added_word", "skipped_passage"].includes(e.errorClass))).toEqual(plain);
    }
    expect(run(wrong).filter((e) => e.state === "confirmed").map((e) => e.errorClass)).toEqual(["wrong_word"]);
  });

  /** Al-Fatiha with timing rows; long vowels held `held` times a short vowel. */
  const recite = (held: number, mode: CheckerOptions["mode"], pronunciation?: CheckerOptions["pronunciation"]) => {
    const W = i3.tokens.size + 1;
    const id = (p: string) => [...i3.tokens].indexOf(p) + 1;
    const f = syntheticFixture(i3, { id: "d", from: w(1, 1, 1), to: w(1, 7, 9) });
    const phonemes: DecodedPhoneme[] = [];
    let at = 0;
    for (const p of f.evidence[0].phonemes) {
      const len = "AIU".includes(p.p) ? held * 4 : 4;
      phonemes.push({ ...p, start: at, end: at + Math.max(0, Math.floor(len / 2) - 1) });
      at += Math.ceil(len / 2);
    }
    const whole = withPosteriors(i3, { ...f.evidence[0], frameMs: 40, phonemes });
    const n = whole.posteriors!.nFrames;
    const timing: number[] = [];
    let k = 0;
    for (let a = 0; a < 2 * n; a++) {
      while (k + 1 < phonemes.length && 2 * phonemes[k + 1].start <= a) k++;
      const r = Array(W).fill(Math.log(1e-4));
      const inside = 2 * phonemes[k].start <= a && a < 2 * (phonemes[k + 1]?.start ?? n) - 1;
      r[inside ? id(phonemes[k].p) : 0] = Math.log(0.9);
      timing.push(...r);
    }
    const heads: MultiHeadPosteriors = { startFrame: 0, nFrames: n, vocab: W, aux: { startFrame: 0, nFrames: 2 * n, timing, gem: Array(2 * n).fill(0.7), conf: Array(2 * n).fill(0.95) } };
    const e: PhonemeEvidence = { ...whole, heads };
    const tracker = createTracker(i3);
    const checker = createChecker(i3, { mode, ...(pronunciation ? { pronunciation } : {}) });
    return [...checker.push(e, tracker.push(e)), ...checker.end(tracker.end())];
  };

  it("judges each madd by its class: two harakat pass a madd tabii but not the madd lazim of ٱلضَّآلِّينَ", () => {
    expect(recite(2, "pronunciation").map((e) => [e.state, e.errorClass, e.location])).toEqual([["confirmed", "madd_natural", w(1, 7, 9)]]);
    // A madd tabii's own length isn't judged: on studio recitation its measured span spreads too wide to call short.
    expect(recite(1, "pronunciation").map((e) => [e.state, e.errorClass, e.location])).toEqual([["confirmed", "madd_natural", w(1, 7, 9)]]);
    expect(recite(1, "memorization")).toEqual([]);
  });

  it("filters pronunciation findings when classes is specified", () => {
    expect(recite(2, "pronunciation", { classes: ["short_vowel"] })).toEqual([]);
    expect(recite(2, "pronunciation", { classes: ["madd_natural"] }).map((e) => e.errorClass)).toEqual(["madd_natural"]);
  });
});
