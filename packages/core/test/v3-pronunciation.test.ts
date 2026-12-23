import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  HeadFrames, MAKHARIJ_TABLE, PosteriorFrames, createChecker, createTracker, effectiveArticulatoryClass, effectiveMaddClass,
  loadReferenceIndex, scoreArticulatorySite, scoreDurationSlip, scorePhonemeSlip,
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
      ["A", "I", "long_vowel"], ["U", "I", "long_vowel"],
      ["A", "a", "vowel_length"], ["I", "i", "vowel_length"], ["U", "u", "vowel_length"],
      ["ظ", "ذ", "consonant_zha_dhal"], ["ظ", "ض", "consonant_zha_dhal"],
      ["خ", "ح", "consonant_kha_ha"], ["خ", "غ", "consonant_kha_ha"],
      ["ش", "س", "consonant_shin_sin"],
    ];
    for (const [a, b, cls] of cases) {
      expect(slip(`ب${a}ل`, `ب${b}ل`)).toMatchObject({ errorClass: cls, state: "confirmed", expected: `ب${a}ل`, observed: `ب${b}ل` });
      expect(slip(`ب${b}ل`, `ب${a}ل`)?.errorClass).toBe(cls);
    }
    expect(MAKHARIJ_TABLE.length).toBe(16);
  });

  it("ignores pairs outside the table, mixed consonant+vowel double slips, and changes in length", () => {
    expect(slip("بقل", "بمل")).toBeNull();
    expect(slip("قaل", "كiل")).toBeNull();
    expect(slip("قAل", "قiل")).toBeNull();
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

  it("flags shortened muttasil, lazim, and aarid madds at per-class thresholds while leaving tabii, munfasil, and leen unjudged", () => {
    const madd = (maddClass: number, ratio: number, cfg = {}) =>
      scoreDurationSlip({ kind: "madd", ref: 0, token: 1, from: 0, to: 2, frames: 2, ratio, maddClass }, 0.9, cfg);
    expect(madd(3, 1.5)).toMatchObject({
      errorClass: "madd_natural",
      state: "confirmed",
      score: 1.5,
      madd: { held: 3, expected: { min: 4, max: 5 }, direction: "short", rule: "muttasil" },
    });
    expect(madd(3, 1.7)).toBeNull();
    expect(madd(4, 2.2)).toMatchObject({
      errorClass: "madd_natural",
      madd: { held: 4.4, expected: { min: 6, max: 6 }, direction: "short", rule: "lazim" },
    });
    expect(madd(4, 2.6)).toBeNull();
    expect(madd(5, 0.75)?.errorClass).toBe("madd_natural");
    expect(madd(5, 0.85)).toBeNull();
    expect(madd(7, 1.5)?.errorClass).toBe("madd_natural");
    expect(madd(7, 1.7)).toBeNull();
    // tabii, munfasil, and leen pass at any length, and no madd is judged too long.
    for (const c of [1, 2, 6]) for (const r of [0.2, 1, 9]) expect(madd(c, r)).toBeNull();
    expect(madd(3, 20)).toBeNull();
    expect(madd(4, 20)).toBeNull();
    expect(madd(5, 20)).toBeNull();
    expect(madd(0, 1)).toBeNull();
    expect(madd(3, 1.4, { maddShort: 1.3 })).toBeNull();
    expect(madd(3, 1.4, { maddShort: 1.5 })?.errorClass).toBe("madd_natural");
    expect(madd(5, 0.5, { maddShortByClass: { 5: null } })).toBeNull();
    expect(madd(4, 2.2, { maddShortByClass: { 4: 2.0 } })).toBeNull();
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

  it("keeps gemination aligned across commit cuts and flags only dropped shaddas", () => {
    // 67:25-30 spans 382 phonemes (> MAX_WINDOW = 240); a stale post-commit index collides a gem=1 consonant with a single one.
    const W = i3.tokens.size + 1;
    const id = (p: string) => [...i3.tokens].indexOf(p) + 1;
    const pFrom = w(67, 25, 1), pTo = w(67, 30, 10);
    const f = syntheticFixture(i3, { id: "commit-shadda", from: pFrom, to: pTo });
    const refStart = find(pFrom).start;
    const phonemes: DecodedPhoneme[] = [];
    const gemFrames = new Set<number>();
    let at = 0;
    const basePhones = f.evidence[0].phonemes;
    // Target one word-internal shadda (67:27:1 فَلَمَّا `مّ`) to drop in the second run.
    const dropWord = find(w(67, 27, 1));
    const dropRef = dropWord.start + i3.phonemes.slice(dropWord.start, dropWord.end).indexOf("م");
    const runCommit = (dropShadda: boolean) => {
      phonemes.length = 0;
      gemFrames.clear();
      at = 0;
      for (let i = 0; i < basePhones.length; i++) {
        const p = basePhones[i]!;
        const refPos = refStart + i;
        const isGem = i3.aux!.gem[refPos] === "1";
        const dropped = dropShadda && refPos === dropRef;
        // Short vowels: 3 frames (6 20ms frames); gem consonants: 1 frame (2 20ms frames, ratio 0.33) so gemProb decides.
        const len40 = "aiu".includes(p.p) ? 3 : isGem ? 1 : 2;
        phonemes.push({ ...p, start: at, end: at });
        if (isGem && !dropped) for (let a = 2 * at; a < 2 * (at + len40); a++) gemFrames.add(a);
        at += len40;
      }
      const whole = withPosteriors(i3, { ...f.evidence[0], frameMs: 40, phonemes });
      const n = whole.posteriors!.nFrames;
      const timing: number[] = [];
      const gem: number[] = [];
      const speechState: number[] = [];
      let k = 0;
      for (let a = 0; a < 2 * n; a++) {
        while (k + 1 < phonemes.length && 2 * phonemes[k + 1].start <= a) k++;
        const r = Array(W).fill(Math.log(1e-4));
        r[id(phonemes[k].p)] = Math.log(0.9);
        timing.push(...r);
        gem.push(gemFrames.has(a) ? 0.85 : 0.01);
        speechState.push(0.02, 0.96, 0.02);
      }
      const tracker = createTracker(i3, { mode: "memorization", passage: { from: pFrom, to: pTo } });
      const checker = createChecker(i3, { mode: "pronunciation", passage: { from: pFrom, to: pTo }, pronunciation: { classes: ["missing_shadda"] } });
      const events: CheckerEvent[] = [];
      // Push in small chunks so commit() triggers mid-stream.
      const chunkPhones = 12;
      let frameCursor = 0;
      for (let i = 0; i < phonemes.length; i += chunkPhones) {
        const slice = phonemes.slice(i, i + chunkPhones);
        const endF = i + chunkPhones < phonemes.length ? phonemes[i + chunkPhones].start : n;
        const nf = endF - frameCursor;
        const kTop = whole.posteriors!.k;
        const cell: PhonemeEvidence = {
          inventory: whole.inventory,
          frameMs: 40,
          phonemes: slice,
          posteriors: {
            k: kTop,
            startFrame: frameCursor,
            nFrames: nf,
            ids: whole.posteriors!.ids.slice(frameCursor * kTop, endF * kTop),
            probs: whole.posteriors!.probs.slice(frameCursor * kTop, endF * kTop),
          },
          heads: {
            startFrame: frameCursor,
            nFrames: nf,
            vocab: W,
            aux: {
              startFrame: 2 * frameCursor,
              nFrames: 2 * nf,
              timing: timing.slice(2 * frameCursor * W, 2 * endF * W),
              gem: gem.slice(2 * frameCursor, 2 * endF),
              speechState: speechState.slice(2 * frameCursor * 3, 2 * endF * 3),
              conf: Array(2 * nf).fill(0.95),
            },
          },
        };
        events.push(...checker.push(cell, tracker.push(cell)));
        frameCursor = endF;
      }
      events.push(...checker.end(tracker.end()));
      return events.filter((e) => e.errorClass === "missing_shadda" && (e.state === "confirmed" || e.state === "uncertain"));
    };
    expect(runCommit(false)).toEqual([]);
    expect(runCommit(true).map((e) => [e.state, e.location])).toEqual([["confirmed", w(67, 27, 1)]]);
  });

  it("does not flag cross-word idgham after a waqf pause (16:101:5-6 ءَايَةٍۢ ۙ وَٱللَّهُ)", () => {
    const W = i3.tokens.size + 1;
    const id = (p: string) => [...i3.tokens].indexOf(p) + 1;
    const pFrom = w(16, 101, 1), pTo = w(16, 101, 10);
    const refStart = find(pFrom).start;
    // Replace 16:101:5 ءَايَةٍۢ connected ending `تi` with waqf `ه` before 16:101:6 وَٱللَّهُ.
    const w5 = find(w(16, 101, 5));
    const waqfEdit: Edit[] = [{ kind: "del", at: w5.end - 2 - refStart, count: 2 }, { kind: "ins", at: w5.end - 2 - refStart, text: "ه" }];
    const f = syntheticFixture(i3, { id: "waqf-idgham", from: pFrom, to: pTo, edits: waqfEdit });
    const w6Start = find(w(16, 101, 6)).start;
    const phonemes: DecodedPhoneme[] = [];
    const gemFrames = new Set<number>();
    const silentFrames = new Set<number>();
    let at = 0;
    // Walk fixture phones; insert 240 ms (6 x 40ms frames) pause right before 16:101:6 `و`.
    const waqfIdx = w5.end - 2 - refStart + 1; // index of `و` in edited fixture (2 deleted, 1 inserted -> -1)
    for (let i = 0; i < f.evidence[0].phonemes.length; i++) {
      const p = f.evidence[0].phonemes[i]!;
      if (i === waqfIdx) {
        for (let a = 2 * at; a < 2 * (at + 6); a++) silentFrames.add(a);
        at += 6;
      }
      const refOffset = i < waqfIdx ? refStart + i : refStart + i + 1;
      const isGem = refOffset >= refStart && refOffset < find(pTo).end && i3.aux!.gem[refOffset] === "1";
      const isPostWaqfWaw = refOffset === w6Start;
      const len40 = "aiu".includes(p.p) ? 3 : isGem ? 1 : 2;
      phonemes.push({ ...p, start: at, end: at });
      // Every real shadda has high gem; the post-waqf `و` in وَٱللَّهُ is plainly ungeminated (0.02).
      if (isGem && !isPostWaqfWaw) for (let a = 2 * at; a < 2 * (at + len40); a++) gemFrames.add(a);
      at += len40;
    }
    const whole = withPosteriors(i3, { ...f.evidence[0], frameMs: 40, phonemes });
    const n = whole.posteriors!.nFrames;
    const timing: number[] = [];
    const gem: number[] = [];
    const speechState: number[] = [];
    let k = 0;
    for (let a = 0; a < 2 * n; a++) {
      while (k + 1 < phonemes.length && 2 * phonemes[k + 1].start <= a) k++;
      const r = Array(W).fill(Math.log(1e-4));
      if (silentFrames.has(a)) r[0] = Math.log(0.95);
      else r[id(phonemes[k].p)] = Math.log(0.9);
      timing.push(...r);
      gem.push(gemFrames.has(a) ? 0.85 : 0.02);
      speechState.push(silentFrames.has(a) ? 0.95 : 0.02, silentFrames.has(a) ? 0.03 : 0.96, 0.02);
    }
    const e: PhonemeEvidence = {
      ...whole,
      heads: { startFrame: 0, nFrames: n, vocab: W, aux: { startFrame: 0, nFrames: 2 * n, timing, gem, speechState, conf: Array(2 * n).fill(0.95) } },
    };
    const tracker = createTracker(i3, { mode: "memorization", passage: { from: pFrom, to: pTo } });
    const checker = createChecker(i3, { mode: "pronunciation", passage: { from: pFrom, to: pTo }, pronunciation: { classes: ["missing_shadda"] } });
    const events = [...checker.push(e, tracker.push(e)), ...checker.end(tracker.end())];
    expect(events.filter((ev) => ev.errorClass === "missing_shadda")).toEqual([]);
  });

  /** Build a custom-timed recitation over a passage with explicit per-20ms-frame aux head builders. */
  const reciteTimed = (
    pFrom: WordRef,
    pTo: WordRef,
    buildPhonemes: (basePhones: DecodedPhoneme[]) => DecodedPhoneme[],
    buildAux: (n20: number, phones: DecodedPhoneme[]) => NonNullable<MultiHeadPosteriors["aux"]>,
    pronunciation?: CheckerOptions["pronunciation"],
  ) => {
    const f = syntheticFixture(i3, { id: "t", from: pFrom, to: pTo });
    const phones = buildPhonemes(f.evidence[0].phonemes);
    const whole = withPosteriors(i3, { ...f.evidence[0], frameMs: 40, phonemes: phones });
    const n40 = whole.posteriors!.nFrames;
    const heads: MultiHeadPosteriors = { startFrame: 0, nFrames: n40, vocab: i3.tokens.size + 1, aux: buildAux(2 * n40, phones) };
    const e: PhonemeEvidence = { ...whole, heads };
    const tracker = createTracker(i3, { mode: "memorization", passage: { from: pFrom, to: pTo } });
    const checker = createChecker(i3, { mode: "pronunciation", passage: { from: pFrom, to: pTo }, ...(pronunciation ? { pronunciation } : {}) });
    return [...checker.push(e, tracker.push(e)), ...checker.end(tracker.end())];
  };

  it("captures held mushaddad ghunnas peaking before a late causal CTC spike without letting leading silence cut the window", () => {
    // 2:6:1 إِنَّ (ءiنa with held mushaddad نّ at index 2) followed by 2:6:2 ٱلَّذِينَ.
    const pFrom = w(2, 6, 1), pTo = w(2, 6, 3);
    const runGhunna = (heldDuringHold: number, heldAtSpike: number, leadingSilence: boolean) =>
      reciteTimed(
        pFrom,
        pTo,
        (basePhones) => {
          const out: DecodedPhoneme[] = [];
          let t = 0;
          for (let idx = 0; idx < basePhones.length; idx++) {
            const p = basePhones[idx];
            // Put a 400 ms (10 x 40 ms) hold gap before the mushaddad نّ at idx=2.
            if (idx === 2) t += 10;
            out.push({ ...p, start: t, end: t });
            t += 2;
          }
          return out;
        },
        (n20, phones) => {
          const nun = phones[2];
          const prevEnd20 = 2 * (phones[1].end + 1);
          const nunStart20 = 2 * nun.start;
          const nextStart20 = 2 * phones[3].start;
          const ghunna: number[] = [];
          const speechState: number[] = [];
          for (let f = 0; f < n20; f++) {
            const inHold = f >= prevEnd20 && f < nunStart20;
            const inSpike = f >= nunStart20 && f < nextStart20;
            const isSil = leadingSilence && inHold;
            speechState.push(...(isSil ? [0.9, 0.1, 0] : [0.02, 0.98, 0]));
            if (inHold) ghunna.push(1 - heldDuringHold, 0, heldDuringHold);
            else if (inSpike) ghunna.push(1 - heldAtSpike, 0, heldAtSpike);
            else ghunna.push(0.05, 0.05, 0.9);
          }
          return { startFrame: 0, nFrames: n20, conf: Array(n20).fill(0.95), ghunna, speechState };
        },
        { classes: ["ghunna"] },
      );

    // Held ghunna peaked during the voiced hold before the late CTC release spike: passes.
    expect(runGhunna(0.85, 0.05, false)).toEqual([]);
    // Genuinely dropped ghunna (low in both hold and release): still confirmed.
    expect(runGhunna(0.05, 0.05, false)).toEqual([
      expect.objectContaining({ state: "confirmed", errorClass: "ghunna", location: w(2, 6, 1), expected: "held", observed: "none" }),
    ]);
    // Leading silence before a spoken held ghunna at the spike: silence does not terminate the window early.
    expect(runGhunna(0.05, 0.85, true)).toEqual([]);
  });

  it("ignores plain unheld nasal letters, drops mid-ayah cross-word ghunna on pause, and judges joined cross-ayah idgham", () => {
    // 11:82 (ends مَّنضُودٍ, we ends in ن) -> 11:83:1 مُّسَوَّمَةً (ayah-initial م, raw ghunna=1).
    const ayahInit = i3.words.findIndex((x) => x.surah === 11 && x.ayah === 83 && x.word === 1);
    expect(i3.aux!.ghunna[i3.words[ayahInit].start]).toBe("1");
    expect(effectiveArticulatoryClass(i3, "ghunna", ayahInit, i3.words[ayahInit].start, { pausedBefore: true, pausedAfter: false })).toBeNull();
    expect(effectiveArticulatoryClass(i3, "ghunna", ayahInit, i3.words[ayahInit].start, { pausedBefore: false, pausedAfter: false })).toBe(2);

    // End-to-end: pausing after 11:82 before 11:83:1 مُّسَوَّمَةً does not flag even when the head predicts held.
    const prevAyahEnd = i3.words[ayahInit - 1];
    const startRef = w(prevAyahEnd.surah, prevAyahEnd.ayah, prevAyahEnd.word - 1);
    const paused1183 = reciteTimed(
      startRef,
      w(11, 83, 2),
      (basePhones) => {
        const boundaryIdx = find(w(11, 83, 1)).start - find(startRef).start;
        const out: DecodedPhoneme[] = [];
        let t = 0;
        for (let idx = 0; idx < basePhones.length; idx++) {
          if (idx === boundaryIdx) t += 20;
          out.push({ ...basePhones[idx], start: t, end: t });
          t += 2;
        }
        return out;
      },
      (n20, phones) => {
        const boundaryIdx = find(w(11, 83, 1)).start - find(startRef).start;
        const pauseFrom = 2 * (phones[boundaryIdx - 1].end + 1);
        const pauseTo = 2 * phones[boundaryIdx].start;
        const speechState: number[] = [];
        for (let f = 0; f < n20; f++) {
          speechState.push(...(f >= pauseFrom && f < pauseTo ? [0.95, 0.05, 0] : [0.02, 0.98, 0]));
        }
        return {
          startFrame: 0, nFrames: n20, conf: Array(n20).fill(0.95),
          ghunna: rows3(n20, [0.1, 0.05, 0.85]),
          speechState,
        };
      },
      { classes: ["ghunna"] },
    );
    expect(paused1183).toEqual([]);

    // Mid-ayah word-final cross-word ghunna=2 (non-gem): active when connected, dropped on pause.
    const midFinalWi = i3.words.findIndex((x, idx) => {
      const next = i3.words[idx + 1];
      return next && next.surah === x.surah && next.ayah === x.ayah && x.end > x.start
        && i3.aux!.ghunna[x.end - 1] === "2" && i3.aux!.gem[x.end - 1] !== "1";
    });
    expect(midFinalWi).toBeGreaterThanOrEqual(0);
    const midRefPos = i3.words[midFinalWi].end - 1;
    expect(effectiveArticulatoryClass(i3, "ghunna", midFinalWi, midRefPos, { pausedBefore: false, pausedAfter: false })).toBe(2);
    expect(effectiveArticulatoryClass(i3, "ghunna", midFinalWi, midRefPos, { pausedBefore: false, pausedAfter: true })).toBeNull();
  });

  it("applies the stopping rules to ghunna, tafkheem and qalqalah inside an ayah", () => {
    const joined = { pausedBefore: false, pausedAfter: false };
    const stopped = { pausedBefore: false, pausedAfter: true };
    const classAt = (head: "tafkheem" | "ghunna" | "qalqalah", at: [number, number, number], ch: string, boundary: { pausedBefore: boolean; pausedAfter: boolean; waslVowel?: string }) => {
      const wi = i3.words.findIndex((x) => x.surah === at[0] && x.ayah === at[1] && x.word === at[2]);
      const { start, end } = i3.words[wi];
      return effectiveArticulatoryClass(i3, head, wi, start + i3.phonemes.slice(start, end).lastIndexOf(ch), boundary);
    };

    // 67:3:6 مَّا: doubled only by joining طِبَاقًا, so starting on it leaves a plain meem.
    expect(classAt("ghunna", [67, 3, 6], "م", joined)).toBe(2);
    expect(classAt("ghunna", [67, 3, 6], "م", { pausedBefore: true, pausedAfter: false })).toBeNull();
    // 2:8:2 ٱلنَّاسِ has its own shadda: still held after a pause.
    expect(classAt("ghunna", [2, 8, 2], "ن", { pausedBefore: true, pausedAfter: false })).toBe(2);

    // 2:54:17 خَيْرٌ: heavy joined, light at a stop. 2:45:2 بِٱلصَّبْرِ: the reverse.
    expect(classAt("tafkheem", [2, 54, 17], "ر", joined)).toBe(2);
    expect(classAt("tafkheem", [2, 54, 17], "ر", stopped)).toBeNull();
    expect(classAt("tafkheem", [2, 45, 2], "ر", joined)).toBeNull();
    expect(classAt("tafkheem", [2, 45, 2], "ر", stopped)).toBe(2);
    // Stopping with the vowel pronounced is not a sukun.
    expect(classAt("tafkheem", [2, 45, 2], "ر", { ...stopped, waslVowel: "i" })).toBeNull();

    // 2:2:2 ٱلْكِتَـٰبُ: qalqalah kubra only at a stop.
    expect(classAt("qalqalah", [2, 2, 2], "ب", joined)).toBeNull();
    expect(classAt("qalqalah", [2, 2, 2], "ب", stopped)).toBe(2);
    expect(classAt("qalqalah", [2, 2, 2], "ب", { ...stopped, waslVowel: "u" })).toBeNull();

    // End to end, 800 ms of silence after 2:2:2 and no qalqalah: judged when the word ends on ب, not when its vowel is heard.
    const stopAfterKitab = (dropVowel: boolean) => {
      const from = w(2, 2, 1), wordEnd = find(w(2, 2, 2)).end - find(from).start;
      return reciteTimed(
        from,
        w(2, 2, 7),
        (basePhones) => {
          const out: DecodedPhoneme[] = [];
          let t = 0;
          basePhones.forEach((p, idx) => {
            if (idx === wordEnd) t += 20;
            if (dropVowel && idx === wordEnd - 1) return;
            out.push({ ...p, start: t, end: t });
            t += 2;
          });
          return out;
        },
        (n20, phones) => {
          const next = phones.findIndex((p, i) => i > 0 && p.start - phones[i - 1].end > 15);
          const from20 = 2 * (phones[next - 1].end + 1), to20 = 2 * phones[next].start;
          const speechState: number[] = [];
          for (let f = 0; f < n20; f++) speechState.push(...(f >= from20 && f < to20 ? [0.95, 0.05, 0] : [0.02, 0.98, 0]));
          return { startFrame: 0, nFrames: n20, conf: Array(n20).fill(0.95), qalqalah: rows3(n20, [0.95, 0.03, 0.02]), speechState };
        },
        { classes: ["qalqalah"] },
      ).filter((e) => e.location.word === 2);
    };
    expect(stopAfterKitab(true)).toEqual([
      expect.objectContaining({ state: "confirmed", errorClass: "qalqalah", location: w(2, 2, 2), expected: "kubra", observed: "none" }),
    ]);
    expect(stopAfterKitab(false)).toEqual([]);
  });

  it("spans across inserted tokens on qalqalah sughra and judges passage-final qalqalah kubra on end()", () => {
    // 50:8:1 تَبْصِرَةً (sughra قلقلة on ب at index 2) with an inserted duplicate ب carrying the sughra peak.
    const pFrom = w(50, 8, 1), pTo = w(50, 8, 2);
    const runSughra = (peakOnDup: number) =>
      reciteTimed(
        pFrom,
        pTo,
        (basePhones) => {
          const out: DecodedPhoneme[] = [];
          let t = 0;
          for (let idx = 0; idx < basePhones.length; idx++) {
            const p = basePhones[idx];
            out.push({ ...p, start: t, end: t });
            t += 2;
            if (idx === 2) {
              out.push({ p: "ب", start: t, end: t, conf: 0.9 });
              t += 2;
            }
          }
          return out;
        },
        (n20, phones) => {
          const dupStart = 2 * phones[3].start;
          const nextStart = 2 * phones[4].start;
          const qalqalah: number[] = [];
          for (let f = 0; f < n20; f++) {
            if (f >= dupStart && f < nextStart) qalqalah.push(1 - peakOnDup, peakOnDup, 0);
            else qalqalah.push(0.92, 0.04, 0.04);
          }
          return { startFrame: 0, nFrames: n20, conf: Array(n20).fill(0.95), qalqalah, speechState: rows3(n20, [0.02, 0.98, 0]) };
        },
        { classes: ["qalqalah"] },
      );

    expect(runSughra(0.9)).toEqual([]);
    expect(runSughra(0.04)).toEqual([
      expect.objectContaining({ state: "confirmed", errorClass: "qalqalah", location: w(50, 8, 1), expected: "sughra", observed: "none" }),
    ]);

    // Passage-final ayah-final qalqalah kubra (112:1:4 أَحَدٌ) is judged on end().
    const runFinalKubra = (kubraProb: number) =>
      reciteTimed(
        w(112, 1, 1),
        w(112, 1, 4),
        (basePhones) => basePhones.map((p, idx) => ({ ...p, start: idx * 2, end: idx * 2 })),
        (n20) => ({
          startFrame: 0, nFrames: n20, conf: Array(n20).fill(0.95),
          qalqalah: rows3(n20, [1 - kubraProb, 0, kubraProb]),
          speechState: rows3(n20, [0.02, 0.98, 0]),
        }),
        { classes: ["qalqalah"] },
      );

    expect(runFinalKubra(0.9)).toEqual([]);
    expect(runFinalKubra(0.05)).toEqual([
      expect.objectContaining({ state: "confirmed", errorClass: "qalqalah", location: w(112, 1, 4), expected: "kubra", observed: "none" }),
    ]);
  });

  it("adapts ayah-final qalqalah kubra and tafkheem on ra to observed waqf, wasl, and rawm", () => {
    // 51:5:3 لَصَادِقٌ (we = لaصAدiقuن): kubra on pause without vowel, skipped when voweled with u or joined in wasl.
    const q51 = i3.words.findIndex((x) => x.surah === 51 && x.ayah === 5 && x.word === 3);
    expect(effectiveArticulatoryClass(i3, "qalqalah", q51, i3.words[q51].end - 1, { pausedBefore: false, pausedAfter: true })).toBe(2);
    expect(effectiveArticulatoryClass(i3, "qalqalah", q51, i3.words[q51].end - 1, { pausedBefore: false, pausedAfter: false })).toBeNull();
    expect(effectiveArticulatoryClass(i3, "qalqalah", q51, i3.words[q51].end - 1, { pausedBefore: false, pausedAfter: true, waslVowel: "u" })).toBeNull();

    // 112:3:4 يُولَدْ (sakin in wasl: we === p): downgrades kubra -> sughra when joined.
    const q112 = i3.words.findIndex((x) => x.surah === 112 && x.ayah === 3 && x.word === 4);
    expect(effectiveArticulatoryClass(i3, "qalqalah", q112, i3.words[q112].end - 1, { pausedBefore: false, pausedAfter: true })).toBe(2);
    expect(effectiveArticulatoryClass(i3, "qalqalah", q112, i3.words[q112].end - 1, { pausedBefore: false, pausedAfter: false })).toBe(1);

    // 74:29:2 لِّلْبَشَرِ (we = لiلبaشaرi): kasra in wasl/rawm makes ra moraqaq (not mofakham).
    const r7429 = i3.words.findIndex((x) => x.surah === 74 && x.ayah === 29 && x.word === 2);
    expect(effectiveArticulatoryClass(i3, "tafkheem", r7429, i3.words[r7429].end - 1, { pausedBefore: false, pausedAfter: true })).toBe(2);
    expect(effectiveArticulatoryClass(i3, "tafkheem", r7429, i3.words[r7429].end - 1, { pausedBefore: false, pausedAfter: false })).toBeNull();
    expect(effectiveArticulatoryClass(i3, "tafkheem", r7429, i3.words[r7429].end - 1, { pausedBefore: false, pausedAfter: true, waslVowel: "i" })).toBeNull();

    // 74:30:3 عَشَرَ (we = عaشaرa): fatha in wasl keeps ra mofakham.
    const r7430 = i3.words.findIndex((x) => x.surah === 74 && x.ayah === 30 && x.word === 3);
    expect(effectiveArticulatoryClass(i3, "tafkheem", r7430, i3.words[r7430].end - 1, { pausedBefore: false, pausedAfter: false, waslVowel: "a" })).toBe(2);

    // End-to-end checker: 51:5:3 joined with wasl vowel u does not false-flag qalqalah even with a pause after u.
    const joined51 = reciteTimed(
      w(51, 5, 1),
      w(51, 6, 2),
      (basePhones) => {
        const w51End = find(w(51, 5, 3)).end - find(w(51, 5, 1)).start;
        const out: DecodedPhoneme[] = [];
        let t = 0;
        for (let idx = 0; idx < basePhones.length; idx++) {
          out.push({ ...basePhones[idx], start: t, end: t });
          t += 2;
          if (idx === w51End - 1) {
            // Immediate wasl vowel u right after ق, then 400 ms hold/silence before 51:6:1.
            out.push({ p: "u", start: t - 1, end: t - 1, conf: 0.95 });
            t += 12;
          }
        }
        return out;
      },
      (n20) => ({
        startFrame: 0, nFrames: n20, conf: Array(n20).fill(0.95),
        qalqalah: rows3(n20, [0.95, 0.03, 0.02]),
        speechState: rows3(n20, [0.02, 0.98, 0]),
      }),
      { classes: ["qalqalah"] },
    );
    expect(joined51).toEqual([]);
  });

  it("applies mid-ayah waqfMadd (wm) only when stopped, downgrades joined ayah-final aarid to tabii, and never downgrades earlier obligatory madds", () => {
    // 1:1:3 ٱلرَّحْمَـٰنِ (رaحمAنi, wm=5): tabii (1) connected, aarid (5) on mid-ayah pause.
    const rahman = i3.words.findIndex((x) => x.surah === 1 && x.ayah === 1 && x.word === 3);
    const rahmanA = i3.words[rahman].start + i3.phonemes.slice(i3.words[rahman].start, i3.words[rahman].end).indexOf("A");
    expect(effectiveMaddClass(i3, rahman, rahmanA, false)).toBe(1);
    expect(effectiveMaddClass(i3, rahman, rahmanA, true)).toBe(5);

    // 2:6:4 سَوَآءٌ (سaوAءuن, wm=7): muttasil (3) connected, muttasil_waqf (7) on mid-ayah pause.
    const sawaa = i3.words.findIndex((x) => x.surah === 2 && x.ayah === 6 && x.word === 4);
    const sawaaA = i3.words[sawaa].start + i3.phonemes.slice(i3.words[sawaa].start, i3.words[sawaa].end).indexOf("A");
    expect(effectiveMaddClass(i3, sawaa, sawaaA, false)).toBe(3);
    expect(effectiveMaddClass(i3, sawaa, sawaaA, true)).toBe(7);

    // 2:22:7 بِنَآءًۭ (بiنAءa, wm=1 for 'iwad): pausing never downgrades the earlier muttasil A (3).
    const binaa = i3.words.findIndex((x) => x.surah === 2 && x.ayah === 22 && x.word === 7);
    const binaaA = i3.words[binaa].start + i3.phonemes.slice(i3.words[binaa].start, i3.words[binaa].end).indexOf("A");
    expect(effectiveMaddClass(i3, binaa, binaaA, true)).toBe(3);

    // 1:2:4 ٱلْعَـٰلَمِينَ (ayah-final raw aarid=5, we ends in a): aarid on pause, tabii when joined or followed by case vowel a.
    const alamin = i3.words.findIndex((x) => x.surah === 1 && x.ayah === 2 && x.word === 4);
    const alaminI = i3.words[alamin].start + i3.phonemes.slice(i3.words[alamin].start, i3.words[alamin].end).indexOf("I");
    expect(effectiveMaddClass(i3, alamin, alaminI, true)).toBe(5);
    expect(effectiveMaddClass(i3, alamin, alaminI, false)).toBe(1);
    expect(effectiveMaddClass(i3, alamin, alaminI, true, "a")).toBe(1);
  });

  it("catches shortened paused aarid, skips joined ayah-final wasl, and does not promote connected mid-ayah wm=5 words to aarid", () => {
    const W = i3.tokens.size + 1;
    const id = (p: string) => [...i3.tokens].indexOf(p) + 1;
    const pFrom = w(1, 1, 1), pTo = w(1, 7, 9);
    const baseRef = find(pFrom).start;
    // Target 1:6:3 ٱلْمُسْتَقِيمَ (ayah-final aarid I) and 1:5:1 إِيَّاكَ (mid-ayah wm=5 tabii A).
    const mustaqim = find(w(1, 6, 3));
    const mustaqimI = mustaqim.start + i3.phonemes.slice(mustaqim.start, mustaqim.end).indexOf("I") - baseRef;
    const iyyaka = find(w(1, 5, 1));
    const iyyakaA = iyyaka.start + i3.phonemes.slice(iyyaka.start, iyyaka.end).indexOf("A") - baseRef;
    const iyyakaEnd = iyyaka.end - baseRef;
    const mustaqimEnd = mustaqim.end - baseRef;

    const runAarid = (opts: { shortenAarid: boolean; pauseAfterAarid: boolean; shortenConnectedWm5?: boolean }) => {
      const f = syntheticFixture(i3, { id: "aarid", from: pFrom, to: pTo });
      const basePhones = f.evidence[0].phonemes;
      const phonemes: DecodedPhoneme[] = [];
      const silent20 = new Set<number>();
      let at = 0;
      for (let i = 0; i < basePhones.length; i++) {
        const p = basePhones[i]!;
        const refPos = baseRef + i;
        const m = i3.aux!.madd[refPos];
        // Tabii = 6 x 40ms (12 x 20ms), lazim = 20 x 40ms (so lazim doesn't fire), normal aarid = 12 x 40ms.
        let len40 = 2;
        if ("AIU".includes(p.p)) {
          if (m === "4") len40 = 20;
          else if (i === mustaqimI) len40 = opts.shortenAarid ? 3 : 12;
          else if (opts.shortenConnectedWm5 && i === iyyakaA) len40 = 3;
          else if (m === "5") len40 = 12;
          else len40 = 6;
        }
        // Put a 240 ms pause after every ayah end except 1:6:3 when testing wasl, and after connected 1:5:1 to test geminate-like gap.
        if (i === iyyakaEnd && opts.shortenConnectedWm5) {
          for (let a = 2 * at; a < 2 * (at + 6); a++) silent20.add(a);
          at += 6;
        } else if (i === mustaqimEnd && opts.pauseAfterAarid) {
          for (let a = 2 * at; a < 2 * (at + 6); a++) silent20.add(a);
          at += 6;
        }
        phonemes.push({ ...p, start: at, end: at });
        at += len40;
      }
      // 320 ms trailing silence so the final ayah's right context always lands.
      at += 8;
      const whole = withPosteriors(i3, { ...f.evidence[0], frameMs: 40, phonemes });
      const n40 = Math.max(whole.posteriors!.nFrames, at);
      const timing: number[] = [];
      const speechState: number[] = [];
      let k = 0;
      for (let a = 0; a < 2 * n40; a++) {
        while (k + 1 < phonemes.length && 2 * phonemes[k + 1].start <= a) k++;
        const r = Array(W).fill(Math.log(1e-4));
        r[silent20.has(a) ? 0 : id(phonemes[k].p)] = Math.log(0.9);
        timing.push(...r);
        speechState.push(...(silent20.has(a) ? [0.95, 0.03, 0.02] : [0.02, 0.96, 0.02]));
      }
      const tracker = createTracker(i3, { mode: "memorization", passage: { from: pFrom, to: pTo } });
      const checker = createChecker(i3, { mode: "pronunciation", passage: { from: pFrom, to: pTo }, pronunciation: { classes: ["madd_natural"] } });
      const events: CheckerEvent[] = [];
      const kTop = whole.posteriors!.k;
      const chunkPhones = 12;
      let fc = 0;
      for (let i = 0; i < phonemes.length; i += chunkPhones) {
        const slice = phonemes.slice(i, i + chunkPhones);
        const endF = i + chunkPhones < phonemes.length ? phonemes[i + chunkPhones].start : n40;
        const nf = endF - fc;
        const pEnd = Math.min(endF, whole.posteriors!.nFrames);
        const cell: PhonemeEvidence = {
          inventory: whole.inventory,
          frameMs: 40,
          phonemes: slice,
          posteriors: {
            k: kTop,
            startFrame: fc,
            nFrames: Math.max(0, pEnd - fc),
            ids: whole.posteriors!.ids.slice(fc * kTop, pEnd * kTop),
            probs: whole.posteriors!.probs.slice(fc * kTop, pEnd * kTop),
          },
          heads: {
            startFrame: fc,
            nFrames: nf,
            vocab: W,
            aux: {
              startFrame: 2 * fc,
              nFrames: 2 * nf,
              timing: timing.slice(2 * fc * W, 2 * endF * W),
              speechState: speechState.slice(2 * fc * 3, 2 * endF * 3),
              conf: Array(2 * nf).fill(0.95),
            },
          },
        };
        events.push(...checker.push(cell, tracker.push(cell)));
        fc = endF;
      }
      events.push(...checker.end(tracker.end()));
      return events.filter((ev) => ev.errorClass === "madd_natural");
    };

    // Shortened paused ayah-final aarid (ratio 0.5 < 0.82) is confirmed.
    expect(runAarid({ shortenAarid: true, pauseAfterAarid: true }).map((e) => [e.state, e.location])).toEqual([["confirmed", w(1, 6, 3)]]);
    // Normal paused ayah-final aarid passes.
    expect(runAarid({ shortenAarid: false, pauseAfterAarid: true })).toEqual([]);
    // Joined ayah-final word (no pause = wasl) downgrades to tabii and is not flagged as shortened aarid.
    expect(runAarid({ shortenAarid: true, pauseAfterAarid: false })).toEqual([]);
    // Connected mid-ayah wm=5 word (final vowel 'a' pronounced) stays tabii even with a 240 ms gap before the next word.
    expect(runAarid({ shortenAarid: false, pauseAfterAarid: true, shortenConnectedWm5: true })).toEqual([]);
  });

  it("reads the pre-commit window in measureDurations so sliding-window commits do not corrupt gem measurements", () => {
    const W = i3.tokens.size + 1;
    const id = (p: string) => [...i3.tokens].indexOf(p) + 1;
    const pFrom = w(2, 1, 1), pTo = w(2, 5, 6);
    const f = syntheticFixture(i3, { id: "commit", from: pFrom, to: pTo });
    const phonemes: DecodedPhoneme[] = [];
    let at = 0;
    for (const p of f.evidence[0].phonemes) {
      phonemes.push({ ...p, start: at, end: at + 1 });
      at += 2;
    }
    const whole = withPosteriors(i3, { ...f.evidence[0], frameMs: 40, phonemes });
    const n40 = whole.posteriors!.nFrames;
    const gemFrames = new Set<number>();
    const gemSites = i3.words.filter((x) => x.surah === 2 && x.ayah <= 5 && x.end > x.start);
    const baseRef = gemSites[0].start;
    for (let idx = 0; idx < phonemes.length; idx++) {
      if (i3.aux!.gem[baseRef + idx] === "1") {
        for (let k = 2 * phonemes[idx].start; k < 2 * (phonemes[idx + 1]?.start ?? n40); k++) gemFrames.add(k);
      }
    }
    // High gemProb strictly on true gem phonemes and 0.01 everywhere else: a shifted commit lookup would hit 0.01 and false-flag.
    const tracker = createTracker(i3, { mode: "memorization", passage: { from: pFrom, to: pTo } });
    const checker = createChecker(i3, { mode: "pronunciation", passage: { from: pFrom, to: pTo }, pronunciation: { classes: ["missing_shadda"] } });
    const events: CheckerEvent[] = [];
    const step = 16;
    for (let f0 = 0; f0 < n40; f0 += step) {
      const f1 = Math.min(n40, f0 + step);
      const chunkPhones = phonemes.filter((p) => p.start >= f0 && p.start < f1);
      const timing: number[] = [];
      const gem: number[] = [];
      for (let a = 2 * f0; a < 2 * f1; a++) {
        const r = Array(W).fill(Math.log(1e-4));
        const cur = phonemes.find((p) => 2 * p.start <= a && a < 2 * (p.end + 1));
        r[cur ? id(cur.p) : 0] = Math.log(0.9);
        timing.push(...r);
        gem.push(gemFrames.has(a) ? 0.9 : 0.01);
      }
      const chunk: PhonemeEvidence = {
        inventory: whole.inventory,
        frameMs: 40,
        phonemes: chunkPhones,
        heads: {
          startFrame: f0, nFrames: f1 - f0, vocab: W,
          aux: { startFrame: 2 * f0, nFrames: 2 * (f1 - f0), timing, gem, conf: Array(2 * (f1 - f0)).fill(0.95) },
        },
      };
      events.push(...checker.push(chunk, tracker.push(chunk)));
    }
    events.push(...checker.end(tracker.end()));
    expect(events.filter((e) => e.errorClass === "missing_shadda")).toEqual([]);
  });

  it("catches an interior short-vowel swap via inter1 even when the final head auto-corrects", () => {
    const pFrom = w(2, 255, 1), pTo = w(2, 255, 6);
    const target = w(2, 255, 4); // الحَيُّ -> لحaيu
    const wordText = text(target);
    const vowelIdx = [...wordText].findIndex((ch, i) => i > 0 && i < wordText.length - 1 && "aiu".includes(ch));
    expect(vowelIdx).toBeGreaterThan(0);
    const altVowel = wordText[vowelIdx] === "a" ? "i" : "a";
    const at = find(target).start + vowelIdx - find(pFrom).start;
    const clean = syntheticFixture(i3, { id: "sv-clean", from: pFrom, to: pTo });
    const swapped = syntheticFixture(i3, { id: "sv-swap", from: pFrom, to: pTo, edits: [{ kind: "sub", at, to: altVowel }] });
    const V = i3.tokens.size + 1;
    const cChunk = withPosteriors(i3, clean.evidence[0], (j) => (j === at ? [[wordText[vowelIdx], 0.85], [altVowel, 0.1]] : undefined));
    const eChunk = withPosteriors(i3, swapped.evidence[0]);
    const p = cChunk.posteriors!;
    const ep = eChunk.posteriors!;
    const eFrames = new PosteriorFrames(i3.tokens.size);
    eFrames.append(ep);
    const inter1: number[] = [];
    const blankRow = Array(V).fill(-20);
    blankRow[0] = Math.log(1 - (V - 1) * Math.exp(-20));
    for (let f = p.startFrame; f < p.startFrame + p.nFrames; f++) {
      inter1.push(...(f >= ep.startFrame && f < ep.startFrame + ep.nFrames ? Array.from(eFrames.row(f)) : blankRow));
    }
    const ev: PhonemeEvidence = {
      ...cChunk,
      heads: {
        startFrame: p.startFrame,
        nFrames: p.nFrames,
        vocab: V,
        inter1,
        aux: { startFrame: 2 * p.startFrame, nFrames: 2 * p.nFrames, conf: Array(2 * p.nFrames).fill(0.95) },
      },
    };
    const tracker = createTracker(i3, { mode: "memorization", passage: { from: pFrom, to: pTo } });
    const checker = createChecker(i3, { mode: "pronunciation", passage: { from: pFrom, to: pTo }, pronunciation: { classes: ["short_vowel"] } });
    const out = [...checker.push(ev, tracker.push(ev)), ...checker.end(tracker.end())];
    expect(out.filter((e) => e.errorClass === "short_vowel" && e.state === "confirmed")).toEqual([
      expect.objectContaining({
        location: target,
        expected: wordText,
        observed: wordText.slice(0, vowelIdx) + altVowel + wordText.slice(vowelIdx + 1),
      }),
    ]);
  });
});
