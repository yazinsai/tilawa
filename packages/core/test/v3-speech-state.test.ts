import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { HeadFrames, HeadsBuffer, createChecker, createTracker, gate, loadReferenceIndex } from "../src/index.js";
import type { CheckerEvent, PhonemeEvidence, ReferenceAssetV3, WordRef } from "../src/index.js";
import { syntheticFixture, withPosteriors } from "../src/fixtures/index.js";
import type { Edit } from "../src/fixtures/index.js";

const i3 = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3);
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => i3.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;

/** 20 ms rows of one 3-class head, the same row on every frame. */
const rows3 = (n: number, row: [number, number, number]) => Array.from({ length: n }, () => row).flat();

describe("speech_state and articulatory head storage", () => {
  it("rechunks speech_state rows with their 40 ms frames", () => {
    const b = new HeadsBuffer();
    b.add({ startFrame: 4, nFrames: 2, vocab: 2, aux: { startFrame: 8, nFrames: 4, speechState: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.2, 0.3, 0.5] } });
    expect(b.take(1)!.aux).toEqual({ startFrame: 8, nFrames: 2, speechState: [1, 0, 0, 0, 1, 0] });
    expect(b.take(1)!.aux).toEqual({ startFrame: 10, nFrames: 2, speechState: [0, 0, 1, 0.2, 0.3, 0.5] });
  });

  it("reads speech_state means over 40 ms spans, and the longest silence run in ms", () => {
    const h = new HeadFrames();
    // 20 ms frames 0..7: speech, silence x3, speech, silence x2, cough.
    const ss = [[0.1, 0.9, 0], [0.9, 0.1, 0], [0.8, 0.2, 0], [0.7, 0.2, 0.1], [0, 1, 0], [0.9, 0, 0.1], [0.95, 0.05, 0], [0, 0.1, 0.9]].flat();
    h.append({ startFrame: 0, nFrames: 4, vocab: 2, aux: { startFrame: 0, nFrames: 8, speechState: ss } });
    expect(h.hasSpeechState).toBe(true);
    expect(h.hasArticulatory).toBe(false);
    expect(Array.from(h.speechStateAt(1)!)).toEqual([Float32Array.of(0.9)[0], Float32Array.of(0.1)[0], 0]);
    const s = h.stats(0, 1);
    expect(s.silenceMean).toBeCloseTo(0.5, 6);
    expect(s.speechMean).toBeCloseTo(0.5, 6);
    expect(s.nonSpeechMean).toBeCloseTo(0, 6);
    expect(h.stats(3, 4).nonSpeechMean).toBeCloseTo(0.45, 6);
    expect(h.maxSilenceSpanMs(0, 4)).toBe(60);
    expect(h.maxSilenceSpanMs(2, 4)).toBe(40);
    expect(h.maxSilenceSpanMs(0, 4, 0.75)).toBe(40);
    // Frames past the rows break the run; they never read as silence.
    expect(h.maxSilenceSpanMs(3, 10)).toBe(20);
    h.dropBefore(2);
    expect(h.speechStateAt(3)).toBeNull();
    expect(h.speechStateAt(4)).not.toBeNull();
    expect(h.hasSpeechState).toBe(true);
  });

  it("reads nothing from speech_state when the model has no such head", () => {
    const h = new HeadFrames();
    h.append({ startFrame: 0, nFrames: 2, vocab: 2, aux: { startFrame: 0, nFrames: 4, conf: [0.9, 0.9, 0.9, 0.9] } });
    expect(h.maxSilenceSpanMs(0, 2)).toBeNull();
    expect(h.stats(0, 2)).toEqual({ confMean: 0.9, confMin: 0.9 });
    expect(h.speechStateAt(0)).toBeNull();
  });

  it("stores the tafkheem, ghunna and qalqalah rows per 20 ms frame", () => {
    const h = new HeadFrames();
    h.append({ startFrame: 0, nFrames: 1, vocab: 2, aux: { startFrame: 0, nFrames: 2, tafkheem: rows3(2, [0.1, 0.2, 0.7]), ghunna: rows3(2, [0.6, 0.3, 0.1]), qalqalah: [0, 0, 1, 1, 0, 0] } });
    expect(h.hasArticulatory).toBe(true);
    expect(Array.from(h.tafkheemAt(1)!).map((v) => +v.toFixed(3))).toEqual([0.1, 0.2, 0.7]);
    expect(Array.from(h.ghunnaAt(0)!).map((v) => +v.toFixed(3))).toEqual([0.6, 0.3, 0.1]);
    expect(Array.from(h.qalqalahAt(0)!)).toEqual([0, 0, 1]);
    expect(Array.from(h.qalqalahAt(1)!)).toEqual([1, 0, 0]);
    expect(h.tafkheemAt(2)).toBeNull();
    h.dropBefore(1);
    expect(h.tafkheemAt(1)).toBeNull();
  });
});

describe("speech_state gating", () => {
  const omit = { cls: "omitted_word" as const, llrFinal: 12, llrInter1: 3, need: 10 };
  const clean = { entropy: 0.1, confMean: 0.95, confMin: 0.9 };

  it("is a no-op without speech_state: same result with or without shortWord", () => {
    const base = gate({ ...omit, stats: clean });
    expect(base.pass).toBe(true);
    expect(gate({ ...omit, stats: clean, shortWord: true })).toEqual(base);
    expect(gate({ cls: "wrong_word", llrFinal: 11, llrInter1: null, need: 10, stats: {} }).pass).toBe(true);
  });

  it("asks a short omission over a wide spoken gap for a larger margin, while passing smooth narrow transitions", () => {
    const spoken = { ...clean, silenceMean: 0.2, speechMean: 0.7, nonSpeechMean: 0.1 };
    expect(gate({ ...omit, stats: spoken, shortWord: true, gapMs: 200 })).toMatchObject({ pass: false, uncertainty: 0.5, required: 15 });
    expect(gate({ ...omit, stats: spoken, shortWord: true })).toMatchObject({ pass: false, uncertainty: 0.5, required: 15 });
    expect(gate({ ...omit, llrFinal: 20, llrInter1: 20, stats: spoken, shortWord: true, gapMs: 200 }).pass).toBe(true);
    // A smooth transition between two words (< 160 ms) cannot hide a spoken word, even when speechMean is high.
    expect(gate({ ...omit, stats: { ...clean, silenceMean: 0.05, speechMean: 0.9, nonSpeechMean: 0.05 }, shortWord: true, gapMs: 80 }).pass).toBe(true);
    // A long word, a silent gap, or a substitution keeps the clean-audio cut.
    expect(gate({ ...omit, stats: spoken, shortWord: false, gapMs: 200 }).pass).toBe(true);
    expect(gate({ ...omit, stats: { ...spoken, silenceMean: 0.9, speechMean: 0.1, nonSpeechMean: 0 }, shortWord: true, gapMs: 200 }).pass).toBe(true);
    expect(gate({ ...omit, cls: "wrong_word", llrInter1: 12, stats: spoken, shortWord: true, gapMs: 200 }).pass).toBe(true);
    expect(gate({ ...omit, stats: spoken, shortWord: true, gapMs: 200 }, { shortOmissionSpeechAbove: 0.8 }).pass).toBe(true);
  });

  it("confirms nothing over a cough, a breath or a mic bump", () => {
    const cough = { ...clean, silenceMean: 0.1, speechMean: 0.2, nonSpeechMean: 0.7 };
    expect(gate({ cls: "wrong_word", llrFinal: 50, llrInter1: 50, need: 10, stats: cough }).pass).toBe(false);
    expect(gate({ cls: "added_word", llrFinal: 50, llrInter1: 50, need: 10, stats: cough }).pass).toBe(false);
    expect(gate({ cls: "wrong_word", llrFinal: 50, llrInter1: 50, need: 10, stats: cough }, { nonSpeechSuppressAbove: 0.8 }).pass).toBe(true);
  });
});

describe("the checker reads speech_state in an omission's gap", () => {
  const from = w(2, 255, 1), to = w(2, 255, 20);
  const base = find(from).start;
  const fi = find(w(2, 255, 15));
  const edits: Edit[] = [
    // `|` before every heard word after the first; none where فِى was left out.
    ...i3.words.filter((x) => x.start > base && x.start < find(to).end && x !== fi).map((x) => ({ kind: "ins" as const, at: x.start - base, text: "|" })),
    { kind: "del", at: fi.start - base, count: fi.end - fi.start },
  ];
  /** فِى (two phonemes) left out. Frames between phonemes (its gap among them, `|` included) read as `gapState`. */
  const run = (gapState?: [number, number, number]) => {
    const e0 = withPosteriors(i3, syntheticFixture(i3, { id: "g", from, to, edits }).evidence[0]);
    const n = e0.posteriors!.nFrames;
    const gap = (f: number) => !e0.phonemes.some((p) => p.p !== "|" && p.start <= f >> 1 && f >> 1 <= p.end);
    const aux = { startFrame: 0, nFrames: 2 * n, conf: Array(2 * n).fill(0.95), ...(gapState ? { speechState: Array.from({ length: 2 * n }, (_, f) => (gap(f) ? gapState : [0.05, 0.9, 0.05])).flat() } : {}) };
    const e: PhonemeEvidence = { ...e0, heads: { startFrame: 0, nFrames: n, vocab: i3.tokens.size + 1, aux } };
    const tracker = createTracker(i3);
    const checker = createChecker(i3);
    const events: CheckerEvent[] = [...checker.push(e, tracker.push(e)), ...checker.end(tracker.end())];
    return events.filter((x) => x.location.word === 15 && x.state !== "suspected").map((x) => `${x.state} ${x.errorClass}`);
  };

  it("confirms the omission over silence, as without the head", () => {
    expect(run()).toEqual(["confirmed omitted_word"]);
    expect(run([0.9, 0.05, 0.05])).toEqual(["confirmed omitted_word"]);
  });

  it("ends it uncertain when the gap was a cough, though the window around it is mostly speech", () => {
    expect(run([0.05, 0.1, 0.85])).toEqual(["uncertain omitted_word"]);
  });
});
