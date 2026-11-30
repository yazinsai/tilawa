import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PosteriorFrames, gate, loadReferenceIndex, uncertainty } from "../src/index.js";
import type { CheckerEvent, CheckerOptions, MultiHeadPosteriors, PhonemeEvidence, ReferenceAsset, WordRef } from "../src/index.js";
import { replayChecked, syntheticFixture, withPosteriors } from "../src/fixtures/index.js";
import type { Edit, Fixture } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v2.json", import.meta.url), "utf8")) as ReferenceAsset);
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;
const text = (r: WordRef) => index.phonemes.slice(find(r).start, find(r).end);
const from = w(2, 255, 1);
const target = w(2, 255, 23);
const at = (word: WordRef) => find(word).start - find(from).start;
const ALIEN = text(w(108, 1, 3));
const replaceWord = (word: WordRef, by: string): Edit[] => [
  { kind: "del", at: at(word), count: text(word).length },
  { kind: "ins", at: at(word), text: by },
];

describe("gate()", () => {
  const stats = { clean: { entropy: 0.1, confMean: 0.95, confMin: 0.9, snr: 35 }, noisy: { entropy: 1.5, confMean: 0.3, confMin: 0.05, snr: 2 } };

  it("is the static cut without any v2 signal: llr >= need", () => {
    expect(gate({ cls: "wrong_word", llrFinal: 10, llrInter1: null, need: 10, stats: {} })).toMatchObject({ pass: true, fused: 10, required: 10, uncertainty: 0 });
    expect(gate({ cls: "wrong_word", llrFinal: 9.99, llrInter1: null, need: 10, stats: {} }).pass).toBe(false);
  });

  it("fuses the heads per error class: alpha 0.5 for substitutions, 0.8 for omissions and additions", () => {
    expect(gate({ cls: "wrong_word", llrFinal: 20, llrInter1: 10, need: 10, stats: stats.clean }).fused).toBe(15);
    expect(gate({ cls: "omitted_word", llrFinal: 20, llrInter1: 10, need: 10, stats: stats.clean }).fused).toBe(18);
    expect(gate({ cls: "added_word", llrFinal: 20, llrInter1: 10, need: 10, stats: stats.clean }).fused).toBe(18);
    expect(gate({ cls: "wrong_word", llrFinal: 20, llrInter1: 10, need: 10, stats: {} }, { alpha: { wrong_word: 0.25 } }).fused).toBe(12.5);
  });

  it("keeps sharp cuts on clean audio and smoothly raises the bar as entropy, conf and SNR degrade", () => {
    expect(uncertainty(stats.clean)).toBe(0);
    expect(uncertainty(stats.noisy)).toBe(1);
    const mid = uncertainty({ confMean: 0.65 });
    expect(mid).toBeGreaterThan(0.3);
    expect(mid).toBeLessThan(0.7);
    const us = [0.85, 0.75, 0.65, 0.55, 0.45].map((c) => uncertainty({ confMean: c }));
    for (let i = 1; i < us.length; i++) expect(us[i]).toBeGreaterThan(us[i - 1]);
    const clean = gate({ cls: "wrong_word", llrFinal: 12, llrInter1: 12, need: 10, stats: stats.clean });
    const doubtful = gate({ cls: "wrong_word", llrFinal: 12, llrInter1: 12, need: 10, stats: { confMean: 0.65 } });
    expect(clean.pass).toBe(true);
    expect(doubtful.required).toBeGreaterThan(12);
    expect(doubtful.pass).toBe(false);
  });

  it("asks doubtful audio for cross-head agreement, and suppresses at full uncertainty", () => {
    const s = { confMean: 0.65 };
    expect(gate({ cls: "omitted_word", llrFinal: 60, llrInter1: 40, need: 10, stats: s }).pass).toBe(true);
    // The early head heard the written word: no agreement, however large the final head's margin.
    expect(gate({ cls: "omitted_word", llrFinal: 60, llrInter1: 2, need: 10, stats: s })).toMatchObject({ pass: false, agree: false });
    expect(gate({ cls: "omitted_word", llrFinal: 500, llrInter1: 500, need: 10, stats: stats.noisy }).pass).toBe(false);
  });

  it("uses span quality for gaps while still requiring support for the omission", () => {
    const input = { llrFinal: 20, llrInter1: 20, need: 10, stats: { entropy: 0.2, confMean: 0.8, confMin: 0.1, snr: 3 } };
    const cfg = { absenceSpanQuality: true };
    expect(gate({ ...input, cls: "omitted_word" }).pass).toBe(false);
    expect(gate({ ...input, cls: "omitted_word" }, cfg).pass).toBe(true);
    expect(gate({ ...input, cls: "skipped_passage" }, cfg).pass).toBe(true);
    expect(gate({ ...input, cls: "added_word" }, cfg).pass).toBe(false);
    expect(gate({ ...input, cls: "wrong_word" }, cfg).pass).toBe(false);
    expect(gate({ ...input, cls: "omitted_word", llrFinal: 2, llrInter1: 2 }, cfg).pass).toBe(false);
    expect(gate({ ...input, cls: "omitted_word", stats: { snr: 3 } }, cfg).pass).toBe(false);
    expect(gate({ ...input, cls: "omitted_word", stats: { confMean: 0.2, snr: 35 } }, cfg).pass).toBe(false);
  });
});

describe("uncertainty-adaptive confirmation in the checker", () => {
  /** The wrong-word session, chunked with top-k posteriors, plus Tilawa-v2 heads from `heads(chunk)`. */
  const session = (edits: Edit[], heads?: (p: NonNullable<PhonemeEvidence["posteriors"]>, frames: PosteriorFrames) => MultiHeadPosteriors): Fixture => {
    const f = syntheticFixture(index, { id: "g", from, to: w(2, 256, 10), edits, chunkSize: 8 });
    const all = f.evidence.flatMap((x) => x.phonemes);
    const whole = withPosteriors(index, { ...f.evidence[0], phonemes: all });
    const { k, startFrame, ids, probs } = whole.posteriors!;
    const frames = new PosteriorFrames(index.tokens.size);
    frames.append(whole.posteriors!);
    let a = startFrame;
    const evidence = f.evidence.map((x, i) => {
      const b = i + 1 < f.evidence.length ? f.evidence[i + 1].phonemes[0].start : startFrame + whole.posteriors!.nFrames;
      const rows = { k, startFrame: a, nFrames: b - a, ids: Array.from(ids).slice((a - startFrame) * k, (b - startFrame) * k), probs: Array.from(probs).slice((a - startFrame) * k, (b - startFrame) * k) };
      a = b;
      return { ...x, posteriors: rows, ...(heads ? { heads: heads(rows, frames) } : {}) };
    });
    return { ...f, evidence };
  };
  const V = index.tokens.size + 1;
  /** Heads whose early head agrees with the final one (same rows) or hears nothing (uniform), at a given conf / SNR. */
  const heads = (conf: number, snr: number, inter1: "same" | "flat") => (p: { startFrame: number; nFrames: number }, frames: PosteriorFrames): MultiHeadPosteriors => {
    const rows: number[] = [];
    for (let f = p.startFrame; f < p.startFrame + p.nFrames; f++) {
      const r = frames.row(f);
      for (let i = 0; i < V; i++) rows.push(inter1 === "same" ? r[i] : -Math.log(V));
    }
    return { startFrame: p.startFrame, nFrames: p.nFrames, vocab: V, inter1: rows, snr: Array(p.nFrames).fill(snr), aux: { startFrame: 2 * p.startFrame, nFrames: 2 * p.nFrames, conf: Array(2 * p.nFrames).fill(conf) } };
  };
  const states = (events: CheckerEvent[]) => events.filter((e) => e.state !== "suspected").map((e) => `${e.state} ${e.errorClass}`);
  const check = (f: Fixture, o: CheckerOptions = {}) => states(replayChecked(index, f, {}, o));
  const wrong = replaceWord(target, ALIEN);

  it("confirms on clean, confident audio exactly as the v1 checker does", () => {
    expect(check(session(wrong))).toEqual(["confirmed wrong_word"]);
    expect(check(session(wrong, heads(0.97, 35, "same")))).toEqual(["confirmed wrong_word"]);
  });

  it("ends uncertain on noisy, low-confidence audio instead of firing a red warning", () => {
    expect(check(session(wrong, heads(0.2, 3, "same")))).toEqual(["uncertain wrong_word"]);
  });

  it("downgrades doubtful audio when the early head does not back the final head", () => {
    const doubtful = { gating: { conf: { clean: 0.95, noisy: 0.6 } } };
    expect(check(session(wrong, heads(0.8, 35, "same")), { v2: doubtful })).toEqual(["confirmed wrong_word"]);
    expect(check(session(wrong, heads(0.8, 35, "flat")), { v2: doubtful })).toEqual(["uncertain wrong_word"]);
  });

  it("is off when disabled, whatever the heads say", () => {
    expect(check(session(wrong, heads(0.2, 3, "flat")), { v2: { gating: { enabled: false } } })).toEqual(["confirmed wrong_word"]);
  });

  it("never fires on clean recitation, with or without heads", () => {
    expect(check(session([], heads(0.97, 35, "same")))).toEqual([]);
    expect(check(session([], heads(0.2, 3, "flat")))).toEqual([]);
  });
});
