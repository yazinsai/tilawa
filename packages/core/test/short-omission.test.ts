import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PosteriorFrames, createChecker, createTracker, gate, loadReferenceIndex } from "../src/index.js";
import type { CheckerEvent, CheckerPolicy, PhonemeEvidence, ReferenceAssetV3, WordRef } from "../src/index.js";
import { syntheticFixture, withPosteriors } from "../src/fixtures/index.js";
import type { Edit } from "../src/fixtures/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3);
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;

describe("gate(): the early head on a short omission", () => {
  const clean = { entropy: 0.1, confMean: 0.95 };
  /** Issue 79: مِّن cut out of لَهُم مِّن مِّثْلِهِۦ. */
  const min = { cls: "omitted_word" as const, llrFinal: 6.85, llrInter1: 9.81, need: 10, stats: clean, shortWord: true };
  const on = { shortOmissionEarly: true };

  it("passes what the fused margin turns down, only when asked", () => {
    expect(gate(min).pass).toBe(false);
    expect(gate(min, on).pass).toBe(true);
    expect(gate({ ...min, llrFinal: 12, llrInter1: 12 }, on)).toEqual(gate({ ...min, llrFinal: 12, llrInter1: 12 }));
  });

  it("needs the early head to win clearly, and the final head not to prefer the written word", () => {
    expect(gate({ ...min, llrInter1: 7.9 }, on).pass).toBe(false);
    expect(gate({ ...min, llrFinal: -0.1 }, on).pass).toBe(false);
    expect(gate({ ...min, llrInter1: null }, on).pass).toBe(false);
  });

  it("leaves longer words, other mistakes and noise as they were", () => {
    expect(gate({ ...min, shortWord: false }, on).pass).toBe(false);
    expect(gate({ ...min, cls: "wrong_word" }, on).pass).toBe(false);
    expect(gate({ ...min, stats: { ...clean, nonSpeechMean: 0.7 } }, on).pass).toBe(false);
  });

  it("speaks only on clear audio, and where the gap holds no more speech than a cut leaves", () => {
    expect(gate({ ...min, llrInter1: 30, stats: { ...clean, confMean: 0.73 } }, on).pass).toBe(false);
    // 2:255:20, مَن: the cut leaves speech in the gap, which raises the fused margin to 15.
    const spoken = { ...min, llrFinal: 10.97, llrInter1: 9.91, gapMs: 640, stats: { ...clean, speechMean: 0.9 } };
    expect(gate(spoken)).toMatchObject({ pass: false, required: 15 });
    expect(gate(spoken, on).pass).toBe(true);
    // 880 ms of speech with no phone decoded: the word can be in there.
    expect(gate({ ...spoken, gapMs: 880 }, on).pass).toBe(false);
  });
});

describe("confirmShortOmission in the checker", () => {
  const from = w(36, 42, 1), to = w(36, 42, 6), missing = find(w(36, 42, 3)), base = find(from).start;
  const V = index.tokens.size + 1;
  const id = (t: string) => [...index.tokens].indexOf(t) + 1;
  /** The ayah without مِّن. The final head keeps a small share for the word it expects on every silent frame; the early head does not. */
  const run = (policy: CheckerPolicy, early: "agrees" | "absent" | "undecided") => {
    const edits: Edit[] = [{ kind: "del", at: missing.start - base, count: missing.end - missing.start }];
    const e0 = withPosteriors(index, syntheticFixture(index, { id: "s", from, to, edits }).evidence[0]);
    const p = e0.posteriors!, n = p.nFrames;
    const sharp = new PosteriorFrames(index.tokens.size);
    sharp.append(p);
    const inter1 = Array.from({ length: n }, (_, f) => (early === "undecided" ? Array(V).fill(-Math.log(V)) : Array.from(sharp.row(p.startFrame + f)))).flat();
    const ids = Array.from(p.ids), probs = Array.from(p.probs);
    for (let r = 0; r < n * p.k; r += p.k) if (ids[r] === 0) [id("م"), id("i")].forEach((t, j) => ((ids[r + 1 + j] = t), (probs[r + 1 + j] = 0.02)));
    const e: PhonemeEvidence = {
      ...e0, posteriors: { ...p, ids, probs },
      heads: { startFrame: p.startFrame, nFrames: n, vocab: V, ...(early !== "absent" && { inter1 }), aux: { startFrame: 2 * p.startFrame, nFrames: 2 * n, conf: Array(2 * n).fill(0.95) } },
    };
    const passage = { from, to };
    const tracker = createTracker(index, { mode: "memorization", passage });
    const checker = createChecker(index, { passage, policy });
    const events: CheckerEvent[] = [...checker.push(e, tracker.push(e)), ...checker.end(tracker.end())];
    return events.filter((x) => x.state !== "suspected").map((x) => `${x.state} ${x.errorClass} ${x.location.word}`);
  };

  it("confirms مِّن left out between two other م, and only when asked", () => {
    expect(run({}, "agrees")).toEqual(["uncertain omitted_word 3"]);
    expect(run({ confirmShortOmission: true }, "agrees")).toEqual(["confirmed omitted_word 3"]);
  });

  it("changes nothing without an early head, or when that head cannot tell", () => {
    expect(run({ confirmShortOmission: true }, "absent")).toEqual(run({}, "absent"));
    expect(run({ confirmShortOmission: true }, "undecided")).toEqual(["uncertain omitted_word 3"]);
  });
});
