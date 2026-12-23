import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PosteriorFrames, confusionClass, createChecker, loadReferenceIndex, scorePhonemeSlip } from "../src/index.js";
import type { CheckerEvent, MultiHeadPosteriors, ReferenceAssetV3, WordRef } from "../src/index.js";
import { syntheticFixture, withPosteriors } from "../src/fixtures/index.js";
import type { Edit } from "../src/fixtures/index.js";

const idx = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3);
const ref = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const wordOf = (r: WordRef) => idx.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;

/** Oracle evidence of `said` on both heads (final and inter1), replayed through one checker in `mode`. */
function run(from: WordRef, to: WordRef, said: Edit[], mode: "memorization" | "pronunciation"): string[] {
  const V = idx.tokens.size + 1;
  const checker = createChecker(idx, { passage: { from, to }, policy: { confirm: { after: "next-word" } }, mode });
  const events: CheckerEvent[] = [];
  for (const c of syntheticFixture(idx, { id: "final-harakah", from, to, edits: said, chunkSize: 4 }).evidence) {
    const chunk = withPosteriors(idx, c);
    const p = chunk.posteriors!;
    const frames = new PosteriorFrames(idx.tokens.size);
    frames.append(p);
    const inter1: number[] = [];
    for (let f = p.startFrame; f < p.startFrame + p.nFrames; f++) inter1.push(...frames.row(f));
    chunk.heads = { startFrame: p.startFrame, nFrames: p.nFrames, vocab: V, inter1 } satisfies MultiHeadPosteriors;
    events.push(...checker.push(chunk, []));
  }
  events.push(...checker.end());
  return events.filter((e) => e.state === "confirmed").map((e) => `${e.errorClass} ${e.location.ayah}:${e.location.word} ${e.observed ?? ""}`.trim());
}

describe("early acoustic evidence for the V5 word verifier", () => {
  // Keep the final decode unchanged. Only the early head sees the acoustic edit.
  function evidence(heard: string, word = ref(104, 2, 2), position = 3) {
    const from = ref(word.surah, word.ayah, 1);
    const to = ref(word.surah, word.ayah, word.word + 1);
    const wi = idx.words.indexOf(wordOf(word));
    const at = idx.words[wi].start - wordOf(from).start + position;
    const checker = createChecker(idx, { passage: { from, to }, mode: "pronunciation", externalPronunciationVerifier: true });
    const [input] = syntheticFixture(idx, { id: "inside-word", from, to, chunkSize: 256 }).evidence;
    const chunk = withPosteriors(idx, input);
    const p = withPosteriors(idx, input, j => j === at ? [[heard, 0.99]] : undefined).posteriors!;
    const frames = new PosteriorFrames(idx.tokens.size);
    frames.append(p);
    const inter1: number[] = [];
    for (let f = p.startFrame; f < p.startFrame + p.nFrames; f++) inter1.push(...frames.row(f));
    chunk.heads = { startFrame: p.startFrame, nFrames: p.nFrames, vocab: idx.tokens.size + 1, inter1 };
    checker.push(chunk, []);
    checker.end();
    const site = checker.drainPronunciationWords().find(s => s.wi === wi);
    expect(site).toBeDefined();
    return site?.internalVowelDrops;
  }

  it("separates silence at an internal vowel from a vowel substitution", () => {
    expect(evidence("")).toMatchObject([{ position: 3, llr: expect.any(Number) }]);
    for (const vowel of "aiuAIU") expect(evidence(vowel)).toBeUndefined();
  });

  it("leaves endings, geminates and long-vowel contexts alone", () => {
    expect(evidence("", ref(104, 2, 2), 5)).toBeUndefined();
    expect(evidence("", ref(79, 41, 1))).toBeUndefined();
    expect(evidence("", ref(18, 61, 2))).toBeUndefined();
  });
});

describe("word-final short vowels (case endings) under oracle evidence", () => {
  // 2:2 ذَٰلِكَ ٱلْكِتَـٰبُ لَا رَيْبَ ... : ٱلْكِتَـٰبُ recited as ٱلْكِتَـٰبَ, mid-ayah (wasl).
  const from = ref(2, 2, 1), to = ref(2, 2, 7);
  const kitab = wordOf(ref(2, 2, 2));
  const at = kitab.end - 1 - wordOf(from).start;

  it("the written final vowel is a short vowel the oracle can swap", () => {
    expect(idx.phonemes[kitab.end - 1]).toBe("u");
  });

  it("is a clean pass with no swap in either mode", () => {
    expect(run(from, to, [], "memorization")).toEqual([]);
    expect(run(from, to, [], "pronunciation")).toEqual([]);
  });

  it("memorization mode reports the swapped case vowel as a wrong word, in both modes", () => {
    expect(run(from, to, [{ kind: "sub", at, to: "a" }], "memorization")).toEqual(["wrong_word 2:2 لكiتAبa"]);
    expect(run(from, to, [{ kind: "sub", at, to: "i" }], "memorization")).toEqual(["wrong_word 2:2 لكiتAبi"]);
    expect(run(from, to, [{ kind: "sub", at, to: "a" }], "pronunciation")).toEqual(["wrong_word 2:2 لكiتAبa"]);
  });

  it("a pause that drops the case vowel is the word, not a swap", () => {
    expect(run(from, to, [{ kind: "del", at, count: 1 }], "memorization")).toEqual([]);
  });

  it("an ayah-final word is not judged: its pausal form has no case vowel", () => {
    // 2:2:7 لِّلْمُتَّقِينَ ends the ayah; its written form is pausal.
    const last = wordOf(ref(2, 2, 7));
    expect(idx.phonemes[last.end - 1]).toBe("ن");
    expect(run(from, to, [{ kind: "ins", at: last.end - wordOf(from).start, text: "u" }], "memorization")).toEqual([]);
  });
});

describe("v4 expanded pronunciation slips (long vowels, vowel length, extended makharij)", () => {
  it("classifies long vowel swaps, vowel length swaps, and new makharij without altering legacy classes", () => {
    expect(confusionClass("A", "I")).toBe("long_vowel");
    expect(confusionClass("U", "I")).toBe("long_vowel");
    expect(confusionClass("A", "a")).toBe("vowel_length");
    expect(confusionClass("i", "I")).toBe("vowel_length");
    expect(confusionClass("ظ", "ذ")).toBe("consonant_zha_dhal");
    expect(confusionClass("ظ", "ض")).toBe("consonant_zha_dhal");
    expect(confusionClass("خ", "ح")).toBe("consonant_kha_ha");
    expect(confusionClass("خ", "غ")).toBe("consonant_kha_ha");
    expect(confusionClass("ش", "س")).toBe("consonant_shin_sin");
    // Existing pairs must preserve their exact classes
    expect(confusionClass("ذ", "ز")).toBe("consonant_dhal_zay");
    expect(confusionClass("ض", "د")).toBe("consonant_dad_dal");
    expect(confusionClass("ح", "ه")).toBe("consonant_h_ha");
  });

  it("scores single long-vowel, vowel-length, and double short-vowel slips cleanly", () => {
    const lv = scorePhonemeSlip({ expected: "قAلa", heard: "قIلa", llrFinal: 8, llrInter1: 7, conf: 0.9 });
    expect(lv?.errorClass).toBe("long_vowel");
    expect(lv?.state).toBe("confirmed");

    const vl = scorePhonemeSlip({ expected: "قAلa", heard: "قaلa", llrFinal: 8, llrInter1: 7, conf: 0.9 });
    expect(vl?.errorClass).toBe("vowel_length");
    expect(vl?.state).toBe("confirmed");

    const twoV = scorePhonemeSlip({ expected: "عaلiمa", heard: "عuلaمa", llrFinal: 8, llrInter1: 7, conf: 0.9 });
    expect(twoV?.errorClass).toBe("short_vowel");
    expect(twoV?.state).toBe("confirmed");
  });
});

describe("the V5 word verifier's crop of a last word", () => {
  it("keeps the sound of the last letter when nothing follows it, and stops at the next phone otherwise", () => {
    // 103:2 إِنَّ ٱلْإِنسَـٰنَ لَفِى خُسْرٍ, recited to its end.
    const from = ref(103, 2, 1), to = ref(103, 2, 4);
    const checker = createChecker(idx, { passage: { from, to }, mode: "pronunciation", externalPronunciationVerifier: true });
    const chunk = withPosteriors(idx, syntheticFixture(idx, { id: "final-ra", from, to, chunkSize: 256 }).evidence[0]);
    checker.push(chunk, []);
    checker.end();
    const crops = new Map(checker.drainPronunciationWords().map((s) => [idx.words[s.wi].word, s]));
    const phones = chunk.phonemes;
    const khusr = crops.get(4)!;
    expect(khusr.nextWi).toBeNull();
    // The ra's spike is the last phone; 160 ms of its trill stay in the crop.
    expect(khusr.cropEndFrame40).toBe(phones.at(-1)!.end + 1 + 4);
    // ٱلْإِنسَـٰنَ is cropped with لَفِى after it: up to the first phone of خُسْرٍ.
    const insan = crops.get(2)!;
    expect(insan.nextWi).toBe(khusr.wi - 1);
    expect(insan.cropEndFrame40).toBe(phones[wordOf(ref(103, 2, 4)).start - wordOf(from).start].start);
  });

  it("adds nothing after a final qalqalah letter", () => {
    // 113:1 قُلْ أَعُوذُ بِرَبِّ ٱلْفَلَقِ, recited to its end.
    const from = ref(113, 1, 1), to = ref(113, 1, 4);
    const checker = createChecker(idx, { passage: { from, to }, mode: "pronunciation", externalPronunciationVerifier: true });
    const chunk = withPosteriors(idx, syntheticFixture(idx, { id: "final-qaf", from, to, chunkSize: 256 }).evidence[0]);
    checker.push(chunk, []);
    checker.end();
    const falaq = checker.drainPronunciationWords().find((s) => idx.words[s.wi].word === 4)!;
    expect(chunk.phonemes.at(-1)!.p).toBe("ق");
    expect(falaq.cropEndFrame40).toBe(chunk.phonemes.at(-1)!.end + 1);
  });
});
