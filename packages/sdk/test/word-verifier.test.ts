import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import type { CompletedPronunciationWord, PronunciationConfig, ReferenceIndex } from "@tilawa/core";
import {
  createWordVerifier,
  ctcViterbiAlign20ms,
  normalizeCropFbank,
  wordCtcPhoneLlr,
} from "../src/word-verifier.js";
import type { InferenceBackend } from "../src/model.js";

const TOKENS = "|ءبتثجحخدذرزسشصضطظعغفقكلمنهويںaiuAIU~";

describe("v5 LocalWordMicroscope verifier", () => {
  it("normalizes per-mel-bin CMVN accurately", () => {
    const t10 = 10;
    const raw = new Float32Array(t10 * 80);
    for (let t = 0; t < t10; t++) {
      for (let m = 0; m < 80; m++) raw[t * 80 + m] = m * 2 + (t % 2 === 0 ? -1 : 1);
    }
    const norm = normalizeCropFbank(raw, t10);
    for (let m = 0; m < 80; m++) {
      let mean = 0;
      for (let t = 0; t < t10; t++) mean += norm[t * 80 + m];
      mean /= t10;
      expect(Math.abs(mean)).toBeLessThan(1e-4);
      expect(Math.abs(Math.abs(norm[m]) - 1)).toBeLessThan(1e-3);
    }
  });

  it("aligns target tokens cleanly with 20 ms CTC Viterbi", () => {
    const t20 = 12;
    const vocab = 38;
    const lp = new Float32Array(t20 * vocab).fill(-10);
    // Token 5 at frames 2..3, token 31 ('a') at frames 5..7, token 8 at frames 9..10
    for (let t = 0; t < t20; t++) lp[t * vocab + 0] = -0.1;
    for (const t of [2, 3]) { lp[t * vocab + 0] = -8; lp[t * vocab + 5] = -0.05; }
    for (const t of [5, 6, 7]) { lp[t * vocab + 0] = -8; lp[t * vocab + 31] = -0.05; }
    for (const t of [9, 10]) { lp[t * vocab + 0] = -8; lp[t * vocab + 8] = -0.05; }
    const spans = ctcViterbiAlign20ms(lp, t20, [5, 31, 8], vocab);
    expect(spans).toEqual([[2, 4], [5, 8], [9, 11]]);
    const { llr, bestId } = wordCtcPhoneLlr(lp, t20, 5, 8, 32, vocab); // expecting 'i' (32) when 'a' (31) was spoken
    expect(bestId).toBe(31);
    expect(llr).toBeGreaterThan(9.5);
  });

  it("detects short vowel swap and missing shadda/ghunna through createWordVerifier", async () => {
    // Word: "بaنi" where 'a' (31) is expected but 'u' (33) is spoken, and 'ن' has shadda + held ghunna dropped.
    const t20 = 16;
    const vocab = 38;
    const lp = new Float32Array(t20 * vocab).fill(-12);
    for (let t = 0; t < t20; t++) lp[t * vocab + 0] = -0.1;
    // ب = id 3, a = id 31 (model hears u = id 33 strongly!), ن = id 27, i = id 32
    const put = (frames: number[], id: number, alt?: [number, number]) => {
      for (const t of frames) {
        lp[t * vocab + 0] = -10;
        lp[t * vocab + id] = alt ? -8.5 : -0.05;
        if (alt) lp[t * vocab + alt[0]] = alt[1];
      }
    };
    put([1, 2], 3);
    put([4, 5, 6], 31, [33, -0.05]); // expected 'a' (31), heard 'u' (33) -> LLR = +8.45
    put([8, 9, 10], 27);
    put([12, 13], 32);

    const gem = new Float32Array(t20 * 2);
    const gh = new Float32Array(t20 * 3);
    const taf = new Float32Array(t20 * 3);
    const qal = new Float32Array(t20 * 3);
    for (let t = 0; t < t20; t++) {
      gem[t * 2] = 4; gem[t * 2 + 1] = -4;     // P(gem=1) ~ 0.0003 (dropped shadda!)
      gh[t * 3 + 1] = 4; gh[t * 3 + 2] = -4;   // P(ghunna=held) ~ 0.0003 (dropped ghunna!)
      qal[t * 3 + 0] = 4;
    }

    const fakeBackend: InferenceBackend = {
      name: "fake-v5",
      async run() {
        return {
          log_probs: { type: "float32", data: lp, dims: [1, t20, vocab] },
          gem_logits: { type: "float32", data: gem, dims: [1, t20, 2] },
          tafkheem_logits: { type: "float32", data: taf, dims: [1, t20, 3] },
          ghunna_logits: { type: "float32", data: gh, dims: [1, t20, 3] },
          qalqalah_logits: { type: "float32", data: qal, dims: [1, t20, 3] },
          lengths_20ms: { type: "int64", data: BigInt64Array.from([BigInt(t20)]), dims: [1] },
        };
      },
      async release() {},
    };

    const verifier = createWordVerifier(
      {
        id: "tilawa-v5-word-microscope-int8",
        version: "1",
        base: "",
        file: "model.onnx",
        bytes: 1,
        sha256: "0",
        inventory: "tilawa-atomic-v3",
        tokens: TOKENS,
      },
      fakeBackend,
    );

    const index = {
      version: "ref-v3",
      inventoryId: "tilawa-atomic-v3",
      phonemes: "بaنi",
      words: [{ surah: 1, ayah: 1, word: 1, start: 0, end: 4 }],
      aux: { gem: "0010", tafkheem: "0000", ghunna: "0020", qalqalah: "0000", madd: "0000" },
    } as unknown as ReferenceIndex;

    const site: CompletedPronunciationWord = {
      wi: 0,
      prevWi: null,
      nextWi: null,
      cropStartFrame40: 0,
      cropEndFrame40: 10,
      confidence: 0.95,
      boundary: { pausedBefore: true, pausedAfter: false },
      occurrence: 1,
      isExactForm: () => false,
    };

    const rawFbank = new Float32Array(38 * 80);
    const res = await verifier.verifyWord(site, (a, b) => rawFbank.subarray(0, (b - a) * 80), 40, index, {});
    const classes = res.map((r) => r.judgment.errorClass).sort();
    expect(classes).toEqual(["ghunna", "missing_shadda", "short_vowel"]);
    const sv = res.find((r) => r.judgment.errorClass === "short_vowel")!;
    expect(sv.judgment.expected).toBe("بaنi");
    expect(sv.judgment.observed).toBe("بuنi");
    expect(sv.judgment.state).toBe("confirmed");
  });

  const runWordCase = async (opts: {
    word: string;
    gemAux: string;
    t20: number;
    spikes: number[];
    gemByFrame: Record<number, number>;
    isolatedWordForms?: string[];
    /** Log-probability of every letter not spoken in a frame. */
    floor?: number;
    pausedBefore?: boolean;
    cfg?: PronunciationConfig;
    site?: Partial<CompletedPronunciationWord>;
    spoken?: string;
    otherWords?: string[];
  }) => {
    const vocab = 38;
    const lp = new Float32Array(opts.t20 * vocab).fill(opts.floor ?? -12);
    for (let t = 0; t < opts.t20; t++) lp[t * vocab] = -0.1;
    for (let i = 0; i < opts.word.length; i++) {
      const ch = opts.spoken?.[i] ?? opts.word[i];
      if (ch === "-") continue;
      const id = TOKENS.indexOf(ch) + 1;
      const t = opts.spikes[i];
      lp[t * vocab] = -10;
      lp[t * vocab + id] = -0.05;
    }
    const gem = new Float32Array(opts.t20 * 2);
    for (let t = 0; t < opts.t20; t++) {
      const p = opts.gemByFrame[t] ?? 0.002;
      const logit = Math.log(p / (1 - p));
      gem[t * 2] = 0;
      gem[t * 2 + 1] = logit;
    }
    const fakeBackend: InferenceBackend = {
      name: "fake-v5-gem",
      async run() {
        return {
          log_probs: { type: "float32", data: lp, dims: [1, opts.t20, vocab] },
          gem_logits: { type: "float32", data: gem, dims: [1, opts.t20, 2] },
          lengths_20ms: { type: "int64", data: BigInt64Array.from([BigInt(opts.t20)]), dims: [1] },
        };
      },
      async release() {},
    };
    const verifier = createWordVerifier(
      {
        id: "tilawa-v5-word-microscope-int8",
        version: "1",
        base: "",
        file: "model.onnx",
        bytes: 1,
        sha256: "0",
        inventory: "tilawa-atomic-v3",
        tokens: TOKENS,
      },
      fakeBackend,
    );
    const others = opts.otherWords ?? [];
    const phonemes = opts.word + others.join("");
    let start = 0;
    const words = [opts.word, ...others].map((w, i) => ({ surah: 1, ayah: 1, word: i + 1, start, end: (start += w.length) }));
    const zeros = "0".repeat(phonemes.length);
    const index = {
      version: "ref-v3",
      inventoryId: "tilawa-atomic-v3",
      phonemes,
      words,
      ...(opts.isolatedWordForms ? { isolatedWordForms: opts.isolatedWordForms } : {}),
      aux: { gem: opts.gemAux, tafkheem: zeros, ghunna: zeros, qalqalah: zeros, madd: zeros },
    } as unknown as ReferenceIndex;
    const site: CompletedPronunciationWord = {
      wi: 0,
      prevWi: null,
      nextWi: null,
      cropStartFrame40: 0,
      cropEndFrame40: 10,
      confidence: 0.95,
      boundary: { pausedBefore: opts.pausedBefore ?? false, pausedAfter: false },
      occurrence: 1,
      isExactForm: () => false,
    };
    const rawFbank = new Float32Array(38 * 80);
    const res = await verifier.verifyWord({ ...site, ...opts.site }, (a, b) => rawFbank.subarray(0, (b - a) * 80), 40, index, opts.cfg ?? {});
    return res;
  };

  describe("an omitted internal short vowel", () => {
    const site = { internalVowelDrops: [{ position: 3, llr: 5 }] };
    const drop = { word: "كaتaبa", spoken: "كaت-بa", gemAux: "000000", spikes: [1, 4, 7, 10, 13, 16], t20: 20, gemByFrame: {}, site };

    it.each(["a", "i", "u"])("reports the shortened word for a missing %s", async (v) => {
      const word = "كaت" + v + "بa";
      const out = await runWordCase({ ...drop, word });
      expect(out.map(r => r.judgment)).toMatchObject([
        { errorClass: "short_vowel", expected: word, observed: "كaتبa", state: "confirmed" },
      ]);
    });

    it("needs both heads and preserves accepted forms and pauses", async () => {
      expect(await runWordCase({ ...drop, site: {} })).toEqual([]);
      expect(await runWordCase({ ...drop, spoken: drop.word })).toEqual([]);
      expect(await runWordCase({ ...drop, spikes: [1, 4, 7, 10, 32, 35], t20: 38 })).toEqual([]);
      expect(await runWordCase({ ...drop, site: { ...site, isExactForm: s => s === "كaتبa" } })).toEqual([]);
      expect(await runWordCase({ ...drop, spoken: "كaتaب-", site: {
        internalVowelDrops: [{ position: 5, llr: 10 }], boundary: { pausedBefore: false, pausedAfter: true },
      } })).toEqual([]);
    });

    it("keeps a real replacement and honors the selected classes and thresholds", async () => {
      const swap = await runWordCase({ ...drop, spoken: "كaتiبa" });
      expect(swap.map(r => r.judgment.observed)).toEqual(["كaتiبa"]);
      expect(await runWordCase({ ...drop, cfg: { classes: ["missing_shadda"] } })).toEqual([]);
      expect(await runWordCase({ ...drop, cfg: { slipNeed: 50 } })).toEqual([]);
      const low = await runWordCase({ ...drop, cfg: { minConf: 0.99 } });
      expect(low.map(r => r.judgment.state)).toEqual(["uncertain"]);
    });
  });

  describe("a letter replaced or left out, whatever word that makes", () => {
    const site = { earlyGain: () => 5 };
    const katab = { word: "كaتaبa", gemAux: "000000", spikes: [1, 4, 7, 10, 13, 16], t20: 20, gemByFrame: {}, site };
    const heard = async (o: Partial<Parameters<typeof runWordCase>[0]>) => (await runWordCase({ ...katab, ...o })).map(r => [r.judgment.errorClass, r.judgment.observed, r.judgment.state]);

    it("reports a consonant replaced by one far from it, first letter included", async () => {
      expect(await heard({ spoken: "كaلaبa" })).toEqual([["consonant_other", "كaلaبa", "confirmed"]]);
      expect(await heard({ spoken: "رaتaبa" })).toEqual([["consonant_other", "رaتaبa", "confirmed"]]);
    });

    it("reports a consonant left out with its vowel, on stronger evidence and unless the word opens the take", async () => {
      expect(await heard({ spoken: "كa--بa" })).toEqual([["consonant_other", "كaبa", "confirmed"]]);
      expect(await heard({ spoken: "كa--بa", site: { ...site, opensTake: true } })).toEqual([]);
      expect(await heard({ spoken: "كa--بa", floor: -6 })).toEqual([]);
      expect(await heard({ spoken: "كa--بa", floor: -6, cfg: { slipNeed: 8 } })).toEqual([["consonant_other", "كaبa", "confirmed"]]);
    });

    it("needs the early head to agree, and to be there", async () => {
      for (const spoken of ["كaلaبa", "كa--بa"]) {
        for (const other of [{ earlyGain: undefined }, { earlyGain: () => 2 }, { earlyGain: () => null }, { isExactForm: () => true }]) {
          expect(await heard({ spoken, site: { ...site, ...other } })).toEqual([]);
        }
      }
    });

    it("says nothing of the word as written, nor of a crop no spelling explains", async () => {
      expect(await heard({ spoken: "كaتaبa" })).toEqual([]);
      expect(await heard({ spoken: "كaلa--" })).toEqual([]);
    });

    it("does not judge the last letter before a pause, a letter beside its like, a hamza or a glide", async () => {
      const paused = { ...site, boundary: { pausedBefore: false, pausedAfter: true } };
      expect(await heard({ spoken: "كaتaلa", site: paused })).toEqual([]);
      expect(await heard({ spoken: "كa--بa", site: paused })).toEqual([]);
      expect(await heard({ word: "كaبaبa", spoken: "كa--بa" })).toEqual([]);
      expect(await heard({ word: "كaءaبa", spoken: "كa--بa" })).toEqual([]);
      expect(await heard({ word: "كiيaبa", spoken: "كi--بa" })).toEqual([]);
    });

    it("reads the word beside neighbours the crop holds only in part", async () => {
      const out = await heard({ spoken: "كaلaبa", otherWords: ["مiنهuم"], gemAux: "000000000000", site: { ...site, nextWi: 1 } });
      expect(out).toEqual([["consonant_other", "كaلaبa", "confirmed"]]);
    });

    it("honors the selected classes and thresholds", async () => {
      expect(await heard({ spoken: "كaلaبa", cfg: { classes: ["short_vowel"] } })).toEqual([]);
      expect(await heard({ spoken: "كaلaبa", cfg: { slipNeed: 50 } })).toEqual([]);
    });
  });

  describe("a consonant outside the makharij table", () => {
    const waw = { word: "وaلA", spoken: "فaلA", gemAux: "0000", spikes: [2, 5, 8, 11], t20: 14, gemByFrame: {} };

    it("reports a word-initial waw read as fa, and fa as waw", async () => {
      for (const [word, spoken] of [["وaلA", "فaلA"], ["فaلA", "وaلA"]]) {
        const out = await runWordCase({ ...waw, word, spoken });
        expect(out.map(r => r.judgment)).toMatchObject([
          { errorClass: "consonant_other", expected: word, observed: spoken, state: "confirmed" },
        ]);
      }
    });

    it("stays silent on the word as written, and on a swap that makes no word of the reference", async () => {
      expect(await runWordCase({ ...waw, spoken: waw.word })).toEqual([]);
      expect(await runWordCase({ ...waw, spoken: "وaمA" })).toEqual([]);
      expect(await runWordCase({ ...waw, word: "بaلA", spoken: "فaلA" })).toEqual([]);
    });

    it("reports a swap that makes another word of the reference", async () => {
      const out = await runWordCase({ ...waw, word: "قAلa", spoken: "مAلa", otherWords: ["مAلa"] });
      expect(out.map(r => r.judgment)).toMatchObject([{ errorClass: "consonant_other", observed: "مAلa" }]);
    });

    it("honors accepted forms, the isolated form, the selected classes and thresholds", async () => {
      expect(await runWordCase({ ...waw, site: { isExactForm: s => s === "فaلA" } })).toEqual([]);
      expect(await runWordCase({ ...waw, isolatedWordForms: ["فaلA"] })).toEqual([]);
      expect(await runWordCase({ ...waw, cfg: { classes: ["short_vowel"] } })).toEqual([]);
      expect(await runWordCase({ ...waw, cfg: { slipNeed: 50 } })).toEqual([]);
    });
  });

  it("requires stronger evidence of omission on long holds and at word boundaries", async () => {
    const base = { word: "بaنi", gemAux: "0010", t20: 20, spikes: [1, 3, 8, 11], gemByFrame: { 8: 0.08 } };
    expect((await runWordCase(base)).map(r => r.judgment.errorClass)).toEqual(["missing_shadda"]);
    expect(await runWordCase({ ...base, spikes: [0, 1, 8, 18] })).toEqual([]);
    expect(await runWordCase({ ...base, gemAux: "1000", gemByFrame: { 1: 0.08 } })).toEqual([]);
  });

  it("reads acoustic gemination peak across the consonant occupancy span when CTC spikes at an edge", async () => {
    const releaseSpike = await runWordCase({
      word: "بaنi",
      gemAux: "0010",
      t20: 16,
      spikes: [1, 3, 9, 12],
      gemByFrame: { 7: 0.85, 8: 0.9, 9: 0.05 },
    });
    expect(releaseSpike).toEqual([]);

    const onsetSpike = await runWordCase({
      word: "بaنi",
      gemAux: "0010",
      t20: 16,
      spikes: [1, 3, 5, 11],
      gemByFrame: { 5: 0.06, 6: 0.88, 7: 0.82 },
    });
    expect(onsetSpike).toEqual([]);
  });

  it("still flags a genuine dropped shadda and never borrows gemination across neighbor midpoints", async () => {
    const dropped = await runWordCase({
      word: "بaنi",
      gemAux: "0010",
      t20: 16,
      spikes: [1, 3, 9, 13],
      gemByFrame: { 1: 0.95, 4: 0.92, 5: 0.92, 12: 0.92, 13: 0.95 },
    });
    expect(dropped).toHaveLength(1);
    expect(dropped[0].judgment.state).toBe("confirmed");
    expect(dropped[0].judgment.score).toBeCloseTo(0.998, 3);
  });

  it("preserves explicit gemProbBelow thresholds over the local gemination peak", async () => {
    const base = {
      word: "بaنi",
      gemAux: "0010",
      t20: 16,
      spikes: [1, 3, 9, 12],
      gemByFrame: { 8: 0.3, 9: 0.05 },
    };
    expect(await runWordCase(base)).toEqual([]);
    expect(await runWordCase({ ...base, cfg: { gemProbBelow: 0.25 } })).toEqual([]);
    const strict = await runWordCase({ ...base, cfg: { gemProbBelow: 0.4 } });
    expect(strict).toHaveLength(1);
    expect(strict[0].judgment.score).toBeCloseTo(0.7, 2);
  });

  it("skips word-initial cross-word idgham after a pause while keeping connected idgham and sun-letter shaddas", async () => {
    const pausedIdgham = await runWordCase({
      word: "رaبi",
      gemAux: "1000",
      t20: 14,
      spikes: [2, 5, 8, 11],
      gemByFrame: {},
      isolatedWordForms: ["رaبi"],
      pausedBefore: true,
    });
    expect(pausedIdgham).toEqual([]);

    const connectedIdgham = await runWordCase({
      word: "رaبi",
      gemAux: "1000",
      t20: 14,
      spikes: [2, 5, 8, 11],
      gemByFrame: {},
      isolatedWordForms: ["رaبi"],
      pausedBefore: false,
    });
    expect(connectedIdgham).toHaveLength(1);

    const pausedSunLetter = await runWordCase({
      word: "رaحIم",
      gemAux: "10000",
      t20: 16,
      spikes: [2, 5, 8, 11, 14],
      gemByFrame: {},
      isolatedWordForms: ["ءaرaحIم"],
      pausedBefore: true,
    });
    expect(pausedSunLetter).toHaveLength(1);
  });

  const realOnnxPath = resolve(process.cwd(), "../../.scratch/v5/exports/tilawa-v5-word-microscope-int8.onnx");
  it.skipIf(!existsSync(realOnnxPath))("runs the real 2.2 MB int8 ONNX verifier in onnxruntime-node", async () => {
    const ort = await import("onnxruntime-node");
    const { ortBackend } = await import("../src/ort.js");
    const backend = await ortBackend(ort as unknown as Parameters<typeof ortBackend>[0], realOnnxPath, "onnxruntime-node", {
      executionProviders: ["cpu"],
      intraOpNumThreads: 1,
    });
    try {
      const t10 = 80;
      const fbank = new Float32Array(t10 * 80);
      const out = await backend.run({
        fbank: { type: "float32", data: fbank, dims: [1, t10, 80] },
        lengths: { type: "int64", data: BigInt64Array.from([BigInt(t10)]), dims: [1] },
      });
      expect(out.log_probs.dims).toEqual([1, 40, 38]);
      expect(out.gem_logits.dims).toEqual([1, 40, 2]);
      expect(out.tafkheem_logits.dims).toEqual([1, 40, 3]);
      expect(out.ghunna_logits.dims).toEqual([1, 40, 3]);
      expect(out.qalqalah_logits.dims).toEqual([1, 40, 3]);
      expect(Number((out.lengths_20ms.data as BigInt64Array)[0])).toBe(40);
    } finally {
      await backend.release();
    }
  });
});
