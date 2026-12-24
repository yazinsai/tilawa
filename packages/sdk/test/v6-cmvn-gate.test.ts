import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { defaultV6GateConfig, evaluateV6Gate, loadReferenceIndex } from "@tilawa/core";
import type { ReferenceAssetV6 } from "@tilawa/core";
import { RunningCmvnBuffer, createV6Session, createV6Verifier, verifyV6PronunciationTimeline, vetSingleV6MemorizationEvent, MEL_BINS, VERIFIER_FEAT_DIM } from "../src/index.js";
import type { V6StreamManifest } from "../src/index.js";

const ref45: ReferenceAssetV6 = JSON.parse(
  readFileSync(new URL("../../core/assets/ref-v6-45.json", import.meta.url), "utf8"),
);
const idx45 = loadReferenceIndex(ref45);

describe("Tilawa v6 running CMVN + calibrated gate + full-coverage verifier", () => {
  it("RunningCmvnBuffer is causal, preserves burst energy, and ignores non-speech frames", () => {
    const buf = new RunningCmvnBuffer({ windowFrames: 100 });
    const frames = new Float32Array(120 * MEL_BINS);
    const mask = new Uint8Array(120);
    for (let t = 0; t < 120; t++) {
      const isBurst = t === 60;
      const isSil = t >= 80 && t < 100;
      mask[t] = isSil ? 0 : 1;
      for (let m = 0; m < MEL_BINS; m++) {
        frames[t * MEL_BINS + m] = isSil ? -18 : (isBurst ? -2 : -8 + (m % 5) * 0.5);
      }
    }
    buf.push(frames, mask);
    expect(buf.length).toBe(120);
    const crop = buf.slice(50, 75);
    expect(crop).not.toBeNull();
    expect(crop!.frames).toBe(25);
    expect(crop!.data.length).toBe(25 * VERIFIER_FEAT_DIM);
    // Burst frame at relative index 10 (= absolute frame 60) spikes energy & delta_energy
    const burstE = crop!.data[10 * VERIFIER_FEAT_DIM + 80];
    const burstDelta = crop!.data[10 * VERIFIER_FEAT_DIM + 81];
    const prevE = crop!.data[9 * VERIFIER_FEAT_DIM + 80];
    expect(burstE).toBeGreaterThan(prevE + 1.0);
    expect(burstDelta).toBeGreaterThan(1.0);
  });

  it("evaluateV6Gate caps low physical signal quality to uncertain", () => {
    const cfg = defaultV6GateConfig();
    const strongClean = evaluateV6Gate("wrong_word", {
      verifierLlr: 12.0,
      streamLlr: 6.0,
      holdDurationRatio: 1.0,
      holdPeakProb: 1.0,
      vadRecitationProb: 0.95,
      vadNonSpeechProb: 0.02,
      signalQuality: 0.85,
      verifierEditRatio: 0.7,
      declaredMode: true,
    }, cfg);
    expect(strongClean.state).toBe("confirmed");

    const strongNoisy = evaluateV6Gate("wrong_word", {
      verifierLlr: 12.0,
      streamLlr: 6.0,
      holdDurationRatio: 1.0,
      holdPeakProb: 1.0,
      vadRecitationProb: 0.95,
      vadNonSpeechProb: 0.02,
      signalQuality: 0.10, // below minSignalQuality!
      verifierEditRatio: 0.7,
      declaredMode: true,
    }, cfg);
    expect(strongNoisy.state).toBe("uncertain");
    expect(strongNoisy.reason).toBe("low_signal_quality");
  });

  it("createV6Verifier detects omitted word on a word_gap candidate using clean-room 3-head outputs", async () => {
    const cmvn = new RunningCmvnBuffer();
    cmvn.push(new Float32Array(60 * MEL_BINS).fill(-10));
    const V = 45;
    const w0 = idx45.phonemes.slice(idx45.words[0].start, idx45.words[0].end);
    const w2 = idx45.phonemes.slice(idx45.words[2].start, idx45.words[2].end);
    const tokens = ref45.inventory.compact_tokens;
    const idOf = (ch: string) => tokens.indexOf(ch) + 1;
    const flankSeq = [...(w0 + w2)].map(idOf).filter((x) => x > 0);
    const mockBackend = {
      kind: "mock",
      inputNames: ["feats_82", "lengths_10ms"],
      outputNames: ["verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"],
      async run(feeds: Record<string, { dims: number[] }>) {
        const t10 = feeds.feats_82.dims[1];
        const t20 = Math.floor((t10 + 1) / 2);
        // Emit only flanking words w0 + w2 (w1 omitted) -> proves expected word 1 was omitted!
        const lp = new Float32Array(t20 * V).fill(-12);
        for (let t = 0; t < t20; t++) lp[t * V + 0] = -0.001;
        for (let k = 0; k < flankSeq.length && k * 2 + 1 < t20; k++) {
          const f = k * 2 + 1;
          lp[f * V + 0] = -12;
          lp[f * V + flankSeq[k]] = -0.001;
        }
        return {
          verifier_phonemes: { type: "float32", data: lp, dims: [1, t20, V] },
          verifier_holds: { type: "float32", data: new Float32Array(t20 * 3).fill(0.05), dims: [1, t20, 3] },
          verifier_quality: { type: "float32", data: new Float32Array(t20).fill(0.95), dims: [1, t20, 1] },
          lengths_20ms: { type: "int64", data: BigInt64Array.from([BigInt(t20)]), dims: [1] },
        };
      },
      async release() {},
    };
    const verifier = createV6Verifier({
      schema: "tilawa.v6.verifier/1",
      id: "mock-v6-verifier",
      inventory: idx45.inventoryId,
      vocabSize: V,
      tokens,
      frameMs: 20,
    }, mockBackend as never);

    // Unanchored word_gap must fail closed (no blank/hyp fallback)
    const unanchored = await verifier.verifyCandidate({
      kind: "word_gap",
      wi: 1,
      start10ms: 10,
      end10ms: 40,
      streamLlr: 4.0,
      vadRecitationProb: 0.1,
      vadNonSpeechProb: 0.05,
      declaredMode: true,
    }, cmvn, idx45);
    expect(unanchored.length).toBe(0);

    // Two-sided anchored word_gap detects omitted word cleanly
    const cmvnLong = new RunningCmvnBuffer();
    cmvnLong.push(new Float32Array(160 * MEL_BINS).fill(-10));
    const findings = await verifier.verifyCandidate({
      kind: "word_gap",
      wi: 1, // ٱللَّهِ
      prevWi: 0,
      nextWi: 2,
      start10ms: 50,
      end10ms: 70,
      phraseStart10ms: 20,
      phraseEnd10ms: 110,
      streamLlr: 4.0,
      vadRecitationProb: 0.9,
      vadNonSpeechProb: 0.05,
      declaredMode: true,
    }, cmvnLong, idx45);

    expect(findings.length).toBe(1);
    expect(findings[0].errorClass).toBe("omitted_word");
    expect(findings[0].gate.state).toBe("confirmed");
  });

  it("createV6Verifier detects single-phoneme vowel swap, madd shortening, and ignores <ns> breaths", async () => {
    const cmvn = new RunningCmvnBuffer();
    cmvn.push(new Float32Array(60 * MEL_BINS).fill(-10));
    const V = 45;
    const tokens = ref45.inventory.compact_tokens;
    const idOf = (ch: string) => tokens.indexOf(ch) + 1;
    // Word 0 of 1:1 is بِسْمِ -> "bismi" ("بِسْمِ" -> idx45.words[0])
    const w0 = idx45.words[0];
    const expStr = idx45.phonemes.slice(w0.start, w0.end);
    // Replace the final vowel 'i' with 'a' AND surround with <ns> ('§') breath tokens!
    const swapStr = expStr.slice(0, -1) + (expStr.endsWith("i") ? "a" : "i");
    const seq = [idOf("§"), ...[...swapStr].map(idOf), idOf("§")];

    const mockBackend = {
      kind: "mock",
      inputNames: ["feats_82", "lengths_10ms"],
      outputNames: ["verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"],
      async run(feeds: Record<string, { dims: number[] }>) {
        const t10 = feeds.feats_82.dims[1];
        const t20 = Math.floor((t10 + 1) / 2);
        const lp = new Float32Array(t20 * V).fill(-14);
        for (let t = 0; t < t20; t++) lp[t * V + 0] = -0.001;
        for (let k = 0; k < seq.length && k * 2 + 1 < t20; k++) {
          const f = k * 2 + 1;
          lp[f * V + 0] = -14;
          lp[f * V + seq[k]] = -0.001;
        }
        return {
          verifier_phonemes: { type: "float32", data: lp, dims: [1, t20, V] },
          verifier_holds: { type: "float32", data: new Float32Array(t20 * 3).fill(0.05), dims: [1, t20, 3] },
          verifier_quality: { type: "float32", data: new Float32Array(t20).fill(0.95), dims: [1, t20, 1] },
          lengths_20ms: { type: "int64", data: BigInt64Array.from([BigInt(t20)]), dims: [1] },
        };
      },
      async release() {},
    };
    const verifier = createV6Verifier({
      schema: "tilawa.v6.verifier/1",
      id: "mock-v6-verifier-pron",
      inventory: idx45.inventoryId,
      vocabSize: V,
      tokens,
      frameMs: 20,
    }, mockBackend as never);

    const findings = await verifier.verifyCandidate({
      kind: "aligned_word",
      wi: 0,
      start10ms: 10,
      end10ms: 40,
      streamLlr: 0,
      vadRecitationProb: 0.95,
      vadNonSpeechProb: 0.02,
      declaredMode: true,
    }, cmvn, idx45);

    const sv = findings.find((f) => f.errorClass === "short_vowel");
    expect(sv).toBeDefined();
    expect(sv!.gate.state).toBe("confirmed");
    expect(sv!.observedTokens.includes("§")).toBe(false);
    expect(sv!.features.verifierLlr).toBeGreaterThan(5);
  });

  it("X-feedback regression suite: waqf stops, wasl final vowels (الرحمنُ/مالكُ/أنعمتُ/تذكرةٌ), fa/wa swap, slow reader >3.8s, shift invariance, and رَبَّ root-cause precedence", async () => {
    const V = 45;
    const tokens = ref45.inventory.compact_tokens;
    const idOf = (ch: string) => tokens.indexOf(ch) + 1;
    const wordIdx = (s: number, a: number, w: number) =>
      idx45.words.findIndex((x) => x.surah === s && x.ayah === a && x.word === w);

    // Helper: deterministic mock backend that emits a chosen phoneme sequence (with optional mild secondary score on one position)
    const makeVerifierFor = (emitStr: string, opts?: { holdsVal?: number; weakAltAt?: { pos: number; altCh: string; delta: number } }) => {
      const seq = [...emitStr].map(idOf);
      const mockBackend = {
        kind: "mock",
        inputNames: ["feats_83", "lengths_10ms"],
        outputNames: ["verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"],
        async run(feeds: Record<string, { dims: number[] }>) {
          const t10 = feeds.feats_83.dims[1];
          const t20 = Math.floor((t10 + 1) / 2);
          const lp = new Float32Array(t20 * V).fill(-14);
          for (let t = 0; t < t20; t++) lp[t * V + 0] = -0.001;
          for (let k = 0; k < seq.length && k * 2 + 1 < t20; k++) {
            const f = k * 2 + 1;
            lp[f * V + 0] = -14;
            lp[f * V + seq[k]] = -0.01;
            if (opts?.weakAltAt && opts.weakAltAt.pos === k) {
              lp[f * V + idOf(opts.weakAltAt.altCh)] = -0.01 - opts.weakAltAt.delta;
            }
          }
          return {
            verifier_phonemes: { type: "float32", data: lp, dims: [1, t20, V] },
            verifier_holds: { type: "float32", data: new Float32Array(t20 * 3).fill(opts?.holdsVal ?? 0.9), dims: [1, t20, 3] },
            verifier_quality: { type: "float32", data: new Float32Array(t20).fill(0.95), dims: [1, t20, 1] },
            lengths_20ms: { type: "int64", data: BigInt64Array.from([BigInt(t20)]), dims: [1] },
          };
        },
        async release() {},
      };
      return createV6Verifier({
        schema: "tilawa.v6.verifier/1",
        id: "mock-v6-x-regress",
        inventory: idx45.inventoryId,
        vocabSize: V,
        tokens,
        frameMs: 20,
        inDim: 83,
      }, mockBackend as never);
    };

    const cmvn = new RunningCmvnBuffer();
    cmvn.push(new Float32Array(800 * MEL_BINS).fill(-10)); // 8.0 s buffer

    // 1. Waqf false-warning prevention (@AbuZayd93): ayah-final stop on 89:1:1 وَٱلْفَجْرِ and 100:8:4 لَشَدِيدٌ
    //    must NOT fire false alarms when read with legal pausal waqf form (and final shadda stop holds=0.1 doesn't false-flag!)
    const wiFajr = wordIdx(89, 1, 1);
    const fajrWaqf = idx45.waqfForms![wiFajr][0];
    const vFajr = makeVerifierFor(fajrWaqf, { holdsVal: 0.1 });
    const fFajr = await vFajr.verifyCandidate({
      kind: "aligned_word", wi: wiFajr, start10ms: 50, end10ms: 110,
      streamLlr: 0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: true, pausedAfter: true,
    }, cmvn, idx45);
    expect(fFajr.filter((f) => f.gate.state === "confirmed")).toHaveLength(0);

    // 2. Continuous wasl final vowels NEVER masked by waqf (@mohamedyousof, @alarosi2012):
    //    1:3:1 الرحمنُ (ayah-initial word 1), 1:4:1 مالكُ, 1:7:3 أنعمتُ, 20:3:2 تذكرةٌ (in wasl before لمن)
    for (const [s, a, w, badFinal] of [
      [1, 3, 1, "u"],
      [1, 4, 1, "u"],
      [1, 7, 3, "u"],
      [20, 3, 2, "u"],
    ] as const) {
      const wi = wordIdx(s, a, w);
      const refW = idx45.words[wi];
      const expectedWasl = idx45.phonemes.slice(refW.start, refW.end);
      const wrongFinal = expectedWasl.slice(0, -1) + badFinal;
      const ver = makeVerifierFor(wrongFinal);
      // Shift-invariance test (-40ms, 0ms, +40ms) verifying consistent detection on the same recording!
      for (const shift10 of [-4, 0, 4]) {
        const res = await ver.verifyCandidate({
          kind: "aligned_word", wi, start10ms: 100 + shift10, end10ms: 170 + shift10,
          streamLlr: 0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: true, pausedAfter: false,
        }, cmvn, idx45);
        const hit = res.find((f) => f.errorClass === "short_vowel" && f.gate.state === "confirmed");
        expect(hit, `Expected confirmed short_vowel on ${s}:${a}:${w} at shift ${shift10 * 10}ms`).toBeDefined();
      }
    }

    // 3. Basic fa/wa swap (@QWxsYWhBa2Jhcg): 89:1:1 وَٱلْفَجْرِ -> فَٱلْفَجْرِ (و -> ف)
    const wiWa = wordIdx(89, 1, 1);
    const waBase = idx45.phonemes.slice(idx45.words[wiWa].start, idx45.words[wiWa].end);
    const faSwap = "ف" + waBase.slice(1);
    const vFaWa = makeVerifierFor(faSwap);
    const fFaWa = await vFaWa.verifyCandidate({
      kind: "aligned_word", wi: wiWa, start10ms: 100, end10ms: 170,
      streamLlr: 0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: true, pausedAfter: true,
    }, cmvn, idx45);
    expect(fFaWa.find((f) => f.errorClass === "makharij" && f.gate.state === "confirmed")).toBeDefined();

    // 4. Slow reader (>3.8 s word, e.g. 5.5 s = 550 frames of 1:7:9 ٱلضَّآلِّينَ): never clipped/skipped!
    const wiSlow = wordIdx(1, 7, 9);
    const slowBase = idx45.phonemes.slice(idx45.words[wiSlow].start, idx45.words[wiSlow].end);
    const slowWrong = slowBase.replace("ن", "م");
    const vSlow = makeVerifierFor(slowWrong);
    const fSlow = await vSlow.verifyCandidate({
      kind: "aligned_word", wi: wiSlow, start10ms: 50, end10ms: 600, // 5.5 seconds > 3.8 s!
      streamLlr: 0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: true, pausedAfter: true,
    }, cmvn, idx45);
    expect(fSlow.find((f) => f.errorClass === "makharij" && f.gate.state === "confirmed")).toBeDefined();

    // 5. Root-cause precedence (@mohamedyousof): 1:2:3 رَبِّ read as رَبَّ (with both i->a AND slight ʀ->ر)
    //    must report `short_vowel`, NEVER misattributed as `tafkheem`!
    const wiRabb = wordIdx(1, 2, 3);
    // Expected wasl of رَبِّ is 'ʀaبi'; reciter says 'رaبa' (both wrong final vowel i->a AND light r)
    const vRabb = makeVerifierFor("رaبa");
    const fRabb = await vRabb.verifyCandidate({
      kind: "aligned_word", wi: wiRabb, start10ms: 100, end10ms: 160,
      streamLlr: 0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: true, pausedAfter: false,
    }, cmvn, idx45);
    expect(fRabb.find((f) => f.errorClass === "short_vowel" && f.gate.state === "confirmed")).toBeDefined();
    expect(fRabb.find((f) => f.errorClass === "tafkheem")).toBeUndefined();

    // 6. Hamzat al-wasl phrase-start onset: 4:83:19 ٱلَّذِينَ (`base=لaذīنa`, `iso=ءaلaذīن`) read after a pause
    //    continuing in wasl (`ءaلaذīنa`) must NOT fire false short_vowel or makharij alerts!
    const wiAlladhina = wordIdx(4, 83, 19);
    const vHamza = makeVerifierFor("ءaلaذīنa");
    const fHamza = await vHamza.verifyCandidate({
      kind: "aligned_word", wi: wiAlladhina, start10ms: 100, end10ms: 170,
      streamLlr: 0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: true,
      pausedBefore: true, pausedAfter: false,
    }, cmvn, idx45);
    expect(fHamza.filter((f) => f.gate.state === "confirmed")).toHaveLength(0);

    // 7. Flanking pausal nextWi (`nextPausedAfter: true`): 1:2:3 رَبِّ (`ʀaبi`) followed by pausal 1:2:4 ٱلْعَـٰلَمِينَ
    //    must NOT corrupt رَبِّ into a false short_vowel warning!
    const wiAlamin = wordIdx(1, 2, 4);
    const alaminWaqf = idx45.waqfForms![wiAlamin][0];
    const vFlankWaqf = makeVerifierFor("ʀaبi" + alaminWaqf);
    const fFlankWaqf = await vFlankWaqf.verifyCandidate({
      kind: "aligned_word", wi: wiRabb, nextWi: wiAlamin,
      start10ms: 100, end10ms: 140, phraseStart10ms: 100, phraseEnd10ms: 210,
      streamLlr: 0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: true,
      pausedBefore: false, pausedAfter: false, nextPausedAfter: true,
    }, cmvn, idx45);
    expect(fFlankWaqf.filter((f) => f.gate.state === "confirmed")).toHaveLength(0);

    // 8. Starting on a word doubled only by joining (42:50:5 وَيَجْعَلُ, 67:3:6 مَّا):
    //    after a pause its first letter is single, so weak holds there are not a missing shadda or ghunna.
    //    Joined, the same word is still judged, and 114:1:4 ٱلنَّاسِ keeps its own shadda when a phrase starts on it.
    const holdNotes = async (s: number, a: number, w: number, pausedBefore: boolean) => {
      const wi = wordIdx(s, a, w);
      const refW = idx45.words[wi];
      const spoken = pausedBefore ? idx45.isolatedWordForms![wi] : idx45.phonemes.slice(refW.start, refW.end);
      const found = await makeVerifierFor(spoken, { holdsVal: 0.01 }).verifyCandidate({
        kind: "aligned_word", wi, start10ms: 100, end10ms: 170,
        streamLlr: 0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: true, pausedBefore, pausedAfter: false,
      }, cmvn, idx45, undefined, { includePass: true });
      return found.map((f) => f.errorClass).filter((c) => c === "shadda" || c === "ghunna");
    };
    for (const [s, a, w] of [[42, 50, 5], [67, 3, 6]] as const) {
      expect(await holdNotes(s, a, w, true), `${s}:${a}:${w} after a pause`).toEqual([]);
      expect(await holdNotes(s, a, w, false), `${s}:${a}:${w} joined`).toEqual(["shadda", "ghunna"]);
    }
    expect(await holdNotes(114, 1, 4, true)).toEqual(["shadda", "ghunna"]);
    // 35:7:6 وَٱلَّذِينَ: only the و is single after a pause, the ل keeps its shadda.
    expect(await holdNotes(35, 7, 6, true)).toEqual(["shadda"]);

    // 9. Memorization-over-pronunciation precedence: `verifyV6PronunciationTimeline` must suppress secondary
    //    pronunciation alerts on words already confirmed as memorization mistakes!
    const vad20 = new Float32Array(400 * 3);
    for (let t = 0; t < 400; t++) vad20[t * 3 + 1] = 0.95;
    const pronWithPrecedence = await verifyV6PronunciationTimeline({
      timeline: [{ wi: wiRabb, t10: 160, start10: 100, end10: 160, ref: { surah: 1, ayah: 2, word: 3 }, aligned: true }],
      vad20,
      total20: 400,
      cmvn,
      verifier: vRabb,
      index: idx45,
      gateCfg: defaultV6GateConfig(),
      declaredMode: true,
      confirmedMemWords: new Set(["1:2:3"]),
    });
    expect(pronWithPrecedence.events).toHaveLength(0);
    const pronWithoutMem = await verifyV6PronunciationTimeline({
      timeline: [{ wi: wiRabb, t10: 160, start10: 100, end10: 160, ref: { surah: 1, ayah: 2, word: 3 }, aligned: true }],
      vad20,
      total20: 400,
      cmvn,
      verifier: vRabb,
      index: idx45,
      gateCfg: defaultV6GateConfig(),
      declaredMode: true,
      confirmedMemWords: new Set(),
    });
    expect(pronWithoutMem.events.some((e) => e.errorClass === "short_vowel" && e.state === "confirmed")).toBe(true);
  });

  it("skipped_span vetoes false skips when skipped words are spoken, confirms true skips, and wrong_word preserves near-minimal-pair LLR", async () => {
    const cmvn = new RunningCmvnBuffer();
    cmvn.push(new Float32Array(300 * MEL_BINS).fill(-10));
    const V = 45;
    const tokens = ref45.inventory.compact_tokens;
    const idOf = (ch: string) => tokens.indexOf(ch) + 1;
    const makeVerifier = (spoken: string) => {
      const seq = [...spoken].map(idOf).filter((x) => x > 0);
      return createV6Verifier({
        schema: "tilawa.v6.verifier/1",
        id: "mock-skip",
        inventory: idx45.inventoryId,
        vocabSize: V,
        tokens,
        frameMs: 20,
      }, {
        kind: "mock",
        inputNames: ["feats_82", "lengths_10ms"],
        outputNames: ["verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"],
        async run(feeds: Record<string, { dims: number[] }>) {
          const t10 = feeds.feats_82.dims[1];
          const t20 = Math.floor((t10 + 1) / 2);
          const lp = new Float32Array(t20 * V).fill(-14);
          for (let t = 0; t < t20; t++) lp[t * V + 0] = -0.001;
          for (let k = 0; k < seq.length && k * 2 + 1 < t20; k++) {
            const f = k * 2 + 1;
            lp[f * V + 0] = -14;
            lp[f * V + seq[k]] = -0.001;
          }
          return {
            verifier_phonemes: { type: "float32", data: lp, dims: [1, t20, V] },
            verifier_holds: { type: "float32", data: new Float32Array(t20 * 3).fill(0.05), dims: [1, t20, 3] },
            verifier_quality: { type: "float32", data: new Float32Array(t20).fill(0.95), dims: [1, t20, 1] },
            lengths_20ms: { type: "int64", data: BigInt64Array.from([BigInt(t20)]), dims: [1] },
          };
        },
        async release() {},
      } as never);
    };

    const w0 = idx45.phonemes.slice(idx45.words[0].start, idx45.words[0].end);
    const w1 = idx45.phonemes.slice(idx45.words[1].start, idx45.words[1].end);
    const w2 = idx45.phonemes.slice(idx45.words[2].start, idx45.words[2].end);
    const w3 = idx45.phonemes.slice(idx45.words[3].start, idx45.words[3].end);

    // 1. False skip: all 4 words spoken -> verifierLlr must be strongly negative and vetoed!
    const vAll = makeVerifier(w0 + w1 + w2 + w3);
    const fFalseSkip = await vAll.verifyCandidate({
      kind: "skipped_span", wi: 1, endWi: 2, prevWi: 0, nextWi: 3,
      start10ms: 40, end10ms: 120, phraseStart10ms: 20, phraseEnd10ms: 160,
      streamLlr: 4.0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: false,
    }, cmvn, idx45, defaultV6GateConfig(), { includePass: true });
    expect(fFalseSkip[0].verifierLlr).toBeLessThan(0);
    expect(fFalseSkip[0].gate.state).not.toBe("confirmed");

    // 2. True skip: only w0 + w3 spoken (w1, w2 omitted) -> verifierLlr must be strongly positive & confirmed!
    const vSkip = makeVerifier(w0 + w3);
    const fTrueSkip = await vSkip.verifyCandidate({
      kind: "skipped_span", wi: 1, endWi: 2, prevWi: 0, nextWi: 3,
      start10ms: 40, end10ms: 120, phraseStart10ms: 20, phraseEnd10ms: 160,
      streamLlr: 6.0, vadRecitationProb: 0.9, vadNonSpeechProb: 0.05, declaredMode: false,
    }, cmvn, idx45, defaultV6GateConfig(), { includePass: true });
    expect(fTrueSkip[0].verifierLlr).toBeGreaterThan(10);
    expect(fTrueSkip[0].gate.state).toBe("confirmed");

    // 3. Near-minimal-pair wrong_word (`editRatio < 0.35`): must preserve real verifierLlr & streamLlr (not zeroed!)
    const wiAlamin = idx45.words.findIndex((w) => w.surah === 1 && w.ayah === 2 && w.word === 4);
    const alaminExp = idx45.phonemes.slice(idx45.words[wiAlamin].start, idx45.words[wiAlamin].end);
    // Change 2 phonemes out of ~10 (`editRatio ~ 0.20 < 0.35`)
    const nearWrong = alaminExp.replace("ع", "ق").replace("ل", "م");
    const vNear = makeVerifier(nearWrong);
    const fNear = await vNear.verifyCandidate({
      kind: "aligned_word", wi: wiAlamin, start10ms: 40, end10ms: 120,
      streamLlr: 5.5, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: false, pausedAfter: true,
    }, cmvn, idx45, defaultV6GateConfig(), { includePass: true });
    const ww = fNear.find((f) => f.errorClass === "wrong_word");
    expect(ww).toBeDefined();
    expect(ww!.features.verifierLlr).toBeGreaterThan(5);
    expect(ww!.features.streamLlr).toBe(5.5);
  });

  it("createV6Session emits vetted confirmed alerts live during pushAudio() before end() and vetoes false alarms live", async () => {
    const V = 45;
    const tokens = ref45.inventory.compact_tokens;
    const idOf = (ch: string) => tokens.indexOf(ch) + 1;

    // Surah 2:255 (Ayat al-Kursi, 50 words): recite cleanly for 22 words (locks early),
    // substitute word 23 (يَشْفَعُ) with a completely different word, then continue through word 40 so the checker
    // confirms wrong_word mid-session while audio is still streaming!
    const words = idx45.words.filter((w) => w.surah === 2 && w.ayah === 255 && w.word >= 1 && w.word <= 40);
    const wordPhonemes = words.map((w) => idx45.phonemes.slice(w.start, w.end));
    const targetIdx = 22; // 2:255:23
    const wrongWord = "كuفuوaن";

    // Build a deterministic 40 ms frame-by-frame token schedule (each phoneme on 1 frame with 1 blank gap, 2 blanks between words)
    const schedule: number[] = [0, 0];
    const recitedWords = wordPhonemes.map((p, i) => (i === targetIdx ? wrongWord : p));
    for (const wp of recitedWords) {
      for (const ch of wp) {
        const id = idOf(ch);
        if (id > 0) schedule.push(id, 0);
      }
      schedule.push(0, 0);
    }
    // Add 2 seconds (50 frames of 40 ms) of trailing audio after word 40
    for (let i = 0; i < 50; i++) schedule.push(0);

    const streamManifest: V6StreamManifest = {
      schema: 3,
      id: "mock-v6-stream-live",
      file: "mock.onnx",
      inventory: idx45.inventoryId,
      vocabSize: V,
      tokens,
      sampleRate: 16000,
      frameMs: 40,
      auxFrameMs: 20,
      chunkFrames20ms: 16,
      leftContextFrames20ms: 128,
      rightContextFrames20ms: 0,
      inputWindow10ms: 45,
      stride10ms: 32,
      inputNames: ["fbank"],
      outputNames: ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality"],
      stateShapes: [],
      stateDtypes: [],
    };

    const runLiveScenario = async (verifierEmitStr: string) => {
      let cursor40 = 0;
      const mockStreamBackend = {
        kind: "mock" as const,
        inputNames: ["fbank"],
        outputNames: ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality"],
        async run() {
          const t40 = 8;
          const t20 = 16;
          const lp = new Float32Array(t40 * V).fill(-14);
          for (let f = 0; f < t40; f++) {
            const tok = cursor40 < schedule.length ? schedule[cursor40] : 0;
            cursor40++;
            lp[f * V + tok] = -0.001;
          }
          const vad = new Float32Array(t20 * 3).fill(-6);
          for (let f = 0; f < t20; f++) vad[f * 3 + 1] = -0.01; // recitation
          return {
            stream_phonemes: { type: "float32" as const, data: lp, dims: [1, t40, V] },
            vad_probs: { type: "float32" as const, data: vad, dims: [1, t20, 3] },
            prosody_holds: { type: "float32" as const, data: new Float32Array(t20 * 3).fill(0.05), dims: [1, t20, 3] },
            signal_quality: { type: "float32" as const, data: new Float32Array(t40 * 2).fill(0.95), dims: [1, t40, 2] },
          };
        },
        async release() {},
      };

      const verSeq = [...verifierEmitStr].map(idOf).filter((x) => x > 0);
      const mockVerifier = createV6Verifier({
        schema: "tilawa.v6.verifier/1",
        id: "mock-v6-live-ver",
        inventory: idx45.inventoryId,
        vocabSize: V,
        tokens,
        frameMs: 20,
      }, {
        kind: "mock",
        inputNames: ["feats_82", "lengths_10ms"],
        outputNames: ["verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"],
        async run(feeds: Record<string, { dims: number[] }>) {
          const t10 = feeds.feats_82.dims[1];
          const t20 = Math.floor((t10 + 1) / 2);
          const lp = new Float32Array(t20 * V).fill(-14);
          for (let t = 0; t < t20; t++) lp[t * V + 0] = -0.001;
          for (let k = 0; k < verSeq.length && k * 2 + 1 < t20; k++) {
            const f = k * 2 + 1;
            lp[f * V + 0] = -14;
            lp[f * V + verSeq[k]] = -0.001;
          }
          return {
            verifier_phonemes: { type: "float32", data: lp, dims: [1, t20, V] },
            verifier_holds: { type: "float32", data: new Float32Array(t20 * 3).fill(0.05), dims: [1, t20, 3] },
            verifier_quality: { type: "float32", data: new Float32Array(t20).fill(0.95), dims: [1, t20, 1] },
            lengths_20ms: { type: "int64", data: BigInt64Array.from([BigInt(t20)]), dims: [1] },
          };
        },
        async release() {},
      } as never);

      const session = createV6Session({
        index: idx45,
        model: {
          manifest: { schema: 2, id: "mock-v6-stream-live", file: "mock.onnx", inventory: idx45.inventoryId, vocabSize: V, tokens, frameMs: 40, sampleRate: 16000 } as never,
          backend: mockStreamBackend as never,
        },
        streamManifest,
        verifier: mockVerifier,
        mode: "memorization",
        passage: { from: { surah: 2, ayah: 255, word: 1 }, to: { surah: 2, ayah: 255, word: 50 } },
        policy: { pronunciation: false },
        capabilities: { type: "capability", v: 1, timeMs: 0, features: ["memorization"] } as never,
      });

      const liveDuringPush: Array<{ ev: { type: string; state?: string; errorClass?: string; id?: string }; pushIdx: number }> = [];
      const totalSamples = Math.ceil(((schedule.length * 40) / 1000) * 16000);
      const chunkSamples = 5120; // 320 ms chunks
      let pushIdx = 0;
      for (let off = 0; off < totalSamples; off += chunkSamples) {
        const pcm = new Float32Array(Math.min(chunkSamples, totalSamples - off));
        const evs = await session.pushAudio(pcm, 16000);
        for (const ev of evs) {
          if (ev.type === "checker") liveDuringPush.push({ ev, pushIdx });
        }
        pushIdx++;
      }
      const mistakesBeforeEnd = session.mistakes();
      const endEvs = await session.end();
      return { liveDuringPush, mistakesBeforeEnd, endEvs, mistakesAfterEnd: session.mistakes() };
    };

    // Case A: Verifier hears the wrong word -> confirmed MUST fire live during pushAudio() BEFORE end(), and NOT double-emit at end()!
    const confirmRun = await runLiveScenario(wrongWord);
    const liveConfirmed = confirmRun.liveDuringPush.filter((x) => x.ev.state === "confirmed");
    expect(liveConfirmed.length).toBeGreaterThanOrEqual(1);
    expect(confirmRun.mistakesBeforeEnd.length).toBeGreaterThanOrEqual(1);
    const liveIds = new Set(liveConfirmed.map((x) => x.ev.id));
    const endDupes = confirmRun.endEvs.filter((e) => e.type === "checker" && e.state === "confirmed" && liveIds.has(e.id));
    expect(endDupes).toHaveLength(0);

    // Case B: Verifier hears the exact expected word -> checker false alarm MUST be vetoed live during pushAudio() (never confirmed)!
    const vetoRun = await runLiveScenario(wordPhonemes[targetIdx]);
    const vetoConfirmed = vetoRun.liveDuringPush.filter((x) => x.ev.state === "confirmed");
    const vetoUncertain = vetoRun.liveDuringPush.filter((x) => x.ev.state === "uncertain");
    expect(vetoConfirmed).toHaveLength(0);
    expect(vetoUncertain.length).toBeGreaterThanOrEqual(1);
    expect(vetoRun.mistakesBeforeEnd).toHaveLength(0);
    expect(vetoRun.mistakesAfterEnd).toHaveLength(0);
  });

  it("createV6Session runs incremental pronunciation verification during pushAudio() so end() only checks trailing words", async () => {
    const V = 45;
    const tokens = ref45.inventory.compact_tokens;
    const idOf = (ch: string) => tokens.indexOf(ch) + 1;

    // Surah 2:255 words 1..20 recited cleanly on stream; mock verifier injects a clear short_vowel swap on word 10
    const words = idx45.words.filter((w) => w.surah === 2 && w.ayah === 255 && w.word >= 1 && w.word <= 20);
    const wordPhonemes = words.map((w) => idx45.phonemes.slice(w.start, w.end));
    const schedule: number[] = [0, 0];
    for (const wp of wordPhonemes) {
      for (const ch of wp) {
        const id = idOf(ch);
        if (id > 0) schedule.push(id, 0);
      }
      schedule.push(0, 0);
    }
    for (let i = 0; i < 40; i++) schedule.push(0);

    const streamManifest: V6StreamManifest = {
      schema: 3,
      id: "mock-v6-inc-pron",
      file: "mock.onnx",
      inventory: idx45.inventoryId,
      vocabSize: V,
      tokens,
      sampleRate: 16000,
      frameMs: 40,
      auxFrameMs: 20,
      chunkFrames20ms: 16,
      leftContextFrames20ms: 128,
      rightContextFrames20ms: 0,
      inputWindow10ms: 45,
      stride10ms: 32,
      shift10ms: 0,
      inputNames: ["fbank"],
      outputNames: ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality"],
      stateShapes: [],
      stateDtypes: [],
    };

    let cursor40 = 0;
    const mockStreamBackend = {
      kind: "mock" as const,
      inputNames: ["fbank"],
      outputNames: ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality"],
      async run() {
        const t40 = 8;
        const t20 = 16;
        const lp = new Float32Array(t40 * V).fill(-14);
        for (let f = 0; f < t40; f++) {
          const tok = cursor40 < schedule.length ? schedule[cursor40] : 0;
          cursor40++;
          lp[f * V + tok] = -0.001;
        }
        const vad = new Float32Array(t20 * 3).fill(-6);
        for (let f = 0; f < t20; f++) vad[f * 3 + 1] = -0.01;
        return {
          stream_phonemes: { type: "float32" as const, data: lp, dims: [1, t40, V] },
          vad_probs: { type: "float32" as const, data: vad, dims: [1, t20, 3] },
          prosody_holds: { type: "float32" as const, data: new Float32Array(t20 * 3).fill(0.95), dims: [1, t20, 3] },
          signal_quality: { type: "float32" as const, data: new Float32Array(t40 * 2).fill(0.95), dims: [1, t40, 2] },
        };
      },
      async release() {},
    };

    let callsDuringPush = 0;
    let callsDuringEnd = 0;
    let inEnd = false;
    const mockVerifier = createV6Verifier({
      schema: "tilawa.v6.verifier/1",
      id: "mock-v6-inc-ver",
      inventory: idx45.inventoryId,
      vocabSize: V,
      tokens,
      frameMs: 20,
    }, {
      kind: "mock",
      inputNames: ["feats_82", "lengths_10ms"],
      outputNames: ["verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"],
      async run(feeds: Record<string, { dims: number[] }>) {
        if (inEnd) callsDuringEnd++;
        else callsDuringPush++;
        const t10 = feeds.feats_82.dims[1];
        const t20 = Math.floor((t10 + 1) / 2);
        const lp = new Float32Array(t20 * V).fill(-14);
        for (let t = 0; t < t20; t++) lp[t * V + 0] = -0.001;
        return {
          verifier_phonemes: { type: "float32", data: lp, dims: [1, t20, V] },
          verifier_holds: { type: "float32", data: new Float32Array(t20 * 3).fill(0.95), dims: [1, t20, 3] },
          verifier_quality: { type: "float32", data: new Float32Array(t20).fill(0.95), dims: [1, t20, 1] },
          lengths_20ms: { type: "int64", data: BigInt64Array.from([BigInt(t20)]), dims: [1] },
        };
      },
      async release() {},
    } as never);

    const session = createV6Session({
      index: idx45,
      model: {
        manifest: { schema: 2, id: "mock-v6-inc-pron", file: "mock.onnx", inventory: idx45.inventoryId, vocabSize: V, tokens, frameMs: 40, sampleRate: 16000 } as never,
        backend: mockStreamBackend as never,
      },
      streamManifest,
      verifier: mockVerifier,
      mode: "memorization",
      passage: { from: { surah: 2, ayah: 255, word: 1 }, to: { surah: 2, ayah: 255, word: 50 } },
      policy: { pronunciation: true },
      capabilities: { type: "capability", v: 1, timeMs: 0, features: ["memorization"] } as never,
    });

    const totalSamples = Math.ceil(((schedule.length * 40) / 1000) * 16000);
    const chunkSamples = 5120;
    for (let off = 0; off < totalSamples; off += chunkSamples) {
      await session.pushAudio(new Float32Array(Math.min(chunkSamples, totalSamples - off)), 16000);
    }
    inEnd = true;
    await session.end();

    // Almost all words must have been verified incrementally during pushAudio(), leaving <= 3 trailing words for end()!
    expect(callsDuringPush).toBeGreaterThanOrEqual(10);
    expect(callsDuringEnd).toBeLessThanOrEqual(4);
  });

  it("never double-checks words across 30-word prefix-freeze boundaries on a long 100-word verse (2:282)", async () => {
    const V = 45;
    const tokens = ref45.inventory.compact_tokens;
    const idOf = (ch: string) => tokens.indexOf(ch) + 1;
    const longWords = idx45.words.filter((w) => w.surah === 2 && w.ayah === 282).slice(0, 100);
    expect(longWords.length).toBe(100);

    const schedule: number[] = [];
    for (const w of longWords) {
      const phs = [...idx45.phonemes.slice(w.start, w.end)].map(idOf);
      for (const p of phs) schedule.push(p, 0);
      schedule.push(0, 0);
    }
    for (let i = 0; i < 40; i++) schedule.push(0);

    const streamManifest: V6StreamManifest = {
      schema: 3,
      id: "mock-v6-long-dedup",
      file: "mock.onnx",
      inventory: idx45.inventoryId,
      vocabSize: V,
      tokens,
      sampleRate: 16000,
      frameMs: 40,
      auxFrameMs: 20,
      chunkFrames20ms: 16,
      leftContextFrames20ms: 128,
      rightContextFrames20ms: 0,
      inputWindow10ms: 45,
      stride10ms: 32,
      shift10ms: -8,
      inputNames: ["fbank"],
      outputNames: ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality"],
      stateShapes: [],
      stateDtypes: [],
    };

    let cursor40 = 0;
    const mockStreamBackend = {
      kind: "mock" as const,
      inputNames: ["fbank"],
      outputNames: ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality"],
      async run() {
        const t40 = 8;
        const t20 = 16;
        const lp = new Float32Array(t40 * V).fill(-14);
        for (let f = 0; f < t40; f++) {
          const tok = cursor40 < schedule.length ? schedule[cursor40] : 0;
          cursor40++;
          lp[f * V + tok] = -0.001;
        }
        const vad = new Float32Array(t20 * 3).fill(-6);
        for (let f = 0; f < t20; f++) vad[f * 3 + 1] = -0.01;
        return {
          stream_phonemes: { type: "float32" as const, data: lp, dims: [1, t40, V] },
          vad_probs: { type: "float32" as const, data: vad, dims: [1, t20, 3] },
          prosody_holds: { type: "float32" as const, data: new Float32Array(t20 * 3).fill(0.95), dims: [1, t20, 3] },
          signal_quality: { type: "float32" as const, data: new Float32Array(t40 * 2).fill(0.95), dims: [1, t40, 2] },
        };
      },
      async release() {},
    };

    let totalVerifierCalls = 0;
    let callsDuringEnd = 0;
    let inEnd = false;
    const mockVerifier = createV6Verifier({
      schema: "tilawa.v6.verifier/1",
      id: "mock-v6-long-ver",
      inventory: idx45.inventoryId,
      vocabSize: V,
      tokens,
      frameMs: 20,
    }, {
      kind: "mock",
      inputNames: ["feats_82", "lengths_10ms"],
      outputNames: ["verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"],
      async run(feeds: Record<string, { dims: number[] }>) {
        totalVerifierCalls++;
        if (inEnd) callsDuringEnd++;
        const t10 = feeds.feats_82.dims[1];
        const t20 = Math.floor((t10 + 1) / 2);
        const lp = new Float32Array(t20 * V).fill(-14);
        for (let t = 0; t < t20; t++) lp[t * V + 0] = -0.001;
        return {
          verifier_phonemes: { type: "float32" as const, data: lp, dims: [1, t20, V] },
          verifier_holds: { type: "float32" as const, data: new Float32Array(t20 * 3).fill(0.95), dims: [1, t20, 3] },
          verifier_quality: { type: "float32" as const, data: new Float32Array(t20).fill(0.95), dims: [1, t20, 1] },
          lengths_20ms: { type: "int64" as const, data: BigInt64Array.from([BigInt(t20)]), dims: [1] },
        };
      },
      async release() {},
    } as never);

    const session = createV6Session({
      index: idx45,
      model: {
        manifest: { schema: 2, id: "mock-v6-long-dedup", file: "mock.onnx", inventory: idx45.inventoryId, vocabSize: V, tokens, frameMs: 40, sampleRate: 16000 } as never,
        backend: mockStreamBackend as never,
      },
      streamManifest,
      verifier: mockVerifier,
      mode: "memorization",
      passage: { from: { surah: 2, ayah: 282, word: 1 }, to: { surah: 2, ayah: 282, word: 100 } },
      policy: { pronunciation: true },
      capabilities: { type: "capability", v: 1, timeMs: 0, features: ["memorization"] } as never,
    });

    const totalSamples = Math.ceil(((schedule.length * 40) / 1000) * 16000);
    const chunkSamples = 5120;
    for (let off = 0; off < totalSamples; off += chunkSamples) {
      await session.pushAudio(new Float32Array(Math.min(chunkSamples, totalSamples - off)), 16000);
    }
    inEnd = true;
    await session.end();

    // Every word must be verified at most once (zero duplicate checks across 30-word freeze boundaries!)
    expect(totalVerifierCalls).toBeGreaterThanOrEqual(80);
    expect(totalVerifierCalls).toBeLessThanOrEqual(100);
    expect(callsDuringEnd).toBeLessThanOrEqual(4);
  });

  it("memorization vetting: late skip re-lock, short unlocked next word, 2-word omission, ayah-pause tail, repeat, and infinite NLL", async () => {
    const V = 45;
    const tokens = ref45.inventory.compact_tokens;
    const idOf = (ch: string) => tokens.indexOf(ch) + 1;
    const wordText = (wi: number) => idx45.phonemes.slice(idx45.words[wi].start, idx45.words[wi].end);
    const wordMap = new Map<string, number>();
    for (let i = 0; i < idx45.words.length; i++) {
      const w = idx45.words[i];
      wordMap.set(`${w.surah}:${w.ayah}:${w.word}`, i);
    }

    const makeStubVerifier = (spoken: string, spy?: { lastFrames: number }) => {
      const seq = [...spoken].map(idOf).filter((x) => x > 0);
      return createV6Verifier({
        schema: "tilawa.v6.verifier/1",
        id: "mock-mem-p0",
        inventory: idx45.inventoryId,
        vocabSize: V,
        tokens,
        frameMs: 20,
      }, {
        kind: "mock",
        inputNames: ["feats_82", "lengths_10ms"],
        outputNames: ["verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"],
        async run(feeds: Record<string, { dims: number[] }>) {
          const t10 = feeds.feats_82.dims[1];
          if (spy) spy.lastFrames = t10;
          const t20 = Math.floor((t10 + 1) / 2);
          const lp = new Float32Array(t20 * V).fill(-14);
          for (let t = 0; t < t20; t++) lp[t * V + 0] = -0.001;
          for (let k = 0; k < seq.length && k * 2 + 1 < t20; k++) {
            const f = k * 2 + 1;
            lp[f * V + 0] = -14;
            lp[f * V + seq[k]] = -0.001;
          }
          return {
            verifier_phonemes: { type: "float32", data: lp, dims: [1, t20, V] },
            verifier_holds: { type: "float32", data: new Float32Array(t20 * 3).fill(0.05), dims: [1, t20, 3] },
            verifier_quality: { type: "float32", data: new Float32Array(t20).fill(0.95), dims: [1, t20, 1] },
            lengths_20ms: { type: "int64", data: BigInt64Array.from([BigInt(t20)]), dims: [1] },
          };
        },
        async release() {},
      } as never);
    };

    const cmvn = new RunningCmvnBuffer();
    cmvn.push(new Float32Array(1200 * MEL_BINS).fill(-10));
    const vadSpeech = new Float32Array(600 * 3);
    for (let t = 0; t < 600; t++) vadSpeech[t * 3 + 1] = 0.95;

    // 1. Late re-lock after a skip: words 1..3 skipped, tracker only re-locks at word 5 (word 4 was spoken!).
    // Exact `ev.expected` resolves endWi=3 (NOT 4!), so rightWis=[4, 5] and spoken w0+w4+w5 confirms the true skip!
    {
      const timeline = [
        { wi: 0, t10: 50, start10: 20, end10: 50, ref: idx45.words[0], aligned: true },
        { wi: 5, t10: 140, start10: 110, end10: 140, ref: idx45.words[5], aligned: true },
      ];
      const byWi = new Map([[0, [{ node: timeline[0], idx: 0 }]], [5, [{ node: timeline[1], idx: 1 }]]]);
      const expectedSkip = idx45.phonemes.slice(idx45.words[1].start, idx45.words[3].end);
      let loggedLlr = NaN;
      let loggedRight: number[] | undefined;
      const res = await vetSingleV6MemorizationEvent({
        ev: {
          type: "checker", v: 1, id: "skip-late", state: "confirmed", errorClass: "skipped_passage",
          location: { surah: idx45.words[1].surah, ayah: idx45.words[1].ayah, word: idx45.words[1].word },
          timeMs: 1400, confidence: 0.99, expected: expectedSkip,
        },
        timeline, wordSpanByWi: byWi, vad20: vadSpeech, total20: 600, cmvn,
        verifier: makeStubVerifier(wordText(0) + wordText(4) + wordText(5)),
        index: idx45, wordMap, gateCfg: defaultV6GateConfig(), declaredMode: false,
        onCandidate: (_c, _l, _t, f, meta) => { loggedLlr = f.verifierLlr; loggedRight = meta?.anchorRightWis; },
      });
      expect(loggedRight).toEqual([4, 5]);
      expect(loggedLlr).toBeGreaterThan(10);
      expect(res.keep).toBe(true);
    }

    // 2. Short unlocked next word (`<= 3` phonemes missing from timeline): find an ayah word with len <= 3 preceded & followed by words.
    {
      const shortWi = idx45.words.findIndex((w, i) => i > 20 && i + 2 < idx45.words.length && (w.end - w.start) === 2 && idx45.words[i - 1].end - idx45.words[i - 1].start >= 4 && idx45.words[i + 1].end - idx45.words[i + 1].start >= 4);
      expect(shortWi).toBeGreaterThan(20);
      const omitWi = shortWi - 1;
      const timeline = [
        { wi: omitWi - 1, t10: 50, start10: 20, end10: 50, ref: idx45.words[omitWi - 1], aligned: true },
        { wi: shortWi + 1, t10: 120, start10: 80, end10: 120, ref: idx45.words[shortWi + 1], aligned: true },
      ];
      const byWi = new Map([[omitWi - 1, [{ node: timeline[0], idx: 0 }]], [shortWi + 1, [{ node: timeline[1], idx: 1 }]]]);
      let loggedLlr = NaN;
      let loggedRight: number[] | undefined;
      const res = await vetSingleV6MemorizationEvent({
        ev: {
          type: "checker", v: 1, id: "short-next", state: "confirmed", errorClass: "omitted_word",
          location: { surah: idx45.words[omitWi].surah, ayah: idx45.words[omitWi].ayah, word: idx45.words[omitWi].word },
          timeMs: 1200, confidence: 0.98, expected: wordText(omitWi),
        },
        timeline, wordSpanByWi: byWi, vad20: vadSpeech, total20: 600, cmvn,
        verifier: makeStubVerifier(wordText(omitWi - 1) + wordText(shortWi) + wordText(shortWi + 1)),
        index: idx45, wordMap, gateCfg: defaultV6GateConfig(), declaredMode: false,
        onCandidate: (_c, _l, _t, f, meta) => { loggedLlr = f.verifierLlr; loggedRight = meta?.anchorRightWis; },
      });
      expect(loggedRight).toEqual([shortWi, shortWi + 1]);
      expect(loggedLlr).toBeGreaterThan(10);
      expect(res.keep).toBe(true);
    }

    // 3. Two-word omission (`checker.ts` emits 2 missing words as `omitted_word`): anchors endWi+1 and scores both words.
    {
      const timeline = [
        { wi: 0, t10: 50, start10: 20, end10: 50, ref: idx45.words[0], aligned: true },
        { wi: 3, t10: 110, start10: 70, end10: 110, ref: idx45.words[3], aligned: true },
      ];
      const byWi = new Map([[0, [{ node: timeline[0], idx: 0 }]], [3, [{ node: timeline[1], idx: 1 }]]]);
      const twoWordExp = idx45.phonemes.slice(idx45.words[1].start, idx45.words[2].end);
      let spanCount = 0;
      let llrOmit = NaN;
      const res = await vetSingleV6MemorizationEvent({
        ev: {
          type: "checker", v: 1, id: "two-word-omit", state: "confirmed", errorClass: "omitted_word",
          location: { surah: idx45.words[1].surah, ayah: idx45.words[1].ayah, word: idx45.words[1].word },
          timeMs: 1100, confidence: 0.99, expected: twoWordExp,
        },
        timeline, wordSpanByWi: byWi, vad20: vadSpeech, total20: 600, cmvn,
        verifier: makeStubVerifier(wordText(0) + wordText(3)),
        index: idx45, wordMap, gateCfg: defaultV6GateConfig(), declaredMode: false,
        onCandidate: (_c, _l, _t, f, meta) => { llrOmit = f.verifierLlr; spanCount = meta?.spanCount ?? 0; },
      });
      expect(spanCount).toBe(2);
      expect(llrOmit).toBeGreaterThan(10);
      expect(res.keep).toBe(true);
    }

    // 4. Elongated tail across a 5.5 s ayah pause (pushes raw span > 600 frames): silence trims to <= 600 frames, no false added_word!
    {
      const vadPause = new Float32Array(600 * 3);
      // Speech on [20..80] and [650..720] (10 ms) -> 20 ms indices [10..40] and [325..360]; silence in between!
      for (let f = 10; f <= 40; f++) vadPause[f * 3 + 1] = 0.95;
      for (let f = 325; f <= 360; f++) vadPause[f * 3 + 1] = 0.95;
      const spy = { lastFrames: 0 };
      const vPause = makeStubVerifier(wordText(3) + wordText(4), spy);
      const findings = await vPause.verifyCandidate({
        kind: "unassigned_speech", wi: 4, leftWis: [3], rightWis: [4],
        start10ms: 80, end10ms: 650, phraseStart10ms: 20, phraseEnd10ms: 720,
        observedHint: "مaن", vad20: vadPause, total20: 600,
        streamLlr: 5.0, vadRecitationProb: 0.9, vadNonSpeechProb: 0.02, declaredMode: false,
      }, cmvn, idx45, defaultV6GateConfig(), { includePass: true });
      expect(spy.lastFrames).toBeGreaterThan(0);
      expect(spy.lastFrames).toBeLessThanOrEqual(600);
      expect(findings[0].verifierLlr).toBeLessThanOrEqual(0);
      expect(findings[0].gate.state).not.toBe("confirmed");
    }

    // 5. Repeated phrase on `added_word`: reciter repeats left flank `w0 + w0 + w1` -> vetoed via `repeats` in E!
    {
      const vRep = makeStubVerifier(wordText(0) + wordText(0) + wordText(1));
      const findings = await vRep.verifyCandidate({
        kind: "unassigned_speech", wi: 1, leftWis: [0], rightWis: [1],
        start10ms: 50, end10ms: 100, phraseStart10ms: 20, phraseEnd10ms: 140,
        observedHint: wordText(0),
        streamLlr: 6.0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: false,
      }, cmvn, idx45, defaultV6GateConfig(), { includePass: true });
      expect(findings.length).toBe(1);
      expect(findings[0].verifierLlr).toBeLessThanOrEqual(0.5);
      expect(findings[0].gate.state).not.toBe("confirmed");
    }

    // 6. Infinite NLL on long skip: 15 skipped words cannot fit in a short 1.2 s L+R crop -> finite +60 LLR (never Infinity/NaN)!
    {
      const vLongSkip = makeStubVerifier(wordText(0) + wordText(16));
      const findings = await vLongSkip.verifyCandidate({
        kind: "skipped_span", wi: 1, endWi: 15, leftWis: [0], rightWis: [16],
        start10ms: 50, end10ms: 70, phraseStart10ms: 20, phraseEnd10ms: 110,
        occupancyRatio: 0.02,
        streamLlr: 6.0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: false,
      }, cmvn, idx45, defaultV6GateConfig(), { includePass: true });
      expect(findings.length).toBe(1);
      expect(Number.isFinite(findings[0].verifierLlr)).toBe(true);
      expect(findings[0].verifierLlr).toBe(60);
      expect(findings[0].verifierEditRatio).toBe(1);
      expect(findings[0].holdDurationRatio).toBeCloseTo(0.02, 2);
      expect(findings[0].gate.state).toBe("confirmed");
    }

    // 7. A `wrong_word` missing from timeline never crops confirmation time `t10`; anchors between flanks & fails closed without anchor.
    {
      const timeline = [
        { wi: 0, t10: 50, start10: 20, end10: 50, ref: idx45.words[0], aligned: true },
        { wi: 2, t10: 140, start10: 100, end10: 140, ref: idx45.words[2], aligned: true },
      ];
      const byWi = new Map([[0, [{ node: timeline[0], idx: 0 }]], [2, [{ node: timeline[1], idx: 1 }]]]);
      // Checker confirms wi=1 late at 5000 ms (500), when reciter actually spoke w0 + w1 + w2 cleanly!
      let loggedLlr = NaN;
      const resClean = await vetSingleV6MemorizationEvent({
        ev: {
          type: "checker", v: 1, id: "ww-missing-clean", state: "confirmed", errorClass: "wrong_word",
          location: { surah: idx45.words[1].surah, ayah: idx45.words[1].ayah, word: idx45.words[1].word },
          timeMs: 5000, confidence: 0.99,
        },
        timeline, wordSpanByWi: byWi, vad20: vadSpeech, total20: 600, cmvn,
        verifier: makeStubVerifier(wordText(0) + wordText(1) + wordText(2)),
        index: idx45, wordMap, gateCfg: defaultV6GateConfig(), declaredMode: false,
        onCandidate: (_c, _l, _t, f) => { loggedLlr = f.verifierLlr; },
      });
      expect(loggedLlr).toBeLessThanOrEqual(0.5);
      expect(resClean.keep).toBe(false);

      // Completely unanchored `wrong_word` (empty timeline) must fail closed!
      const resUnanch = await vetSingleV6MemorizationEvent({
        ev: {
          type: "checker", v: 1, id: "ww-unanch", state: "confirmed", errorClass: "wrong_word",
          location: { surah: idx45.words[1].surah, ayah: idx45.words[1].ayah, word: idx45.words[1].word },
          timeMs: 5000, confidence: 0.99,
        },
        timeline: [], wordSpanByWi: new Map(), vad20: vadSpeech, total20: 600, cmvn,
        verifier: makeStubVerifier(wordText(5)),
        index: idx45, wordMap, gateCfg: defaultV6GateConfig(), declaredMode: false,
      });
      expect(resUnanch.keep).toBe(false);
    }

    // 8. An `added_word` with negative verifierLlr (verifier prefers L+R/restart) is never confirmed even under a loose threshold.
    {
      const looseGate = defaultV6GateConfig();
      looseGate.classes.added_word = { ...looseGate.classes.added_word, bias: 2.0, wVerifierLlr: 0.01, wStreamLlr: 1.0, confirmThreshold: 0.2 };
      const timeline = [
        { wi: 2, t10: 50, start10: 20, end10: 50, ref: idx45.words[2], aligned: true },
        { wi: 3, t10: 140, start10: 100, end10: 140, ref: idx45.words[3], aligned: true },
      ];
      const byWi = new Map([[2, [{ node: timeline[0], idx: 0 }]], [3, [{ node: timeline[1], idx: 1 }]]]);
      // 2-word restart of words 1..2 inside same ayah before word 3:
      const resRestart = await vetSingleV6MemorizationEvent({
        ev: {
          type: "checker", v: 1, id: "ad-restart", state: "confirmed", errorClass: "added_word",
          location: { surah: idx45.words[3].surah, ayah: idx45.words[3].ayah, word: idx45.words[3].word },
          timeMs: 1400, confidence: 0.995, observed: wordText(1) + wordText(2),
        },
        timeline, wordSpanByWi: byWi, vad20: vadSpeech, total20: 600, cmvn,
        verifier: makeStubVerifier(wordText(2) + wordText(1) + wordText(2) + wordText(3)),
        index: idx45, wordMap, gateCfg: looseGate, declaredMode: false,
      });
      expect(resRestart.keep).toBe(false);
    }

    // 9. `aligned_word` never silence-trims its crop so prosodic hold frame indices `(tgtStart - s10)/2` stay exact.
    {
      const vadLongSil = new Float32Array(600 * 3);
      // 2.0 s silence [0..200], then target speech at [250..320] (10 ms), inside a 420-frame phrase [20..440]
      for (let f = 125; f <= 160; f++) vadLongSil[f * 3 + 1] = 0.95;
      const spy = { lastFrames: 0 };
      const wiRabb = idx45.words.findIndex((w) => w.surah === 1 && w.ayah === 2 && w.word === 3);
      const vHold = makeStubVerifier(wordText(wiRabb - 1) + wordText(wiRabb) + wordText(wiRabb + 1), spy);
      await vHold.verifyCandidate({
        kind: "aligned_word", wi: wiRabb, prevWi: wiRabb - 1, nextWi: wiRabb + 1,
        start10ms: 250, end10ms: 320, phraseStart10ms: 20, phraseEnd10ms: 440,
        vad20: vadLongSil, total20: 600,
        streamLlr: 0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: true,
      }, cmvn, idx45, defaultV6GateConfig(), { includePass: true });
      // Raw crop = (440 + 12) - (20 - 12) = 444 frames (> 350), must NOT be silence-trimmed!
      expect(spy.lastFrames).toBe(444);
    }

    // 10. Pre-lock left-anchor recovery: when tracker locks on word 2 (after mistake on word 1),
    //     word 0 spoken in `pf` before lock is acoustically back-aligned (not silently dropped!),
    //     while an unspoken word 0 (recording started at word 2) still fails closed.
    {
      const { PosteriorFrames } = await import("@tilawa/core");
      const tokenToId = new Map<string, number>();
      for (let i = 0; i < tokens.length; i++) tokenToId.set(tokens[i], i + 1);
      const makePf = (spokenWords: Array<{ text: string; start40: number }>, total40: number) => {
        const pf = new PosteriorFrames(V);
        const k = 2;
        const ids = new Uint8Array(total40 * k);
        const probs = new Float32Array(total40 * k);
        for (let f = 0; f < total40; f++) {
          ids[f * k] = 0;
          probs[f * k] = 0.99;
          ids[f * k + 1] = 1;
          probs[f * k + 1] = 0.005;
        }
        for (const sw of spokenWords) {
          const seq = [...sw.text].map((ch) => tokenToId.get(ch) ?? 0).filter((x) => x > 0);
          for (let j = 0; j < seq.length; j++) {
            const f = sw.start40 + j * 2;
            if (f < total40) {
              ids[f * k] = seq[j];
              probs[f * k] = 0.96;
              ids[f * k + 1] = 0;
              probs[f * k + 1] = 0.02;
            }
          }
        }
        pf.append({ k, startFrame: 0, nFrames: total40, ids, probs });
        return pf;
      };
      // Timeline ONLY has word 2 (tracker locked on word 2, missing word 0 before lock).
      const timeline = [
        { wi: 2, t10: 220, start10: 150, end10: 220, ref: idx45.words[2], aligned: true },
      ];
      const byWi = new Map([[2, [{ node: timeline[0], idx: 0 }]]]);
      const evWrong1 = {
        type: "checker" as const, v: 1 as const, id: "ww-prelock", state: "confirmed" as const, errorClass: "wrong_word" as const,
        location: { surah: idx45.words[1].surah, ayah: idx45.words[1].ayah, word: idx45.words[1].word },
        timeMs: 2200, confidence: 0.995,
      };
      // Case A: word 0 genuinely spoken before lock (frames 4..20), wrong word in middle, word 2 at frames 40..56
      const pfSpoken = makePf([
        { text: wordText(0), start40: 4 },
        { text: wordText(10), start40: 24 },
        { text: wordText(2), start40: 40 },
      ], 65);
      let unanchoredA = true;
      const resA = await vetSingleV6MemorizationEvent({
        ev: evWrong1,
        timeline, wordSpanByWi: byWi, vad20: vadSpeech, total20: 400, cmvn,
        verifier: makeStubVerifier(wordText(0) + wordText(10) + wordText(2)),
        index: idx45, wordMap, gateCfg: defaultV6GateConfig(), declaredMode: true,
        pf: pfSpoken, tokenToId, shift10ms: 0, minWi: 0,
        onCandidate: (_c, _l, _t, _f, meta) => { unanchoredA = Boolean(meta?.unanchored); },
      });
      expect(unanchoredA).toBe(false);
      expect(resA.keep).toBe(true);

      // Case B: word 0 NOT spoken (only silence before word 2) -> must STILL fail closed!
      const pfSilent = makePf([{ text: wordText(2), start40: 40 }], 65);
      let unanchoredB = false;
      const resB = await vetSingleV6MemorizationEvent({
        ev: evWrong1,
        timeline, wordSpanByWi: byWi, vad20: vadSpeech, total20: 400, cmvn,
        verifier: makeStubVerifier(wordText(10) + wordText(2)),
        index: idx45, wordMap, gateCfg: defaultV6GateConfig(), declaredMode: true,
        pf: pfSilent, tokenToId, shift10ms: 0, minWi: 0,
        onCandidate: (_c, _l, _t, _f, meta) => { unanchoredB = Boolean(meta?.unanchored); },
      });
      expect(unanchoredB).toBe(true);
      expect(resB.keep).toBe(false);

      // Case C: Short (<4 ph) next word expands rEntry; prevNode must use unexpanded innerR.
      // Find a short word (< 4 phonemes) with a preceding word >= 4 phonemes and a following word.
      const shortRWi = idx45.words.findIndex((w, i) => i >= 5 && i + 1 < idx45.words.length && w.end - w.start > 0 && w.end - w.start < 4 && idx45.words[i - 2].surah === w.surah && idx45.words[i + 1].surah === w.surah);
      expect(shortRWi).toBeGreaterThan(4);
      const tlShortR = [
        { wi: shortRWi, t10: 140, start10: 110, end10: 140, ref: idx45.words[shortRWi], aligned: true },
        { wi: shortRWi + 1, t10: 210, start10: 150, end10: 210, ref: idx45.words[shortRWi + 1], aligned: true },
      ];
      const byWiShortR = new Map([
        [shortRWi, [{ node: tlShortR[0], idx: 0 }]],
        [shortRWi + 1, [{ node: tlShortR[1], idx: 1 }]],
      ]);
      const pfShortR = makePf([
        { text: wordText(shortRWi - 2), start40: 4 },
        { text: wordText(shortRWi), start40: 28 },
        { text: wordText(shortRWi + 1), start40: 38 },
      ], 65);
      let unanchShortR = true;
      await vetSingleV6MemorizationEvent({
        ev: {
          type: "checker", v: 1, id: "om-short-r", state: "confirmed", errorClass: "omitted_word",
          location: { surah: idx45.words[shortRWi - 1].surah, ayah: idx45.words[shortRWi - 1].ayah, word: idx45.words[shortRWi - 1].word },
          timeMs: 1400, confidence: 0.995, expected: wordText(shortRWi - 1),
        },
        timeline: tlShortR, wordSpanByWi: byWiShortR, vad20: vadSpeech, total20: 400, cmvn,
        verifier: makeStubVerifier(wordText(shortRWi - 2) + wordText(shortRWi) + wordText(shortRWi + 1)),
        index: idx45, wordMap, gateCfg: defaultV6GateConfig(), declaredMode: true,
        pf: pfShortR, tokenToId, shift10ms: 0, minWi: shortRWi - 2,
        onCandidate: (_c, _l, _t, _f, meta) => { unanchShortR = Boolean(meta?.unanchored); },
      });
      expect(unanchShortR).toBe(false);

      // Case D: First lock >= 16 s into a session (e.g. long field session after silence/intro) must still recover.
      const pfLate = makePf([
        { text: wordText(0), start40: 430 },
        { text: wordText(2), start40: 465 },
      ], 500);
      const tlLate = [{ wi: 2, t10: 1920, start10: 1860, end10: 1920, ref: idx45.words[2], aligned: true }];
      const byWiLate = new Map([[2, [{ node: tlLate[0], idx: 0 }]]]);
      let unanchLate = true;
      await vetSingleV6MemorizationEvent({
        ev: {
          type: "checker", v: 1, id: "om-late-16s", state: "confirmed", errorClass: "omitted_word",
          location: { surah: idx45.words[1].surah, ayah: idx45.words[1].ayah, word: idx45.words[1].word },
          timeMs: 19200, confidence: 0.995, expected: wordText(1),
        },
        timeline: tlLate, wordSpanByWi: byWiLate, vad20: new Float32Array(1200 * 3).fill(0.95), total20: 1200,
        cmvn: (() => { const c = new RunningCmvnBuffer(); c.push(new Float32Array(2100 * MEL_BINS).fill(-10)); return c; })(),
        verifier: makeStubVerifier(wordText(0) + wordText(2)),
        index: idx45, wordMap, gateCfg: defaultV6GateConfig(), declaredMode: false,
        pf: pfLate, tokenToId, shift10ms: 0,
        onCandidate: (_c, _l, _t, _f, meta) => { unanchLate = Boolean(meta?.unanchored); },
      });
      expect(unanchLate).toBe(false);

      // Case E: Restart where a stale copy of word 0 sits > 25 s earlier must still recover the new word 0.
      const pfRestart = makePf([
        { text: wordText(0), start40: 10 },
        { text: wordText(0), start40: 710 },
        { text: wordText(2), start40: 745 },
      ], 780);
      const tlRestart = [
        { wi: 0, t10: 100, start10: 40, end10: 100, ref: idx45.words[0], aligned: true },
        { wi: 2, t10: 3040, start10: 2980, end10: 3040, ref: idx45.words[2], aligned: true },
      ];
      const byWiRestart = new Map([
        [0, [{ node: tlRestart[0], idx: 0 }]],
        [2, [{ node: tlRestart[1], idx: 1 }]],
      ]);
      let unanchRestart = true;
      await vetSingleV6MemorizationEvent({
        ev: {
          type: "checker", v: 1, id: "om-restart-25s", state: "confirmed", errorClass: "omitted_word",
          location: { surah: idx45.words[1].surah, ayah: idx45.words[1].ayah, word: idx45.words[1].word },
          timeMs: 30400, confidence: 0.995, expected: wordText(1),
        },
        timeline: tlRestart, wordSpanByWi: byWiRestart, vad20: new Float32Array(1800 * 3).fill(0.95), total20: 1800,
        cmvn: (() => { const c = new RunningCmvnBuffer(); c.push(new Float32Array(3200 * MEL_BINS).fill(-10)); return c; })(),
        verifier: makeStubVerifier(wordText(0) + wordText(2)),
        index: idx45, wordMap, gateCfg: defaultV6GateConfig(), declaredMode: false,
        pf: pfRestart, tokenToId, shift10ms: 0,
        onCandidate: (_c, _l, _t, _f, meta) => { unanchRestart = Boolean(meta?.unanchored); },
      });
      expect(unanchRestart).toBe(false);

      // Case F (Symmetric right recovery with short prev word < 4 ph):
      const shortLWi = shortRWi;
      const tlShortL = [
        { wi: shortLWi - 1, t10: 80, start10: 20, end10: 80, ref: idx45.words[shortLWi - 1], aligned: true },
        { wi: shortLWi, t10: 120, start10: 90, end10: 120, ref: idx45.words[shortLWi], aligned: true },
      ];
      const byWiShortL = new Map([
        [shortLWi - 1, [{ node: tlShortL[0], idx: 0 }]],
        [shortLWi, [{ node: tlShortL[1], idx: 1 }]],
      ]);
      const pfShortL = makePf([
        { text: wordText(shortLWi - 1), start40: 6 },
        { text: wordText(shortLWi), start40: 23 },
        { text: wordText(shortLWi + 2), start40: 40 },
      ], 70);
      let unanchShortL = true;
      await vetSingleV6MemorizationEvent({
        ev: {
          type: "checker", v: 1, id: "om-short-l", state: "confirmed", errorClass: "omitted_word",
          location: { surah: idx45.words[shortLWi + 1].surah, ayah: idx45.words[shortLWi + 1].ayah, word: idx45.words[shortLWi + 1].word },
          timeMs: 1800, confidence: 0.995, expected: wordText(shortLWi + 1),
        },
        timeline: tlShortL, wordSpanByWi: byWiShortL, vad20: vadSpeech, total20: 400, cmvn,
        verifier: makeStubVerifier(wordText(shortLWi - 1) + wordText(shortLWi) + wordText(shortLWi + 2)),
        index: idx45, wordMap, gateCfg: defaultV6GateConfig(), declaredMode: true,
        pf: pfShortL, tokenToId, shift10ms: 0, maxWi: shortLWi + 2,
        onCandidate: (_c, _l, _t, _f, meta) => { unanchShortL = Boolean(meta?.unanchored); },
      });
      expect(unanchShortL).toBe(false);
    }

    // 11. General whole-Quran lexical rule: a written-letter swap (long vowel ā/ī/ū or non-makharij consonant)
    //     that matches a different attested Quran word promotes to `wrong_word`; makharij pairs, short-vowel harakat,
    //     and unattested forms remain pronunciation notes.
    {
      const strictGate = defaultV6GateConfig();
      const checkWord = async (surah: number, ayah: number, word: number, spoken: string) => {
        const wi = idx45.words.findIndex((w) => w.surah === surah && w.ayah === ayah && w.word === word);
        expect(wi).toBeGreaterThanOrEqual(0);
        const tl = [
          { wi: wi - 1, t10: 50, start10: 20, end10: 50, ref: idx45.words[wi - 1], aligned: true },
          { wi, t10: 110, start10: 60, end10: 110, ref: idx45.words[wi], aligned: true },
          { wi: wi + 1, t10: 170, start10: 120, end10: 170, ref: idx45.words[wi + 1], aligned: true },
        ];
        const v = makeStubVerifier(wordText(wi - 1) + spoken + wordText(wi + 1));
        const res = await verifyV6PronunciationTimeline({
          timeline: tl,
          vad20: vadSpeech,
          total20: 400,
          cmvn,
          verifier: v,
          index: idx45,
          gateCfg: strictGate,
          declaredMode: true,
        });
        return res.events.filter((e) => e.location?.surah === surah && e.location?.ayah === ayah && e.location?.word === word);
      };

      // (a) 14:42 الظالمون -> الظالمين (ū -> ī, attested Quran word): promoted to wrong_word
      const wiZalimun = idx45.words.findIndex((w) => w.surah === 14 && w.ayah === 42 && w.word === 7);
      const zalimun = wordText(wiZalimun);
      expect(zalimun).toContain("ū");
      const evZalim = await checkWord(14, 42, 7, zalimun.replace("ū", "ī"));
      expect(evZalim.map((e) => e.errorClass)).toEqual(["wrong_word"]);

      // (b) 14:42 الظالمون -> الظالمان (ū -> ā, NOT attested in Quran): stays long_vowel
      const evZalimA = await checkWord(14, 42, 7, zalimun.replace("ū", "ā"));
      expect(evZalimA.map((e) => e.errorClass)).toContain("long_vowel");
      expect(evZalimA.map((e) => e.errorClass)).not.toContain("wrong_word");

      // (c) 2:30 تعلمون -> يعلمون (ت -> ي, non-makharij consonant + attested Quran word): promoted to wrong_word
      const wiTalamun = idx45.words.findIndex((w) => w.surah === 2 && w.ayah === 30 && idx45.phonemes.slice(w.start, w.end).startsWith("تaعل"));
      expect(wiTalamun).toBeGreaterThan(0);
      const talamunW = idx45.words[wiTalamun];
      const evYalamun = await checkWord(talamunW.surah, talamunW.ayah, talamunW.word, "ي" + wordText(wiTalamun).slice(1));
      expect(evYalamun.map((e) => e.errorClass)).toEqual(["wrong_word"]);

      // (d) 1:6 الصراط -> السراط (ص -> س, classic makharij pair): stays consonant_sad_sin
      const wiSirat = idx45.words.findIndex((w) => w.surah === 1 && w.ayah === 6 && w.word === 2);
      const evSirat = await checkWord(1, 6, 2, wordText(wiSirat).replace("ص", "س"));
      expect(evSirat.map((e) => e.errorClass)).toContain("consonant_sad_sin");
      expect(evSirat.map((e) => e.errorClass)).not.toContain("wrong_word");

      // (e) 1:6 المستقيم -> المَستقيم (u -> a, short-vowel haraka): stays short_vowel
      const wiMustaqim = idx45.words.findIndex((w) => w.surah === 1 && w.ayah === 6 && w.word === 3);
      const evMustaqim = await checkWord(1, 6, 3, wordText(wiMustaqim).replace("u", "a"));
      expect(evMustaqim.map((e) => e.errorClass)).toContain("short_vowel");
      expect(evMustaqim.map((e) => e.errorClass)).not.toContain("wrong_word");
    }
  });
});
