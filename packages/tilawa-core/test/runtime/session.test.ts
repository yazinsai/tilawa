import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { loadReferenceIndex } from "../../src/engine/index.js";
import type { CheckerEvent, EngineEvent, PhraseAsset, ReferenceAssetV6, WordRef } from "../../src/engine/index.js";
import { syntheticFixture } from "../fixtures/synthetic.js";
import type { Edit } from "../fixtures/synthetic.js";
import { createEngine } from "../../src/runtime/session.js";
import { ALL_CLASSES } from "../../src/runtime/capabilities.js";
import { RunningCmvnBuffer } from "../../src/runtime/v6-cmvn.js";
import { mapV6FindingToErrorClass, verifyV6PronunciationTimeline } from "../../src/runtime/v6-session.js";
import type { V6Verifier } from "../../src/runtime/v6-verifier.js";
import { loadNodeModel, readWav } from "../../src/runtime/node.js";
import { MODEL_REGISTRY } from "../../src/registry.js";

const core = (p: string) => new URL(`../../assets/${p}`, import.meta.url);
const index = loadReferenceIndex(JSON.parse(readFileSync(core("ref-v6-45.json"), "utf8")) as ReferenceAssetV6);
const phrases = JSON.parse(readFileSync(core("phrases-v1.json"), "utf8")) as PhraseAsset;
const tiny = fileURLToPath(new URL("../fixtures/tiny-v6", import.meta.url));
const tinyVerifierManifest = JSON.parse(readFileSync(new URL("../fixtures/tiny-v6/verifier-manifest.json", import.meta.url), "utf8"));

const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;
const text = (r: WordRef) => index.phonemes.slice(find(r).start, find(r).end);
const key = (r: WordRef) => `${r.surah}:${r.ayah}:${r.word}`;
const from = w(2, 255, 1);
const target = w(2, 255, 23);
const at = (r: WordRef) => find(r).start - find(from).start;
const selfCorrection: Edit[] = [{ kind: "ins", at: at(target), text: text(target).replace("ش", "س").replace("ف", "م") }];
const evidence = (edits: Edit[]) => syntheticFixture(index, { id: "s", from, to: w(2, 256, 10), edits, chunkSize: 2 }).evidence;
const summary = (es: EngineEvent[]) => es.filter((e): e is CheckerEvent => e.type === "checker").map((e) => `${e.state} ${e.errorClass} ${key(e.location)}`);
const last256 = index.words.filter((x) => x.surah === 2 && x.ayah === 256 && x.end > x.start).at(-1)!.word;

async function engine() {
  const model = await loadNodeModel(tiny, {
    verifierPath: `${tiny}/verifier.onnx`,
    verifierManifest: tinyVerifierManifest,
    gate: MODEL_REGISTRY.gate,
  });
  return createEngine({ reference: index, phrases, model, requireVerifier: true });
}

describe("sessions", () => {
  it("start with v6 capabilities covering memorization and pronunciation classes", async () => {
    const seen: EngineEvent[] = [];
    const s = (await engine()).startMemorization({ surah: 2, fromAyah: 255, toAyah: 256 });
    s.subscribe((e) => seen.push(e));
    expect(seen[0]).toMatchObject({ type: "capabilities", v: 1, referenceVersion: "ref-v6-45" });
    expect(seen[0].type === "capabilities" && seen[0].supported).toContain("wrong_word");
    expect(seen[0].type === "capabilities" && seen[0].supported).toContain("short_vowel");
  });

  it("declare the passage from the first word of fromAyah to the last of toAyah", async () => {
    const e = await engine();
    expect(e.startMemorization({ surah: 2, fromAyah: 255, toAyah: 256 }).passage).toEqual({ from: w(2, 255, 1), to: w(2, 256, last256) });
    expect(e.startFreeRecitation().passage).toBeNull();
    expect(() => e.startMemorization({ surah: 1, fromAyah: 5, toAyah: 3 })).toThrow();
    expect(() => e.startMemorization({ surah: 1, fromAyah: 1, toAyah: 8 })).toThrow();
  });

  it("report a self-correction as suspected then resolved, and count it only when the policy says so", async () => {
    const e = await engine();
    const run = (countSelfCorrections?: boolean) => {
      const s = e.startMemorization({ surah: 2, fromAyah: 255, toAyah: 256 }, { countSelfCorrections, evidenceMs: 60 });
      const out: EngineEvent[] = [];
      for (const c of evidence(selfCorrection)) out.push(...s.pushEvidence(c));
      out.push(...s.endEvidence());
      return { out, mistakes: s.mistakes() };
    };
    const byDefault = run();
    expect(summary(byDefault.out)).toEqual(["suspected wrong_word 2:255:23", "resolved wrong_word 2:255:23"]);
    expect(byDefault.mistakes).toEqual([]);
    expect(summary(run(true).mistakes)).toEqual(["resolved wrong_word 2:255:23"]);
  });

  it("give the same events however the evidence is chunked", async () => {
    const e = await engine();
    const wrong: Edit[] = [
      { kind: "del", at: at(target), count: text(target).length },
      { kind: "ins", at: at(target), text: text(target).replace("ش", "س").replace("ف", "م") },
    ];
    const run = (chunkSize: number, free: boolean) => {
      const s = free ? e.startFreeRecitation() : e.startMemorization({ surah: 2, fromAyah: 255, toAyah: 256 });
      const out: EngineEvent[] = [];
      for (const c of syntheticFixture(index, { id: "c", from, to: w(2, 256, 10), edits: wrong, chunkSize }).evidence) out.push(...s.pushEvidence(c));
      out.push(...s.endEvidence());
      return out;
    };
    for (const free of [true, false]) {
      const fine = run(3, free);
      expect(summary(fine)).toContain(`confirmed wrong_word ${key(target)}`);
      expect(summary(run(25, free))).toEqual(summary(fine));
      expect(summary(run(10_000, free))).toEqual(summary(fine));
    }
  });

  it("run audio through the v6 listener into position events", async () => {
    const s = (await engine()).startFreeRecitation();
    const wav = await readWav(fileURLToPath(new URL("../fixtures/tlog-clean-00010-630.wav", import.meta.url)));
    const out: EngineEvent[] = [];
    for (let a = 0; a < wav.samples.length; a += 8000) out.push(...(await s.pushAudio(wav.samples.subarray(a, a + 8000), wav.sampleRate)));
    out.push(...(await s.end()));
    expect(out.some((e) => e.type === "position")).toBe(true);
  });

  it("maps v6 pronunciation findings to declared ErrorClass values and enforces class filters", async () => {
    const declared = new Set(ALL_CLASSES);
    expect(mapV6FindingToErrorClass({ errorClass: "shadda" })).toBe("missing_shadda");
    expect(mapV6FindingToErrorClass({ errorClass: "madd_natural" })).toBe("madd_natural");
    expect(mapV6FindingToErrorClass({ errorClass: "makharij", expectedToken: "ص", observedToken: "س" })).toBe("consonant_sad_sin");
    expect(mapV6FindingToErrorClass({ errorClass: "makharij", expectedToken: "ح", observedToken: "خ" })).toBe("consonant_kha_ha");
    expect(mapV6FindingToErrorClass({ errorClass: "makharij", expectedToken: "ذ", observedToken: "ز" })).toBe("consonant_dhal_zay");
    expect(mapV6FindingToErrorClass({ errorClass: "makharij", expectedToken: "ر", observedToken: "ل" })).toBe("consonant_other");
    expect(mapV6FindingToErrorClass({ errorClass: "makharij" })).toBe("consonant_other");
    expect(mapV6FindingToErrorClass({ errorClass: "long_vowel", expectedToken: "ā", observedToken: "a" })).toBe("vowel_length");
    expect(mapV6FindingToErrorClass({ errorClass: "long_vowel", expectedToken: "ā", observedToken: "ī" })).toBe("long_vowel");
    for (const c of ["short_vowel", "tafkheem", "ghunna", "qalqalah"] as const) {
      expect(declared.has(mapV6FindingToErrorClass({ errorClass: c }))).toBe(true);
    }

    const fakeGate = { state: "confirmed" as const, probability: 0.95, logit: 3, rawScore: 3 };
    const fakeFeats = {
      verifierLlr: 6,
      streamLlr: 3,
      holdDurationRatio: 0.5,
      holdPeakProb: 0.2,
      vadRecitationProb: 0.9,
      vadNonSpeechProb: 0.01,
      signalQuality: 0.9,
      verifierEditRatio: 0.2,
      declaredMode: true,
    };
    const fakeVerifier: V6Verifier = {
      manifest: tinyVerifierManifest,
      backend: { name: "mock", run: async () => ({}), release: async () => {} },
      release: async () => {},
      verifyCandidate: async (span) => [
        { kind: span.kind, wi: span.wi, errorClass: "makharij", expectedToken: "ص", observedToken: "س", gate: fakeGate, features: fakeFeats, verifierLlr: 6, verifierEditRatio: 0.2, holdPeakProb: 1, holdDurationRatio: 1, signalQuality: 0.9, observedTokens: "س" },
        { kind: span.kind, wi: span.wi, errorClass: "madd_natural", gate: fakeGate, features: fakeFeats, verifierLlr: 0, verifierEditRatio: 0, holdPeakProb: 0.2, holdDurationRatio: 0.4, signalQuality: 0.9, observedTokens: "ā" },
        { kind: span.kind, wi: span.wi, errorClass: "shadda", gate: fakeGate, features: fakeFeats, verifierLlr: 0, verifierEditRatio: 0, holdPeakProb: 0.2, holdDurationRatio: 0.4, signalQuality: 0.9, observedTokens: "ب" },
      ],
    };
    const wi = index.words.findIndex((x) => x.surah === 1 && x.ayah === 1 && x.word === 1);
    const common = {
      timeline: [{ wi, t10: 50, start10: 10, end10: 60, ref: index.words[wi], aligned: true }],
      vad20: new Float32Array(60 * 3),
      total20: 60,
      cmvn: new RunningCmvnBuffer(),
      verifier: fakeVerifier,
      index,
      gateCfg: MODEL_REGISTRY.gate,
      declaredMode: true,
    };
    const all = await verifyV6PronunciationTimeline({ ...common, allowedClasses: null });
    expect(all.events.map((e) => e.errorClass)).toEqual(["consonant_sad_sin", "madd_natural", "missing_shadda"]);
    for (const ev of all.events) expect(declared.has(ev.errorClass)).toBe(true);

    const onlyMadd = await verifyV6PronunciationTimeline({ ...common, allowedClasses: new Set(["madd_natural"]) });
    expect(onlyMadd.events.map((e) => e.errorClass)).toEqual(["madd_natural"]);

    const none = await verifyV6PronunciationTimeline({ ...common, allowedClasses: new Set() });
    expect(none.events).toEqual([]);
  });
});
