import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { defaultV6GateConfig, loadReferenceIndex, pageRange } from "@tilawa/core";
import type { CheckerEvent, EngineEvent, PageAsset, PhraseAsset, PositionEvent, ReferenceAssetV6, WordRef } from "@tilawa/core";
import { syntheticFixture } from "../../core/src/fixtures/index.js";
import type { Edit } from "../../core/src/fixtures/index.js";
import { ALL_CLASSES } from "../src/capabilities.js";
import { createEngine } from "../src/session.js";
import type { MemorizationRange } from "../src/session.js";
import { loadNodeModel, readWav } from "../src/node.js";
import type { V6VerifierManifest } from "../src/v6-verifier.js";

const core = (p: string) => new URL(`../../core/assets/${p}`, import.meta.url);
const index = loadReferenceIndex(JSON.parse(readFileSync(core("ref-v6-45.json"), "utf8")) as ReferenceAssetV6);
const phrases = JSON.parse(readFileSync(core("phrases-v1.json"), "utf8")) as PhraseAsset;
const tinyDir = new URL("./fixtures/tiny-v6", import.meta.url).pathname;
const tinyVerifierPath = new URL("./fixtures/tiny-v6/verifier.onnx", import.meta.url).pathname;
const tinyVerifierManifest = JSON.parse(readFileSync(new URL("./fixtures/tiny-v6/verifier-manifest.json", import.meta.url), "utf8")) as V6VerifierManifest;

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

async function engine(withVerifier = true) {
  const model = await loadNodeModel(tinyDir, withVerifier ? {
    verifierPath: tinyVerifierPath,
    verifierManifest: tinyVerifierManifest,
    gate: defaultV6GateConfig(),
  } : {});
  return { model, eng: createEngine({ reference: index, phrases, model, requireVerifier: withVerifier }) };
}

describe("v6 sessions", () => {
  it("starts with full v6 capabilities and enforces fail-closed verifier/gate/token validation", async () => {
    const { model, eng } = await engine(true);
    try {
      const seen: EngineEvent[] = [];
      const s = eng.startMemorization({ surah: 2, fromAyah: 255, toAyah: 256 });
      s.subscribe((e) => seen.push(e));
      expect(seen[0]).toMatchObject({ type: "capabilities", v: 1, supported: ALL_CLASSES, unsupported: [] });

      // Fail-closed: missing verifier or gate rejected when requireVerifier is true.
      expect(() => createEngine({ reference: index, model: { ...model, verifier: undefined }, requireVerifier: true })).toThrow(/verifier/i);
      expect(() => createEngine({ reference: index, model: { ...model, gate: undefined }, requireVerifier: true })).toThrow(/gate/i);
      // Fail-closed: mismatched token ordering rejected.
      const badTokens = [...model.manifest.tokens].reverse().join("");
      expect(() => createEngine({ reference: index, model: { ...model, manifest: { ...model.manifest, tokens: badTokens } } })).toThrow(/token ordering/i);
    } finally {
      await model.backend.release();
    }
  });

  it("declares passages including cross-surah mushaf pages and rejects invalid ranges", async () => {
    const { model, eng: e } = await engine(false);
    try {
      expect(e.startMemorization({ surah: 2, fromAyah: 255, toAyah: 256 }).passage).toEqual({ from: w(2, 255, 1), to: w(2, 256, last256) });
      expect(e.startFreeRecitation().passage).toBeNull();
      expect(() => e.startMemorization({ surah: 1, fromAyah: 5, toAyah: 3 })).toThrow();
      expect(() => e.startMemorization({ surah: 1, fromAyah: 1, toAyah: 8 })).toThrow();

      const pages = JSON.parse(readFileSync(core("madani-pages-v1.json"), "utf8")) as PageAsset;
      const page = pageRange(pages, 604);
      expect(e.startMemorization(page).passage).toEqual({ from: w(112, 1, 1), to: w(114, 6, 3) });
      expect(e.startMemorization({ from: { surah: 112, ayah: 4 }, to: { surah: 113, ayah: 1 } }).passage)
        .toEqual({ from: w(112, 4, 1), to: w(113, 1, 4) });
      expect(() => e.startMemorization({ from: page.to, to: page.from })).toThrow(RangeError);
      expect(() => e.startMemorization({ from: { surah: 114, ayah: 5 }, to: { surah: 114, ayah: 2 } })).toThrow(RangeError);
      expect(() => e.startMemorization({ from: page.from } as MemorizationRange)).toThrow(RangeError);
    } finally {
      await model.backend.release();
    }
  });

  it("tracks a full cross-surah page, confirms skipped ayah, honours confirmOmission, and follows past toAyah", async () => {
    const { model, eng: e } = await engine(false);
    try {
      const range = { from: { surah: 112, ayah: 1 }, to: { surah: 114, ayah: 6 } };
      const startOf = (surah: number, ayah: number) => index.words.find((word) => word.surah === surah && word.ayah === ayah)!.start;
      const omitted = startOf(113, 3);
      const after = startOf(113, 4);
      const run = (edits: Edit[]) => {
        const s = e.startMemorization(range, { evidenceMs: 60 });
        const { evidence: ev } = syntheticFixture(index, { id: "page-604", ...s.passage!, edits, chunkSize: 2 });
        const events = [...ev.flatMap((chunk) => s.pushEvidence(chunk)), ...s.endEvidence()];
        return { events, mistakes: s.mistakes() };
      };
      const clean = run([]);
      const locked = clean.events.flatMap((event) => event.type === "position" && event.state === "locked" ? [event.observed[0].word] : []);
      expect([...new Set(locked.map((word) => word.surah))]).toEqual([112, 113, 114]);
      expect(locked.at(-1)).toEqual(w(114, 6, 3));
      expect(clean.mistakes).toEqual([]);
      const skip = run([{ kind: "del", at: omitted - startOf(112, 1), count: after - omitted }]);
      expect(skip.mistakes).toContainEqual(expect.objectContaining({
        state: "confirmed", errorClass: "skipped_passage", location: w(113, 3, 1),
      }));

      // confirmOmission option is validated and forwarded by createV6Session.
      expect(() => e.startMemorization({ surah: 1, fromAyah: 1, toAyah: 7 }, { confirmOmission: { afterWords: 0 } })).toThrow(RangeError);
      const sEarly = e.startMemorization({ surah: 112, fromAyah: 1, toAyah: 2 }, { confirmOmission: { afterWords: 2 } });
      // Follows past toAyah (112:2 -> 112:4) without crashing.
      const past = syntheticFixture(index, { id: "past", from: w(112, 1, 1), to: w(112, 4, 4), edits: [], chunkSize: 2 }).evidence;
      const pastEvs = [...past.flatMap((c) => sEarly.pushEvidence(c)), ...sEarly.endEvidence()];
      expect(pastEvs.some((ev) => ev.type === "position" && ev.state === "locked" && ev.observed[0].word.ayah === 4)).toBe(true);
    } finally {
      await model.backend.release();
    }
  });

  it("say ayahs came in the wrong order only when the policy asks", async () => {
    const { model, eng: e } = await engine(false);
    try {
      const start = find(w(1, 1, 1)).start;
      const [fifth, sixth, seventh] = [5, 6, 7].map((ayah) => find(w(1, ayah, 1)).start);
      // Al-Fatiha recited 1, 2, 3, 4, 6, 5, 7.
      const swapped: Edit[] = [
        { kind: "del", at: fifth - start, count: sixth - fifth },
        { kind: "ins", at: seventh - start, text: index.phonemes.slice(fifth, sixth) },
      ];
      const recite = (outOfOrder?: boolean) => {
        const s = e.startMemorization({ surah: 1, fromAyah: 1, toAyah: 7 }, { outOfOrder });
        const out: EngineEvent[] = [];
        for (const c of syntheticFixture(index, { id: "order", from: w(1, 1, 1), to: w(1, 7, 9), edits: swapped, chunkSize: 2 }).evidence) out.push(...s.pushEvidence(c));
        out.push(...s.endEvidence());
        return out.filter((x): x is CheckerEvent => x.type === "checker");
      };
      expect(recite().at(-1)).toMatchObject({ state: "resolved", errorClass: "skipped_passage", location: w(1, 5, 1) });
      expect(recite().some((x) => x.outOfOrder)).toBe(false);
      expect(recite(true).at(-1)).toMatchObject({ state: "resolved", errorClass: "skipped_passage", location: w(1, 5, 1), outOfOrder: true });
    } finally {
      await model.backend.release();
    }
  });

  it("reports self-correction as suspected then resolved, and rejects endEvidence() after pushAudio()", async () => {
    const { model, eng: e } = await engine(true);
    try {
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

      // Audio session: pushAudio runs full v6 stream + verifier and blocks endEvidence() bypass.
      const sAudio = e.startFreeRecitation();
      const wav = await readWav(new URL("./fixtures/tlog-clean-00010-630.wav", import.meta.url).pathname);
      const out: EngineEvent[] = [];
      for (let a = 0; a < wav.samples.length; a += 8000) out.push(...(await sAudio.pushAudio(wav.samples.subarray(a, a + 8000), wav.sampleRate)));
      expect(() => sAudio.endEvidence()).toThrow(/end\(\)/i);
      out.push(...(await sAudio.end()));
      const positions = out.filter((ev): ev is PositionEvent => ev.type === "position");
      expect(positions.length).toBeGreaterThan(0);
      expect(positions.every(({ audioMs, speechMs }) =>
        audioMs !== undefined && speechMs !== undefined && audioMs >= speechMs)).toBe(true);
    } finally {
      await model.backend.release();
    }
  });
  it("carries the evidence watermark through silence without moving the speech clock", async () => {
    const { model, eng } = await engine(false);
    try {
      const session = eng.startMemorization({ surah: 1, fromAyah: 1, toAyah: 1 });
      const [speech] = syntheticFixture(index, { id: "opening", ...session.passage! }).evidence;
      const speechFrame = speech.phonemes.at(-1)!.end + 1;
      const quietFrame = speechFrame + 500;
      expect(session.pushEvidence(speech).some(e => e.type === "position" && e.state === "locked")).toBe(true);
      expect(session.pushEvidence({ ...speech, phonemes: [], decodedTo: quietFrame })).toEqual([]);
      const final = session.endEvidence().filter((e): e is PositionEvent => e.type === "position").at(-1);
      expect(final).toMatchObject({
        audioMs: quietFrame * speech.frameMs,
        speechMs: speechFrame * speech.frameMs,
        freeRun: true,
      });
    } finally {
      await model.backend.release();
    }
  });

});
