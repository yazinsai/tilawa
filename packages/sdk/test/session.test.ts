import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { loadReferenceIndex, pageRange } from "@tilawa/core";
import type { CheckerEvent, EngineEvent, PageAsset, PhraseAsset, ReferenceAsset, ReferenceAssetV3, WordRef } from "@tilawa/core";
import { syntheticFixture } from "../../core/src/fixtures/index.js";
import type { Edit } from "../../core/src/fixtures/index.js";
import { createEngine } from "../src/session.js";
import type { MemorizationRange } from "../src/session.js";
import { loadNodeModel, readWav } from "../src/node.js";

const core = (p: string) => new URL(`../../core/assets/${p}`, import.meta.url);
const index = loadReferenceIndex(JSON.parse(readFileSync(core("ref-v2.json"), "utf8")) as ReferenceAsset);
const phrases = JSON.parse(readFileSync(core("phrases-v1.json"), "utf8")) as PhraseAsset;
const tiny = new URL("./fixtures/tiny", import.meta.url).pathname;

const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;
const text = (r: WordRef) => index.phonemes.slice(find(r).start, find(r).end);
const key = (r: WordRef) => `${r.surah}:${r.ayah}:${r.word}`;
const from = w(2, 255, 1);
const target = w(2, 255, 23);
const at = (r: WordRef) => find(r).start - find(from).start;
/** يسمع for يشفع, then the right word: a self-correction. */
const selfCorrection: Edit[] = [{ kind: "ins", at: at(target), text: text(target).replace("ش", "س").replace("ف", "م") }];
const evidence = (edits: Edit[]) => syntheticFixture(index, { id: "s", from, to: w(2, 256, 10), edits, chunkSize: 2 }).evidence;
const summary = (es: EngineEvent[]) => es.filter((e): e is CheckerEvent => e.type === "checker").map((e) => `${e.state} ${e.errorClass} ${key(e.location)}`);

const last256 = index.words.filter((x) => x.surah === 2 && x.ayah === 256 && x.end > x.start).at(-1)!.word;

async function engine() {
  return createEngine({ reference: index, phrases, model: await loadNodeModel(tiny) });
}

describe("sessions", () => {
  it("start with the model's capabilities: every pronunciation class is unsupported", async () => {
    const seen: EngineEvent[] = [];
    const s = (await engine()).startMemorization({ surah: 2, fromAyah: 255, toAyah: 256 });
    s.subscribe((e) => seen.push(e));
    expect(seen[0]).toMatchObject({ type: "capabilities", v: 1, supported: ["wrong_word", "omitted_word", "added_word", "skipped_passage"] });
    expect(seen[0].type === "capabilities" && seen[0].unsupported).toContain("short_vowel");
    expect(seen[0].type === "capabilities" && seen[0].unsupported).toHaveLength(11);
  });

  it("declare the passage from the first word of fromAyah to the last of toAyah", async () => {
    const e = await engine();
    expect(e.startMemorization({ surah: 2, fromAyah: 255, toAyah: 256 }).passage).toEqual({ from: w(2, 255, 1), to: w(2, 256, last256) });
    expect(e.startFreeRecitation().passage).toBeNull();
    expect(() => e.startMemorization({ surah: 1, fromAyah: 5, toAyah: 3 })).toThrow();
    expect(() => e.startMemorization({ surah: 1, fromAyah: 1, toAyah: 8 })).toThrow();
  });

  it("accepts a mushaf page across consecutive surahs and rejects invalid ranges", async () => {
    const e = await engine();
    const pages = JSON.parse(readFileSync(core("madani-pages-v1.json"), "utf8")) as PageAsset;
    const page = pageRange(pages, 604);
    expect(e.startMemorization(page).passage).toEqual({ from: w(112, 1, 1), to: w(114, 6, 3) });
    expect(e.startMemorization({ from: { surah: 112, ayah: 4 }, to: { surah: 113, ayah: 1 } }).passage)
      .toEqual({ from: w(112, 4, 1), to: w(113, 1, 4) });
    const sameSurah = { from: page.from, to: { surah: 112, ayah: 4 } };
    expect(e.startMemorization(sameSurah).passage)
      .toEqual(e.startMemorization({ surah: 112, fromAyah: 1, toAyah: 4 }).passage);
    const legacyWithEndpoints = { ...page, surah: 112, fromAyah: 1, toAyah: 4 };
    expect(e.startMemorization(legacyWithEndpoints).passage).toEqual(e.startMemorization(sameSurah).passage);
    expect(() => e.startMemorization({ from: page.to, to: page.from })).toThrow(RangeError);
    expect(() => e.startMemorization({ from: { surah: 114, ayah: 5 }, to: { surah: 114, ayah: 2 } })).toThrow(RangeError);
    expect(() => e.startMemorization({ from: page.from, to: { surah: 114, ayah: 7 } })).toThrow(RangeError);
    expect(() => e.startMemorization({ from: page.from } as MemorizationRange)).toThrow(RangeError);
  });

  it("tracks the full page and checks a skipped ayah after crossing into another surah", async () => {
    const ref = loadReferenceIndex(JSON.parse(readFileSync(core("ref-v3.json"), "utf8")) as ReferenceAssetV3);
    const model = await loadNodeModel(new URL("./fixtures/tiny-v2", import.meta.url).pathname);
    try {
      const e = createEngine({ reference: ref, phrases, model });
      const range = { from: { surah: 112, ayah: 1 }, to: { surah: 114, ayah: 6 } };
      const startOf = (surah: number, ayah: number) => ref.words.find((word) => word.surah === surah && word.ayah === ayah)!.start;
      const omitted = startOf(113, 3);
      const after = startOf(113, 4);
      const run = (edits: Edit[]) => {
        const s = e.startMemorization(range, { evidenceMs: 60 });
        const { evidence } = syntheticFixture(ref, { id: "page-604", ...s.passage!, edits, chunkSize: 2 });
        const events = [...evidence.flatMap((chunk) => s.pushEvidence(chunk)), ...s.endEvidence()];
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
    } finally {
      await model.backend.release();
    }
  });

  it("report a self-correction as suspected then resolved, and count it only when the policy says so", async () => {
    const e = await engine();
    const run = (countSelfCorrections?: boolean) => {
      // Synthetic phonemes are 60 ms apart: a cell per phoneme shows the wrong word before its correction.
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

  it("say ayahs came in the wrong order only when the policy asks", async () => {
    const e = await engine();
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
      expect(run(25, free)).toEqual(fine);
      expect(run(10_000, free)).toEqual(fine);
    }
  });

  it("run audio through the listener into position events", async () => {
    const s = (await engine()).startFreeRecitation();
    const wav = await readWav(new URL("./fixtures/tlog-clean-00010-630.wav", import.meta.url).pathname);
    const out: EngineEvent[] = [];
    for (let a = 0; a < wav.samples.length; a += 8000) out.push(...(await s.pushAudio(wav.samples.subarray(a, a + 8000), wav.sampleRate)));
    out.push(...(await s.end()));
    expect(out.some((e) => e.type === "position")).toBe(true);
  });
});
