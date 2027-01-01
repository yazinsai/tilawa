import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { defaultV6GateConfig, loadReferenceIndex } from "@tilawa/core";
import type { CheckerEvent, ReferenceAssetV6 } from "@tilawa/core";
import { createV6Session } from "../src/v6-session.js";
import type { V6Verifier } from "../src/v6-verifier.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../../core/assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const manifest = JSON.parse(readFileSync(new URL("./fixtures/tiny-v6/manifest.json", import.meta.url), "utf8"));
const V: number = manifest.vocabSize;
const wordsOf = (surah: number, ayah: number) => index.words.filter((w) => w.surah === surah && w.ayah === ayah && w.end > w.start);
const text = (surah: number, ayah: number, word?: number) =>
  wordsOf(surah, ayah).filter((w) => word === undefined || w.word === word).map((w) => index.phonemes.slice(w.start, w.end)).join("");
const MEMORIZATION = new Set(["wrong_word", "omitted_word", "added_word", "skipped_passage"]);
const key = (e: CheckerEvent) => `${e.location.surah}:${e.location.ayah}:${e.location.word}`;

/**
 * A declared surah where the streaming model hears `said`, a phoneme every 120 ms, and the verifier has a note for every
 * word it is asked about. It confirms the mistakes of the memorization checker, or none of them when `agrees` is false.
 */
async function recite(surah: number, toAyah: number, said: string, agrees = true) {
  const frames: number[] = [0, 0];
  for (const p of said) frames.push(manifest.tokens.indexOf(p) + 1, 0, 0);
  let at = 0;
  const backend = {
    kind: "mock", inputNames: manifest.inputNames, outputNames: manifest.outputNames,
    async run() {
      const lp = new Float32Array(8 * V).fill(-14), vad = new Float32Array(16 * 3).fill(-6);
      for (let t = 0; t < 8; t++) lp[t * V + (frames[at + t] ?? 0)] = -0.001;
      for (let t = 0; t < 16; t++) vad[t * 3 + (at + (t >> 1) < frames.length ? 1 : 0)] = -0.01;
      at += 8;
      return {
        stream_phonemes: { data: lp, dims: [1, 8, V] },
        vad_probs: { data: vad, dims: [1, 16, 3] },
        prosody_holds: { data: new Float32Array(48), dims: [1, 16, 3] },
        signal_quality: { data: new Float32Array(16), dims: [1, 8, 2] },
        state_out_0: { type: "float32", data: new Float32Array(80), dims: [1, 80] },
      };
    },
    async release() {},
  };
  const verifier = {
    async verifyCandidate(span: { kind: string; wi: number }, _cmvn: unknown, _index: unknown, _gate: unknown, opts?: { includePass?: boolean }) {
      const finding = (errorClass: string, state: string) =>
        ({ kind: span.kind, wi: span.wi, errorClass, gate: { state, probability: 0.9 }, features: { verifierLlr: 20 }, observedTokens: "ب" });
      if (!opts?.includePass) return [finding("makharij", "confirmed")];
      const cls = { word_gap: "omitted_word", skipped_span: "skipped_passage", unassigned_speech: "added_word" }[span.kind] ?? "wrong_word";
      return [finding(cls, agrees ? "confirmed" : "uncertain")];
    },
    async release() {},
  } as unknown as V6Verifier;
  const passage = { from: { surah, ayah: 1, word: 1 }, to: { surah, ayah: toAyah, word: wordsOf(surah, toAyah).at(-1)!.word } };
  const session = createV6Session({
    index, model: { manifest, backend, supported: [] } as never, streamManifest: manifest, verifier, gate: defaultV6GateConfig(),
    mode: "memorization", passage, policy: { pronunciation: true }, capabilities: { type: "capabilities" } as never,
  });
  const events: CheckerEvent[] = [];
  session.subscribe((e) => void (e.type === "checker" && events.push(e)));
  for (let ms = 0; ms < frames.length * 40 + 1000; ms += 100) await session.pushAudio(new Float32Array(1600), 16000);
  await session.end();
  return {
    events,
    mistakes: events.filter((e) => MEMORIZATION.has(e.errorClass) && e.state !== "suspected").map((e) => `${e.state} ${e.errorClass} ${key(e)}`),
    notes: events.filter((e) => !MEMORIZATION.has(e.errorClass)).map(key),
  };
}

const ayahs = (surah: number, list: number[]) => list.map((a) => text(surah, a)).join("");

describe("pronunciation notes on a memorization mistake", () => {
  it("are sent for every word read right", async () => {
    const { mistakes, notes } = await recite(114, 6, ayahs(114, [1, 2, 3, 4, 5, 6]));
    expect(mistakes).toEqual([]);
    expect(new Set(notes).size).toBe(20);
  });

  it.each([
    [112, 4, [1, 2, 4], 3],
    [113, 5, [1, 3, 4, 5], 2],
    [114, 6, [1, 2, 3, 5, 6], 4],
  ])("are not sent for any word of a skipped ayah (surah %i)", async (surah, toAyah, read, skipped) => {
    const { mistakes, notes } = await recite(surah, toAyah, ayahs(surah, read));
    expect(mistakes).toEqual([`confirmed skipped_passage ${surah}:${skipped}:1`]);
    expect(notes.filter((n) => n.startsWith(`${surah}:${skipped}:`))).toEqual([]);
    for (const a of read) expect(notes.some((n) => n.startsWith(`${surah}:${a}:`)), `ayah ${a}`).toBe(true);
  });

  // قُلُوبِ for صُدُورِ in 114:5.
  const swapped = ayahs(114, [1, 2, 3, 4]) + [1, 2, 3].map((w) => text(114, 5, w)).join("") + "قuلūبi" + text(114, 5, 5) + text(114, 6);

  it("are not sent for a word said as another one", async () => {
    const { mistakes, notes } = await recite(114, 6, swapped);
    expect(mistakes).toEqual(["confirmed wrong_word 114:5:4"]);
    expect(notes).not.toContain("114:5:4");
    expect(notes).toEqual(expect.arrayContaining(["114:5:3", "114:5:5"]));
  });

  it("wait for a suspected mistake, and are sent when it is not confirmed", async () => {
    const { events, mistakes } = await recite(114, 6, swapped, false);
    expect(mistakes).toEqual(["uncertain wrong_word 114:5:4"]);
    expect(events.filter((e) => key(e) === "114:5:4").map((e) => `${e.state} ${e.errorClass}`))
      .toEqual(["suspected wrong_word", "uncertain wrong_word", "confirmed consonant_other"]);
  });

  it("are sent for a skipped ayah the reciter goes back to after the skip is confirmed", async () => {
    const { mistakes, notes } = await recite(114, 6, ayahs(114, [1, 2, 3, 5, 6, 4, 5, 6]));
    expect(mistakes).toContain("confirmed skipped_passage 114:4:1");
    expect(notes).toEqual(expect.arrayContaining(["114:4:2", "114:4:3", "114:4:4"]));
  });
});
