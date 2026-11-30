import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { loadReferenceIndex, PosteriorFrames } from "@tilawa/core";
import type { ReferenceAssetV3 } from "@tilawa/core";
import { syntheticFixture, withPosteriors } from "../../core/src/fixtures/index.js";
import { createEngine } from "../src/session.js";
import { loadNodeModel, readWav } from "../src/node.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../../core/assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3);

describe("a Tilawa-v2 session", () => {
  it("confirms an omitted word supported by both heads on low-SNR audio", async () => {
    const model = await loadNodeModel(new URL("./fixtures/tiny-v2", import.meta.url).pathname);
    try {
      const from = { surah: 2, ayah: 255, word: 1 };
      const location = { surah: 2, ayah: 255, word: 23 };
      const find = (word: number) => index.words.find((w) => w.surah === 2 && w.ayah === 255 && w.word === word)!;
      const omitted = find(location.word);
      const fixture = syntheticFixture(index, {
        id: "low-snr-omission",
        from,
        to: { surah: 2, ayah: 257, word: 9 },
        edits: [{ kind: "del", at: omitted.start - find(from.word).start, count: omitted.end - omitted.start }],
        chunkSize: 10_000,
      });
      const cell = withPosteriors(index, { ...fixture.evidence[0], frameMs: model.manifest.frameMs });
      const posteriors = cell.posteriors!;
      const { startFrame, nFrames } = posteriors;
      const frames = new PosteriorFrames(index.tokens.size);
      frames.append(posteriors);
      const inter1: number[] = [];
      for (let f = startFrame; f < startFrame + nFrames; f++) inter1.push(...frames.row(f));
      const s = createEngine({ reference: index, model })
        .startMemorization({ surah: 2, fromAyah: 255, toAyah: 257 });
      s.pushEvidence({
        ...cell,
        heads: {
          startFrame, nFrames, vocab: index.tokens.size + 1, inter1, snr: Array(nFrames).fill(3),
          aux: { startFrame: 2 * startFrame, nFrames: 2 * nFrames, conf: Array(2 * nFrames).fill(0.8) },
        },
      });
      s.endEvidence();
      expect(s.mistakes()).toEqual([expect.objectContaining({ errorClass: "omitted_word", location, state: "confirmed" })]);
    } finally {
      await model.backend.release();
    }
  });

  it("runs a multi-head model against ref-v3 and keeps the heads aligned through the evidence grid", async () => {
    const model = await loadNodeModel(new URL("./fixtures/tiny-v2", import.meta.url).pathname);
    const s = createEngine({ reference: index, model, recordEvidence: true }).startFreeRecitation();
    const wav = await readWav(new URL("./fixtures/tlog-clean-00010-630.wav", import.meta.url).pathname);
    for (let a = 0; a < wav.samples.length; a += 3200) await s.pushAudio(wav.samples.subarray(a, a + 3200), wav.sampleRate);
    await s.end();
    const cells = s.evidence();
    expect(cells.length).toBeGreaterThan(0);
    let next = cells[0].posteriors!.startFrame;
    for (const c of cells) {
      expect(c.inventory).toBe("tilawa-atomic-v3");
      expect(c.heads!.startFrame).toBe(c.posteriors!.startFrame);
      expect(c.heads!.nFrames).toBe(c.posteriors!.nFrames);
      expect(c.heads!.inter1!.length).toBe(c.heads!.nFrames * 38);
      expect(c.heads!.aux!.nFrames).toBe(2 * c.heads!.nFrames);
      expect(c.posteriors!.startFrame).toBe(next);
      next += c.posteriors!.nFrames;
    }
    // Every 40 ms frame of the clip, with its heads: (frames - 7) / 2 at 20 ms, halved again.
    const fbank = Math.floor((wav.samples.length - 400) / 160) + 1;
    expect(next).toBe(Math.floor((Math.floor((fbank - 7) / 2) + 1) / 2));
  });
});
