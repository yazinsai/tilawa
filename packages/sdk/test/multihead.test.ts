import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { PhonemeEvidence } from "@tilawa/core";
import { createListener, isMultiHead } from "../src/listener.js";
import { loadNodeModel } from "../src/node.js";
import { Fbank } from "../src/fbank.js";
import { LevelMeter } from "../src/level.js";
import { SnrEstimator } from "../src/snr.js";
import { decodeWav } from "../src/wav.js";

const fixture = (p: string) => new URL(`./fixtures/${p}`, import.meta.url).pathname;
const wav = decodeWav(readFileSync(fixture("tlog-clean-00010-630.wav")));

async function run(dir: string, step: number) {
  const listener = createListener(await loadNodeModel(fixture(dir)), { posteriors: true });
  const out: PhonemeEvidence[] = [];
  for (let a = 0; a < wav.samples.length; a += step) {
    const e = await listener.push(wav.samples.subarray(a, a + step), wav.sampleRate);
    if (e) out.push(e);
  }
  const last = await listener.end();
  if (last) out.push(last);
  return out;
}

describe("multi-head listener (Tilawa-v2 graph)", () => {
  it("attaches every v2 head and an SNR per frame, aligned with the top-k posteriors", async () => {
    const chunks = await run("tiny-v2", 4000);
    let next = 0;
    for (const c of chunks) {
      const p = c.posteriors!, h = c.heads!;
      expect(h.startFrame).toBe(p.startFrame);
      expect(h.nFrames).toBe(p.nFrames);
      expect(h.vocab).toBe(38);
      expect(h.inter1!.length).toBe(h.nFrames * 38);
      expect(h.snr!.length).toBe(h.nFrames);
      expect(h.level!.length).toBe(h.nFrames);
      expect(h.aux!.startFrame).toBe(2 * h.startFrame);
      expect(h.aux!.nFrames).toBe(2 * h.nFrames);
      expect(h.aux!.timing!.length).toBe(2 * h.nFrames * 38);
      for (const k of ["gem", "boundary", "conf"] as const) {
        expect(h.aux![k]!.length).toBe(2 * h.nFrames);
        for (const v of Array.from(h.aux![k]!)) expect(v > 0 && v < 1).toBe(true);
      }
      for (const v of Array.from(h.snr!)) expect(v >= 0 && v <= 60).toBe(true);
      // Each inter1 row is a log-distribution.
      for (let t = 0; t < h.nFrames; t++) {
        let z = 0;
        for (let i = 0; i < 38; i++) z += Math.exp(h.inter1![t * 38 + i]);
        expect(z).toBeCloseTo(1, 4);
      }
      expect(p.startFrame).toBe(next);
      next += p.nFrames;
    }
    expect(next).toBeGreaterThan(50);
  });

  it("emits the same heads however the audio is pushed", async () => {
    const flat = (cs: PhonemeEvidence[]) => {
      const inter1 = cs.flatMap((c) => Array.from(c.heads!.inter1!));
      const conf = cs.flatMap((c) => Array.from(c.heads!.aux!.conf!));
      const snr = cs.flatMap((c) => Array.from(c.heads!.snr!));
      const level = cs.flatMap((c) => Array.from(c.heads!.level!));
      return { inter1, conf, snr, level, phonemes: cs.flatMap((c) => c.phonemes) };
    };
    const small = flat(await run("tiny-v2", 4000));
    expect(small).toEqual(flat(await run("tiny-v2", 16000 * 3)));
    // Level frame t is the RMS of samples 640t..640t+639, in dBFS.
    for (const t of [0, 7, 40]) {
      const x = Array.from(wav.samples.subarray(640 * t, 640 * (t + 1)));
      expect(small.level[t]).toBeCloseTo(10 * Math.log10(x.reduce((s, v) => s + v * v, 0) / 640 + 1e-10), 6);
    }
  });

  it("reads a speech_state head as 20 ms [silence, speech, non_speech] probabilities", async () => {
    const model = await loadNodeModel(fixture("tiny-v2"));
    const run = model.backend.run.bind(model.backend);
    // Every row the same logits: softmax([1, 3, 0]).
    model.backend = { ...model.backend, name: model.backend.name, release: () => model.backend.release(), run: async (feeds) => {
      const out = await run(feeds);
      const n = out.timing_log_probs.dims[1];
      return { ...out, speech_state: { type: "float32", data: Float32Array.from({ length: 3 * n }, (_, i) => [1, 3, 0][i % 3]), dims: [1, n, 3] } };
    } };
    const listener = createListener(model, { posteriors: true });
    const chunks: PhonemeEvidence[] = [];
    for (let a = 0; a < wav.samples.length; a += 8000) {
      const e = await listener.push(wav.samples.subarray(a, a + 8000), wav.sampleRate);
      if (e) chunks.push(e);
    }
    const last = await listener.end();
    if (last) chunks.push(last);
    const z = Math.E + Math.E ** 3 + 1;
    for (const c of chunks) {
      const ss = Array.from(c.heads!.aux!.speechState!);
      expect(ss.length).toBe(2 * c.heads!.nFrames * 3);
      for (let i = 0; i < ss.length; i += 3) {
        expect(ss[i]).toBeCloseTo(Math.E / z, 6);
        expect(ss[i + 1]).toBeCloseTo(Math.E ** 3 / z, 6);
        expect(ss[i + 2]).toBeCloseTo(1 / z, 6);
      }
    }
    expect(chunks.length).toBeGreaterThan(1);
    expect(isMultiHead({ speech_state: 0 })).toBe(true);
  });

  it("carries no speech_state when the graph has no such head", async () => {
    for (const c of await run("tiny-v2", 4000)) expect(c.heads!.aux!.speechState).toBeUndefined();
  });

  it("leaves single-head v1 evidence exactly as before: no heads", async () => {
    for (const c of await run("tiny", 4000)) expect(c.heads).toBeUndefined();
  });

  it("measures the level of each whole frame, whatever its pitch and however the audio is pushed", () => {
    const tone = (hz: number, amp: number) => Float32Array.from({ length: 6400 }, (_, i) => amp * Math.sin((2 * Math.PI * hz * i) / 16000));
    const low = new LevelMeter(640).push(tone(200, 0.1));
    expect(low.length).toBe(10);
    // A 0.1 sine is -23 dBFS RMS.
    for (const db of low) expect(db).toBeCloseTo(-23.01, 1);
    for (const db of new LevelMeter(640).push(tone(3000, 0.1))) expect(db).toBeCloseTo(-23.01, 1);
    const meter = new LevelMeter(640), x = tone(200, 0.1);
    expect([...meter.push(x.subarray(0, 700)), ...meter.push(x.subarray(700, 701)), ...meter.push(x.subarray(701))]).toEqual(low);
    expect(new LevelMeter(640).push(new Float32Array(640))).toEqual([-100]);
  });

  it("estimates SNR as energy above a floor that tracks the quietest recent frame", () => {
    const est = new SnrEstimator();
    const frame = (logE: number) => new Float32Array(80).fill(logE);
    expect(est.push(frame(-10))).toBe(0);
    // +20 nats of power is 86.9 dB, clamped at 60.
    expect(est.push(frame(10))).toBe(60);
    // +2.3026 nats = 10 dB above the floor (which has risen 0.04 dB in two frames).
    expect(est.push(frame(-10 + Math.LN10))).toBeCloseTo(10 - 0.04, 3);
  });

  it("reads low SNR on background noise and high SNR on a voiced tone over the same noise", () => {
    let seed = 1;
    const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648) * 2 - 1;
    const audio = Float32Array.from({ length: 32000 }, (_, i) => 1e-3 * rand() + (i >= 16000 ? 0.3 * Math.sin((2 * Math.PI * 220 * i) / 16000) : 0));
    const est = new SnrEstimator();
    const snr = new Fbank().push(audio).map((f) => est.push(f));
    const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
    expect(mean(snr.slice(20, 90))).toBeLessThan(5);
    expect(mean(snr.slice(110, 190))).toBeGreaterThan(20);
  });
});
