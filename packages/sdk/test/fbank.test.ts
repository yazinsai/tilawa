import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Fbank } from "../src/fbank.js";
import { decodeWav } from "../src/wav.js";

const fixture = (p: string) => new URL(`./fixtures/${p}`, import.meta.url);
const reference = JSON.parse(readFileSync(fixture("fbank-reference.json"), "utf8")) as { fbank: number[]; fbankFrames: number };
const wav = decodeWav(readFileSync(fixture("tlog-clean-00010-630.wav")));

describe("fbank", () => {
  it("matches torchaudio's kaldi fbank on a recitation clip", () => {
    const frames = new Fbank().push(wav.samples);
    expect(frames.length).toBe(reference.fbankFrames);
    let worst = 0;
    for (let t = 0; t < 40; t++) for (let m = 0; m < 80; m++) worst = Math.max(worst, Math.abs(frames[t][m] - reference.fbank[t * 80 + m]));
    expect(worst).toBeLessThan(1e-2);
  });

  it("gives the same frames however the audio is split", () => {
    const whole = new Fbank().push(wav.samples);
    const f = new Fbank();
    const parts: Float32Array[] = [];
    for (let a = 0; a < wav.samples.length; a += 1234) parts.push(...f.push(wav.samples.subarray(a, a + 1234)));
    expect(parts.length).toBe(whole.length);
    expect(Array.from(parts[100])).toEqual(Array.from(whole[100]));
  });

  it.each([undefined, 8000])("matches the definition, bin by bin (highFrequency %s)", (highFrequency) => {
    // Speech, noise at full scale, a click, a tone on a bin and digital silence.
    const signals = {
      speech: wav.samples.slice(16000, 16720),
      noise: Float32Array.from({ length: 720 }, (_, i) => ((Math.imul(i + 1, 2654435761) >>> 0) / 2 ** 31 - 1)),
      click: Float32Array.from({ length: 720 }, (_, i) => (i === 201 ? 1 : 0)),
      tone: Float32Array.from({ length: 720 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 64 * i) / 512)),
      silence: new Float32Array(720),
    };
    for (const [name, samples] of Object.entries(signals)) {
      const frames = new Fbank({ highFrequency }).push(samples);
      expect(frames).toHaveLength(3);
      frames.forEach((frame, t) => {
        const want = definition(samples.subarray(t * 160, t * 160 + 400), highFrequency ?? 7600);
        frame.forEach((v, m) => expect(Math.abs(v - want[m]), `${name}, frame ${t}, mel ${m}`).toBeLessThan(1e-5));
      });
    }
  });
});

/** One frame from the formulas: DC removal, pre-emphasis, povey window, a plain DFT, triangular mel filters, log. */
function definition(samples: Float32Array, highFrequency: number): number[] {
  const mean = samples.reduce((a, s) => a + s, 0) / 400;
  const x = Array.from(samples, (s, i) =>
    (s - mean - 0.97 * (samples[Math.max(0, i - 1)] - mean)) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 399)) ** 0.85);
  const power = Array.from({ length: 256 }, (_, k) => {
    let re = 0, im = 0;
    x.forEach((v, i) => {
      re += v * Math.cos((2 * Math.PI * ((k * i) % 512)) / 512);
      im -= v * Math.sin((2 * Math.PI * ((k * i) % 512)) / 512);
    });
    return re * re + im * im;
  });
  const mel = (hz: number) => 1127 * Math.log(1 + hz / 700);
  const step = (mel(highFrequency) - mel(20)) / 81;
  return Array.from({ length: 80 }, (_, m) => {
    const left = mel(20) + m * step;
    const energy = power.reduce((sum, p, k) => {
      const at = (mel((k * 16000) / 512) - left) / step;
      return sum + p * Math.max(0, Math.min(at, 2 - at));
    }, 0);
    return Math.log(Math.max(energy, 1.1920928955078125e-7));
  });
}
