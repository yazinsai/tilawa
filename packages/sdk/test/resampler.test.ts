import { afterEach, expect, it, vi } from "vitest";
import { Resampler } from "../src/audio.js";

/** The same filter computed at every output sample, over the whole input at once: what `Resampler` must give. */
function direct(input: Float32Array, from: number, to: number): number[] {
  const cutoff = Math.min(1, to / from) * 0.95;
  const taps = Math.ceil(16 / cutoff);
  const out: number[] = [];
  for (let n = 0; (n * from) / to + taps < input.length; n++) {
    const pos = (n * from) / to;
    const c = Math.floor(pos);
    let s = 0;
    let norm = 0;
    for (let k = c - taps + 1; k <= c + taps; k++) {
      const x = (k - pos) * cutoff;
      const h = (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x)) * (0.5 + 0.5 * Math.cos((Math.PI * (k - pos)) / (taps + 1)));
      norm += h;
      if (k >= 0) s += input[k] * h;
    }
    out.push(s / norm);
  }
  return out;
}

/** A sweep from 100 Hz to 7 kHz with some deterministic noise. */
function sound(rate: number, seconds: number): Float32Array {
  let seed = 1;
  return Float32Array.from({ length: Math.round(rate * seconds) }, (_, i) => {
    const t = i / rate;
    seed = (seed * 48271) % 2147483647;
    return 0.6 * Math.sin(2 * Math.PI * (100 * t + (6900 * t * t) / (2 * seconds))) + 0.1 * (seed / 2147483647 - 0.5);
  });
}

afterEach(() => vi.restoreAllMocks());

// 44101 shares no factor with 16000, so it has 16,000 phases; 44100.5 isn't whole. Neither keeps its filters.
it.each([48000, 44100, 22050, 11025, 8000, 96000, 44101, 44100.5])("resamples %d Hz in chunks as the filter computed directly", (rate) => {
  const input = sound(rate, 1);
  const resampler = new Resampler(rate, 16000);
  const out: number[] = [];
  for (let i = 0, n = 1; i < input.length; i += n, n = (n * 7) % 4001) out.push(...resampler.push(input.subarray(i, i + n)));
  const expected = direct(input, rate, 16000);
  expect(out.length).toBe(expected.length);
  let worst = 0;
  for (let i = 0; i < out.length; i++) worst = Math.max(worst, Math.abs(out[i] - expected[i]));
  expect(worst).toBeLessThan(1e-6);
});

it.each([48000, 44100, 11025, 16000, 44101, 44100.1])("gives the same at %d Hz however the sound is cut up, its end included", (rate) => {
  const input = sound(rate, 0.25);
  const whole = new Resampler(rate, 16000);
  const expected = [...whole.push(input), ...whole.flush()];
  const resampler = new Resampler(rate, 16000);
  const out: number[] = [];
  for (let i = 0; i < input.length; i++) out.push(...resampler.push(input.subarray(i, i + 1)), ...resampler.push(new Float32Array(0)));
  out.push(...resampler.flush());
  expect(out).toEqual(expected);
});

it("gives a sample as soon as its filter's last input is there", () => {
  // From 48 kHz the filter reaches 51 inputs ahead: the 101st sample, at input 300, needs input 351, the 352nd.
  const resampler = new Resampler(48000, 16000);
  expect(resampler.push(new Float32Array(351)).length).toBe(100);
  expect(resampler.push(new Float32Array(1)).length).toBe(1);
});

it("holds no sample back over a rounding", () => {
  const resampler = new Resampler(44100.1, 16000);
  resampler.push(new Float32Array(441048));
  expect(resampler.push(new Float32Array(0)).length).toBe(0);
});

it("keeps its place when neither rate is whole", () => {
  // Six inputs for each output, though the rates' remainders come out a rounding away from it.
  const [from, to] = [48000 * 1.001, 8000 * 1.001];
  const input = sound(48048, 0.25);
  const out = new Resampler(from, to).push(input);
  const expected = new Resampler(48048, 8008).push(input);
  expect(Math.abs(out.length - expected.length)).toBeLessThanOrEqual(1); // the last one may be ready by a rounding
  expect(Math.max(...expected.map((v, i) => Math.abs(v - (out[i] ?? v))))).toBeLessThan(1e-5);
});

it("gives as many samples as the input lasts", () => {
  // Adding up 44100 / 16000 as a float gave one more here.
  const resampler = new Resampler(44100, 16000);
  expect(resampler.push(new Float32Array(44099)).length + resampler.flush().length).toBe(16000);
});

it.each([48000, 44100, 11025])("computes each of %d Hz's filters once, however long the audio", (rate) => {
  const resampler = new Resampler(rate, 16000);
  resampler.push(sound(rate, 0.5)); // every phase, 640 of them at 11.025 kHz
  const sin = vi.spyOn(Math, "sin");
  resampler.push(new Float32Array(Math.floor(rate / 2)));
  expect(sin.mock.calls.length).toBe(0);
});

// Too many phases, a filter too wide for the phases it has, and rates that aren't whole.
it.each([[44101, 16000], [399999, 400], [44100.5, 16000], [1000.1, 480]])("keeps no filter from %d Hz to %d Hz", (from, to) => {
  const resampler = new Resampler(from, to);
  resampler.push(new Float32Array(100_000));
  expect(Object.keys((resampler as unknown as { kernels: object }).kernels).length).toBe(0);
});
