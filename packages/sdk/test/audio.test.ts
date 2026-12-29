import { describe, expect, it } from "vitest";
import { Resampler } from "../src/audio.js";

const INVALID_RATES = [0, -48000, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY];

describe("Resampler", () => {
  it("rejects non-finite or non-positive input sample rates", () => {
    for (const bad of INVALID_RATES) {
      expect(() => new Resampler(bad, 16000)).toThrow(RangeError);
      expect(() => new Resampler(bad, 16000)).toThrow(String(bad));
    }
  });

  it("rejects non-finite or non-positive output sample rates", () => {
    for (const bad of INVALID_RATES) {
      expect(() => new Resampler(16000, bad)).toThrow(RangeError);
      expect(() => new Resampler(16000, bad)).toThrow(String(bad));
    }
  });

  it("accepts finite positive sample rates", () => {
    const r = new Resampler(48000, 16000);
    expect(r.from).toBe(48000);
    expect(r.to).toBe(16000);
    expect(r.push(new Float32Array(4800)).length).toBeGreaterThan(0);
  });
});
