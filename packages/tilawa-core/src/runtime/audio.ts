const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);

/**
 * Streaming windowed-sinc resampler, low-passed just under the output Nyquist. The next output sample sits
 * `phase / up` of a sample after input `at`. Few phases come back over and over (one from 48 kHz to 16 kHz, 160 from
 * 44.1 kHz), so each one's filter is computed once and kept.
 */
export class Resampler {
  private readonly cutoff: number;
  private readonly taps: number;
  /** from / to, in lowest terms when they're whole. */
  private readonly up: number;
  private readonly down: number;
  /** One filter per phase. When they'd take too much room, each is computed in `scratch` as it's needed. */
  private readonly keep: boolean;
  private readonly kernels: Float64Array[] = [];
  private scratch?: Float64Array;
  private history = new Float32Array(0);
  /** Input position of the next output sample, relative to `history[0]`. */
  private at = 0;
  private phase = 0;
  private static readonly TAPS = 16;
  /** Coefficients kept at most, half a megabyte. 11.025 kHz to 16 kHz, the most of the usual rates, needs 21,760. */
  private static readonly MAX_KEPT = 65_536;

  constructor(readonly from: number, readonly to: number) {
    if (!Number.isFinite(from) || from <= 0) {
      throw new RangeError(`sampleRate (from) must be a finite number above 0, got ${from}`);
    }
    if (!Number.isFinite(to) || to <= 0) {
      throw new RangeError(`sampleRate (to) must be a finite number above 0, got ${to}`);
    }
    this.cutoff = Math.min(1, to / from) * 0.95;
    this.taps = Math.ceil(Resampler.TAPS / this.cutoff);
    const whole = Number.isInteger(from) && Number.isInteger(to);
    const g = whole ? gcd(from, to) : 1;
    this.up = to / g;
    this.down = from / g;
    this.keep = whole && this.up * 2 * this.taps <= Resampler.MAX_KEPT;
  }

  /** The filter around `at` for this phase, its sum 1. */
  private kernel(phase: number): Float64Array {
    const known = this.keep && this.kernels[phase];
    if (known) return known;
    const { taps, cutoff } = this;
    const h = this.keep ? (this.kernels[phase] = new Float64Array(2 * taps)) : (this.scratch ??= new Float64Array(2 * taps));
    let norm = 0;
    for (let j = 0; j < h.length; j++) {
      const d = j - taps + 1 - phase / this.up;
      const x = d * cutoff;
      const w = 0.5 + 0.5 * Math.cos((Math.PI * d) / (taps + 1));
      h[j] = (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x)) * w;
      norm += h[j];
    }
    for (let j = 0; j < h.length; j++) h[j] /= norm;
    return h;
  }

  push(input: Float32Array): Float32Array {
    if (this.from === this.to) return input;
    const buf = new Float32Array(this.history.length + input.length);
    buf.set(this.history);
    buf.set(input, this.history.length);
    const { taps, up } = this;
    const out: number[] = [];
    while (this.at + taps < buf.length) {
      const h = this.kernel(this.phase);
      const first = this.at - taps + 1;
      let s = 0;
      for (let j = Math.max(0, -first); j < h.length; j++) s += buf[first + j] * h[j];
      out.push(s);
      const next = this.phase + this.down;
      this.phase = next % up;
      this.at += Math.round((next - this.phase) / up); // a whole number, but for rounding at rates that aren't
    }
    const keep = Math.max(0, this.at - taps);
    this.history = buf.slice(keep);
    this.at -= keep;
    return Float32Array.from(out);
  }

  /** The samples still held back for the filter's right side. */
  flush(): Float32Array {
    return this.from === this.to ? new Float32Array(0) : this.push(new Float32Array(this.taps + 1));
  }
}

export interface VadOptions {
  /** Speech starts above this RMS level in dBFS once the noise floor is learnt; default 12 dB above the floor. */
  marginDb?: number;
  /** Keep this much audio after speech ends before closing, and this much before it starts. */
  hangMs?: number;
  preRollMs?: number;
}

/**
 * Energy VAD with an adaptive noise floor, on 16 kHz audio in 20 ms frames. It gates what reaches the listener, so the
 * model doesn't run on long silences. Dropped audio compresses the session's timeline, so the hangover must outlast the
 * checker's confirm delay (2.5 s by default): pending errors confirm on the blanks decoded during the hangover.
 */
export class Vad {
  private floorDb = -60;
  private speaking = false;
  private silentMs = 0;
  private pre: Float32Array[] = [];
  private rest = new Float32Array(0);
  private readonly margin: number;
  private readonly hang: number;
  private readonly preRoll: number;
  private static readonly FRAME = 320;

  constructor(options: VadOptions = {}) {
    this.margin = options.marginDb ?? 12;
    this.hang = options.hangMs ?? 4000;
    this.preRoll = options.preRollMs ?? 300;
  }

  get active() {
    return this.speaking;
  }

  /** Returns the audio to pass on: speech plus pre-roll and hangover, in order. */
  push(samples: Float32Array): Float32Array {
    const buf = new Float32Array(this.rest.length + samples.length);
    buf.set(this.rest);
    buf.set(samples, this.rest.length);
    const out: Float32Array[] = [];
    let off = 0;
    for (; off + Vad.FRAME <= buf.length; off += Vad.FRAME) {
      const f = buf.subarray(off, off + Vad.FRAME);
      let e = 0;
      for (let i = 0; i < f.length; i++) e += f[i] * f[i];
      const db = 10 * Math.log10(e / f.length + 1e-12);
      const loud = db > this.floorDb + this.margin;
      if (!loud) this.floorDb += (db - this.floorDb) * (db < this.floorDb ? 0.2 : 0.01);
      if (loud) {
        if (!this.speaking) out.push(...this.pre);
        this.pre = [];
        this.speaking = true;
        this.silentMs = 0;
      } else if (this.speaking) {
        this.silentMs += 20;
        if (this.silentMs > this.hang) this.speaking = false;
      }
      if (this.speaking) out.push(f.slice());
      else {
        this.pre.push(f.slice());
        if (this.pre.length * 20 > this.preRoll) this.pre.shift();
      }
    }
    this.rest = buf.slice(off);
    const n = out.reduce((a, b) => a + b.length, 0);
    const res = new Float32Array(n);
    let o = 0;
    for (const f of out) {
      res.set(f, o);
      o += f.length;
    }
    return res;
  }
}
