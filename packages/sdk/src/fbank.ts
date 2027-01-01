/**
 * Streaming 80-dim log-mel fbank at 16 kHz, identical to the student's training features:
 * `torchaudio.compliance.kaldi.fbank(w, num_mel_bins=80, dither=0, energy_floor=1e-10, high_freq=-400)` on float
 * samples in [-1, 1]: 25 ms povey window, 10 ms shift, snip_edges, per-frame DC removal, pre-emphasis 0.97.
 */
export const SAMPLE_RATE = 16000;
const WIN = 400;
const HOP = 160;
const NFFT = 512;
const MELS = 80;
const EPS = 1.1920928955078125e-7;

const mel = (hz: number) => 1127 * Math.log(1 + hz / 700);

const povey = Float64Array.from({ length: WIN }, (_, i) => Math.pow(0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WIN - 1)), 0.85));

const makeMelBank = (highFrequency: number) => {
  const lo = mel(20);
  const hi = mel(highFrequency);
  const step = (hi - lo) / (MELS + 1);
  return Array.from({ length: MELS }, (_, m) => {
    const [l, c, r] = [lo + m * step, lo + (m + 1) * step, lo + (m + 2) * step];
    const bins: number[] = [];
    const weights: number[] = [];
    for (let k = 0; k < NFFT / 2; k++) {
      const f = mel((k * SAMPLE_RATE) / NFFT);
      const v = Math.min((f - l) / (c - l), (r - f) / (r - c));
      if (v > 0) {
        bins.push(k);
        weights.push(v);
      }
    }
    return { start: bins[0] ?? 0, weights: Float64Array.from(weights) };
  });
};
const melBank = makeMelBank(SAMPLE_RATE / 2 - 400);

const HALF = NFFT / 2;
const cos = Float64Array.from({ length: NFFT }, (_, k) => Math.cos((2 * Math.PI * k) / NFFT));
const sin = Float64Array.from({ length: NFFT }, (_, k) => Math.sin((2 * Math.PI * k) / NFFT));
/** Base-4 digits of a HALF-point index, reversed. */
const reversed = Uint8Array.from({ length: HALF }, (_, i) => {
  let r = 0;
  for (let q = 1, x = i; q < HALF; q <<= 2, x >>= 2) r = (r << 2) | (x & 3);
  return r;
});

/**
 * Power of bins 0 to HALF - 1 (the mel bank's) of the NFFT real samples `x`. Two samples are read as one complex number,
 * which takes an FFT of half the length, in radix 4: about a third of the array reads and writes of a radix-2 FFT of
 * `x`. The native SDKs run this without a JIT, where each of those is paid in full. `re` and `im` are HALF long.
 */
function powerSpectrum(x: Float64Array, re: Float64Array, im: Float64Array, power: Float64Array) {
  // First stage: every twiddle is 1.
  for (let a = 0; a < HALF; a += 4) {
    const p = reversed[a] * 2; // The next three are HALF / 4, HALF / 2 and 3 * HALF / 4 complex numbers further on.
    const ar = x[p], ai = x[p + 1];
    const br = x[p + 128], bi = x[p + 129];
    const cr = x[p + 256], ci = x[p + 257];
    const dr = x[p + 384], di = x[p + 385];
    const sr = ar + cr, si = ai + ci, tr = ar - cr, ti = ai - ci;
    const ur = br + dr, ui = bi + di, vr = br - dr, vi = bi - di;
    re[a] = sr + ur;
    im[a] = si + ui;
    re[a + 1] = tr + vi;
    im[a + 1] = ti - vr;
    re[a + 2] = sr - ur;
    im[a + 2] = si - ui;
    re[a + 3] = tr - vi;
    im[a + 3] = ti + vr;
  }
  for (let q = 4; q < HALF; q <<= 2) {
    const stride = NFFT / (4 * q);
    for (let k = 0; k < q; k++) {
      const c1 = cos[k * stride], s1 = sin[k * stride];
      const c2 = cos[2 * k * stride], s2 = sin[2 * k * stride];
      const c3 = cos[3 * k * stride], s3 = sin[3 * k * stride];
      for (let a = k; a < HALF; a += 4 * q) {
        const b = a + q, c = b + q, d = c + q;
        let r = re[b], i = im[b];
        const br = r * c1 + i * s1, bi = i * c1 - r * s1;
        r = re[c];
        i = im[c];
        const cr = r * c2 + i * s2, ci = i * c2 - r * s2;
        r = re[d];
        i = im[d];
        const dr = r * c3 + i * s3, di = i * c3 - r * s3;
        r = re[a];
        i = im[a];
        const sr = r + cr, si = i + ci, tr = r - cr, ti = i - ci;
        const ur = br + dr, ui = bi + di, vr = br - dr, vi = bi - di;
        re[a] = sr + ur;
        im[a] = si + ui;
        re[b] = tr + vi;
        im[b] = ti - vr;
        re[c] = sr - ur;
        im[c] = si - ui;
        re[d] = tr - vi;
        im[d] = ti + vr;
      }
    }
  }
  // Split the packed result into the spectra of the even and the odd samples, and join them: bins k and HALF - k at once.
  power[0] = (re[0] + im[0]) ** 2;
  for (let k = 1, j = HALF - 1; k <= j; k++, j--) {
    const ar = re[k], ai = im[k], br = re[j], bi = im[j];
    const er = (ar + br) / 2, ei = (ai - bi) / 2;
    const or = (ai + bi) / 2, oi = (br - ar) / 2;
    const c = cos[k], s = sin[k];
    const tr = or * c + oi * s, ti = oi * c - or * s;
    const pr = er + tr, pi = ei + ti, mr = er - tr, mi = ei - ti;
    power[k] = pr * pr + pi * pi;
    power[j] = mr * mr + mi * mi;
  }
}

// Android's QuickJS binding returns contiguous frames for the default mel bank.
type NativeFbank = (buffer: ArrayBuffer, byteOffset: number, byteLength: number) => ArrayBuffer;

export class Fbank {
  private readonly bank: typeof melBank;
  /** The bank's weights end to end, and each filter's first and last-plus-one bin: one array read a weight. */
  private readonly flat: { starts: Int32Array; ends: Int32Array; weights: Float64Array };
  constructor(options: { highFrequency?: number } = {}) {
    this.bank = options.highFrequency === undefined ? melBank : makeMelBank(options.highFrequency);
    const starts = Int32Array.from(this.bank, (b) => b.start);
    const ends = Int32Array.from(this.bank, (b) => b.start + b.weights.length);
    const weights = new Float64Array(this.bank.reduce((n, b) => n + b.weights.length, 0));
    let at = 0;
    for (const b of this.bank) {
      weights.set(b.weights, at);
      at += b.weights.length;
    }
    this.flat = { starts, ends, weights };
  }
  private pending = new Float32Array(0);
  /** The FFT's input. Samples WIN to NFFT - 1 are always zero. */
  private readonly x = new Float64Array(NFFT);
  private readonly re = new Float64Array(HALF);
  private readonly im = new Float64Array(HALF);
  private readonly power = new Float64Array(HALF);

  /** Accepts 16 kHz float samples in [-1, 1]; returns every newly complete frame. */
  push(samples: Float32Array): Float32Array[] {
    const buf = new Float32Array(this.pending.length + samples.length);
    buf.set(this.pending);
    buf.set(samples, this.pending.length);
    const out: Float32Array[] = [];
    if (buf.length < WIN) {
      this.pending = buf;
      return out;
    }
    const native = this.bank === melBank && (globalThis as typeof globalThis & { __fbank?: NativeFbank }).__fbank;
    if (native) {
      const frames = new Float32Array(native(buf.buffer, buf.byteOffset, buf.byteLength));
      for (let i = 0; i < frames.length; i += MELS) out.push(frames.subarray(i, i + MELS));
      this.pending = buf.slice(out.length * HOP);
      return out;
    }
    const { re, im } = this;
    let off = 0;
    for (; off + WIN <= buf.length; off += HOP) {
      const { x, power } = this;
      let mean = 0;
      for (let i = 0; i < WIN; i++) mean += buf[off + i];
      mean /= WIN;
      // Each centred sample once, as the one before the next (the first is its own).
      let prev = buf[off] - mean;
      for (let i = 0; i < WIN; i++) {
        const s = buf[off + i] - mean;
        x[i] = (s - 0.97 * prev) * povey[i];
        prev = s;
      }
      powerSpectrum(x, re, im, power);
      const frame = new Float32Array(MELS);
      const { starts, ends, weights } = this.flat;
      for (let m = 0, w = 0; m < MELS; m++) {
        let e = 0;
        for (let k = starts[m], end = ends[m]; k < end; k++, w++) e += weights[w] * power[k];
        frame[m] = Math.log(Math.max(e, EPS));
      }
      out.push(frame);
    }
    this.pending = buf.slice(off);
    return out;
  }
}
