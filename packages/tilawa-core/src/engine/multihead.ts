import { ctcNll, logAdd } from "./ctc.js";
import { EvidenceError } from "./evidence.js";
import type { DecodedPhoneme, MultiHeadPosteriors, PhonemeEvidence } from "./evidence.js";

/**
 * Merges the word-boundary token into blank in one log-probability row: `p'_blank = p_blank + p_|`, `p'_| = 0`,
 * in log space (no exp underflow), then renormalized so the row sums to 1 in float64.
 */
export function mergeBoundaryIntoBlank(row: ArrayLike<number>, boundaryId: number): Float64Array {
  const out = Float64Array.from(row as ArrayLike<number>);
  if (boundaryId <= 0 || boundaryId >= out.length) return out;
  out[0] = logAdd(out[0], out[boundaryId]);
  out[boundaryId] = -Infinity;
  let lse = -Infinity;
  for (let i = 0; i < out.length; i++) lse = logAdd(lse, out[i]);
  if (Number.isFinite(lse) && lse !== 0) for (let i = 0; i < out.length; i++) out[i] -= lse;
  return out;
}

/** Shannon entropy, in nats, of one log-probability row. */
export function rowEntropy(row: ArrayLike<number>): number {
  let h = 0;
  for (let i = 0; i < row.length; i++) {
    const lp = row[i];
    if (lp > -Infinity) h -= Math.exp(lp) * lp;
  }
  return h;
}

/**
 * Splits `ref-v3` word-boundary tokens out of the decoded phonemes. The tracker and checker align phonemes only;
 * the boundary is timing, returned as the frame where each `|` run started. No-op (same object) without one.
 */
export function splitBoundaries(evidence: PhonemeEvidence, boundary: string | undefined): { evidence: PhonemeEvidence; boundaries: number[] } {
  if (!boundary || !evidence.phonemes.some((p) => p.p === boundary)) return { evidence, boundaries: [] };
  const phonemes: DecodedPhoneme[] = [];
  const boundaries: number[] = [];
  for (const p of evidence.phonemes) (p.p === boundary ? boundaries.push(p.start) : phonemes.push(p));
  return { evidence: { ...evidence, phonemes }, boundaries };
}

export interface FrameStats {
  /** Mean per-frame entropy of the final head, nats. */
  entropy?: number;
  /** Mean and minimum `conf` probability over the 20 ms frames inside the span. */
  confMean?: number;
  confMin?: number;
  /** Mean local SNR, dB. */
  snr?: number;
}

/**
 * Multi-head rows accumulated across a session, by absolute frame. Each head is optional: rows a chunk did not carry
 * read as absent (`null`), never as zeros.
 */
export class HeadFrames {
  private inter1 = new Map<number, Float64Array>();
  private snr = new Map<number, number>();
  private conf = new Map<number, number>();
  private gem = new Map<number, number>();
  private boundary = new Map<number, number>();
  private timing = new Map<number, Float64Array>();
  private vocab = 0;
  /** Which heads the session has carried; sticky, so dropping old rows never turns a feature off. */
  private seen = { inter1: false, conf: false, snr: false, timing: false, gem: false };
  /** Latest aux (20 ms) frame + 1 seen; the right edge delayed duration checks wait on. */
  auxEnd = 0;
  end = 0;

  constructor(private readonly boundaryId?: number) {}

  get hasInter1() {
    return this.seen.inter1;
  }
  get hasConf() {
    return this.seen.conf;
  }
  get hasSnr() {
    return this.seen.snr;
  }
  get hasTiming() {
    return this.seen.timing;
  }
  get hasAny() {
    return Object.values(this.seen).some(Boolean);
  }

  append(h: MultiHeadPosteriors) {
    if (this.vocab && h.vocab !== this.vocab) throw new EvidenceError(`Head vocab changed from ${this.vocab} to ${h.vocab} within a session`);
    this.vocab = h.vocab;
    const V = h.vocab;
    if (h.inter1?.length) this.seen.inter1 = true;
    if (h.snr?.length) this.seen.snr = true;
    if (h.aux?.conf?.length) this.seen.conf = true;
    if (h.aux?.timing?.length) this.seen.timing = true;
    if (h.aux?.gem?.length) this.seen.gem = true;
    if (h.inter1 && h.inter1.length !== h.nFrames * V) throw new EvidenceError(`inter1 holds ${h.inter1.length} values, expected nFrames x vocab = ${h.nFrames * V}`);
    for (let t = 0; t < h.nFrames; t++) {
      const f = h.startFrame + t;
      if (h.inter1) {
        const row = new Float64Array(V);
        for (let i = 0; i < V; i++) row[i] = h.inter1[t * V + i];
        this.inter1.set(f, this.boundaryId === undefined ? row : mergeBoundaryIntoBlank(row, this.boundaryId));
      }
      if (h.snr && t < h.snr.length) this.snr.set(f, h.snr[t]);
    }
    this.end = Math.max(this.end, h.startFrame + h.nFrames);
    const a = h.aux;
    if (!a) return;
    for (let t = 0; t < a.nFrames; t++) {
      const f = a.startFrame + t;
      if (a.conf && t < a.conf.length) this.conf.set(f, a.conf[t]);
      if (a.gem && t < a.gem.length) this.gem.set(f, a.gem[t]);
      if (a.boundary && t < a.boundary.length) this.boundary.set(f, a.boundary[t]);
      if (a.timing && a.timing.length >= (t + 1) * V) {
        const row = new Float64Array(V);
        for (let i = 0; i < V; i++) row[i] = a.timing[t * V + i];
        this.timing.set(f, row);
      }
    }
    this.auxEnd = Math.max(this.auxEnd, a.startFrame + a.nFrames);
  }

  /** Forget 40 ms rows before `frame` (and their 20 ms rows). */
  dropBefore(frame: number) {
    for (const m of [this.inter1, this.snr]) for (const f of m.keys()) if (f < frame) m.delete(f);
    for (const m of [this.conf, this.gem, this.boundary, this.timing]) for (const f of m.keys()) if (f < 2 * frame) m.delete(f);
  }

  /** Early-layer row with `|` merged into blank; null when absent. */
  inter1Row(frame: number): Float64Array | null {
    return this.inter1.get(frame) ?? null;
  }

  /** CTC NLL on the early-layer head over `[from, to)`; null when any row is missing. */
  inter1Nll(labels: ArrayLike<number>, from: number, to: number): number | null {
    for (let f = from; f < to; f++) if (!this.inter1.has(f)) return null;
    return ctcNll((f) => this.inter1.get(f)!, labels, from, to);
  }

  timingRow(auxFrame: number): Float64Array | null {
    return this.timing.get(auxFrame) ?? null;
  }
  gemAt(auxFrame: number): number | null {
    return this.gem.get(auxFrame) ?? null;
  }
  /** P(word boundary / unit onset) at a 20 ms frame. */
  boundaryAt(auxFrame: number): number | null {
    return this.boundary.get(auxFrame) ?? null;
  }

  /** `conf` and SNR over the 40 ms frames `[from, to)`; fields stay undefined where the head is absent. */
  stats(from: number, to: number): FrameStats {
    const out: FrameStats = {};
    let n = 0, sum = 0, min = Infinity;
    for (let f = 2 * from; f < 2 * to; f++) {
      const c = this.conf.get(f);
      if (c === undefined) continue;
      n++;
      sum += c;
      min = Math.min(min, c);
    }
    if (n) {
      out.confMean = sum / n;
      out.confMin = min;
    }
    let m = 0, s = 0;
    for (let f = from; f < to; f++) {
      const v = this.snr.get(f);
      if (v === undefined) continue;
      m++;
      s += v;
    }
    if (m) out.snr = s / m;
    return out;
  }
}

type AuxKey = "timing" | "gem" | "boundary" | "conf" | "tafkheem" | "ghunna" | "qalqalah";
const AUX_WIDTH: Record<AuxKey, "vocab" | 1 | 3> = { timing: "vocab", gem: 1, boundary: 1, conf: 1, tafkheem: 3, ghunna: 3, qalqalah: 3 };

/**
 * Contiguous multi-head rows, appended per frame and cut into chunks of whole 40 ms frames (with their two 20 ms
 * frames each). The listener builds its chunks with it, and rechunking (the session's evidence grid) keeps the heads
 * aligned with `posteriors`.
 */
export class HeadsBuffer {
  startFrame = -1;
  vocab = 0;
  private inter1: number[] | null = null;
  private snr: number[] | null = null;
  private aux: Partial<Record<AuxKey, number[]>> = {};
  private frames = 0;

  get length() {
    return this.frames;
  }

  add(h: MultiHeadPosteriors) {
    if (this.startFrame < 0) this.startFrame = h.startFrame;
    this.vocab = h.vocab;
    if (h.inter1) (this.inter1 ??= []).push(...Array.from(h.inter1));
    if (h.snr) (this.snr ??= []).push(...Array.from(h.snr));
    if (h.aux) for (const k of Object.keys(AUX_WIDTH) as AuxKey[]) {
      const v = h.aux[k];
      if (v) (this.aux[k] ??= []).push(...Array.from(v));
    }
    this.frames += h.nFrames;
  }

  /** The first `n` 40 ms frames (fewer if not held), removed from the buffer; null when nothing is held. */
  take(n: number): MultiHeadPosteriors | null {
    if (this.startFrame < 0 || !this.frames) return null;
    n = Math.max(0, Math.min(n, this.frames));
    const V = this.vocab;
    const out: MultiHeadPosteriors = { startFrame: this.startFrame, nFrames: n, vocab: V };
    if (this.inter1) out.inter1 = this.inter1.splice(0, n * V);
    if (this.snr) out.snr = this.snr.splice(0, n);
    const keys = (Object.keys(this.aux) as AuxKey[]).filter((k) => this.aux[k]);
    if (keys.length) {
      out.aux = { startFrame: 2 * this.startFrame, nFrames: 2 * n };
      for (const k of keys) {
        const w = AUX_WIDTH[k] === "vocab" ? V : (AUX_WIDTH[k] as number);
        const rows = this.aux[k]!.splice(0, 2 * n * w);
        out.aux[k] = rows;
        out.aux.nFrames = Math.min(out.aux.nFrames, rows.length / w);
      }
    }
    this.startFrame += n;
    this.frames -= n;
    return out;
  }
}
