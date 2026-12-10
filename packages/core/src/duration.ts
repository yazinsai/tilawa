import type { HeadFrames } from "./multihead.js";

/**
 * Speaker-rate-normalized duration ratios from the 20 ms `timing_log_probs` and `gem` heads. A site is measured only
 * once `rightContext` frames past its end have landed, never at the causal edge. A shadda's duration is divided by the
 * speaker's running median short vowel; a madd's by their running median madd tabii, so a madd of ratio ~1 is held as
 * long as this reciter holds a natural madd at this pace.
 */
export interface DurationConfig {
  /** 20 ms frames of evidence past a site's end before it is measured. Default 10 (200 ms). */
  rightContext?: number;
  /** Most recent short vowels the median runs over. Default 64. */
  window?: number;
  /** Short vowels (for a shadda) or madd tabii (for a madd) measured before any ratio is reported. Default 5. */
  minVowels?: number;
}

export type DurationKind = "short" | "madd" | "gem";

export interface DurationSite {
  kind: DurationKind;
  /** Reference phoneme offset the site measures. */
  ref: number;
  /** CTC id of its token. */
  token: number;
  /** Half-open 20 ms frame range the token may occupy: from its onset to the next phone's onset. */
  from: number;
  to: number;
  /** `ref-v3` aux madd class (`aux_schema.madd`), for madd sites. */
  maddClass?: number;
}

export interface DurationRatio extends DurationSite {
  /** Measured 20 ms frames: onset to the next phone's onset for a madd; the spoken span (or the timing head's mass on the token) otherwise. */
  frames: number;
  /** `frames` over the running median at measuring time: madd tabii frames for a madd, short-vowel frames otherwise. */
  ratio: number;
  /** Mean P(geminated) over the range, for `gem` sites with the head present. */
  gemProb?: number;
}

/** Running median over the latest `window` values. */
export class RunningMedian {
  private values: number[] = [];
  constructor(private readonly window = 64) {}
  get count() {
    return this.values.length;
  }
  push(v: number) {
    if (!Number.isFinite(v) || v <= 0) return;
    this.values.push(v);
    if (this.values.length > this.window) this.values.shift();
  }
  median(): number | null {
    if (!this.values.length) return null;
    const s = [...this.values].sort((a, b) => a - b);
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }
}

/** Soft occupancy: sum over `[from, to)` of the timing head's probability of `token`; null if a row is missing. */
export function occupancy(heads: HeadFrames, token: number, from: number, to: number): number | null {
  let n = 0;
  for (let f = from; f < to; f++) {
    const row = heads.timingRow(f);
    if (!row) return null;
    n += Math.exp(row[token]);
  }
  return n;
}

/**
 * Spoken 20 ms span inside `[from, to)` using `speech_state`: counts frames from `from` until `to` or a silence run
 * of 2+ consecutive frames (`P(silence) >= 0.6`). Real CTC timing heads emit 1-2 frame spikes regardless of how long a
 * vowel is held, so measuring spoken inter-onset span gives true harakat ratios without counting trailing pauses.
 */
export function spokenSpan(heads: HeadFrames, from: number, to: number, silenceThreshold = 0.6): number | null {
  let spoken = 0;
  let silentRun = 0;
  for (let f = from; f < to; f++) {
    const ss = heads.speechStateAt(f);
    if (!ss) return null;
    if (ss[0] >= silenceThreshold) {
      silentRun++;
      if (silentRun >= 2) break;
    } else {
      if (silentRun === 1) spoken++;
      silentRun = 0;
      spoken++;
    }
  }
  return spoken;
}

export class DelayedDurations {
  private readonly pending = new Map<string, DurationSite>();
  private readonly done = new Set<string>();
  private readonly rate: RunningMedian;
  private readonly tabii: RunningMedian;
  private readonly results: DurationRatio[] = [];
  private readonly rightContext: number;
  private readonly minVowels: number;

  constructor(private readonly heads: HeadFrames, cfg: DurationConfig = {}) {
    this.rate = new RunningMedian(cfg.window ?? 64);
    this.tabii = new RunningMedian(cfg.window ?? 64);
    this.rightContext = cfg.rightContext ?? 10;
    this.minVowels = cfg.minVowels ?? 5;
  }

  /** Queue a site; the same reference phoneme at the same onset is queued once. */
  add(site: DurationSite) {
    const key = `${site.ref}@${site.from}`;
    if (this.done.has(key) || this.pending.has(key) || site.to <= site.from) return;
    this.pending.set(key, site);
  }

  /** Median short vowel, in 20 ms frames, so far. */
  get median(): number | null {
    return this.rate.count >= this.minVowels ? this.rate.median() : null;
  }

  /** Measure every site whose right context has landed, oldest first. Short vowels update the rate before later sites. */
  flush(): DurationRatio[] {
    const edge = this.heads.auxEnd - this.rightContext;
    const ready = [...this.pending.entries()].filter(([, s]) => s.to <= edge).sort((a, b) => a[1].from - b[1].from);
    const out: DurationRatio[] = [];
    for (const [key, s] of ready) {
      this.pending.delete(key);
      this.done.add(key);
      // A madd runs from its onset to the next phone's: `speech_state` reads a steadily held vowel as silence, and the
      // timing head spikes once however long the vowel is held.
      const frames = s.kind === "madd" ? s.to - s.from
        : this.heads.hasSpeechState ? spokenSpan(this.heads, s.from, s.to) : occupancy(this.heads, s.token, s.from, s.to);
      if (frames === null || frames <= 0) continue;
      if (s.kind === "short") {
        this.rate.push(frames);
        continue;
      }
      const unit = s.kind === "madd" ? this.tabii : this.rate;
      const median = unit.count >= this.minVowels ? unit.median() : null;
      if (s.kind === "madd" && s.maddClass === 1) this.tabii.push(frames);
      if (median === null) continue;
      const r: DurationRatio = { ...s, frames, ratio: frames / median };
      if (s.kind === "gem") {
        let n = 0, sum = 0, peak = 0;
        for (let f = s.from; f < s.to; f++) {
          const ss = this.heads.speechStateAt(f);
          if (ss && ss[0] >= 0.6 && n > 0) break;
          const g = this.heads.gemAt(f);
          if (g !== null) {
            n++;
            sum += g;
            if (g > peak) peak = g;
          }
        }
        if (n) r.gemProb = this.heads.hasSpeechState ? peak : sum / n;
      }
      out.push(r);
      this.results.push(r);
    }
    return out;
  }

  all(): readonly DurationRatio[] {
    return this.results;
  }
}
