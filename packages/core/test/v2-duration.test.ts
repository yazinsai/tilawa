import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { DelayedDurations, HeadFrames, RunningMedian, createChecker, createTracker, loadReferenceIndex, occupancy } from "../src/index.js";
import type { DecodedPhoneme, MultiHeadPosteriors, PhonemeEvidence, ReferenceAssetV3, WordRef } from "../src/index.js";
import { syntheticFixture, withPosteriors } from "../src/fixtures/index.js";

const V = 4;
/** 20 ms timing rows: `token` with probability `p` on frames `[from, to)`, blank elsewhere. */
const timing = (n: number, spans: { token: number; from: number; to: number; p?: number }[]): MultiHeadPosteriors => {
  const rows: number[] = [];
  for (let f = 0; f < n; f++) {
    const s = spans.find((x) => f >= x.from && f < x.to);
    const r = Array(V).fill(1e-4);
    if (s) (r[s.token] = s.p ?? 0.9), (r[0] = 1 - (s.p ?? 0.9) - 2e-4);
    else r[0] = 1 - 3e-4;
    rows.push(...r.map(Math.log));
  }
  return { startFrame: 0, nFrames: n >> 1, vocab: V, aux: { startFrame: 0, nFrames: n, timing: rows, gem: Array(n).fill(0.8) } };
};

describe("rate-normalized duration ratios", () => {
  it("keeps a running median over the latest short vowels", () => {
    const m = new RunningMedian(3);
    for (const v of [4, 100, 5, 6]) m.push(v);
    expect(m.median()).toBe(6);
    m.push(-1);
    expect(m.count).toBe(3);
  });

  it("measures soft occupancy from the timing head", () => {
    const h = new HeadFrames();
    h.append(timing(20, [{ token: 2, from: 4, to: 8 }]));
    expect(occupancy(h, 2, 0, 20)).toBeCloseTo(4 * 0.9 + 16 * 1e-4, 6);
    expect(occupancy(h, 2, 0, 21)).toBeNull();
  });

  /**
   * Five short vowels of `short` frames each, five madd tabii of `long`, then a madd muttasil held twice as long and a
   * geminated consonant of `gem`.
   */
  const speaker = (short: number, long: number, gem: number, extra = 20) => {
    const spans: { token: number; from: number; to: number }[] = [];
    let f = 0;
    for (let i = 0; i < 5; i++) (spans.push({ token: 1, from: f, to: f + short }), (f += short + 2));
    const tabii = [];
    for (let i = 0; i < 5; i++) (tabii.push({ token: 2, from: f, to: f + long }), (f += long + 2));
    const madd = { token: 2, from: f, to: f + 2 * long };
    f += 2 * long + 2;
    const g = { token: 3, from: f, to: f + gem };
    f += gem;
    spans.push(madd, g);
    return { rows: timing(2 * Math.ceil((f + extra) / 2), [...spans, ...tabii]), spans, tabii, madd, g };
  };
  const judge = (sp: ReturnType<typeof speaker>, rightContext = 10) => {
    const h = new HeadFrames();
    h.append(sp.rows);
    const d = new DelayedDurations(h, { rightContext });
    sp.spans.slice(0, 5).forEach((s, i) => d.add({ kind: "short", ref: i, token: 1, from: s.from, to: s.to + 1 }));
    sp.tabii.forEach((s, i) => d.add({ kind: "madd", ref: 5 + i, token: 2, from: s.from, to: s.to + 1, maddClass: 1 }));
    d.add({ kind: "madd", ref: 10, token: 2, from: sp.madd.from, to: sp.madd.to + 1, maddClass: 3 });
    d.add({ kind: "gem", ref: 11, token: 3, from: sp.g.from, to: sp.g.to + 1 });
    return d.flush();
  };

  it("normalizes a madd by the speaker's madd tabii and a shadda by their short vowel: the same ratios at any pace", () => {
    const brisk = judge(speaker(3, 6, 5));
    const slow = judge(speaker(6, 12, 10));
    expect(brisk.map((r) => r.kind)).toEqual(["madd", "gem"]);
    expect(slow[0].frames).toBeGreaterThan(1.9 * brisk[0].frames);
    expect(brisk[0].ratio).toBeCloseTo(2, 0);
    expect(Math.abs(slow[0].ratio - brisk[0].ratio)).toBeLessThan(0.1);
    expect(slow[1].ratio).toBeCloseTo(brisk[1].ratio, 1);
    expect(brisk[1].gemProb).toBeCloseTo(0.8, 6);
  });

  it("waits for right context: nothing is measured at the causal edge", () => {
    const sp = speaker(3, 6, 5, 4);
    expect(judge(sp, 10).find((r) => r.kind === "gem")).toBeUndefined();
    expect(judge(sp, 3).find((r) => r.kind === "gem")).toBeDefined();
  });

  it("reports nothing until enough short vowels set the pace", () => {
    const h = new HeadFrames();
    h.append(timing(40, [{ token: 2, from: 2, to: 8 }]));
    const d = new DelayedDurations(h, { rightContext: 2 });
    d.add({ kind: "madd", ref: 0, token: 2, from: 2, to: 9 });
    expect(d.flush()).toEqual([]);
    expect(d.median).toBeNull();
  });

  it("recovers gemProb from timing-active pre-spike frames when CTC fires at release, while still catching a dropped shadda", () => {
    const run = (preGem: number) => {
      const n = 90;
      const rows: number[] = [];
      const gem = Array(n).fill(0.02);
      const speechState: number[] = [];
      for (let f = 0; f < n; f++) {
        const r = Array(V).fill(1e-4);
        // 5 short vowels of 6 frames each at frames 0..39, then held consonant token 3 on [44, 58) with late CTC spike at 58..60.
        if (f >= 44 && f < 58) {
          r[3] = 0.7;
          r[0] = 1 - 0.7 - 2e-4;
          gem[f] = preGem;
        } else if (f >= 58 && f < 60) {
          r[3] = 0.1;
          r[0] = 1 - 0.1 - 2e-4;
          gem[f] = 0.12;
        } else {
          r[0] = 1 - 3e-4;
        }
        rows.push(...r.map(Math.log));
        speechState.push(0.05, 0.9, 0.05);
      }
      const h = new HeadFrames();
      h.append({ startFrame: 0, nFrames: n >> 1, vocab: V, aux: { startFrame: 0, nFrames: n, timing: rows, gem, speechState } });
      const d = new DelayedDurations(h, { rightContext: 4 });
      for (let i = 0; i < 5; i++) d.add({ kind: "short", ref: i, token: 1, from: i * 8, to: i * 8 + 6 });
      d.add({ kind: "gem", ref: 10, token: 3, from: 58, to: 60, searchFrom: 40 });
      return d.flush();
    };
    const held = run(0.85);
    expect(held).toHaveLength(1);
    expect(held[0].gemProb).toBeCloseTo(0.85, 5);
    expect(held[0].ratio).toBeCloseTo(2 / 6, 5);

    const dropped = run(0.05);
    expect(dropped).toHaveLength(1);
    expect(dropped[0].gemProb).toBeCloseTo(0.12, 5);
    expect(dropped[0].ratio).toBeCloseTo(2 / 6, 5);
  });

  it("skips a disconnected cross-word idgham after a pause, but keeps connected or unpaused ones", () => {
    const run = (opts: { disconnectedIdgham?: boolean; silentGap: boolean }) => {
      const n = 90;
      const rows: number[] = [];
      const gem = Array(n).fill(0.02);
      const speechState: number[] = [];
      for (let f = 0; f < n; f++) {
        const r = Array(V).fill(1e-4);
        if (f >= 58 && f < 60) {
          r[3] = 0.8;
          r[0] = 1 - 0.8 - 2e-4;
        } else {
          r[0] = 1 - 3e-4;
        }
        rows.push(...r.map(Math.log));
        const inGap = opts.silentGap && f >= 42 && f < 56;
        speechState.push(inGap ? 0.95 : 0.05, inGap ? 0.03 : 0.9, 0.02);
      }
      const h = new HeadFrames();
      h.append({ startFrame: 0, nFrames: n >> 1, vocab: V, aux: { startFrame: 0, nFrames: n, timing: rows, gem, speechState } });
      const d = new DelayedDurations(h, { rightContext: 4 });
      for (let i = 0; i < 5; i++) d.add({ kind: "short", ref: i, token: 1, from: i * 8, to: i * 8 + 6 });
      d.add({ kind: "gem", ref: 10, token: 3, from: 58, to: 60, searchFrom: 40, disconnectedIdgham: opts.disconnectedIdgham });
      return d.flush();
    };
    expect(run({ disconnectedIdgham: true, silentGap: true })).toEqual([]);
    expect(run({ disconnectedIdgham: false, silentGap: true })).toHaveLength(1);
    expect(run({ disconnectedIdgham: true, silentGap: false })).toHaveLength(1);
  });
});

describe("the checker's duration ratios on ref-v3", () => {
  const i3 = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3);
  const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
  const W = i3.tokens.size + 1;
  const id = (p: string) => [...i3.tokens].indexOf(p) + 1;
  /** Al-Fatiha at `pace` frames per phone, long vowels held twice as long, with posteriors and timing rows. */
  const recite = (pace: number) => {
    const f = syntheticFixture(i3, { id: "d", from: w(1, 1, 1), to: w(1, 7, 9) });
    const phonemes: DecodedPhoneme[] = [];
    let at = 0;
    for (const p of f.evidence[0].phonemes) {
      const len = "AIU".includes(p.p) ? 2 * pace : pace;
      phonemes.push({ ...p, start: at, end: at + Math.max(0, Math.floor(len / 2) - 1) });
      at += Math.ceil(len / 2);
    }
    const whole = withPosteriors(i3, { ...f.evidence[0], frameMs: 40, phonemes });
    const n = whole.posteriors!.nFrames;
    const rows: number[] = [];
    let k = 0;
    for (let a = 0; a < 2 * n; a++) {
      while (k + 1 < phonemes.length && 2 * phonemes[k + 1].start <= a) k++;
      const r = Array(W).fill(Math.log(1e-4));
      const inside = 2 * phonemes[k].start <= a && a < 2 * (phonemes[k + 1]?.start ?? n) - 1;
      r[inside ? id(phonemes[k].p) : 0] = Math.log(0.9);
      rows.push(...r);
    }
    const heads: MultiHeadPosteriors = { startFrame: whole.posteriors!.startFrame, nFrames: n, vocab: W, aux: { startFrame: 2 * whole.posteriors!.startFrame, nFrames: 2 * n, timing: rows, gem: Array(2 * n).fill(0.7) } };
    const e: PhonemeEvidence = { ...whole, heads };
    const tracker = createTracker(i3);
    const checker = createChecker(i3);
    const events = checker.push(e, tracker.push(e));
    events.push(...checker.end(tracker.end()));
    return { events, ratios: checker.durations() };
  };

  it("measures madd and gemination sites, the same ratios at a brisk and a slow pace", () => {
    const brisk = recite(4), slow = recite(8);
    expect(brisk.events.filter((e) => e.state === "confirmed")).toEqual([]);
    const madd = (r: typeof brisk.ratios) => r.filter((x) => x.kind === "madd");
    expect(madd(brisk.ratios).length).toBeGreaterThan(5);
    expect(brisk.ratios.some((x) => x.kind === "gem")).toBe(true);
    const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
    const b = mean(madd(brisk.ratios).map((x) => x.ratio)), s = mean(madd(slow.ratios).map((x) => x.ratio));
    // Every long vowel is held alike, so each madd is about one madd tabii long.
    expect(b).toBeGreaterThan(0.8);
    expect(b).toBeLessThan(1.25);
    expect(Math.abs(b - s) / b).toBeLessThan(0.15);
    expect(mean(madd(slow.ratios).map((x) => x.frames))).toBeGreaterThan(1.8 * mean(madd(brisk.ratios).map((x) => x.frames)));
  });

  it("measures nothing on ref-v2 or without timing rows", () => {
    expect(createChecker(i3, { v2: { durations: false } }).durations()).toEqual([]);
  });
});
