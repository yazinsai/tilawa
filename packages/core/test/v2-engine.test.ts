import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Hypotheses, boundaryWindows, createChecker, createTracker, legalForms, legalReadings, loadReferenceIndex } from "../src/index.js";
import type { CheckerEvent, CheckerOptions, PhonemeEvidence, PhraseAsset, PositionEvent, ReferenceAsset, ReferenceAssetV3, ReferenceIndex, TrackerOptions, WordRef } from "../src/index.js";
import { syntheticFixture, withPosteriors } from "../src/fixtures/index.js";
import type { Edit, Fixture } from "../src/fixtures/index.js";

const i2 = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v2.json", import.meta.url), "utf8")) as ReferenceAsset);
const i3 = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3);
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const idxOf = (index: ReferenceIndex, r: WordRef) => index.words.findIndex((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word);
const find = (index: ReferenceIndex, r: WordRef) => index.words[idxOf(index, r)];
const text = (index: ReferenceIndex, r: WordRef) => index.phonemes.slice(find(index, r).start, find(index, r).end);
const lastWord = (index: ReferenceIndex, s: number, a: number) => w(s, a, Math.max(...index.words.filter((x) => x.surah === s && x.ayah === a).map((x) => x.word)));
const replace = (index: ReferenceIndex, from: WordRef, word: WordRef, by: string): Edit[] => {
  const at = find(index, word).start - find(index, from).start;
  return [{ kind: "del", at, count: text(index, word).length }, { kind: "ins", at, text: by }];
};
/** `|` before every word after the first, as a Tilawa-v2 listener decodes it. */
const boundaries = (index: ReferenceIndex, from: WordRef, to: WordRef): Edit[] => {
  const base = find(index, from).start, end = find(index, to).end;
  return index.words.filter((x) => x.start > base && x.start < end).map((x) => ({ kind: "ins" as const, at: x.start - base, text: "|" }));
};
/** A fixture's chunks with top-k posteriors; `rows` may rewrite the whole session's posteriors first. */
const withRows = (index: ReferenceIndex, f: Fixture, rows?: (e: PhonemeEvidence) => PhonemeEvidence): PhonemeEvidence[] => {
  const all = f.evidence.flatMap((x) => x.phonemes);
  const whole = (rows ?? ((e) => withPosteriors(index, e)))({ ...f.evidence[0], phonemes: all });
  const { k, ids, probs, startFrame, nFrames } = whole.posteriors!;
  let a = startFrame;
  return f.evidence.map((x, i) => {
    const b = i + 1 < f.evidence.length ? f.evidence[i + 1].phonemes[0].start : startFrame + nFrames;
    const e = { ...x, posteriors: { k, startFrame: a, nFrames: b - a, ids: Array.from(ids).slice((a - startFrame) * k, (b - startFrame) * k), probs: Array.from(probs).slice((a - startFrame) * k, (b - startFrame) * k) } };
    a = b;
    return e;
  });
};
const run = (index: ReferenceIndex, evidence: PhonemeEvidence[], o: CheckerOptions = {}, t: TrackerOptions = {}, withhold = false) => {
  const tracker = createTracker(index, t);
  const checker = createChecker(index, o);
  const events: CheckerEvent[] = [];
  const positions: PositionEvent[] = [];
  const take = (x: ReturnType<typeof tracker.push>) => (positions.push(...x.filter((e): e is PositionEvent => e.type === "position")), x);
  for (const e of evidence) {
    const x = take(tracker.push(e));
    events.push(...checker.push(e, withhold ? [] : x));
  }
  events.push(...checker.end(withhold ? [] : take(tracker.end())));
  return { events, positions };
};
const summary = (events: CheckerEvent[]) => events.map((e) => `${e.state} ${e.errorClass} ${e.location.surah}:${e.location.ayah}:${e.location.word}${e.occurrence ? `#${e.occurrence}` : ""}`);
const confirmed = (events: CheckerEvent[]) => summary(events.filter((e) => e.state === "confirmed"));

describe("legal readings and boundary windows", () => {
  it("lists each word's connected, pausal, wasl and isolated forms on ref-v3, only its own on ref-v2", () => {
    const a = idxOf(i3, w(1, 1, 4));
    expect(legalForms(i3, a)).toEqual(["رaحIم", "رaحIمi", "ءaرaحIم"]);
    expect(legalForms(i2, idxOf(i2, w(1, 1, 4)))).toEqual([text(i2, w(1, 1, 4))]);
  });

  it("varies flanks one at a time and the two ends together, canonical first, capped", () => {
    const ws = [idxOf(i3, w(1, 1, 4)), idxOf(i3, w(1, 2, 1))];
    const r = legalReadings(i3, ws, new Set(ws));
    expect(r[0]).toBe("رaحIمءaلحaمدu");
    expect(r).toContain("رaحIمiءaلحaمدu"); // wasl into 1:2
    expect(r).toContain("رaحIمءaلحaمد"); // stop on 1:2:1
    expect(r).toContain("ءaرaحIمءaلحaمد"); // both ends
    expect(legalReadings(i3, ws, new Set(ws), 2)).toHaveLength(2);
    expect(legalReadings(i3, ws, new Set())).toEqual(["رaحIمءaلحaمدu"]);
  });

  it("snaps window edges to heard `|` boundaries within reach, inside the posterior range", () => {
    expect(boundaryWindows(10, 30, [], 3, 3, 0, 100)).toEqual([[10, 30]]);
    expect(boundaryWindows(10, 30, [8, 32], 3, 3, 0, 100)).toEqual([[10, 30], [8, 32]]);
    expect(boundaryWindows(10, 30, [12, 29], 3, 3, 0, 100)).toEqual([[10, 30], [12, 29]]);
    expect(boundaryWindows(10, 30, [8, 29], 3, 3, 0, 100)).toEqual([[10, 30], [8, 29], [10, 29]]);
    expect(boundaryWindows(10, 30, [8, 29], 3, 2, 0, 100)).toHaveLength(2);
    expect(boundaryWindows(10, 30, [2, 40], 3, 3, 0, 100)).toEqual([[10, 30]]);
    expect(boundaryWindows(10, 30, [8, 32], 3, 3, 9, 100)).toEqual([[10, 30]]);
  });
});

describe("ref-v3 sessions with `|` word boundaries", () => {
  const from = w(2, 255, 1), to = w(2, 256, 10);
  const session = (edits: Edit[], f = from, t = to) => withRows(i3, syntheticFixture(i3, { id: "v3", from: f, to: t, edits: [...boundaries(i3, f, t), ...edits], chunkSize: 8 }));

  it("lock and stay silent on clean recitation", () => {
    const { events, positions } = run(i3, session([]));
    expect(events).toEqual([]);
    expect(positions.some((p) => p.state === "locked")).toBe(true);
  });

  it.each(["", "basmala"])("skips an atomic isti'adha with optional %s before locking", (opening) => {
    const phrases: PhraseAsset = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8"));
    const istiadha = "ءaعUذu|بiلAهi|مiنa|شaيطAنi|رaجIم";
    const basmala = opening ? [1, 2, 3, 4].map(word => text(i3, w(1, 1, word))).join("|") + "|" : "";
    const quran = [1, 2, 3, 4].map(word => text(i3, w(94, 1, word))).join("|") + "|" +
      [1, 2, 3].map(word => text(i3, w(94, 2, word))).join("|");
    const evidence = [...(istiadha + "|" + basmala + quran)].map((p, i) => ({
      inventory: i3.inventoryId, frameMs: 40, phonemes: [{ p, start: 3 * i, end: 3 * i, conf: 0.98 }], decodedTo: 3 * i + 1,
    }));
    const { positions } = run(i3, evidence, { phrases }, { phrases, acquireMs: 1000 });
    const locks = positions.filter(p => p.state === "locked");
    expect(locks[0]?.expected?.surah).toBe(94);
    expect(locks.every(p => p.expected?.surah === 94)).toBe(true);
    expect(locks[0]?.timeMs).toBeGreaterThan((istiadha.length + basmala.length) * 120);
  });

  it("retains a short opening through a wrong word and locks on the matching continuation", () => {
    const speech = "فaءaمA|ءaدرAكa|فaقuلaت|مaوAزIن";
    const evidence = [...speech].map((p, i) => ({
      inventory: i3.inventoryId, frameMs: 40, phonemes: [{ p, start: 24 + 4 * i, end: 24 + 4 * i, conf: 0.98 }],
      decodedTo: 25 + 4 * i,
    }));
    const { positions } = run(i3, evidence, {}, { acquireMs: 1000 });
    expect(positions.find(p => p.state === "locked")?.observed[0].span).toEqual({
      start: w(101, 6, 1), end: w(101, 6, 4),
    });
  });

  it("still confirm a real wrong word, once, on its first occurrence", () => {
    const { events } = run(i3, session(replace(i3, from, w(2, 255, 23), text(i3, w(108, 1, 3)))));
    expect(confirmed(events)).toEqual(["confirmed wrong_word 2:255:23#1"]);
  });

  it("never confirm a legal stop: a pausal form mid-ayah, then a breath", () => {
    for (const [s, a, k] of [[2, 45, 5], [2, 65, 11], [2, 140, 22], [2, 196, 31]]) {
      const t = w(s, a, k), f = w(s, a - 1, 1), end = w(s, a + 1, 4);
      const waqf = i3.waqfForms![idxOf(i3, t)][0];
      const at = find(i3, t).end - find(i3, f).start;
      const stop = [...replace(i3, f, t, waqf), { kind: "gap" as const, at, frames: 12 }];
      expect(confirmed(run(i3, session(stop, f, end)).events), `${s}:${a}:${k}`).toEqual([]);
    }
  });

  it("never confirm an ayah joined to the next (wasl), on any seam of al-Fatiha", () => {
    const f = w(1, 1, 1), t = w(1, 7, 9);
    const edits: Edit[] = [];
    for (let a = 1; a < 7; a++) {
      const last = idxOf(i3, lastWord(i3, 1, a));
      const wasl = i3.waslForms![last];
      if (wasl) edits.push(...replace(i3, f, i3.words[last], wasl));
    }
    expect(edits.length).toBeGreaterThan(4);
    expect(confirmed(run(i3, session(edits, f, t)).events)).toEqual([]);
  });
});

describe("an ayah-final ة with tanween read on into the next ayah", () => {
  const session = (edits: Edit[], f: WordRef, t: WordRef) => withRows(i3, syntheticFixture(i3, { id: "joined", from: f, to: t, edits: [...boundaries(i3, f, t), ...edits], chunkSize: 8 }));
  /** Every event, from the start of the ayah before to the end of the ayah after, with the last word of `s`:`a` said as `said`. */
  const read = (s: number, a: number, said: string, stop = false) => {
    const f = w(s, a - 1, 1), last = lastWord(i3, s, a), at = find(i3, last).end - find(i3, f).start;
    const edits: Edit[] = [...replace(i3, f, last, said), ...(stop ? [{ kind: "gap" as const, at, frames: 12 }] : [])];
    return summary(run(i3, session(edits, f, lastWord(i3, s, a + 1))).events);
  };

  it("is not suspected when the tanween is read م before a ب (iqlab)", () => {
    for (const [s, a, said] of [[80, 14, "مuطaهaرaتiم"], [74, 51, "قaسوaرaتiم"]] as const) {
      expect(i3.waslForms![idxOf(i3, lastWord(i3, s, a))]).toBe(`${said.slice(0, -1)}ن`);
      expect(read(s, a, said), `${s}:${a}`).toEqual([]);
    }
  });

  it("is not suspected when the tanween stays ن (izhar)", () => {
    for (const [s, a] of [[56, 2], [75, 22], [79, 8], [80, 41], [88, 2]]) {
      expect(read(s, a, i3.waslForms![idxOf(i3, lastWord(i3, s, a))]!), `${s}:${a}`).toEqual([]);
    }
  });

  it("is still a mistake when another word, vowel or letter is read, and still right at a stop", () => {
    const wrong = ["suspected wrong_word 80:14:2", "confirmed wrong_word 80:14:2"].map((e) => `${e}#1`);
    for (const said of [text(i3, w(108, 1, 3)), "مuطaهaرaتuم", "مuطaهaكaتiم"]) expect(read(80, 14, said), said).toEqual(wrong);
    expect(read(80, 14, "مuطaهaرaه", true)).toEqual([]);
    // م only where a ب follows: 80:41 is read on into أُو۟لَـٰٓئِكَ.
    expect(read(80, 41, "قaتaرaتuم").length).toBeGreaterThan(0);
  });

  it("is left alone before a hamzat al-wasl, where the tanween takes a kasra (104:1-2)", () => {
    const f = w(104, 1, 1), last = w(104, 1, 4);
    const { events } = run(i3, session(replace(i3, f, last, "لuمaزaتiنi"), f, w(104, 2, 4)));
    // تiنi is also a word of the Quran: with the ة accepted, the mistake would end as a word added to 104:2.
    expect(summary(events).at(-1)).toMatch(/ wrong_word 104:1:4#1$/);
  });

  it("is not sent to the word verifier, which would read it against its form at a stop", () => {
    const queued = (said: string, stop = false) => {
      const f = w(80, 13, 1), t = w(80, 15, 2), last = w(80, 14, 2), at = find(i3, last).end - find(i3, f).start;
      const evidence = session([...replace(i3, f, last, said), ...(stop ? [{ kind: "gap" as const, at, frames: 12 }] : [])], f, t);
      const tracker = createTracker(i3), checker = createChecker(i3, { mode: "pronunciation", externalPronunciationVerifier: true });
      for (const e of evidence) checker.push(e, tracker.push(e));
      checker.end(tracker.end());
      return checker.drainPronunciationWords().map((x) => i3.words[x.wi]).map((x) => `${x.ayah}:${x.word}`);
    };
    expect(queued("مuطaهaرaه", true)).toEqual(["13:1", "13:2", "13:3", "14:1", "14:2", "15:1", "15:2"]);
    expect(queued("مuطaهaرaتiم")).toEqual(["13:1", "13:2", "13:3", "14:1", "15:1", "15:2"]);
  });
});

describe("skipped_passage posterior verification", () => {
  const from = w(2, 255, 1);
  const at = (r: WordRef) => find(i2, r).start - find(i2, from).start;
  const n = at(w(2, 255, 40)) - at(w(2, 255, 30));
  const f = syntheticFixture(i2, { id: "s", from, to: w(2, 257, 5), chunkSize: 8, edits: [{ kind: "del", at: at(w(2, 255, 30)), count: n }, { kind: "gap", at: at(w(2, 255, 40)), frames: 3 * n }] });
  const skipped = i2.phonemes.slice(find(i2, w(2, 255, 30)).start, find(i2, w(2, 255, 40)).start);
  /** The decoder dropped 2:255:30–39, but the gap's posteriors carry those phonemes at 0.6, blank at 0.35. */
  const heardInGap = (e: PhonemeEvidence): PhonemeEvidence => {
    const base = withPosteriors(i2, e);
    const p = base.posteriors!;
    const j = e.phonemes.findIndex((_, i) => i > 0 && e.phonemes[i].start - e.phonemes[i - 1].start > 6);
    const g0 = e.phonemes[j - 1].end + 1, g1 = e.phonemes[j].start;
    const ids = Array.from(p.ids), probs = Array.from(p.probs), tok = [...i2.tokens];
    for (let fr = g0; fr < g1; fr++) {
      const row: [number, number][] = [[tok.indexOf(skipped[Math.floor(((fr - g0) / (g1 - g0)) * skipped.length)]) + 1, 0.6], [0, 0.35]];
      for (let t = 1; row.length < p.k; t++) if (!row.some(([x]) => x === t)) row.push([t, 0]);
      row.forEach(([a, b], c) => ((ids[(fr - p.startFrame) * p.k + c] = a), (probs[(fr - p.startFrame) * p.k + c] = b)));
    }
    return { ...base, posteriors: { ...p, ids, probs } };
  };

  it("confirms a real skip with or without verification", () => {
    for (const verifySkips of [false, true]) expect(confirmed(run(i2, withRows(i2, f), { v2: { verifySkips } }).events)).toEqual(["confirmed skipped_passage 2:255:30"]);
  });

  it("downgrades a skip whose words the posteriors heard between the flanks", () => {
    expect(confirmed(run(i2, withRows(i2, f, heardInGap), { v2: { verifySkips: false } }).events)).toEqual(["confirmed skipped_passage 2:255:30"]);
    expect(summary(run(i2, withRows(i2, f, heardInGap), { v2: { verifySkips: true } }).events)).toEqual(["suspected skipped_passage 2:255:30", "uncertain skipped_passage 2:255:30"]);
  });
});

describe("declared-mode flank anchoring", () => {
  const from = w(2, 255, 1);
  const passage = { from, to: w(2, 255, 50) };

  it("keeps confirming a wrong word between heard flanks", () => {
    const f = syntheticFixture(i2, { id: "d", from, to: w(2, 255, 50), chunkSize: 8, edits: replace(i2, from, w(2, 255, 23), text(i2, w(108, 1, 3))) });
    expect(confirmed(run(i2, withRows(i2, f), { passage, v2: { declaredFlankAnchor: true } }, {}, true).events)).toEqual(["confirmed wrong_word 2:255:23"]);
  });

  it("does not fire red warnings across audio that is another passage entirely", () => {
    const other = withRows(i2, syntheticFixture(i2, { id: "o", from: w(3, 1, 1), to: w(3, 9, 5), chunkSize: 8 }));
    const off = confirmed(run(i2, other, { passage, v2: { declaredFlankAnchor: false } }, {}, true).events).length;
    const on = confirmed(run(i2, other, { passage, v2: { declaredFlankAnchor: true } }, {}, true).events).length;
    expect(off).toBeGreaterThan(40);
    expect(on).toBeLessThan(off / 10);
  }, 120_000);
});

describe("occurrence-aware checker", () => {
  const from = w(2, 255, 1), to = w(2, 255, 40);
  const pass = () => syntheticFixture(i2, { id: "p", from, to, chunkSize: 8, edits: replace(i2, from, w(2, 255, 23), text(i2, w(108, 1, 3))) });
  const other = () => syntheticFixture(i2, { id: "o", from: w(36, 1, 1), to: lastWord(i2, 36, 12), chunkSize: 8 });
  /** Fixtures back to back, frames shifted so they form one session. */
  const concat = (fs: Fixture[]): PhonemeEvidence[] => {
    let shift = 0;
    const out: PhonemeEvidence[] = [];
    for (const f of fs) {
      let end = 0;
      for (const e of f.evidence) {
        out.push({ ...e, phonemes: e.phonemes.map((p) => ({ ...p, start: p.start + shift, end: p.end + shift })) });
        end = Math.max(end, e.phonemes.at(-1)!.end + shift);
      }
      shift = end + 25;
    }
    return out;
  };
  const ofTarget = (events: CheckerEvent[]) => confirmed(events).filter((s) => s.includes("2:255:23"));

  it("judges a later pass over the same words afresh, tagged with its occurrence", () => {
    const session = concat([pass(), other(), pass()]);
    expect(ofTarget(run(i2, session, { v2: { occurrences: false } }).events)).toEqual(["confirmed wrong_word 2:255:23"]);
    expect(ofTarget(run(i2, session, { v2: { occurrences: true } }).events)).toEqual(["confirmed wrong_word 2:255:23#1", "confirmed wrong_word 2:255:23#2"]);
  }, 120_000);

  it("does not leak the first pass's mistake into a clean second pass", () => {
    const clean = () => syntheticFixture(i2, { id: "c", from, to, chunkSize: 8 });
    const events = run(i2, concat([pass(), other(), clean()]), { v2: { occurrences: true } }).events;
    expect(ofTarget(events)).toEqual(["confirmed wrong_word 2:255:23#1"]);
    expect(events.filter((e) => e.location.ayah === 255 && e.occurrence === 2 && e.state === "confirmed")).toEqual([]);
  }, 120_000);
});

describe("multi-hypothesis tracker", () => {
  it("retains top-K hypotheses and resolves the one the continuation extends", () => {
    const h = new Hypotheses({ k: 3, resolveAfter: 2 });
    // Two copies of a refrain tie; then the heard continuation extends copy A only.
    expect(h.update([{ firstWord: 10, lastWord: 12, score: 0 }, { firstWord: 50, lastWord: 52, score: 0 }, { firstWord: 90, lastWord: 92, score: 1 }], 10).resolved).toBe(false);
    expect(h.retained).toHaveLength(3);
    expect(h.update([{ firstWord: 10, lastWord: 13, score: 1 }, { firstWord: 50, lastWord: 52, score: 5 }], 10).resolved).toBe(false);
    expect(h.update([{ firstWord: 10, lastWord: 14, score: 1 }, { firstWord: 50, lastWord: 52, score: 8 }], 10).resolved).toBe(true);
    expect(h.retained.map((x) => x.firstWord)).toEqual([10, 50]);
  });

  it("does not resolve while the runner-up keeps extending too, or the lead shrinks", () => {
    const h = new Hypotheses();
    h.update([{ firstWord: 10, lastWord: 12, score: 0 }, { firstWord: 50, lastWord: 52, score: 0 }], 10);
    h.update([{ firstWord: 10, lastWord: 13, score: 0 }, { firstWord: 50, lastWord: 53, score: 6 }], 10);
    expect(h.update([{ firstWord: 10, lastWord: 14, score: 0 }, { firstWord: 50, lastWord: 54, score: 7 }], 10).resolved).toBe(false);
    const g = new Hypotheses();
    g.update([{ firstWord: 10, lastWord: 12, score: 0 }, { firstWord: 50, lastWord: 52, score: 0 }], 10);
    g.update([{ firstWord: 10, lastWord: 13, score: 0 }, { firstWord: 50, lastWord: 52, score: 9 }], 10);
    expect(g.update([{ firstWord: 10, lastWord: 14, score: 0 }, { firstWord: 50, lastWord: 52, score: 6 }], 10).resolved).toBe(false);
  });

  it("drops a hypothesis no longer listed", () => {
    const h = new Hypotheses({ dropAfter: 2 });
    h.update([{ firstWord: 1, lastWord: 2, score: 0 }, { firstWord: 7, lastWord: 8, score: 1 }], 10);
    h.update([{ firstWord: 1, lastWord: 3, score: 0 }], 10);
    expect(h.retained).toHaveLength(2);
    h.update([{ firstWord: 1, lastWord: 4, score: 0 }], 10);
    expect(h.retained.map((x) => x.firstWord)).toEqual([1]);
  });

  it("lists the competing copies of a mutashabih refrain while ambiguous, and locks where the continuation goes", () => {
    for (const [s, a] of [[55, 13], [55, 40], [77, 15]] as const) {
      const f = syntheticFixture(i2, { id: "m", from: w(s, a, 1), to: lastWord(i2, s, a + 2), chunkSize: 4 });
      const withH = run(i2, f.evidence, {}, { hypotheses: true }).positions;
      const without = run(i2, f.evidence, {}, { hypotheses: false }).positions;
      const ambiguous = withH.filter((p) => p.state === "ambiguous");
      expect(ambiguous.length).toBeGreaterThan(0);
      expect(ambiguous.at(-1)!.hypotheses!.length).toBeGreaterThan(1);
      expect(without.some((p) => p.hypotheses)).toBe(false);
      const lock = (ps: PositionEvent[]) => ps.find((p) => p.state === "locked")!;
      expect(lock(withH).expected!.ayah).toBeGreaterThan(a);
      expect(lock(withH).timeMs).toBeLessThanOrEqual(lock(without).timeMs);
      // No false jump: every lock stays inside the recited ayahs.
      for (const p of withH.filter((x) => x.state === "locked")) expect(p.expected!.surah === s && p.expected!.ayah >= a && p.expected!.ayah <= a + 2).toBe(true);
    }
  }, 120_000);

  it("is on by default with ref-v3 and off with ref-v2", () => {
    const f = syntheticFixture(i3, { id: "m", from: w(55, 13, 1), to: lastWord(i3, 55, 14), chunkSize: 4 });
    expect(run(i3, f.evidence).positions.some((p) => p.hypotheses)).toBe(true);
    const g = syntheticFixture(i2, { id: "m", from: w(55, 13, 1), to: lastWord(i2, 55, 14), chunkSize: 4 });
    expect(run(i2, g.evidence).positions.some((p) => p.hypotheses)).toBe(false);
  }, 120_000);
});
