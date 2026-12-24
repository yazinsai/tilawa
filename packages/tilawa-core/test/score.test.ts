import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { loadReferenceIndex, scoreRecitation } from "../src/index.js";
import type { CheckerEvent, CheckerState, EngineEvent, ErrorClass, PositionEvent, WordRef } from "../src/index.js";
import { asset, tinyTilawa } from "./helpers.js";
import { syntheticFixture } from "./fixtures/synthetic.js";
import type { Edit } from "./fixtures/synthetic.js";

const reference = loadReferenceIndex(asset("ref-v6-45.json"));
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => reference.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;
const phonemes = (from: WordRef, to = from) => reference.phonemes.slice(find(from).start, find(to).end);

const at = (start: WordRef, end: WordRef, extra: Partial<PositionEvent> = {}): EngineEvent => ({
  type: "position", v: 1, timeMs: 0, referenceVersion: "ref-v6-45", expected: null, state: "locked",
  observed: [{ word: end, span: { start, end }, confidence: 1, cost: 0, per: 0 }], ...extra,
});
const check = (errorClass: ErrorClass, state: CheckerState, location: WordRef, last = location): CheckerEvent => ({
  type: "checker", v: 1, id: `${errorClass}@${location.surah}:${location.ayah}:${location.word}`, timeMs: 0, state, errorClass, location,
  expected: phonemes(location, last), confidence: 1,
});
const results = (events: EngineEvent[], passage?: Parameters<typeof scoreRecitation>[1]["passage"]) => {
  const r = scoreRecitation(events, { reference, passage });
  return { ...r, of: (x: WordRef) => r.words.find((y) => y.surah === x.surah && y.ayah === x.ayah && y.word === x.word)?.result };
};

// Al-Ikhlas: 4 + 2 + 4 + 5 = 15 words.
const ikhlas = { surah: 112, fromAyah: 1, toAyah: 4 };
const full = at(w(112, 1, 1), w(112, 4, 5));

describe("scoreRecitation on hand-written events", () => {
  it("counts a word recited with no mistake as correct", () => {
    const r = results([full], ikhlas);
    expect(r).toMatchObject({ score: 100, coverage: 100, added: 0, counts: { correct: 15, mistake: 0, uncertain: 0, missed: 0, unreached: 0 } });
    expect(r.words).toHaveLength(15);
    expect(Object.keys(r.words[0]).sort()).toEqual(["ayah", "result", "surah", "word"]);
  });

  it("doesn't lower the score of a reader who stops early", () => {
    const r = results([at(w(112, 1, 1), w(112, 2, 2))], ikhlas);
    expect(r).toMatchObject({ score: 100, coverage: 40, counts: { correct: 6, missed: 0, unreached: 9 } });
  });

  it("never shows 100 with a confirmed mistake, however long the passage", () => {
    const r = results([at(w(2, 1, 1), w(2, 286, 1)), check("wrong_word", "confirmed", w(2, 100, 2))], { surah: 2, fromAyah: 1, toAyah: 286 });
    expect(r.counts.mistake).toBe(1);
    expect(r.counts.correct).toBeGreaterThan(5000);
    expect(r.score).toBe(99);
  });

  it("costs nothing for a resolved mistake or one still suspected", () => {
    for (const state of ["resolved", "suspected"] as const) {
      expect(results([full, check("wrong_word", "suspected", w(112, 3, 2)), check("wrong_word", state, w(112, 3, 2))], ikhlas)).toMatchObject({ score: 100, counts: { correct: 15 } });
    }
  });

  it("leaves an uncertain word out of the score", () => {
    const r = results([full, check("wrong_word", "uncertain", w(112, 3, 2)), check("wrong_word", "confirmed", w(112, 4, 1))], ikhlas);
    expect(r.of(w(112, 3, 2))).toBe("uncertain");
    expect(r.score).toBe(92); // 13 of 14
  });

  it("counts an added word without marking the word after it", () => {
    const r = results([full, check("added_word", "confirmed", w(112, 2, 1)), check("added_word", "uncertain", w(112, 3, 1))], ikhlas);
    expect(r).toMatchObject({ score: 93, added: 1, counts: { correct: 15 } }); // 15 of 16
  });

  it("marks both words when one omitted_word covers two", () => {
    const r = results([full, check("omitted_word", "confirmed", w(112, 3, 1), w(112, 3, 2))], ikhlas);
    expect(["1", "2", "3"].map((n) => r.of(w(112, 3, Number(n))))).toEqual(["missed", "missed", "correct"]);
  });

  it("marks words passed over with no event as missed, the opening included", () => {
    const r = results([at(w(112, 2, 1), w(112, 4, 5))], ikhlas);
    expect(r).toMatchObject({ score: 73, coverage: 100, counts: { correct: 11, missed: 4 } });
  });

  it("scores a passage across two surahs and ignores what is outside it", () => {
    const events = [at(w(112, 3, 1), w(113, 4, 1)), check("wrong_word", "confirmed", w(113, 1, 2)), check("wrong_word", "confirmed", w(113, 3, 1))];
    const r = results(events, { from: { surah: 112, ayah: 4 }, to: { surah: 113, ayah: 2 } });
    expect(r.words[0]).toMatchObject(w(112, 4, 1));
    expect(r.words.at(-1)).toMatchObject(w(113, 2, 4));
    expect(r).toMatchObject({ score: 92, coverage: 100, counts: { correct: 12, mistake: 1 } });
  });

  it("drops words the tracker takes back", () => {
    // Withdrawn: the take started at 112:3, not at the declared opening.
    const withdrawn = results([at(w(112, 1, 1), w(112, 1, 2)), at(w(112, 3, 1), w(112, 3, 2), { withdrawn: [w(112, 1, 1), w(112, 1, 2)] })]);
    expect(withdrawn.words.map((x) => x.ayah)).toEqual([3, 3]);
    // Relocated: 26:122 was heard at first as its copy, 26:104.
    const relocated = results([
      at(w(26, 121, 1), w(26, 121, 2)),
      at(w(26, 103, 1), w(26, 104, 2)),
      at(w(26, 122, 1), w(26, 122, 2), { relocated: { from: w(26, 104, 1), to: w(26, 122, 1) } }),
    ]);
    expect(relocated.of(w(26, 104, 1))).toBeUndefined();
    expect(relocated.of(w(26, 103, 1))).toBe("correct");
    expect(relocated.of(w(26, 122, 2))).toBe("correct");
  });

  it("counts a pronunciation mistake on its own word only", () => {
    const r = results([full, { ...check("ghunna", "confirmed", w(112, 4, 1)), expected: "x".repeat(6) }], ikhlas);
    expect(r).toMatchObject({ score: 93, counts: { mistake: 1, correct: 14 } });
  });

  it("has no score when nothing was recited", () => {
    expect(results([], ikhlas)).toMatchObject({ score: null, coverage: 0, counts: { unreached: 15 } });
    expect(results([])).toMatchObject({ score: null, coverage: null, words: [] });
  });
});

describe("scoreRecitation on the engine's events", () => {
  let t: Awaited<ReturnType<typeof tinyTilawa>>;
  beforeAll(async () => void (t = await tinyTilawa()));
  afterAll(() => t.dispose());
  /** Recites `from`..`to` with `edits` into a real session, on synthetic evidence. */
  const recite = async (passage: { surah: number; fromAyah: number; toAyah: number } | null, from: WordRef, to: WordRef, edits: Edit[] = []) => {
    const s = passage ? t.startMemorization(passage) : t.startFreeRecitation();
    const events: EngineEvent[] = [];
    for (const c of syntheticFixture(reference, { id: "score", from, to, edits, chunkSize: 4 }).evidence) events.push(...s.pushEvidence(c));
    events.push(...s.endEvidence());
    const r = results(events, s.passage);
    s.dispose();
    return r;
  };
  const naba = { surah: 78, fromAyah: 1, toAyah: 12 };
  const offset = (r: WordRef) => find(r).start - find(w(78, 1, 1)).start;
  const cut = (a: WordRef, b: WordRef): Edit => ({ kind: "del", at: offset(a), count: phonemes(a, b).length });
  const total = reference.words.filter((x) => x.surah === 78 && x.ayah <= 12).length;

  it("clean, whole or stopped early", async () => {
    expect(await recite(naba, w(78, 1, 1), w(78, 12, 4))).toMatchObject({ score: 100, coverage: 100, counts: { correct: total } });
    const stopped = await recite(naba, w(78, 1, 1), w(78, 6, 4));
    expect(stopped).toMatchObject({ score: 100, counts: { missed: 0, mistake: 0 } });
    expect(stopped.coverage).toBeLessThan(100);
    expect(stopped.of(w(78, 7, 1))).toBe("unreached");
  });

  it("a word left out", async () => {
    const r = await recite(naba, w(78, 1, 1), w(78, 12, 4), [cut(w(78, 6, 3), w(78, 6, 3))]);
    expect(r.words.filter((x) => x.result !== "correct")).toEqual([{ ...w(78, 6, 3), result: "missed" }]);
    expect(r.score).toBeLessThan(100);
  });

  it("a word added", async () => {
    const r = await recite(naba, w(78, 1, 1), w(78, 12, 4), [{ kind: "ins", at: offset(w(78, 3, 1)), text: phonemes(w(112, 1, 4)) }]);
    expect(r).toMatchObject({ added: 1, counts: { correct: total } });
    expect(r.score).toBeLessThan(100);
  });

  it("a passage skipped, with or without a declared passage", async () => {
    const skipped = reference.words.filter((x) => x.surah === 78 && (x.ayah === 5 || x.ayah === 6)).length;
    for (const passage of [naba, null]) {
      const r = await recite(passage, w(78, 1, 1), w(78, 12, 4), [cut(w(78, 5, 1), w(78, 6, 4))]);
      expect(r.counts).toMatchObject({ correct: total - skipped, missed: skipped });
      expect(r.words.filter((x) => x.result === "missed").every((x) => x.ayah === 5 || x.ayah === 6)).toBe(true);
      expect(r.coverage).toBe(passage ? 100 : null);
    }
  });

  it("a skip the reader goes back for", async () => {
    const r = await recite(naba, w(78, 1, 1), w(78, 9, 3), [
      cut(w(78, 5, 1), w(78, 6, 4)),
      { kind: "ins", at: offset(w(78, 8, 1)), text: phonemes(w(78, 5, 1), w(78, 7, 2)) },
    ]);
    expect(r).toMatchObject({ score: 100, counts: { missed: 0, mistake: 0 } });
  });

  it("a free recitation across two surahs", async () => {
    const r = await recite(null, w(112, 1, 1), w(113, 2, 4));
    expect(r).toMatchObject({ score: 100, coverage: null, counts: { missed: 0, unreached: 0 } });
    expect(r.words[0]).toMatchObject(w(112, 1, 1));
    expect(r.words.at(-1)).toMatchObject(w(113, 2, 4));
  });
});
