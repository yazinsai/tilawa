import { describe, expect, it } from "vitest";
import { loadReferenceIndex, wordTimes, wordTimesToCsv, wordTimesToSrt, wordTimesToVtt } from "../src/index.js";
import type { CheckerEvent, EngineEvent, PositionEvent, WordRef } from "../src/index.js";
import { asset } from "./helpers.js";

/** Surah 1: ayahs of 3, 4 and 5 words. */
const reference = { words: [3, 4, 5].flatMap((n, i) => Array.from({ length: n }, (_, k): WordRef => ({ surah: 1, ayah: i + 1, word: k + 1 }))) };
const ref = (s: string): WordRef => {
  const [ayah, word] = s.split(":").map(Number);
  return { surah: 1, ayah: ayah!, word: word! };
};
const at = (timeMs: number, word: string, start = "1:1", more: Partial<PositionEvent> = {}): PositionEvent => ({
  type: "position", v: 1, timeMs, referenceVersion: "test", expected: null, state: "locked",
  observed: [{ word: ref(word), span: { start: ref(start), end: ref(word) }, confidence: 1, cost: 0, per: 0 }], ...more,
});
const lost = (timeMs: number): PositionEvent => ({ ...at(timeMs, "1:1"), observed: [], state: "lost" });
const omission = (timeMs: number, word: string, state: CheckerEvent["state"], errorClass: CheckerEvent["errorClass"] = "omitted_word"): CheckerEvent =>
  ({ type: "checker", v: 1, id: `${errorClass}-${word}`, timeMs, state, errorClass, location: ref(word), confidence: 1 }) as CheckerEvent;
/** `ayah:word@heardMs-untilMs`, then `#occurrence` from the second, `g` for grouped and `?` for unsure. */
const show = (events: EngineEvent[]) => wordTimes(events, reference).map((t) =>
  `${t.word.ayah}:${t.word.word}@${t.heardMs}-${t.untilMs}${t.occurrence > 1 ? `#${t.occurrence}` : ""}${t.grouped ? "g" : ""}${t.unsure ? "?" : ""}`);

describe("wordTimes", () => {
  it("times each word and ends the last at the session's final report", () => {
    expect(show([at(100, "1:1"), at(500, "1:2"), at(900, "1:3"), at(1500, "1:3")])).toEqual(["1:1@100-500", "1:2@500-900", "1:3@900-1500"]);
  });

  it("leaves the last word open until something follows", () => {
    expect(show([at(100, "1:1"), at(500, "1:2")])).toEqual(["1:1@100-500", "1:2@500-null"]);
    expect(show([])).toEqual([]);
  });

  it("gives a pause to the word before it, across ayahs", () => {
    expect(show([at(100, "1:3", "1:3"), at(9000, "2:1", "1:3"), at(9400, "2:1", "1:3")])).toEqual(["1:3@100-9000", "2:1@9000-9400"]);
  });

  it("marks words first reported together", () => {
    expect(show([at(800, "1:3"), at(1200, "2:2")])).toEqual([
      "1:1@800-1200g", "1:2@800-1200g", "1:3@800-1200", "2:1@1200-nullg", "2:2@1200-null",
    ]);
  });

  it("lists a restart again and flags the guess before it", () => {
    expect(show([at(100, "2:1", "2:1"), at(500, "2:2", "2:1"), at(900, "2:3", "2:1"), at(1300, "2:1", "2:1"), at(1700, "2:2", "2:1"), at(2100, "2:3", "2:1")])).toEqual([
      "2:1@100-500", "2:2@500-900", "2:3@900-1300?", "2:1@1300-1700#2", "2:2@1700-2100#2", "2:3@2100-null",
    ]);
  });

  it("covers a move from the start of its new span", () => {
    expect(show([at(100, "1:1"), at(500, "1:2"), at(900, "3:2", "3:1")])).toEqual(["1:1@100-500", "1:2@500-900?", "3:1@900-nullg", "3:2@900-null"]);
  });

  it("ends a word when the place is lost, and resumes without repeating", () => {
    expect(show([at(100, "1:1"), at(500, "1:2"), lost(1500), at(4000, "2:1", "1:2"), at(4400, "2:2", "1:2")])).toEqual([
      "1:1@100-500", "1:2@500-1500", "1:3@4000-4400g", "2:1@4000-4400", "2:2@4400-null",
    ]);
  });

  it("ignores positions that aren't locked", () => {
    expect(show([at(50, "2:1", "2:1", { state: "ambiguous" }), at(100, "1:1"), at(500, "1:2")])).toEqual(["1:1@100-500", "1:2@500-null"]);
  });

  it("leaves out an omitted word, but not an uncertain one", () => {
    const events = [at(100, "2:1", "2:1"), at(500, "2:3", "2:1")];
    expect(show([...events, omission(520, "2:2", "suspected"), omission(3000, "2:2", "confirmed")])).toEqual(["2:1@100-500", "2:3@500-null"]);
    expect(show([...events, omission(520, "2:2", "suspected"), omission(3000, "2:2", "uncertain")])).toEqual(["2:1@100-500", "2:2@500-nullg", "2:3@500-null"]);
  });

  it("leaves out a skipped passage from its first word", () => {
    expect(show([at(100, "1:1"), at(900, "2:3"), omission(950, "1:3", "confirmed", "skipped_passage")])).toEqual([
      "1:1@100-900", "1:2@900-nullg", "2:3@900-null",
    ]);
  });

  it("drops a wrong guess the checker calls omitted, and keeps the word when the reader goes back for it", () => {
    expect(show([
      at(100, "1:3", "1:3"), at(500, "2:1", "1:3"), at(900, "3:2", "3:1"), omission(900, "2:1", "suspected"),
      at(1300, "2:2", "2:1"), omission(1500, "2:1", "resolved"),
    ])).toEqual(["1:3@100-900", "3:1@900-1300g", "3:2@900-1300?", "2:1@1300-nullg", "2:2@1300-null"]);
  });

  it("moves the words of a twin passage to the copy it resolved to", () => {
    expect(show([at(100, "1:1"), at(500, "1:2"), at(900, "2:3", "2:1", { relocated: { from: ref("1:1"), to: ref("2:1") } })])).toEqual([
      "2:1@100-500", "2:2@500-900", "2:3@900-null",
    ]);
  });

  it("takes the SDK's own reference, and returns plain word references", () => {
    const real = loadReferenceIndex(asset("ref-v6-45.json"));
    const w = (word: number): WordRef => ({ surah: 112, ayah: 1, word });
    const events = [1, 2, 4].map((word): PositionEvent => ({
      ...at(word * 400, "1:1"), observed: [{ word: w(word), span: { start: w(1), end: w(word) }, confidence: 1, cost: 0, per: 0 }],
    }));
    expect(wordTimes(events, real).map((t) => t.word)).toEqual([w(1), w(2), w(3), w(4)]);
  });

  it("rejects a word outside the reference", () => {
    expect(() => show([at(100, "9:1", "9:1")])).toThrow("Word 1:9:1 is not in the reference");
  });
});

describe("writers", () => {
  const text = (w: WordRef) => `w${w.ayah}.${w.word}`;
  const take = wordTimes([
    at(80, "1:1"), at(500, "1:2"), at(900, "1:3"), at(61_040, "2:2"), at(61_500, "2:3"), at(62_000, "2:1", "2:1"), at(3_661_005, "2:2", "2:1"),
  ], reference);

  it("writes SRT, one subtitle for each reading of an ayah", () => {
    expect(wordTimesToSrt(take, { text, endMs: 3_662_000 })).toBe(`1
00:00:00,080 --> 00:01:01,040
w1.1 w1.2 w1.3

2
00:01:01,040 --> 00:01:01,500
w2.1 w2.2

3
00:01:02,000 --> 01:01:02,000
w2.1 w2.2
`);
  });

  it("writes WebVTT with word timestamps, one for words reported together", () => {
    expect(wordTimesToVtt(take, { text, endMs: 3_662_000 })).toBe(`WEBVTT

00:00:00.080 --> 00:01:01.040
w1.1 <00:00:00.500>w1.2 <00:00:00.900>w1.3

00:01:01.040 --> 00:01:01.500
w2.1 w2.2

00:01:02.000 --> 01:01:02.000
w2.1 <01:01:01.005>w2.2
`);
  });

  it("starts another cue after the place was lost", () => {
    const t = wordTimes([at(100, "1:1"), lost(400), at(2000, "1:2"), at(2500, "1:2")], reference);
    expect(wordTimesToSrt(t, { text }).match(/-->/g)).toHaveLength(2);
  });

  it("never overlaps cues when one event reports words of two ayahs", () => {
    const straddling = wordTimes([at(100, "1:2"), at(900, "2:1"), at(1300, "2:2"), at(1700, "2:2")], reference);
    expect(wordTimesToSrt(straddling, { text })).toBe(`1
00:00:00,100 --> 00:00:00,900
w1.1 w1.2 w1.3

2
00:00:00,900 --> 00:00:01,700
w2.1 w2.2
`);
    expect(wordTimesToVtt(straddling, { text })).toContain("--> 00:00:00.900\nw1.1 w1.2 w1.3\n");
    const together = wordTimes([at(900, "2:1"), at(1300, "2:2"), at(1700, "2:2")], reference);
    expect(wordTimesToSrt(together, { text })).toBe("1\n00:00:00,900 --> 00:00:01,700\nw1.1 w1.2 w1.3 w2.1 w2.2\n");
  });

  it("keeps cue text on one line and escapes WebVTT markup", () => {
    const t = wordTimes([at(0, "1:1"), at(100, "1:1")], reference);
    expect(wordTimesToVtt(t, { text: () => "a<b>\n\n&" })).toContain("\na&lt;b&gt; &amp;\n");
    expect(wordTimesToSrt(t, { text: () => "a\n\nb" })).toContain("\na b\n");
  });

  it("needs an end for a last word that has none", () => {
    expect(() => wordTimesToSrt(take, { text })).toThrow(RangeError);
    expect(() => wordTimesToVtt(take, { text, endMs: 10 })).toThrow(RangeError);
    expect(wordTimesToSrt([], { text })).toBe("");
  });

  it("writes CSV with every entry, and text only when given", () => {
    const csv = wordTimesToCsv(take);
    expect(csv.split("\n").slice(0, 2)).toEqual(["surah,ayah,word,occurrence,heard_ms,until_ms,grouped,unsure", "1,1,1,1,80,500,0,0"]);
    expect(csv.trimEnd().split("\n").slice(-5)).toEqual([
      "1,2,1,1,61040,61500,1,0", "1,2,2,1,61040,61500,0,0", "1,2,3,1,61500,62000,0,1", "1,2,1,2,62000,3661005,0,0", "1,2,2,2,3661005,,0,0",
    ]);
    expect(wordTimesToCsv(take.slice(0, 1), { text: () => 'a,"b"' })).toBe('surah,ayah,word,occurrence,heard_ms,until_ms,grouped,unsure,text\n1,1,1,1,80,500,0,0,"a,""b"""\n');
  });
});
