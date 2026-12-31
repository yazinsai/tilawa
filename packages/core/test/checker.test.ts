import { readFileSync, readdirSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createChecker, createTracker, loadReferenceIndex } from "../src/index.js";
import type {
  CheckerEvent, CheckerOptions, DecodedPhoneme, PhonemeEvidence, PhraseAsset, ReferenceAsset, TrackerRefinements, WordRef,
} from "../src/index.js";
import { isAssertable, replayChecked, syntheticFixture, withPosteriors } from "../src/fixtures/index.js";
import type { Edit, Fixture } from "../src/fixtures/index.js";
import { alignSubstring } from "../src/fuzzy.js";
import { fatihaMeta } from "../src/reference.js";

const asset: ReferenceAsset = JSON.parse(readFileSync(new URL("../assets/ref-v2.json", import.meta.url), "utf8"));
const phrases: PhraseAsset = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8"));
const index = loadReferenceIndex(asset);
const w = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const find = (r: WordRef) => index.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;
const key = (r: WordRef) => `${r.surah}:${r.ayah}:${r.word}`;
const text = (r: WordRef) => index.phonemes.slice(find(r).start, find(r).end);
/** A word that occurs nowhere near 2:255, so it can't be read as a repeat or a skip. */
const ALIEN = text(w(108, 1, 3));

const from = w(2, 255, 1);
const at = (word: WordRef) => find(word).start - find(from).start;
const target = w(2, 255, 23);
const replaceWord = (word: WordRef, by: string): Edit[] => [
  { kind: "del", at: at(word), count: text(word).length },
  { kind: "ins", at: at(word), text: by },
];

const run = (edits: Edit[], o: { to?: WordRef; chunkSize?: number; checker?: CheckerOptions } = {}) =>
  replayChecked(index, syntheticFixture(index, { id: "c", from, to: o.to ?? w(2, 256, 10), edits, chunkSize: o.chunkSize ?? 8 }), {}, o.checker);

const summary = (events: CheckerEvent[]) => events.map((e) => `${e.state} ${e.errorClass} ${key(e.location)}`);
const confirmed = (events: CheckerEvent[]) => events.filter((e) => e.state === "confirmed");

describe("event schema", () => {
  it("emits versioned checker events with class, location and the expected text", () => {
    const events = run(replaceWord(target, ALIEN));
    expect(events.length).toBeGreaterThan(0);
    for (const e of events) {
      expect(e).toMatchObject({ type: "checker", v: 1, errorClass: "wrong_word", location: target, expected: text(target) });
      expect(ALIEN).toContain(e.observed);
      expect(e.id).toBe(events[0].id);
      expect(e.confidence).toBeGreaterThan(0.9);
    }
  });
});

describe("clean recitation", () => {
  it("emits nothing", () => {
    expect(run([])).toEqual([]);
  });

  it("ignores a single mispronounced phoneme and a confusable pair", () => {
    expect(run([{ kind: "sub", at: at(target) + 2, to: "س" }])).toEqual([]);
    expect(run([{ kind: "sub", at: at(w(2, 255, 16)), to: "ه" }])).toEqual([]);
  });
});

describe("words without consonants", () => {
  it("are never wrong words: a held ghunna heard as ن is how it's said", () => {
    const start = w(67, 16, 1);
    const ghunna = find(w(67, 16, 3));
    expect(index.phonemes.slice(ghunna.start, ghunna.end)).toBe("ںںں");
    const f = syntheticFixture(index, { id: "c", from: start, to: w(67, 17, 5), edits: [{ kind: "del", at: ghunna.start - find(start).start, count: 3 }, { kind: "ins", at: ghunna.start - find(start).start, text: "ن" }], chunkSize: 8 });
    expect(confirmed(replayChecked(index, f, {}, { passage: { from: start, to: w(67, 17, 5) } }))).toEqual([]);
  });
});

describe("memorization errors", () => {
  it("confirms a wrong word", () => {
    expect(summary(run(replaceWord(target, ALIEN)))).toEqual(["suspected wrong_word 2:255:23", "confirmed wrong_word 2:255:23"]);
  });

  it("confirms an omitted word once the next ayah ends", () => {
    const events = run([{ kind: "del", at: at(target), count: text(target).length }], { to: w(2, 257, 5) });
    expect(summary(events)).toEqual(["suspected omitted_word 2:255:23", "confirmed omitted_word 2:255:23"]);
    // Confirmed at 2:257, not at the end of the session.
    const ended = syntheticFixture(index, { id: "c", from, to: w(2, 257, 5) }).evidence[0].phonemes.at(-1)!.end;
    expect(events[1].timeMs).toBeLessThan(ended * 20);
  });

  it("doesn't count vowels and a glottal stop between words as an added word", () => {
    expect(confirmed(run([{ kind: "ins", at: at(target), text: "ااءِ" }]))).toEqual([]);
  });

  it("confirms an added word", () => {
    expect(summary(run([{ kind: "ins", at: at(target), text: ALIEN }]))).toEqual(["suspected added_word 2:255:23", "confirmed added_word 2:255:23"]);
  });
});

describe("self-correction", () => {
  // A wrong word, then a restart on the right one: يسمع for يشفع.
  const attempt = text(target).replace("ش", "س").replace("ف", "م");

  it("goes suspected, then resolved", () => {
    expect(summary(run([{ kind: "ins", at: at(target), text: attempt }], { chunkSize: 2 }))).toEqual(["suspected wrong_word 2:255:23", "resolved wrong_word 2:255:23"]);
  });

  it("resolves a restart from an earlier word too", () => {
    const edits: Edit[] = [
      { kind: "repeat", from: at(w(2, 255, 22)), to: at(target) },
      { kind: "ins", at: at(target), text: attempt },
    ];
    expect(summary(run(edits, { chunkSize: 2 }))).toEqual(["suspected wrong_word 2:255:23", "resolved wrong_word 2:255:23"]);
  });

  it("counts as a mistake only when the policy says so", { timeout: 30_000 }, () => {
    const fixture = syntheticFixture(index, { id: "c", from, to: w(2, 256, 10), edits: [{ kind: "ins", at: at(target), text: attempt }], chunkSize: 2 });
    const mistakes = (countResolved?: boolean) => {
      const tracker = createTracker(index);
      const checker = createChecker(index, { policy: { countResolved } });
      for (const e of fixture.evidence) checker.push(e, tracker.push(e));
      checker.end(tracker.end());
      return checker.mistakes();
    };
    expect(mistakes()).toEqual([]);
    expect(summary(mistakes(true))).toEqual(["resolved wrong_word 2:255:23"]);
  });
});

describe("repeats", () => {
  it("emit nothing, short or long", () => {
    expect(run([{ kind: "repeat", from: at(w(2, 255, 10)), to: at(w(2, 255, 13)) }])).toEqual([]);
    expect(run([{ kind: "repeat", from: at(w(2, 255, 22)), to: at(w(2, 255, 24)) }])).toEqual([]);
    expect(run([{ kind: "repeat", from: at(w(2, 255, 1)), to: at(w(2, 255, 20)) }])).toEqual([]);
  });
});

describe("skips", () => {
  it("resolve when the skipped words are recited before the next ayah ends", () => {
    // 2:255:22–24 skipped, then the reciter goes back for them and carries on.
    const edits: Edit[] = [
      { kind: "repeat", from: at(w(2, 255, 22)), to: at(w(2, 255, 27)) },
      { kind: "del", at: at(w(2, 255, 22)), count: at(w(2, 255, 25)) - at(w(2, 255, 22)) },
    ];
    expect(summary(run(edits))).toEqual(["suspected skipped_passage 2:255:22", "resolved skipped_passage 2:255:22"]);
  });

  it("are placed on the skipped words when the word before them recurs after them", () => {
    // قل أعوذ برب الناس [ملك الناس] إله الناس: the first الناس is 114:1:4, not 114:2:2.
    const nas = w(114, 1, 1);
    const skipped = [find(w(114, 2, 1)), find(w(114, 2, 2))];
    const f = syntheticFixture(index, { id: "c", from: nas, to: w(114, 3, 2), edits: [{ kind: "del", at: skipped[0].start - find(nas).start, count: skipped[1].end - skipped[0].start }], chunkSize: 8 });
    const events = replayChecked(index, f, {}, { passage: { from: nas, to: w(114, 3, 2) } });
    expect(new Set(events.map((e) => `${e.errorClass} ${key(e.location)}`))).toEqual(new Set(["omitted_word 114:2:1"]));
  });

  it("are placed on the skipped ayah when its first word recurs after it", () => {
    // ما تعبدون [ولا أنتم عابدون ما أعبد] ولا أنا: the ولا heard is 109:4:1.
    const from109 = w(109, 2, 1);
    const skipped = [find(w(109, 3, 1)), find(w(109, 3, 5))];
    const f = syntheticFixture(index, { id: "c", from: from109, to: w(109, 5, 5), edits: [{ kind: "del", at: skipped[0].start - find(from109).start, count: skipped[1].end - skipped[0].start }], chunkSize: 8 });
    const events = replayChecked(index, f, {}, { passage: { from: from109, to: w(109, 5, 5) } });
    expect(new Set(events.map((e) => `${e.errorClass} ${key(e.location)}`))).toEqual(new Set(["skipped_passage 109:3:1"]));
  });

  it("are placed on an ayah's first word after a word ending like آمين", () => {
    // رب العالمين [أتبنون] بكل ريع: ٱلْعَـٰلَمِينَ in waqf passes for the آمين phrase.
    const start = w(26, 123, 1);
    const omitted = find(w(26, 128, 1));
    const f = syntheticFixture(index, { id: "c", from: start, to: w(26, 130, 3), edits: [{ kind: "del", at: omitted.start - find(start).start, count: omitted.end - omitted.start }], chunkSize: 8 });
    expect(summary(confirmed(replayChecked(index, f, { phrases }, { phrases })))).toEqual(["confirmed omitted_word 26:128:1"]);
  });

  it("are placed after a word that is آمين's sounds, not on it", () => {
    // ما هـٰهنا (madd held short) ءامنين [في] جنات: ءَامِنِينَ is the window's text, not the phrase.
    const start = w(26, 141, 1);
    const at26 = (r: WordRef) => find(r).start - find(start).start;
    const omitted = find(w(26, 147, 1));
    const edits: Edit[] = [
      { kind: "del", at: at26(w(26, 146, 5)) - 2, count: 2 },
      { kind: "del", at: at26(w(26, 147, 1)), count: omitted.end - omitted.start },
    ];
    const f = syntheticFixture(index, { id: "c", from: start, to: w(26, 149, 3), edits, chunkSize: 8 });
    expect(summary(confirmed(replayChecked(index, f, { phrases }, { phrases })))).toEqual(["confirmed omitted_word 26:147:1"]);
  });

  it("leave a real آمين after al-Fatiha alone", () => {
    const f = syntheticFixture(index, { id: "c", from: w(1, 1, 1), to: w(2, 5, 3), edits: [{ kind: "ins", at: find(w(2, 1, 1)).start - find(w(1, 1, 1)).start, text: "ءَاامِۦۦن" }], chunkSize: 8 });
    expect(confirmed(replayChecked(index, f, { phrases }, { phrases }))).toEqual([]);
  });

  it("places a look-alike skip on the ayah seam when the jump is a pause", () => {
    // 26:102 ends المؤمنين; 26:103 ends مؤمنين. With the article erased the two endings tie, and the seam
    // lands on 26:102:7. A pause after the heard word is the stop-and-resume, so the seam moves to 26:103:1.
    const start = w(26, 102, 1);
    const at26 = (r: WordRef) => find(r).start - find(start).start;
    const ayah = find(w(26, 103, 1));
    const ayahEnd = find(w(26, 103, 8));
    const to = w(26, 105, 4);
    const recite = (pause: boolean) => {
      const edits: Edit[] = [
        { kind: "del", at: at26(w(26, 102, 7)), count: 1 },
        { kind: "del", at: ayah.start - find(start).start, count: ayahEnd.end - ayah.start },
      ];
      if (pause) edits.push({ kind: "gap", at: at26(w(26, 104, 1)), frames: 20 });
      const f = syntheticFixture(index, { id: "c", from: start, to, edits, chunkSize: 8 });
      return confirmed(replayChecked(index, f, {}, { passage: { from: start, to } }));
    };
    expect(summary(recite(false))).toEqual(["confirmed skipped_passage 26:102:7"]);
    expect(summary(recite(true))).toEqual(["confirmed skipped_passage 26:103:1"]);
  });

  it("does not warn when the same pause is just the end of an ayah", () => {
    const start = w(26, 102, 1);
    const to = w(26, 105, 4);
    const f = syntheticFixture(index, {
      id: "c", from: start, to, chunkSize: 8,
      edits: [{ kind: "gap", at: find(w(26, 104, 1)).start - find(start).start, frames: 20 }],
    });
    expect(confirmed(replayChecked(index, f, {}, { passage: { from: start, to } }))).toEqual([]);
  });

  it("confirm when they are not", () => {
    const edits: Edit[] = [{ kind: "del", at: at(w(2, 255, 30)), count: at(w(2, 255, 40)) - at(w(2, 255, 30)) }];
    expect(summary(run(edits, { to: w(2, 257, 5) }))).toEqual(["suspected skipped_passage 2:255:30", "confirmed skipped_passage 2:255:30"]);
  });
});

describe("confirm delay", () => {
  const edits = replaceWord(target, ALIEN);
  const timing = (checker: CheckerOptions) => {
    const events = run(edits, { chunkSize: 2, checker });
    const s = events.find((e) => e.state === "suspected")!;
    const c = events.find((e) => e.state === "confirmed")!;
    return c.timeMs - s.timeMs;
  };

  it("waits the configured delay", { timeout: 30_000 }, () => {
    expect(timing({ policy: { confirm: { after: "delay", ms: 2000 } } })).toBeGreaterThanOrEqual(2000);
    expect(timing({ policy: { confirm: { after: "delay", ms: 3000 } } })).toBeGreaterThanOrEqual(3000);
    expect(timing({ policy: { confirm: { after: "delay", ms: 3000 } } })).toBeLessThan(3500);
  });

  it("or confirms at the next word's onset", () => {
    // Three phonemes into the next word, at 60 ms each.
    expect(timing({ policy: { confirm: { after: "next-word" } } })).toBeLessThan(500);
  });
});

describe("configurable omission confirmation", () => {
  const passage = { from, to: w(2, 257, 5) };
  const omit = (start: WordRef, end = start) => syntheticFixture(index, {
    id: "confirm-omission",
    ...passage,
    edits: [{ kind: "del", at: at(start), count: at(end) + text(end).length - at(start) }],
    chunkSize: 2,
  });
  const word = omit(target);
  const span = omit(w(2, 255, 30), w(2, 255, 39));
  const check = (fixture: Fixture, policy?: CheckerOptions["policy"]) =>
    replayChecked(index, fixture, { mode: "memorization", passage }, { passage, policy });

  it.each([
    { fixture: word, errorClass: "omitted_word", location: target },
    { fixture: span, errorClass: "skipped_passage", location: w(2, 255, 30) },
  ])("confirms a sure $errorClass earlier with the option", ({ fixture, errorClass, location }) => {
    const normal = confirmed(check(fixture))[0];
    const early = confirmed(check(fixture, {
      confirmOmission: { afterWords: 2 },
      refinements: { omissionDue: false },
    }))[0];
    expect(normal).toMatchObject({ errorClass, location });
    expect(early).toMatchObject({ errorClass, location });
    expect(early.timeMs).toBeLessThan(normal.timeMs);
  });

  it("keeps the usual due signal and fallback deadline for a large word count", () => {
    const normal = check(word);
    expect(normal).toContainEqual(expect.objectContaining({ state: "suspected", due: true }));
    expect(check(word, { confirmOmission: { afterWords: Number.MAX_SAFE_INTEGER } })).toEqual(normal);
  });

  it("keeps a confirmed skip when the reciter repairs it after the earlier deadline", () => {
    const start = w(2, 255, 22);
    const resumed = syntheticFixture(index, {
      id: "repair-omission", ...passage, chunkSize: 2,
      edits: [
        { kind: "repeat", from: at(start), to: at(w(2, 255, 27)) },
        { kind: "del", at: at(start), count: at(w(2, 255, 25)) - at(start) },
      ],
    });
    expect(check(resumed)).toContainEqual(expect.objectContaining({
      state: "resolved", errorClass: "skipped_passage", location: start,
    }));
    expect(confirmed(check(resumed, { confirmOmission: { afterWords: 2 } }))).toContainEqual(expect.objectContaining({
      state: "confirmed", errorClass: "skipped_passage", location: start,
    }));
  });

  it("leaves free recitation on the default confirmation rule", () => {
    expect(replayChecked(index, span, {}, { policy: { confirmOmission: { afterWords: 2 } } }))
      .toEqual(replayChecked(index, span));
  });

  it("rejects invalid word counts", () => {
    for (const afterWords of [0, -1, 1.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1]) {
      expect(() => createChecker(index, { policy: { confirmOmission: { afterWords } } })).toThrow(RangeError);
    }
  });
});

describe("configurable omission confirmation across surahs", () => {
  // 112:1 to the end of An-Nas, with the basmala a reciter says before 113 and 114.
  const start = w(112, 1, 1);
  const lastOf = (surah: number, ayah: number) =>
    w(surah, ayah, index.words.filter((x) => x.surah === surah && x.ayah === ayah && x.end > x.start).at(-1)!.word);
  const passage = { from: start, to: lastOf(114, 6) };
  const pos = (r: WordRef) => find(r).start - find(start).start;
  const { basmala } = fatihaMeta(index);
  const take = (dropped?: [WordRef, WordRef]) => {
    const fixture = syntheticFixture(index, {
      id: "cross-surah-basmala", ...passage, chunkSize: 2,
      edits: [
        { kind: "ins", at: pos(w(113, 1, 1)), text: basmala },
        { kind: "ins", at: pos(w(114, 1, 1)), text: basmala },
        ...(dropped ? [{ kind: "del", at: pos(dropped[0]), count: pos(dropped[1]) + text(dropped[1]).length - pos(dropped[0]) } as Edit] : []),
      ],
    });
    return { ...fixture, evidence: fixture.evidence.map((e) => withPosteriors(index, e)) };
  };
  const check = (fixture: Fixture, policy?: CheckerOptions["policy"]) =>
    replayChecked(index, fixture, { mode: "memorization", passage, phrases }, { passage, phrases, policy });
  const early = { confirmOmission: { afterWords: 2 } };

  it("does not confirm a skip while the basmala before An-Nas is heard", () => {
    const clean = take();
    expect(confirmed(check(clean))).toEqual([]);
    expect(confirmed(check(clean, early))).toEqual([]);
  });

  it.each([
    { name: "113:2", dropped: [w(113, 2, 1), lastOf(113, 2)] as [WordRef, WordRef], errorClass: "skipped_passage" },
    { name: "the last word of 114:1", dropped: [lastOf(114, 1), lastOf(114, 1)] as [WordRef, WordRef], errorClass: "omitted_word" },
  ])("still confirms $name left out earlier, and nothing else", ({ dropped, errorClass }) => {
    const fixture = take(dropped);
    const normal = confirmed(check(fixture));
    const fast = confirmed(check(fixture, early));
    expect(fast).toEqual([expect.objectContaining({ errorClass, location: dropped[0] })]);
    expect(summary(fast)).toEqual(summary(normal));
    expect(fast[0].timeMs).toBeLessThan(normal[0].timeMs);
  });
});

describe("unclear evidence", () => {
  it("ends uncertain on low decoder confidence", () => {
    const f = syntheticFixture(index, { id: "c", from, to: w(2, 256, 10), edits: replaceWord(target, ALIEN), chunkSize: 8 });
    const start = at(target);
    let k = 0;
    const evidence = f.evidence.map((e) => ({
      ...e,
      phonemes: e.phonemes.map((p) => (k++ >= start && k <= start + ALIEN.length ? { ...p, conf: 0.3 } : p)),
    }));
    const events = replayChecked(index, { ...f, evidence });
    expect(summary(events)).toEqual(["suspected wrong_word 2:255:23", "uncertain wrong_word 2:255:23"]);
  });

  it("ends uncertain when a misfit hold starts on an open issue", () => {
    // The wrong word, then noise long enough to open a relocation search. The lock stays held so later tokens are
    // still judged, but the issue already open when the hold starts is downgraded the way a lock drop would.
    const edits: Edit[] = [...replaceWord(target, ALIEN), { kind: "noise", at: at(w(2, 255, 24)), length: 60, seed: 7 }];
    const events = run(edits, { checker: { policy: { confirm: { after: "delay", ms: 3000 } } } });
    const here = events.filter((e) => key(e.location) === "2:255:23");
    expect(here.some((e) => e.state === "confirmed")).toBe(false);
    expect(here[0]?.state).toBe("suspected");
    expect(here.some((e) => e.state === "uncertain")).toBe(true);
  });

  it("never confirms a wrong word the session ended on", () => {
    // لعظيم said as لعزيز, the last word.
    const last = at(w(2, 255, 50));
    const events = run([{ kind: "sub", at: last + 2, to: "ز" }, { kind: "sub", at: last + 6, to: "ز" }], { to: w(2, 255, 50) });
    expect(confirmed(events)).toEqual([]);
  });
});

describe("local-window confirmation", () => {
  // يسمع for يشفع: two consonants decoded wrong.
  const misheard = text(target).replace("ش", "س").replace("ف", "م");
  const edits: Edit[] = [
    { kind: "sub", at: at(target) + text(target).indexOf("ش"), to: "س" },
    { kind: "sub", at: at(target) + text(target).indexOf("ف"), to: "م" },
  ];
  /** The fixture's chunks with posteriors: `alt(j)` gives decoded phoneme `j`'s distribution, otherwise the decode at 0.9. */
  const heard = (e: Edit[], alt: (j: number, p: string) => [string, number][] | undefined, o: { from?: WordRef; to?: WordRef } = {}) => {
    const f = syntheticFixture(index, { id: "c", from: o.from ?? from, to: o.to ?? w(2, 256, 10), edits: e, chunkSize: 8 });
    const all = f.evidence.flatMap((x) => x.phonemes);
    const whole = withPosteriors(index, { ...f.evidence[0], phonemes: all }, (j) => alt(j, all[j].p));
    const { k, startFrame, ids, probs } = whole.posteriors!;
    let a = startFrame;
    const evidence = f.evidence.map((x, i) => {
      const b = i + 1 < f.evidence.length ? f.evidence[i + 1].phonemes[0].start : startFrame + whole.posteriors!.nFrames;
      const rows = { k, startFrame: a, nFrames: b - a, ids: Array.from(ids).slice((a - startFrame) * k, (b - startFrame) * k), probs: Array.from(probs).slice((a - startFrame) * k, (b - startFrame) * k) };
      a = b;
      return { ...x, posteriors: rows };
    });
    return { ...f, evidence };
  };
  const word = (j: number) => j >= at(target) && j < at(target) + text(target).length;
  const check = (f: Fixture, localWindow?: boolean) => confirmed(replayChecked(index, f, {}, { policy: { localWindow } }));

  it("doesn't confirm a wrong word when the audio supports the intended word almost as well", () => {
    // The decoder's runner-up at each misheard sound is the written one.
    const f = heard(edits, (j, p) => (word(j) && (p === "س" || p === "م") ? [[p, 0.5], [p === "س" ? "ش" : "ف", 0.45], ["", 0.03]] : undefined));
    expect(misheard).not.toBe(text(target));
    expect(summary(check(f, false))).toEqual(["confirmed wrong_word 2:255:23"]);
    expect(check(f, true)).toEqual([]);
  });

  it("wants twice the margin when the decoder was unsure of the changed sounds", () => {
    // Phone audio: each misheard sound at even odds with blank, the written one unlisted.
    const f = heard(edits, (j, p) => (word(j) && (p === "س" || p === "م") ? [[p, 0.5], ["", 0.45]] : undefined));
    let j = 0;
    const unsure = { ...f, evidence: f.evidence.map((x) => ({ ...x, phonemes: x.phonemes.map((p) => (word(j++) && (p.p === "س" || p.p === "م") ? { ...p, conf: 0.5 } : p)) })) };
    expect(summary(check(f, true))).toEqual(["confirmed wrong_word 2:255:23"]);
    expect(summary(check(unsure, false))).toEqual(["confirmed wrong_word 2:255:23"]);
    expect(check(unsure, true)).toEqual([]);
  });

  it("withholds a heard non-word unless it clears twice the margin", () => {
    // غ/ق for ش/ف is the same two-frame margin as يسمع above, and spells no mushaf word.
    const subs: Edit[] = [
      { kind: "sub", at: at(target) + text(target).indexOf("ش"), to: "غ" },
      { kind: "sub", at: at(target) + text(target).indexOf("ف"), to: "ق" },
    ];
    const marginal = heard(subs, (j, p) => (word(j) && (p === "غ" || p === "ق") ? [[p, 0.5], ["", 0.45]] : undefined));
    // Same frames as يسمع above: past one SUPPORT, short of two. Halving the margin puts two SUPPORT back at that level.
    expect(summary(check(marginal, false))).toEqual(["confirmed wrong_word 2:255:23"]);
    expect(check(marginal, true)).toEqual([]);
    expect(summary(confirmed(replayChecked(index, marginal, {}, { policy: { localWindow: { nats: 5 } } })))).toEqual(["confirmed wrong_word 2:255:23"]);
  });

  it("keeps today's margin when the heard span has more consonants than the written word", () => {
    // A vowel heard as a consonant is extra speech, not a same-length blur. The two real substitutions sit in the
    // one-support band; the added consonant is tied with the vowel it replaced, so it does not clear two SUPPORT.
    const vowel = at(target) + text(target).lastIndexOf("َ");
    const fa = at(target) + text(target).indexOf("ف");
    const subs: Edit[] = [
      { kind: "sub", at: at(target) + text(target).indexOf("ش"), to: "غ" },
      { kind: "sub", at: fa, to: "ق" },
      { kind: "sub", at: vowel, to: "ق" },
    ];
    const glued = heard(subs, (j, p) => {
      if (!word(j)) return undefined;
      if (p === "غ" || j === fa) return [[p, 0.5], ["", 0.45]];
      if (j === vowel) return [["ق", 0.5], ["َ", 0.45], ["", 0.03]];
      return undefined;
    });
    expect(summary(check(glued, true))).toEqual(["confirmed wrong_word 2:255:23"]);
  });

  it("still confirms a spelled word once a waqf tail is stripped", () => {
    // The final damma heard as a madd mark is a waqf tail. Under it the span is يَسمَع, an attested word.
    const subs: Edit[] = [
      { kind: "sub", at: at(target) + text(target).indexOf("ش"), to: "س" },
      { kind: "sub", at: at(target) + text(target).indexOf("ف"), to: "م" },
      { kind: "sub", at: at(target) + text(target).length - 1, to: "ۦ" },
    ];
    const marginal = heard(subs, (j, p) => {
      if (!word(j)) return undefined;
      if (p === "س" || p === "م") return [[p, 0.5], ["", 0.45]];
      if (p === "ۦ") return [["ۦ", 0.5], ["ُ", 0.45], ["", 0.03]];
      return undefined;
    });
    expect(summary(check(marginal, true))).toEqual(["confirmed wrong_word 2:255:23"]);
  });

  it("still confirms a wrong word the audio doesn't support as written", () => {
    expect(summary(check(heard(replaceWord(target, ALIEN), () => undefined), true))).toEqual(["confirmed wrong_word 2:255:23"]);
    expect(summary(check(heard(edits, () => undefined), true))).toEqual(["confirmed wrong_word 2:255:23"]);
  });

  it("confirms an added word said after a word ending in the same held sound, as said", () => {
    // كريم alone after وبنين (26:133 ends ۦۦن): aligned inside وبنين, it took that word's ۦۦن and left its own ۦۦم behind.
    const start = w(26, 130, 1);
    const kareem = "كَرِۦۦم";
    expect(text(w(26, 133, 3)).endsWith("ۦۦن")).toBe(true);
    const f = heard([{ kind: "ins", at: find(w(26, 134, 1)).start - find(start).start, text: kareem }], () => undefined, { from: start, to: w(26, 136, 4) });
    expect(check(f, true).map((e) => `${e.state} ${e.errorClass} ${key(e.location)} ${e.observed}`)).toEqual([`confirmed added_word 26:134:1 ${kareem}`]);
  });

  it("confirms an added word ending in the sound the word before it ends in, as said", () => {
    // فإن alone after للمكذبين (77:15): both end in ن, so aligned inside للمكذبين it fit as well as نفإ.
    const start = w(77, 12, 1);
    const fain = "فَءِن";
    expect(text(w(77, 15, 3)).endsWith("ن")).toBe(true);
    const f = heard([{ kind: "ins", at: find(w(77, 16, 1)).start - find(start).start, text: fain }], () => undefined, { from: start, to: w(77, 17, 3) });
    expect(check(f, true).map((e) => `${e.state} ${e.errorClass} ${key(e.location)} ${e.observed}`)).toEqual([`confirmed added_word 77:16:1 ${fain}`]);
  });
});

describe("declared passage", () => {
  const passage = { from, to: w(2, 255, 50) };
  /** The checker alone, with the tracker's events optionally withheld. */
  const declared = (edits: Edit[], o: { to?: WordRef; withhold?: boolean; policy?: CheckerOptions["policy"] } = {}) => {
    const f = syntheticFixture(index, { id: "c", from, to: o.to ?? w(2, 255, 50), edits, chunkSize: 8 });
    const tracker = createTracker(index, { mode: "memorization", phrases });
    const checker = createChecker(index, { phrases, passage, policy: o.policy });
    const out: CheckerEvent[] = [];
    for (const e of f.evidence) {
      const events = tracker.push(e);
      out.push(...checker.push(e, o.withhold ? [] : events));
    }
    out.push(...checker.end(o.withhold ? [] : tracker.end()));
    return out;
  };

  it("aligns against the passage without a tracker lock", () => {
    expect(summary(confirmed(declared(replaceWord(target, ALIEN), { withhold: true })))).toEqual(["confirmed wrong_word 2:255:23"]);
  });

  it("emits nothing on clean recitation", () => {
    expect(confirmed(declared([]))).toEqual([]);
  });

  it("confirms at session end a wrong word a later word followed, inside the confirm delay", () => {
    const events = declared(replaceWord(w(2, 255, 48), ALIEN), { policy: { confirm: { after: "delay", ms: 60_000 } } });
    expect(summary(confirmed(events))).toEqual(["confirmed wrong_word 2:255:48"]);
  });

  it("follows a deliberate jump out of the passage and back without flagging it", () => {
    const away = [w(112, 1, 1), w(112, 4, 5)].map(find);
    const jump = index.phonemes.slice(away[0].start, away[1].end);
    expect(confirmed(declared([{ kind: "ins", at: at(w(2, 255, 10)), text: jump }]))).toEqual([]);
  });
});

const tlogDir = new URL("./fixtures/tlog/", import.meta.url);
const tlog: Fixture[] = readdirSync(tlogDir)
  .filter((f) => f.endsWith(".json"))
  .sort()
  .map((f) => JSON.parse(readFileSync(new URL(f, tlogDir), "utf8")));

describe("tlog fixtures", () => {
  it("emit no confirmed errors", { timeout: 60_000 }, () => {
    for (const f of tlog) expect(confirmed(replayChecked(index, f, { phrases }, { phrases, policy: { finaliseFree: false } })), f.id).toEqual([]);
  });

  it("confirm no errors when free recitation finalises at session end", { timeout: 60_000 }, () => {
    const found = tlog.flatMap((f) => confirmed(replayChecked(index, f, { phrases }, { phrases })).map((e) => `${f.id} ${e.errorClass} ${key(e.location)}`));
    // فالموريات heard as فمليات a word before the clip ends: the posteriors back it, but the decoder was unsure of it.
    expect(found).toEqual([]);
  });
});

/** The 1.0.0-rc.1 tracker: every refinement off. */
const RC1_TRACKER: Required<TrackerRefinements> = {
  declaredStart: false,
  declaredLeadIn: false,
  declaredMove: false,
  noLostBeforeLock: false,
  consonantConfirm: false,
  rivalHold: false,
  passageWindow: false,
  restartNoEntry: false,
};

/**
 * Real teacher evidence with one word corrupted: the clip's phonemes are aligned to its reviewed span to find the word,
 * which is then replaced, dropped, or preceded by an alien word.
 */
describe("corrupted teacher evidence", () => {
  type Corruption = "wrong_word" | "omitted_word" | "added_word";
  const corrupt = (f: Fixture, word: number, kind: Corruption): PhonemeEvidence[] => {
    const ph = f.evidence.flatMap((e) => e.phonemes);
    const span = f.expect!.span!;
    const lo = find(span.start).start;
    const a = alignSubstring(index.phonemes, lo, find(span.end).end, ph.map((p) => p.p).join(""), () => true)!;
    const w0 = index.words[word];
    const inWord = a.path.filter((o) => o.op !== "ins" && o.op !== "del" && a.start + o.refAt >= w0.start && a.start + o.refAt < w0.end);
    const first = (inWord[0] as { obsAt: number }).obsAt;
    const last = (inWord.at(-1) as { obsAt: number }).obsAt;
    const alien = (frame: number): DecodedPhoneme[] => [...ALIEN].map((p) => ({ p, start: frame, end: frame, conf: 0.99 }));
    const out =
      kind === "wrong_word"
        ? [...ph.slice(0, first), ...alien(ph[first].start), ...ph.slice(last + 1)]
        : kind === "omitted_word"
          ? [...ph.slice(0, first), ...ph.slice(last + 1)]
          : [...ph.slice(0, first), ...alien(ph[first].start), ...ph.slice(first)];
    const chunks: PhonemeEvidence[] = [];
    for (let i = 0; i < out.length; i += 10) chunks.push({ inventory: f.evidence[0].inventory, frameMs: f.evidence[0].frameMs, phonemes: out.slice(i, i + 10) });
    return chunks;
  };

  /** Audio-verified clips spanning at least 5 words; the corrupted word is in the middle, two words clear of both edges. */
  const cases = tlog
    .filter((f) => isAssertable(f) && f.expect?.span)
    .map((f) => {
      const s = index.words.indexOf(find(f.expect!.span!.start));
      const e = index.words.indexOf(find(f.expect!.span!.end));
      let mid = Math.floor((s + e) / 2);
      while (mid < e - 2 && index.words[mid].end - index.words[mid].start < 4) mid++;
      return { f, s, e, mid };
    })
    .filter(({ s, e, mid }) => e - s + 1 >= 5 && mid >= s + 2 && mid <= e - 2 && index.words[mid].end - index.words[mid].start >= 4);

  it("has enough clips", () => {
    expect(cases.length).toBeGreaterThanOrEqual(8);
  });

  /**
   * Where the tracker first locked, if it then stayed locked: the checker judges only words while locked. The clips are
   * picked with the 1.0.0-rc.1 tracker (every refinement off), so the set this test scores stays the same: with
   * `rivalHold` one clip (tlog-clean-00000-of-00411-140) locks a word earlier, just before the corrupted word, and joins
   * the set, a wrong and an added word the checker missed there under rc.1's rules as well.
   */
  const firstLock = (evidence: PhonemeEvidence[]) => {
    const t = createTracker(index, { phrases, refinements: RC1_TRACKER });
    const states = [...evidence.flatMap((c) => t.push(c)), ...t.end()].filter((e) => e.type === "position");
    const at = states.findIndex((e) => e.state === "locked");
    if (at === -1 || states.slice(at).some((e) => e.state !== "locked")) return null;
    return index.words.indexOf(find(states[at].observed[0].word));
  };

  for (const kind of ["wrong_word", "omitted_word", "added_word"] as const) {
    it(`confirms a ${kind.replace("_", " ")} at its location and nothing else`, { timeout: 60_000 }, () => {
      let eligible = 0;
      const misses: string[] = [];
      for (const { f, s, mid } of cases) {
        const evidence = corrupt(f, mid, kind);
        const events = confirmed(replayChecked(index, { ...f, evidence }, { phrases }, { phrases, policy: { confirm: { after: "next-word" } } }));
        const where = key(index.words[mid]);
        // Nothing confirmed anywhere else, for any corruption.
        expect(events.filter((e) => key(e.location) !== where).map((e) => `${e.errorClass} ${key(e.location)}`), f.id).toEqual([]);
        // Short clips often lock only after the corrupted word, lose the lock over it, or never lock: the tracker's part.
        const lock = firstLock(evidence);
        if (lock === null || lock < s || lock >= mid) continue;
        eligible++;
        if (!events.some((e) => key(e.location) === where && e.errorClass === kind)) misses.push(`${f.id} ${where}`);
      }
      expect(eligible).toBeGreaterThanOrEqual(5);
      expect(1 - misses.length / eligible, misses.join(", ")).toBeGreaterThanOrEqual(0.8);
    });
  }
});

describe("free recitation", () => {
  const free = (o: { from: WordRef; to: WordRef; edits?: Edit[]; continuousReading?: boolean }) =>
    confirmed(replayChecked(
      index,
      syntheticFixture(index, { id: "c", from: o.from, to: o.to, edits: o.edits ?? [], chunkSize: 8 }),
      { phrases },
      { phrases, policy: { continuousReading: o.continuousReading } },
    ));
  const offset = (start: WordRef, word: WordRef) => find(word).start - find(start).start;
  const concat = (segments: { from: WordRef; to: WordRef; edits?: Edit[] }[]): PhonemeEvidence[] => {
    const phonemes: DecodedPhoneme[] = [];
    let frame = 0;
    let frameMs = 20;
    for (const s of segments) {
      const evidence = syntheticFixture(index, { id: "s", from: s.from, to: s.to, edits: s.edits }).evidence[0];
      if (!evidence) continue;
      frameMs = evidence.frameMs;
      for (const p of evidence.phonemes) phonemes.push({ ...p, start: p.start + frame, end: p.end + frame });
      frame = (phonemes.at(-1)?.end ?? frame) + 2;
    }
    const chunks: PhonemeEvidence[] = [];
    for (let i = 0; i < phonemes.length; i += 8) chunks.push({ inventory: index.inventoryId, frameMs, phonemes: phonemes.slice(i, i + 8) });
    return chunks;
  };

  it("checks a wrong word that sends the tracker to another ayah against where it latched", () => {
    // 26:124 and 26:142 differ in their fifth word only; the tracker follows the wrong word there for one chunk.
    const start = w(26, 123, 1);
    const wrong = w(26, 124, 5);
    const edits: Edit[] = [
      { kind: "del", at: offset(start, wrong), count: text(wrong).length },
      { kind: "ins", at: offset(start, wrong), text: text(w(26, 142, 5)) },
    ];
    const f = syntheticFixture(index, { id: "c", from: start, to: w(26, 127, 4), edits, chunkSize: 8 });
    const tracker = createTracker(index, { phrases });
    const checker = createChecker(index, { phrases });
    const out: CheckerEvent[] = [];
    let sent = 0;
    let injected = false;
    for (const e of f.evidence) {
      const events = tracker.push(e);
      sent += e.phonemes.length;
      const inject = !injected && sent >= offset(start, w(26, 125, 2));
      if (inject) injected = true;
      const elsewhere = { word: w(26, 142, 5), span: { start: w(26, 142, 1), end: w(26, 142, 5) }, confidence: 0.5, cost: 0.1, per: 0.1 };
      const lock = { type: "position" as const, v: 1, timeMs: (e.phonemes.at(-1)!.end + 1) * e.frameMs, referenceVersion: index.version, state: "locked" as const, expected: elsewhere.word, observed: [elsewhere] };
      out.push(...checker.push(e, inject ? [lock] : events));
    }
    out.push(...checker.end(tracker.end()));
    expect(summary(confirmed(out))).toEqual(["confirmed wrong_word 26:124:5"]);
  });

  it("confirms at session end a wrong word a later word followed, when finalising free recitation", () => {
    const edits = replaceWord(w(2, 255, 48), ALIEN);
    const fx = syntheticFixture(index, { id: "c", from, to: w(2, 255, 50), edits, chunkSize: 8 });
    const slow = { confirm: { after: "delay" as const, ms: 60_000 } };
    expect(summary(confirmed(replayChecked(index, fx, { phrases }, { phrases, policy: { ...slow, finaliseFree: true } })))).toEqual(["confirmed wrong_word 2:255:48"]);
    expect(confirmed(replayChecked(index, fx, { phrases }, { phrases, policy: { ...slow, finaliseFree: false } }))).toEqual([]);
  });

  it("never confirms the last recited word at session end", () => {
    const fx = syntheticFixture(index, { id: "c", from, to: w(2, 255, 50), edits: replaceWord(w(2, 255, 50), ALIEN), chunkSize: 8 });
    const events = confirmed(replayChecked(index, fx, { phrases }, { phrases, policy: { confirm: { after: "delay", ms: 60_000 }, finaliseFree: true } }));
    expect(events.filter((e) => e.errorClass === "wrong_word" || e.errorClass === "added_word")).toEqual([]);
  });

  it("follows a sustained jump elsewhere without flagging it", () => {
    const away = [w(112, 1, 1), w(112, 4, 5)].map(find);
    const jump = index.phonemes.slice(away[0].start, away[1].end);
    expect(free({ from, to: w(2, 256, 10), edits: [{ kind: "ins", at: at(w(2, 255, 10)), text: jump }] })).toEqual([]);
  });

  it("follows on across a surah boundary", () => {
    expect(free({ from: w(113, 4, 1), to: w(114, 3, 2) })).toEqual([]);
  });

  it("flags a jump to another surah with where the reciter was and went under continuous reading", () => {
    const start = w(78, 1, 1);
    const end = w(78, 6, 4);
    const tail = find(end).end - find(start).start;
    const away = index.phonemes.slice(find(w(79, 1, 1)).start, find(w(79, 3, 2)).end);
    const edits: Edit[] = [{ kind: "gap", at: tail, frames: 100 }, { kind: "ins", at: tail, text: away }];
    const jumped = (continuousReading: boolean) =>
      free({ from: start, to: end, edits, continuousReading }).filter((e) => e.errorClass === "jumped_passage");
    expect(jumped(true)).toMatchObject([{
      state: "confirmed", errorClass: "jumped_passage", location: w(79, 1, 1), jump: { from: end, to: w(79, 1, 1) },
    }]);
    expect(jumped(false)).toEqual([]);
  });

  it("flags a re-lock after losing the tracker's place that does not continue where the reciter was", () => {
    const base = syntheticFixture(index, { id: "c", from: w(78, 5, 1), to: w(78, 6, 4) });
    const lost: Edit[] = [{ kind: "noise", at: 0, length: 60, seed: 3 }, { kind: "del", at: 0, count: 99 }];
    const replay = (segments: { from: WordRef; to: WordRef; edits?: Edit[] }[], continuousReading: boolean) =>
      confirmed(replayChecked(index, { ...base, evidence: concat(segments) }, { phrases }, { phrases, policy: { continuousReading } }));
    const awaySegments = [
      { from: w(78, 5, 1), to: w(78, 6, 4) },
      { from: w(78, 6, 4), to: w(78, 6, 4), edits: lost },
      { from: w(78, 3, 1), to: w(78, 5, 2) },
    ];
    expect(replay(awaySegments, true).filter((e) => e.errorClass === "jumped_passage")).toMatchObject([{
      state: "confirmed", location: w(78, 3, 1), jump: { from: w(78, 6, 4), to: w(78, 3, 1) },
    }]);
    expect(replay(awaySegments, false).filter((e) => e.errorClass === "jumped_passage")).toEqual([]);
    const naturalSegments = [
      { from: w(113, 4, 1), to: w(113, 5, 5) },
      { from: w(113, 5, 5), to: w(113, 5, 5), edits: lost },
      { from: w(114, 1, 1), to: w(114, 3, 2) },
    ];
    expect(replay(naturalSegments, true).filter((e) => e.errorClass === "jumped_passage")).toEqual([]);
  });

  it("follows natural continuations under continuous reading: next surah and one or two ayahs back", () => {
    expect(free({ from: w(113, 4, 1), to: w(114, 3, 2), continuousReading: true })).toEqual([]);
    const start = w(78, 5, 1);
    const end = w(78, 6, 4);
    const tail = find(end).end - find(start).start;
    for (const [from, to] of [[w(78, 5, 1), w(78, 5, 3)], [w(78, 4, 1), w(78, 5, 3)]] as const) {
      const back = index.phonemes.slice(find(from).start, find(to).end);
      const edits: Edit[] = [{ kind: "gap", at: tail, frames: 100 }, { kind: "ins", at: tail, text: back }];
      expect(free({ from: start, to: end, edits, continuousReading: true })).toEqual([]);
    }
  });

  it("keeps an already-reported skip as skipped_passage under continuous reading", () => {
    const start = w(78, 1, 1);
    const end = w(78, 2, 3);
    const tail = find(end).end - find(start).start;
    const skip = index.phonemes.slice(find(w(78, 5, 1)).start, find(w(78, 7, 2)).end);
    const edits: Edit[] = [{ kind: "gap", at: tail, frames: 100 }, { kind: "ins", at: tail, text: skip }];
    const events = free({ from: start, to: end, edits, continuousReading: true });
    expect(events.filter((e) => e.errorClass === "jumped_passage")).toEqual([]);
    expect(events.some((e) => e.errorClass === "skipped_passage")).toBe(true);
  });

  it("does not flag a wrong first lock that moves to the right place under continuous reading", () => {
    const checker = createChecker(index, { phrases, policy: { continuousReading: true } });
    const a = syntheticFixture(index, { id: "a", from: w(26, 163, 1), to: w(26, 163, 3), chunkSize: 8 });
    const b = syntheticFixture(index, { id: "b", from: w(79, 1, 1), to: w(79, 3, 2), chunkSize: 8 });
    const lock = (start: WordRef, end: WordRef) => ({
      type: "position" as const, v: 1, timeMs: 0, referenceVersion: index.version, expected: end,
      observed: [{ word: end, span: { start, end }, confidence: 1, cost: 0, per: 0 }], state: "locked" as const,
    });
    const lost = { type: "position" as const, v: 1, timeMs: 0, referenceVersion: index.version, expected: null, observed: [], state: "lost" as const };
    const out: CheckerEvent[] = [];
    a.evidence.forEach((e, i) => out.push(...checker.push(e, i === 0 ? [lock(w(26, 163, 1), w(26, 163, 3))] : [])));
    b.evidence.forEach((e, i) => out.push(...checker.push(e, i === 0 ? [lost, lock(w(79, 1, 1), w(79, 3, 2))] : [])));
    out.push(...checker.end([]));
    expect(out.filter((e) => e.errorClass === "jumped_passage")).toEqual([]);
  });

  it("follows a move back two ayahs to the last word read under continuous reading", () => {
    const start = w(67, 10, 1);
    const end = w(67, 10, 11);
    const tail = find(end).end - find(start).start;
    const back = index.phonemes.slice(find(w(67, 8, 1)).start, find(end).end);
    const edits: Edit[] = [{ kind: "gap", at: tail, frames: 100 }, { kind: "ins", at: tail, text: back }];
    expect(free({ from: start, to: end, edits, continuousReading: true })).toEqual([]);
  });

  const lateSkipJump = () => {
    const start = w(43, 59, 1);
    const end = w(43, 59, 10);
    const tail = find(end).end - find(start).start;
    const away = index.phonemes.slice(find(w(79, 1, 1)).start, find(w(79, 3, 2)).end);
    const edits: Edit[] = [{ kind: "gap", at: tail, frames: 100 }, { kind: "ins", at: tail, text: away }];
    return replayChecked(index, syntheticFixture(index, { id: "late-skip", from: start, to: end, edits, chunkSize: 8 }), { phrases }, { phrases, policy: { continuousReading: true } });
  };

  it("reports a jump when a skip between the places is only suspected and ends uncertain", () => {
    const events = lateSkipJump();
    expect(events.filter((e) => e.errorClass === "jumped_passage")).toMatchObject([{
      state: "confirmed", location: w(79, 1, 1), jump: { from: w(43, 59, 10), to: w(79, 1, 1) },
    }]);
    const skips = events.filter((e) => e.errorClass === "skipped_passage");
    expect(skips.some((e) => e.state === "uncertain")).toBe(true);
    expect(skips.some((e) => e.state === "confirmed")).toBe(false);
  });

  it("reports the last word read at the old place as jump.from", () => {
    const jump = lateSkipJump().find((e) => e.errorClass === "jumped_passage");
    expect(jump?.jump?.from).toEqual(w(43, 59, 10));
  });

  it("does not raise a second skipped_passage when a later realignment overlaps an already-confirmed skip", () => {
    // Recite 22:1-22:3:8, then slip into mutashabih 22:8:9-13 (rhyming with 22:4:10-11) and continue with 22:9.
    const a = index.phonemes.slice(find(w(22, 1, 1)).start, find(w(22, 3, 8)).end);
    const b = index.phonemes.slice(find(w(22, 8, 9)).start, find(w(22, 9, 10)).end);
    const phones = [...(a + b)].map((ch, i) => ({ p: ch, start: i * 3, end: i * 3 + 1, conf: 0.96 }));
    const chunks = [];
    for (let i = 0; i < phones.length; i += 8) {
      chunks.push({ inventory: index.inventoryId, frameMs: 40, phonemes: phones.slice(i, i + 8) });
    }
    const events = confirmed(replayChecked(index, { id: "h22-skip", evidence: chunks } as any, { phrases }, { phrases }));
    const skips = events.filter((e) => e.errorClass === "skipped_passage");
    expect(skips.length).toBeLessThanOrEqual(1);
  });
});

describe("a lock the tracker reaches only at the end of the session", () => {
  it("still gets the recitation checked", () => {
    const start = w(94, 5, 1);
    const skip = find(w(94, 5, 2));
    const f = syntheticFixture(index, { id: "end-lock", from: start, to: w(94, 5, 4), edits: [{ kind: "del", at: skip.start - find(start).start, count: skip.end - skip.start }], chunkSize: 4 });
    const checker = createChecker(index, { phrases });
    const events: CheckerEvent[] = [];
    for (const e of f.evidence) events.push(...checker.push(e, []));
    const end = f.evidence.at(-1)!.phonemes.at(-1)!.end;
    const lock = {
      type: "position" as const, v: 1, timeMs: (end + 1) * 20, referenceVersion: index.version, state: "locked" as const, expected: w(94, 5, 4),
      observed: [{ word: w(94, 5, 4), span: { start, end: w(94, 5, 4) }, confidence: 0.4, cost: 0.1, per: 0.1 }],
    };
    events.push(...checker.end([lock]));
    expect(summary(confirmed(events))).toEqual(["confirmed omitted_word 94:5:2"]);
  });
});

describe("fast jump due alerts", () => {
  it("flags a skipped ayah or two-ayah jump as due within two words of the landing ayah", () => {
    const checkDueWord = (passFrom: WordRef, passTo: WordRef, skipFrom: WordRef, skipTo: WordRef) => {
      const base = find(passFrom).start;
      const s0 = find(skipFrom).start - base;
      const s1 = find(skipTo).end - base;
      const fx = syntheticFixture(index, {
        id: "fast-jump",
        from: passFrom,
        to: passTo,
        edits: [{ kind: "del", at: s0, count: s1 - s0 }],
        chunkSize: 4,
      });
      const tracker = createTracker(index, { mode: "memorization", passage: { from: passFrom, to: passTo } });
      const checker = createChecker(index, { passage: { from: passFrom, to: passTo } });
      let lastWord: WordRef | undefined;
      for (const raw of fx.evidence) {
        const ev = withPosteriors(index, raw);
        const pos = tracker.push(ev);
        for (const p of pos) if (p.type === "position" && p.state === "locked" && p.observed[0]) lastWord = p.observed[0].word;
        const chk = checker.push(ev, pos);
        const due = chk.find((c) => c.due && c.errorClass === "skipped_passage");
        if (due) return { location: due.location, atWord: lastWord };
      }
      return null;
    };
    const oneAyah = checkDueWord(w(13, 10, 1), w(13, 13, 5), w(13, 11, 1), w(13, 11, 35));
    expect(oneAyah?.location).toEqual(w(13, 11, 1));
    expect(oneAyah?.atWord?.ayah).toBe(12);
    expect(oneAyah?.atWord?.word).toBeLessThanOrEqual(2);

    const twoAyahs = checkDueWord(w(13, 10, 1), w(13, 14, 5), w(13, 11, 1), w(13, 12, 9));
    expect(twoAyahs?.location).toEqual(w(13, 11, 1));
    expect(twoAyahs?.atWord?.ayah).toBe(13);
    expect(twoAyahs?.atWord?.word).toBeLessThanOrEqual(3);
  });
});
