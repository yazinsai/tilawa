import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createChecker, createPassageHold, createTracker, loadReferenceIndex } from "../src/index.js";
import type { CheckerEvent, DecodedPhoneme, EngineEvent, PhonemeEvidence, PhraseAsset, PositionEvent, ReferenceAssetV6, WordRef } from "../src/index.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const phrases = JSON.parse(readFileSync(new URL("../assets/phrases-v1.json", import.meta.url), "utf8")) as PhraseAsset;

type Ayahs = [surah: number, from: number, to: number];
const inAyahs = ([surah, from, to]: Ayahs) => index.words.filter((x) => x.surah === surah && x.ayah >= from && x.ayah <= to);
const textOf = (a: Ayahs) => inAyahs(a).map((x) => index.phonemes.slice(x.start, x.end)).join("");

/** Recites the parts one after another to a session declared on `passage`, as the SDK runs one. */
function recite(passage: Ayahs, parts: (Ayahs | string)[], chunk = 8) {
  const ayahs = inAyahs(passage);
  const declared = { from: ayahs[0] as WordRef, to: ayahs.at(-1) as WordRef };
  const tracker = createTracker(index, { mode: "memorization", phrases, passage: declared });
  const checker = createChecker(index, { phrases, passage: declared });
  const hold = createPassageHold(index, declared);
  const starts: number[] = [];
  let said = "";
  for (const part of parts) {
    starts.push(said.length);
    said += typeof part === "string" ? part : textOf(part);
  }
  const heard: DecodedPhoneme[] = [...said].map((p, i) => ({ p, start: i * 2, end: i * 2, conf: 1 }));
  const events: { at: number; e: EngineEvent }[] = [];
  const show = (at: number, out: EngineEvent[]) => {
    events.push(...hold.show(out).map((e) => ({ at, e })));
    tracker.awaitReturn(hold.home());
  };
  for (let i = 0; i < heard.length; i += chunk) {
    const phonemes = heard.slice(i, i + chunk);
    const evidence: PhonemeEvidence = { inventory: index.inventoryId, frameMs: 40, phonemes };
    const moved = tracker.push(evidence);
    const found = checker.push(evidence, moved);
    hold.hear(evidence);
    show(i + phonemes.length, [...moved, ...found]);
  }
  const moved = tracker.end();
  show(heard.length, [...moved, ...checker.end(moved)]);
  const positions = events.filter((x): x is { at: number; e: PositionEvent } => x.e.type === "position");
  return {
    starts,
    positions,
    shown: positions.filter(({ e }) => e.state === "locked").map(({ at, e }) => ({ at, ...e.observed[0].word })),
    aways: positions.filter(({ e }) => e.away),
    checks: events.flatMap(({ e }) => (e.type === "checker" ? [e as CheckerEvent] : [])),
  };
}
const within = (w: WordRef, [surah, from, to]: Ayahs) => w.surah === surah && w.ayah >= from && w.ayah <= to;
const lastOf = (a: Ayahs) => {
  const { surah, ayah, word } = inAyahs(a).at(-1)!;
  return { surah, ayah, word };
};

describe("a slip into another surah", () => {
  for (const [home, stray, back] of [
    [[18, 60, 63], [67, 2, 3], [18, 64, 66]],
    [[36, 13, 16], [2, 255, 255], [36, 17, 19]],
    [[78, 1, 10], [56, 10, 16], [78, 11, 16]],
  ] as Ayahs[][]) {
    for (const chunk of [1, 8, 32]) {
      it(`${home[0]} -> ${stray[0]} keeps the place, then follows the return (chunks of ${chunk})`, () => {
        const r = recite([home[0], home[1], home[2] + 20], [home, stray, back], chunk);
        expect(r.shown.filter((w) => w.surah !== home[0])).toEqual([]);
        expect(r.aways).toHaveLength(1);
        expect(r.aways[0].e.away).toMatchObject({ surah: stray[0] });
        const returned = r.shown.find((w) => w.at > r.starts[2] && within(w, back))!;
        expect(returned.at - r.starts[2]).toBeLessThanOrEqual(24 + chunk);
        expect(r.positions.at(-1)!.e).toMatchObject({ state: "locked", expected: lastOf(back) });
        expect(r.checks.filter((e) => e.state === "confirmed" && e.location.surah !== home[0])).toEqual([]);
      });
    }
  }

  it("shows dark again the words lit before the slip was noticed", () => {
    const { aways } = recite([18, 60, 80], [[18, 60, 63], [67, 2, 3], [18, 64, 66]]);
    const { observed, withdrawn = [] } = aways[0].e;
    for (const w of withdrawn) expect([w.ayah, w.word] > [observed[0].word.ayah, observed[0].word.word]).toBe(true);
  });
});

describe("a skip ahead", () => {
  it("keeps the place, reports what was skipped, and follows the correction", () => {
    const r = recite([67, 1, 30], [[67, 1, 5], [67, 12, 14], [67, 6, 8]]);
    expect(r.shown.filter((w) => w.ayah > 8)).toEqual([]);
    expect(r.aways).toHaveLength(1);
    expect(r.positions.at(-1)!.e.observed[0].word).toEqual(lastOf([67, 8, 8]));
  });

  it("holds on one ayah left out and still reports it", () => {
    const r = recite([67, 1, 30], [[67, 1, 5], [67, 7, 10]]);
    expect(r.shown.filter((w) => w.ayah > 6)).toEqual([]);
    expect(r.checks.some((e) => e.errorClass === "skipped_passage" && e.location.ayah === 6)).toBe(true);
  });

  it("does not take reading on from there for having read what was skipped", () => {
    const r = recite([78, 1, 40], [[78, 1, 8], [78, 11, 30]]);
    expect(r.shown.filter((w) => w.ayah > 9)).toEqual([]);
  });
});

describe("words the tracker shows before it notices a jump", () => {
  for (const chunk of [1, 8, 32]) {
    it(`do not hide a skip of two words (chunks of ${chunk})`, () => {
      const r = recite([78, 1, 40], [[78, 1, 6], [78, 8, 12]], chunk);
      expect(r.shown.filter((w) => w.ayah > 7)).toEqual([]);
      expect(r.aways[0].e.observed[0].word).toEqual(lastOf([78, 6, 6]));
    });

    it(`do not finish a passage (chunks of ${chunk})`, () => {
      const cut = inAyahs([67, 1, 4]).filter((w) => w.ayah < 4 || w.word <= 8).map((w) => index.phonemes.slice(w.start, w.end)).join("");
      const r = recite([67, 1, 4], [cut, [18, 60, 62]], chunk);
      expect(r.shown.filter((w) => w.surah !== 67)).toEqual([]);
      expect(r.aways).toHaveLength(1);
    });

    it(`do not move the place left (chunks of ${chunk})`, () => {
      const { aways } = recite([67, 1, 15], [[67, 1, 3], [67, 6, 6]], chunk);
      expect(aways[0].e.observed[0].word).toEqual(lastOf([67, 3, 3]));
    });
  }
});

describe("a slip whose first sounds fit the passage", () => {
  for (const [passage, upTo, stray] of [
    [[97, 1, 5], [97, 4, 7], [45, 15, 16]],
    [[41, 50, 54], [41, 51, 1], [15, 88, 90]],
    [[36, 82, 83], [36, 82, 8], [13, 29, 30]],
  ] as [Ayahs, [number, number, number], Ayahs][]) {
    it(`${upTo.join(":")} -> ${stray[0]} keeps the place`, () => {
      const read = inAyahs(passage).filter((w) => w.ayah < upTo[1] || (w.ayah === upTo[1] && w.word <= upTo[2]));
      const r = recite(passage, [read.map((w) => index.phonemes.slice(w.start, w.end)).join(""), stray]);
      expect(r.shown.filter((w) => w.surah !== passage[0])).toEqual([]);
      expect(r.aways[0].e.observed[0].word).toEqual({ surah: upTo[0], ayah: upTo[1], word: upTo[2] });
    });
  }
});

describe("edges of a slip", () => {
  const upTo = (passage: Ayahs, ayah: number, word: number) =>
    inAyahs(passage).filter((w) => w.ayah < ayah || (w.ayah === ayah && w.word <= word)).map((w) => index.phonemes.slice(w.start, w.end)).join("");
  const rest = (passage: Ayahs, ayah: number, word: number) =>
    inAyahs(passage).filter((w) => w.ayah > ayah || (w.ayah === ayah && w.word > word)).map((w) => index.phonemes.slice(w.start, w.end)).join("");

  for (const chunk of [1, 8, 32]) {
    it(`a step back it only resembled does not finish the passage (chunks of ${chunk})`, () => {
      const r = recite([18, 1, 5], [upTo([18, 1, 5], 5, 14), [2, 160, 161]], chunk);
      expect(r.shown.filter((w) => w.surah !== 18)).toEqual([]);
    });

    it(`two words left out of a short passage (chunks of ${chunk})`, () => {
      const r = recite([112, 1, 4], [[112, 1, 2], rest([112, 3, 4], 3, 2)], chunk);
      expect(r.aways).toHaveLength(1);
      expect(r.shown.filter((w) => w.ayah > 3)).toEqual([]);
    });

    it(`a return to the passage's last two short words (chunks of ${chunk})`, () => {
      const r = recite([3, 4, 5], [upTo([3, 4, 5], 5, 9), [18, 60, 60], rest([3, 4, 5], 5, 9)], chunk);
      expect(r.shown.at(-1)).toMatchObject(lastOf([3, 5, 5]));
      expect(r.positions.at(-1)!.e.away).toBeUndefined();
    });

    it(`a slip that opens with the passage's next word (chunks of ${chunk})`, () => {
      const r = recite([18, 1, 5], [upTo([18, 1, 5], 5, 15), [2, 160, 162]], chunk);
      expect(r.shown.filter((w) => w.surah !== 18)).toEqual([]);
    });

    it(`a return to the passage's last word alone, the Quran's too (chunks of ${chunk})`, () => {
      for (const [passage, ayah, word, stray] of [[[112, 1, 4], 4, 4, [67, 2, 2]], [[114, 1, 6], 6, 2, [18, 60, 60]]] as [Ayahs, number, number, Ayahs][]) {
        const r = recite(passage, [upTo(passage, ayah, word), stray, rest(passage, ayah, word)], chunk);
        expect(r.positions.at(-1)!.e.away).toBeUndefined();
        expect(r.shown.at(-1)).toMatchObject(lastOf(passage));
      }
    });

    it(`every word shown past the place left is withdrawn (chunks of ${chunk})`, () => {
      const r = recite([20, 24, 25], [upTo([20, 24, 25], 25, 3), [18, 60, 60]], chunk);
      const left = r.aways[0].e;
      expect(left.observed[0].word).toEqual({ surah: 20, ayah: 25, word: 3 });
      if (r.shown.some((w) => w.ayah === 25 && w.word === 4)) expect(left.withdrawn).toContainEqual({ surah: 20, ayah: 25, word: 4 });
    });
  }
});

describe("the passage's opening", () => {
  it("is enough to hold a short passage", () => {
    const r = recite([112, 1, 2], [[112, 1, 1], [67, 2, 3]]);
    expect(r.shown.filter((w) => w.surah !== 112)).toEqual([]);
  });

  it("holds a skip after the first few words", () => {
    const r = recite([36, 1, 5], [[36, 1, 2], [36, 4, 5]]);
    expect(r.shown.filter((w) => w.ayah > 3)).toEqual([]);
  });

  it("does not hold a reader who began elsewhere with the same words", () => {
    const r = recite([18, 1, 10], [[1, 1, 7]]);
    expect(r.positions.at(-1)!.e.observed[0].word).toEqual(lastOf([1, 7, 7]));
  });
});

describe("what is followed", () => {
  it("reading in order, with no hold, through refrains and look-alikes", () => {
    for (const a of [[55, 1, 30], [26, 105, 130], [2, 1, 20], [1, 1, 7]] as Ayahs[]) {
      const r = recite(a, [a]);
      expect(r.aways).toEqual([]);
      expect(r.positions.at(-1)!.e.observed[0].word).toEqual(lastOf(a));
    }
  });

  it("one word left out", () => {
    const words = inAyahs([67, 1, 8]);
    const out = words.findIndex((w) => w.ayah === 3 && w.word === 5);
    const text = words.filter((_, i) => i !== out).map((w) => index.phonemes.slice(w.start, w.end)).join("");
    const r = recite([67, 1, 30], [text]);
    expect(r.aways).toEqual([]);
    expect(r.positions.at(-1)!.e.observed[0].word).toEqual(lastOf([67, 8, 8]));
  });

  for (const [surah, ayah, word, other] of [[26, 124, 5, 142], [26, 106, 5, 124]]) {
    it(`${surah}:${ayah} with the name from ${surah}:${other}, then read on`, () => {
      const wrong = inAyahs([surah, other, other])[word - 1];
      const text = inAyahs([surah, ayah, ayah + 3]).map((w) => (w.ayah === ayah && w.word === word ? wrong : w)).map((w) => index.phonemes.slice(w.start, w.end)).join("");
      const r = recite([surah, ayah, ayah + 10], [text]);
      expect(r.aways).toEqual([]);
      expect(r.shown.filter((w) => w.ayah > ayah + 3)).toEqual([]);
      expect(r.positions.at(-1)!.e.observed[0].word).toEqual(lastOf([surah, ayah + 3, ayah + 3]));
    });
  }

  it("a word said unclearly", () => {
    const text = inAyahs([41, 30, 34]).map((w) => (w.ayah === 32 && w.word === 1 ? "نز" : w.ayah === 32 && w.word === 2 ? "" : index.phonemes.slice(w.start, w.end))).join("");
    const r = recite([41, 30, 40], [text]);
    expect(r.aways).toEqual([]);
    expect(r.positions.at(-1)!.e.observed[0].word).toEqual(lastOf([41, 34, 34]));
  });

  it("going back to repeat", () => {
    const r = recite([67, 1, 30], [[67, 1, 8], [67, 2, 4], [67, 5, 12]]);
    expect(r.aways).toEqual([]);
    expect(r.shown.some((w) => w.at > r.starts[1] && w.at <= r.starts[2] && within(w, [67, 2, 4]))).toBe(true);
    expect(r.positions.at(-1)!.e.observed[0].word).toEqual(lastOf([67, 12, 12]));
  });

  it("going on from a repeat to a place already read", () => {
    const r = recite([67, 1, 30], [[67, 1, 8], [67, 2, 3], [67, 7, 10]]);
    expect(r.aways).toEqual([]);
    expect(r.positions.at(-1)!.e.observed[0].word).toEqual(lastOf([67, 10, 10]));
  });

  it("reading on past the passage, and anywhere once it is read", () => {
    const on = recite([36, 1, 6], [[36, 1, 14]]);
    expect(on.positions.at(-1)!.e.observed[0].word).toEqual(lastOf([36, 14, 14]));
    const next = recite([1, 1, 7], [[1, 1, 7], [67, 1, 3]]);
    expect(next.positions.at(-1)!.e.observed[0].word).toEqual(lastOf([67, 3, 3]));
  });

  it("a take that starts off the passage", () => {
    const r = recite([2, 1, 5], [[2, 255, 255]]);
    expect(r.positions.at(-1)!.e.observed[0].word).toEqual(lastOf([2, 255, 255]));
  });
});
