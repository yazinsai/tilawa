import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { HeadFrames, PosteriorFrames, createChecker, loadReferenceIndex } from "../src/index.js";
import type { CheckerEvent, MultiHeadPosteriors, ReferenceAsset, ReferenceAssetV3, WordRef } from "../src/index.js";
import { lexicalWords } from "../src/checker-lexical.js";
import { syntheticFixture, withPosteriors } from "../src/fixtures/index.js";
import type { Edit } from "../src/fixtures/index.js";

const atomicAsset: ReferenceAsset = {
  version: "case-ending-test",
  text: "synthetic",
  profile: {},
  inventory: { id: "case-ending-test", tokens: "كaنمuءiIUرهحلتذجعقAيبذغدصف" },
  ayahs: [
    // Attested alternate forms far outside the passage alignment window.
    {
      s: 1, a: 1,
      w: ["muminun", "tukadhdhibani", "rajulayni", "qala", "qali", "raghadi", "halim"],
      p: "مuءمiنUنaتuكaذiبAنiرaجuلaينiقAلAقAلIرaغaدIحaلIم",
      o: [0, 9, 19, 28, 32, 36, 42],
      iso: ["مuءمiنUن", "تuكaذiبAن", "رaجuلaين", "قAلA", "قAلI", "رaغaدI", "حaلIم"],
    },
    ...[2, 3, 4, 5].map((a) => ({ s: 1, a, w: ["halim", "kana"], p: "حaلIمكaنa", o: [0, 5], iso: ["حaلIم", "كaن"] })),
    {
      s: 1, a: 6,
      w: ["kana", "muminin", "rahim"],
      p: "كaنaمuءمiنIنaرaحIم",
      o: [0, 4, 13],
      iso: ["كaن", "مuءمiنIن", "رaحIم"],
    },
    {
      s: 1, a: 7,
      w: ["kana", "bimuminin", "tukadhdhibuna", "rajulani", "qalu", "fi", "raghadan", "adhabun", "yalamuna", "rahim"],
      p: "كaنaبiمuءمiنIنaتuكaذiبUنaرaجuلAنiقAلUفIرaغaدaنعaذAبuنيaعلaمUنaرaحIم",
      o: [0, 4, 15, 25, 33, 37, 39, 46, 53, 62],
      iso: ["كaن", "بiمuءمiنIن", "تuكaذiبUن", "رaجuلAن", "قAلU", "فI", "رaغaدA", "عaذAب", "يaعلaمUن", "رaحIم"],
    },
  ],
};

const atomicIndex = loadReferenceIndex(atomicAsset);
const ref = (surah: number, ayah: number, word: number): WordRef => ({ surah, ayah, word });
const wordOf = (idx: ReturnType<typeof loadReferenceIndex>, r: WordRef) =>
  idx.words.find((x) => x.surah === r.surah && x.ayah === r.ayah && x.word === r.word)!;

function buildInter1Rows(
  idx: ReturnType<typeof loadReferenceIndex>,
  chunk: ReturnType<typeof withPosteriors>,
  lag = 0,
): Map<number, Float64Array> {
  const p = chunk.posteriors!;
  const frames = new PosteriorFrames(idx.tokens.size);
  frames.append(p);
  const out = new Map<number, Float64Array>();
  for (let f = p.startFrame; f < p.startFrame + p.nFrames; f++) {
    out.set(f + lag, Float64Array.from(frames.row(f)));
  }
  return out;
}

interface SessionOpts {
  index?: ReturnType<typeof loadReferenceIndex>;
  from: WordRef;
  to: WordRef;
  said: Edit[];
  early?: Edit[];
  earlyLag?: number;
  odds?: Map<number, [string, number][]>;
  headsExtra?: (startFrame: number, nFrames: number) => Partial<MultiHeadPosteriors>;
}

function runSession(opts: SessionOpts): string[] {
  const idx = opts.index ?? atomicIndex;
  const V = idx.tokens.size + 1;
  const baseChunks = syntheticFixture(idx, { id: "case", from: opts.from, to: opts.to, edits: opts.said, chunkSize: 4 }).evidence;
  const earlyRows = new Map<number, Float64Array>();
  if (opts.early) {
    const eChunks = syntheticFixture(idx, { id: "case-early", from: opts.from, to: opts.to, edits: opts.early, chunkSize: 4 }).evidence;
    for (const ec of eChunks) {
      for (const [f, row] of buildInter1Rows(idx, withPosteriors(idx, ec), opts.earlyLag ?? 0)) {
        earlyRows.set(f, row);
      }
    }
  }
  const blankRow = new Float64Array(V).fill(-20);
  blankRow[0] = Math.log(1 - (V - 1) * Math.exp(-20));
  const checker = createChecker(idx, {
    passage: { from: opts.from, to: opts.to },
    policy: { confirm: { after: "next-word" } },
  });
  const events: CheckerEvent[] = [];
  let heard = 0;
  for (const c of baseChunks) {
    const at = heard;
    heard += c.phonemes.length;
    const chunk = withPosteriors(idx, c, (j) => opts.odds?.get(at + j));
    const p = chunk.posteriors!;
    if (opts.early || opts.headsExtra) {
      const inter1: number[] = [];
      if (opts.early) {
        for (let f = p.startFrame; f < p.startFrame + p.nFrames; f++) {
          inter1.push(...(earlyRows.get(f) ?? blankRow));
        }
      }
      chunk.heads = {
        startFrame: p.startFrame,
        nFrames: p.nFrames,
        vocab: V,
        ...(opts.early ? { inter1 } : {}),
        ...(opts.headsExtra ? opts.headsExtra(p.startFrame, p.nFrames) : {}),
      } satisfies MultiHeadPosteriors;
    }
    events.push(...checker.push(chunk, []));
  }
  events.push(...checker.end());
  return events
    .filter((e) => e.state === "confirmed")
    .map((e) => `${e.errorClass} ${e.location.ayah}:${e.location.word} ${e.observed}`);
}

describe("case-ending swaps", () => {
  const from6 = ref(1, 6, 1), to6 = ref(1, 6, 3);
  const vowel6 = atomicIndex.phonemes.indexOf("I", wordOf(atomicIndex, ref(1, 6, 2)).start) - wordOf(atomicIndex, from6).start;
  const from7 = ref(1, 7, 1), to7 = ref(1, 7, 10);
  const off7 = (r: WordRef, ch: string) => atomicIndex.phonemes.indexOf(ch, wordOf(atomicIndex, r).start) - wordOf(atomicIndex, from7).start;

  it("catches -īna -> -ūna when both heads hear it, and abstains without inter1 evidence", () => {
    const swap: Edit[] = [{ kind: "sub", at: vowel6, to: "U" }];
    // Without inter1 (final-head-only model like legacy v2), case-ending swaps stay off.
    expect(runSession({ from: from6, to: to6, said: swap })).toEqual([]);
    // With inter1 agreeing, the dual-head gate confirms the swap.
    expect(runSession({ from: from6, to: to6, said: swap, early: swap }))
      .toEqual(["wrong_word 6:2 مuءمiنUنa"]);
  });

  it("catches -īna -> -ūna when only inter1 hears it, including with 3-frame inter1 lag", () => {
    const odds = new Map<number, [string, number][]>([[vowel6, [["I", 0.85], ["U", 0.1]]]]);
    const swap: Edit[] = [{ kind: "sub", at: vowel6, to: "U" }];
    expect(runSession({ from: from6, to: to6, said: [], early: swap, odds }))
      .toEqual(["wrong_word 6:2 مuءمiنUنa"]);
    expect(runSession({ from: from6, to: to6, said: [], early: swap, earlyLag: 3, odds }))
      .toEqual(["wrong_word 6:2 مuءمiنUنa"]);
  });

  it("catches proclitic-prefixed -īna -> -ūna when only the bare stem is attested", () => {
    const at = off7(ref(1, 7, 2), "I");
    const swap: Edit[] = [{ kind: "sub", at, to: "U" }];
    expect(runSession({ from: from7, to: to7, said: swap, early: swap }))
      .toEqual(["wrong_word 7:2 بiمuءمiنUنa"]);
  });

  it("catches plural-to-dual -ūna -> -āni and dual -āni -> -ayni, and excludes word-final long vowels", () => {
    const atPl = off7(ref(1, 7, 3), "U");
    const plSwap: Edit[] = [{ kind: "sub", at: atPl, to: "A" }, { kind: "sub", at: atPl + 2, to: "i" }];
    expect(runSession({ from: from7, to: to7, said: plSwap, early: plSwap }))
      .toEqual(["wrong_word 7:3 تuكaذiبAنi"]);

    const atDual = off7(ref(1, 7, 4), "A");
    const dualSwap: Edit[] = [{ kind: "sub", at: atDual, to: "a" }, { kind: "ins", at: atDual + 1, text: "ي" }];
    expect(runSession({ from: from7, to: to7, said: dualSwap, early: dualSwap }))
      .toEqual(["wrong_word 7:4 رaجuلaينi"]);

    // Word-final long vowels (قAلU -> قAلA/قAلI) have no trailing ن to anchor against inter1 lag and stay excluded.
    const atFinal = off7(ref(1, 7, 5), "U");
    const finalA: Edit[] = [{ kind: "sub", at: atFinal, to: "A" }];
    expect(runSession({ from: from7, to: to7, said: finalA, early: finalA })).toEqual([]);
    const finalI: Edit[] = [{ kind: "sub", at: atFinal, to: "I" }];
    expect(runSession({ from: from7, to: to7, said: finalI, early: finalI })).toEqual([]);
  });

  it("does not leak a following word's long vowel into clean recitation", () => {
    // 1:7:5 قAلU is followed immediately by 1:7:6 فI; clean recitation with 0-lag inter1 must stay silent.
    expect(runSession({ from: from7, to: to7, said: [], early: [] })).toEqual([]);
  });

  it("accepts legitimate waqf forms: sukun, dropped tanwin, and -ā for tanwin fath", () => {
    // Sukun on -īna (drop final 'a') and on dual -āni (drop final 'i').
    const del6: Edit[] = [{ kind: "del", at: vowel6 + 2, count: 1 }];
    expect(runSession({ from: from6, to: to6, said: del6, early: del6 })).toEqual([]);
    const dualEnd = wordOf(atomicIndex, ref(1, 7, 4)).end - 1 - wordOf(atomicIndex, from7).start;
    const delDual: Edit[] = [{ kind: "del", at: dualEnd, count: 1 }];
    expect(runSession({ from: from7, to: to7, said: delDual, early: delDual })).toEqual([]);

    // Tanwin fath (رaغaدaن) paused as -ā (رaغaدA), even though رaغaدI is attested.
    const raghStart = wordOf(atomicIndex, ref(1, 7, 7)).start - wordOf(atomicIndex, from7).start;
    const raghWaqf: Edit[] = [{ kind: "del", at: raghStart + 4, count: 2 }, { kind: "ins", at: raghStart + 4, text: "A" }];
    expect(runSession({ from: from7, to: to7, said: raghWaqf, early: raghWaqf })).toEqual([]);

    // Dropped tanwin (عaذAبuن -> عaذAب).
    const adhabStart = wordOf(atomicIndex, ref(1, 7, 8)).start - wordOf(atomicIndex, from7).start;
    const adhabWaqf: Edit[] = [{ kind: "del", at: adhabStart + 4, count: 2 }];
    expect(runSession({ from: from7, to: to7, said: adhabWaqf, early: adhabWaqf })).toEqual([]);
  });

  it("abstains on self-correction when the reciter repeats the written ending", () => {
    const w6 = wordOf(atomicIndex, ref(1, 6, 2));
    const base6 = wordOf(atomicIndex, from6).start;
    const selfCorr: Edit[] = [
      { kind: "sub", at: vowel6, to: "U" },
      { kind: "repeat", from: w6.start - base6, to: w6.end - base6 },
    ];
    expect(runSession({ from: from6, to: to6, said: selfCorr, early: selfCorr })).toEqual([]);
  });

  it("abstains on unattested swaps, strong final-head contradiction, and non-speech/high-uncertainty spans", () => {
    // يaعلaمUنa -> *يaعلaمIنa is not attested.
    const atUnatt = off7(ref(1, 7, 9), "U");
    const unatt: Edit[] = [{ kind: "sub", at: atUnatt, to: "I" }];
    expect(runSession({ from: from7, to: to7, said: unatt, early: unatt })).toEqual([]);

    const swap: Edit[] = [{ kind: "sub", at: vowel6, to: "U" }];
    // Final head strongly backs written I (~99.9%) -> llrFinal < -CASE_FINAL_FLOOR -> abstain.
    const strongWritten = new Map<number, [string, number][]>([[vowel6, [["I", 0.999], ["U", 0.0001]]]]);
    expect(runSession({ from: from6, to: to6, said: [], early: swap, odds: strongWritten })).toEqual([]);

    // Non-speech frames (cough/bump) block inter1 override.
    const weakWritten = new Map<number, [string, number][]>([[vowel6, [["I", 0.85], ["U", 0.1]]]]);
    expect(runSession({
      from: from6, to: to6, said: [], early: swap, odds: weakWritten,
      headsExtra: (sf, nf) => ({
        aux: {
          startFrame: 2 * sf,
          nFrames: 2 * nf,
          speechState: Array.from({ length: 2 * nf }, () => [0.05, 0.1, 0.85]).flat(),
        },
      }),
    })).toEqual([]);

    // Extreme uncertainty (near-zero conf and SNR) blocks inter1 override.
    expect(runSession({
      from: from6, to: to6, said: [], early: swap, odds: weakWritten,
      headsExtra: (sf, nf) => ({
        snr: Array(nf).fill(0),
        aux: {
          startFrame: 2 * sf,
          nFrames: 2 * nf,
          conf: Array(2 * nf).fill(0.05),
        },
      }),
    })).toEqual([]);
  });

  it("supports legacy ref-v2 double-madd spellings for -ūna/-īna and dual -āni/-ayni when inter1 is present", () => {
    const legacyAsset: ReferenceAsset = {
      version: "case-ending-v2-test",
      text: "synthetic",
      profile: {},
      inventory: { id: "case-ending-v2-test", tokens: "كَنمُءِۦۥرهحلجَاي" },
      ayahs: [
        {
          s: 1, a: 1,
          w: ["muminun", "rajulayni", "halim"],
          p: "مُءمِنُۥۥنَرَجُلَينِحَلِۦۦم",
          o: [0, 11, 20],
          iso: ["مُءمِنُۥۥن", "رَجُلَين", "حَلِۦۦم"],
        },
        ...[2, 3, 4, 5].map((a) => ({ s: 1, a, w: ["halim", "kana"], p: "حَلِۦۦمكَنَ", o: [0, 7], iso: ["حَلِۦۦم", "كَن"] })),
        {
          s: 1, a: 6,
          w: ["kana", "muminin", "rajulani", "rahim"],
          p: "كَنَمُءمِنِۦۦنَرَجُلَاانِرَحِۦۦم",
          o: [0, 4, 15, 25],
          iso: ["كَن", "مُءمِنِۦۦن", "رَجُلَاان", "رَحِۦۦم"],
        },
      ],
    };
    const v2Idx = loadReferenceIndex(legacyAsset);
    const f = ref(1, 6, 1), t = ref(1, 6, 4);
    const baseStart = wordOf(v2Idx, f).start;
    const iAt = v2Idx.phonemes.indexOf("ِۦۦ", wordOf(v2Idx, ref(1, 6, 2)).start) - baseStart;
    const plEdit: Edit[] = [
      { kind: "sub", at: iAt, to: "ُ" },
      { kind: "sub", at: iAt + 1, to: "ۥ" },
      { kind: "sub", at: iAt + 2, to: "ۥ" },
    ];
    expect(runSession({ index: v2Idx, from: f, to: t, said: plEdit })).toEqual([]);
    expect(runSession({ index: v2Idx, from: f, to: t, said: plEdit, early: plEdit }))
      .toEqual(["wrong_word 6:2 مُءمِنُۥۥنَ"]);

    const aAt = v2Idx.phonemes.indexOf("َاان", wordOf(v2Idx, ref(1, 6, 3)).start) - baseStart;
    const dualEdit: Edit[] = [
      { kind: "sub", at: aAt + 1, to: "ي" },
      { kind: "del", at: aAt + 2, count: 1 },
    ];
    expect(runSession({ index: v2Idx, from: f, to: t, said: dualEdit, early: dualEdit }))
      .toEqual(["wrong_word 6:3 رَجُلَينِ"]);

    // Waqf (dropping trailing short vowel) stays clean.
    const waqfEdit: Edit[] = [{ kind: "del", at: iAt + 4, count: 1 }];
    expect(runSession({ index: v2Idx, from: f, to: t, said: waqfEdit, early: waqfEdit })).toEqual([]);
  });

  it("matches real ref-v3 words for attested swaps while excluding word-final long vowels and non-inflectional -āna/-ayna", () => {
    const refV3 = JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3;
    const idx = loadReferenceIndex(refV3);
    const lex = lexicalWords(idx);
    const wiOf = (s: number, a: number, w: number) => idx.words.findIndex((x) => x.surah === s && x.ayah === a && x.word === w);

    // 26:139:10 مُّؤْمِنِينَ -> مuءمiنUن (with symmetric waqf and wasl forms)
    const muminin = lex.caseEndingSwaps(wiOf(26, 139, 10));
    expect(muminin?.written).toContain("مuءمiنIن");
    expect(muminin?.written).toContain("مuءمiنIنa");
    expect(muminin?.swaps.find((s) => s.observed === "مuءمiنUن")?.forms).toEqual(["مuءمiنUن", "مuءمiنUنa"]);

    // 2:8:8 بِمُؤْمِنِينَ (proclitic-prefixed) -> بِمُؤْمِنُونَ
    const biMuminin = idx.words.findIndex((_, i) => idx.wordText?.[i] === "بِمُؤْمِنِينَ");
    expect(lex.caseEndingSwaps(biMuminin)?.swaps.some((s) => s.observed.endsWith("Uن"))).toBe(true);

    // 5:23:2 رَجُلَانِ -> رَجُلَيْنِ
    const rajulani = lex.caseEndingSwaps(wiOf(5, 23, 2));
    expect(rajulani?.swaps.some((s) => s.observed === "رaجuلaينi")).toBe(true);

    // 55:13:4 تُكَذِّبَانِ -> تُكَذِّبُونَ
    const tukadh = idx.words.findIndex((x) => x.surah === 55 && x.ayah === 13 && idx.wordText?.[idx.words.indexOf(x)]?.includes("تُكَذِّبَانِ"));
    expect(lex.caseEndingSwaps(tukadh)?.swaps.some((s) => s.observed.endsWith("Uن"))).toBe(true);

    // Unattested verb يَعْلَمُونَ must not propose *يَعْلَمِينَ.
    const yalamuna = idx.words.findIndex((_, i) => idx.wordText?.[i] === "يَعْلَمُونَ");
    expect(lex.caseEndingSwaps(yalamuna)?.swaps.some((s) => s.observed.includes("Iن")) ?? false).toBe(false);

    // Word-final long vowels (79:46:3 يَرَوْنَهَا, 2:11:5 قَالُوٓا۟) stay excluded.
    expect(lex.caseEndingSwaps(wiOf(79, 46, 3))).toBeNull();
    const qalu = idx.words.findIndex((_, i) => idx.wordText?.[i] === "قَالُوا۟");
    expect(lex.caseEndingSwaps(qalu)).toBeNull();

    // Non-inflectional -āna (مَكَانَ, أَكُونَ -> *أَكَانِ) stay excluded.
    const akuna = idx.words.findIndex((_, i) => idx.wordText?.[i] === "أَكُونَ");
    expect(lex.caseEndingSwaps(akuna)?.swaps.some((s) => s.observed.includes("Aن")) ?? false).toBe(false);
  });

  it("catches attested imperfect-verb prefix swaps (13:16:26 تَسْتَوِي -> يَسْتَوِي) with both heads or inter1 alone", () => {
    const refV3 = JSON.parse(readFileSync(new URL("../assets/ref-v3.json", import.meta.url), "utf8")) as ReferenceAssetV3;
    const idx = loadReferenceIndex(refV3);
    const from = ref(13, 16, 24), to = ref(13, 16, 28);
    const target = ref(13, 16, 26);
    const at = wordOf(idx, target).start - wordOf(idx, from).start;
    const swap: Edit[] = [{ kind: "sub", at, to: "ي" }];
    // Clean recitation stays quiet.
    expect(runSession({ index: idx, from, to, said: [], early: [] })).toEqual([]);
    // Without inter1, stays off.
    expect(runSession({ index: idx, from, to, said: swap })).toEqual([]);
    // With both heads hearing يَسْتَوِي, confirmed wrong_word.
    expect(runSession({ index: idx, from, to, said: swap, early: swap }))
      .toEqual(["wrong_word 16:26 يaستaوi"]);
    // Even when the final head auto-corrects to تَسْتَوِي, a strong inter1 catches يَسْتَوِي.
    const odds = new Map<number, [string, number][]>([[at, [["ت", 0.85], ["ي", 0.1]]]]);
    expect(runSession({ index: idx, from, to, said: [], early: swap, odds }))
      .toEqual(["wrong_word 16:26 يaستaوi"]);
  });
});

describe("HeadFrames.inter1Nll cache", () => {
  it("invalidates cached NLL on dropBefore and frame overwrite", () => {
    const heads = new HeadFrames();
    const rowA = [Math.log(0.1), Math.log(0.85), Math.log(0.05)];
    const rowB = [Math.log(0.1), Math.log(0.05), Math.log(0.85)];
    heads.append({ startFrame: 0, nFrames: 2, vocab: 3, inter1: [...rowA, ...rowA] });
    const first = heads.inter1Nll([1], 0, 2);
    expect(first).not.toBeNull();
    expect(heads.inter1Nll([1], 0, 2)).toBe(first);

    // Overwriting a frame inside [0, 2) must recompute.
    heads.append({ startFrame: 0, nFrames: 2, vocab: 3, inter1: [...rowB, ...rowB] });
    const overwritten = heads.inter1Nll([1], 0, 2);
    expect(overwritten).not.toBeNull();
    expect(overwritten!).toBeGreaterThan(first! + 2);

    // Dropping frame 0 must make [0, 2) return null rather than stale cache.
    heads.dropBefore(1);
    expect(heads.inter1Nll([1], 0, 2)).toBeNull();
  });
});
