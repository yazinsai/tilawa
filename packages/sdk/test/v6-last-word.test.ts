import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PosteriorFrames, loadReferenceIndex } from "@tilawa/core";
import type { CheckerEvent, ReferenceAssetV6 } from "@tilawa/core";
import { refineV6TimelineFromPosteriorFrames, vetSingleV6MemorizationEvent } from "../src/v6-session.js";
import type { V6TimelineNode } from "../src/v6-session.js";

const index = loadReferenceIndex(JSON.parse(readFileSync(new URL("../../core/assets/ref-v6-45.json", import.meta.url), "utf8")) as ReferenceAssetV6);
const tokenToId = new Map([...index.tokens].map((t, i) => [t, i + 1]));
const at = (s: number, a: number, w: number) => index.words.findIndex((x) => x.surah === s && x.ayah === a && x.word === w);

/**
 * 112:1 with its third word said again in place of the last one. The tracker locks the last word on what it hears,
 * 40 ms before it goes back to the third.
 */
function take() {
  const pf = new PosteriorFrames(index.tokens.size + 1);
  const ids: number[] = [0, 0], raw: V6TimelineNode[] = [];
  const lock = (wi: number, t10: number) => {
    const { surah, ayah, word } = index.words[wi];
    raw.push({ wi, t10, start10: t10 - 60, end10: t10 + 10, ref: { surah, ayah, word }, aligned: false });
  };
  const said = [1, 2, 3, 3].map((w) => at(112, 1, w));
  let from = 0;
  for (const [i, wi] of said.entries()) {
    from = ids.length;
    for (const p of index.phonemes.slice(index.words[wi].start, index.words[wi].end)) ids.push(tokenToId.get(p)!, 0, 0);
    if (i === 3) lock(at(112, 1, 4), (from + 2) * 4);
    lock(wi, (from + 3) * 4);
  }
  ids.push(0, 0);
  pf.append({ k: 1, startFrame: 0, nFrames: ids.length, ids, probs: ids.map(() => 0.98) });
  const line = (joinSeams: boolean) => refineV6TimelineFromPosteriorFrames(pf, raw, index, tokenToId, { shift10ms: 0, joinSeams });
  return { pf, from10: from * 4, end10: ids.length * 4, line };
}

/** The verdict on 112:1:4, and the span the verifier was asked about. The verifier here always agrees with the checker. */
async function vet(own: boolean) {
  const { pf, end10, line } = take();
  const timeline = line(true);
  const asked: { start10ms: number; end10ms: number }[] = [];
  const wordSpanByWi = new Map<number, { node: V6TimelineNode; idx: number }[]>();
  timeline.forEach((node, idx) => wordSpanByWi.set(node.wi, [...(wordSpanByWi.get(node.wi) ?? []), { node, idx }]));
  const verifier = {
    verifyCandidate: async (span: { start10ms: number; end10ms: number }) => {
      asked.push(span);
      return [{ errorClass: "wrong_word", gate: { state: "confirmed" }, features: { verifierLlr: 9 } }];
    },
  };
  const ev = { type: "checker", errorClass: "wrong_word", state: "confirmed", location: { surah: 112, ayah: 1, word: 4 }, confidence: 0.95, timeMs: end10 * 10 };
  const vad = Math.ceil(end10 / 2);
  const res = await vetSingleV6MemorizationEvent({
    ev: ev as unknown as CheckerEvent, timeline, wordSpanByWi, vad20: new Float32Array(vad * 4).fill(0.25), total20: vad,
    cmvn: {} as never, verifier: verifier as never, index, wordMap: new Map([["112:1:4", at(112, 1, 4)]]), gateCfg: {} as never,
    declaredMode: true, pf, tokenToId, shift10ms: 0, minWi: at(112, 1, 1), maxWi: at(112, 1, 4),
    ...(own && { ownChunks: () => line(false) }),
  });
  return { ...res, asked };
}

describe("the last word of a take, said as an earlier word", () => {
  it("is left out of the joined timeline, and kept by its own chunk", () => {
    const { line } = take();
    const last = at(112, 1, 4);
    expect(line(true).some((n) => n.wi === last)).toBe(false);
    expect(line(false).some((n) => n.wi === last)).toBe(true);
  });

  it("is checked where its own chunk heard it", async () => {
    const { from10 } = take();
    const { keep, asked } = await vet(true);
    expect(keep).toBe(true);
    expect(asked).toHaveLength(1);
    expect(asked[0].end10ms).toBeGreaterThan(from10);
  });

  it("has no verdict without judgeLastWord", async () => {
    expect(await vet(false)).toMatchObject({ keep: false, asked: [] });
  });
});
