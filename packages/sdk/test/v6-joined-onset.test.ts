import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { loadReferenceIndex } from "@tilawa/core";
import type { ReferenceAssetV6 } from "@tilawa/core";
import { MEL_BINS, RunningCmvnBuffer, createV6Verifier } from "../src/index.js";

const asset: ReferenceAssetV6 = JSON.parse(readFileSync(new URL("../../core/assets/ref-v6-45.json", import.meta.url), "utf8"));
const index = loadReferenceIndex(asset);
const tokens = asset.inventory.compact_tokens;
const at = (s: number, a: number, w: number) => index.words.findIndex((x) => x.surah === s && x.ayah === a && x.word === w);

/** The hold notes on word `wi` when its phonemes are heard as written and nothing is held. */
async function notes(wi: number, pausedBefore: boolean) {
  const w = index.words[wi], V = tokens.length + 1;
  const ids = [...index.phonemes.slice(w.start, w.end)].map((p) => tokens.indexOf(p) + 1);
  const backend = {
    kind: "mock",
    inputNames: ["feats_83", "lengths_10ms"],
    outputNames: ["verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"],
    async run(feeds: Record<string, { dims: number[] }>) {
      const n = Math.floor((feeds.feats_83.dims[1] + 1) / 2);
      const lp = new Float32Array(n * V).fill(-14);
      for (let t = 0; t < n; t++) lp[t * V] = -0.001;
      ids.forEach((id, k) => ((lp[(2 * k + 1) * V] = -14), (lp[(2 * k + 1) * V + id] = -0.001)));
      return {
        verifier_phonemes: { data: lp, dims: [1, n, V] },
        verifier_holds: { data: new Float32Array(n * 3), dims: [1, n, 3] },
        verifier_quality: { data: new Float32Array(n).fill(0.95), dims: [1, n, 1] },
        lengths_20ms: { data: BigInt64Array.from([BigInt(n)]), dims: [1] },
      };
    },
    async release() {},
  };
  const verifier = createV6Verifier({ schema: "tilawa.v6.verifier/1", id: "mock", inventory: index.inventoryId, vocabSize: V, tokens, frameMs: 20, inDim: 83 }, backend as never);
  const cmvn = new RunningCmvnBuffer();
  cmvn.push(new Float32Array(200 * MEL_BINS).fill(-10));
  const findings = await verifier.verifyCandidate(
    { kind: "aligned_word", wi, start10ms: 50, end10ms: 110, streamLlr: 0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: true, pausedBefore, pausedAfter: false },
    cmvn, index,
  );
  return findings.filter((f) => f.errorClass === "shadda" || f.errorClass === "ghunna").map((f) => f.errorClass).sort();
}

describe("a first letter doubled only by joining", () => {
  // Issue 113: مَّا (67:3) is "mmā" after a tanween, and "mā" when the reciter starts on it.
  it.each([[67, 3, 6, ["ghunna", "shadda"]], [104, 1, 4, ["shadda"]]] as const)("%i:%i:%i is held after the word before it, not after a stop", async (s, a, w, joined) => {
    expect(await notes(at(s, a, w), false)).toEqual(joined);
    expect(await notes(at(s, a, w), true)).toEqual([]);
  });

  it("ٱلنَّاسِ keeps its own shadda when the reciter starts on it", async () => {
    expect(await notes(at(114, 1, 4), true)).toEqual(["ghunna", "shadda"]);
  });

  it("a shadda inside the word is still judged after a stop", async () => {
    expect(await notes(at(5, 109, 12), true)).toEqual(["ghunna", "shadda"]);
  });
});
