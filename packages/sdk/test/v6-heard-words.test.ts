import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { loadReferenceIndex } from "@tilawa/core";
import type { ReferenceAssetV6 } from "@tilawa/core";
import { MEL_BINS, RunningCmvnBuffer, createV6Verifier } from "../src/index.js";

const asset: ReferenceAssetV6 = JSON.parse(readFileSync(new URL("../../core/assets/ref-v6-45.json", import.meta.url), "utf8"));
const index = loadReferenceIndex(asset);
const tokens = asset.inventory.compact_tokens;
const at = (s: number, a: number, w: number) => index.words.findIndex((x) => x.surah === s && x.ayah === a && x.word === w);
const text = (wi: number) => index.phonemes.slice(index.words[wi].start, index.words[wi].end);

/** The hold notes on word `wi` when the verifier hears `heard` and no hold at all. */
async function notes(wi: number, heard: string) {
  const V = tokens.length + 1, ids = [...heard].map((p) => tokens.indexOf(p) + 1);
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
    { kind: "aligned_word", wi, start10ms: 50, end10ms: 110, streamLlr: 0, vadRecitationProb: 0.95, vadNonSpeechProb: 0.02, declaredMode: true, pausedBefore: false, pausedAfter: false },
    cmvn, index,
  );
  return findings.filter((f) => ["shadda", "ghunna", "madd_natural"].includes(f.errorClass)).map((f) => f.errorClass).sort();
}

describe("the holds of a word", () => {
  // إِنَّآ (108:1): a shadda, a ghunna and a madd.
  const inna = at(108, 1, 1);

  it("are not judged over another word's audio", async () => {
    // The end of the basmala, recited before the passage.
    expect(await notes(inna, text(at(1, 1, 4)))).toEqual([]);
    expect(await notes(inna, text(at(108, 1, 2)))).toEqual([]);
  });

  it("are judged when the word is heard, as written or with a letter changed", async () => {
    expect(await notes(inna, text(inna))).toEqual(["ghunna", "madd_natural", "shadda"]);
    expect(await notes(inna, text(inna).replace("ن", "ل"))).toEqual(["ghunna", "madd_natural", "shadda"]);
  });
});
