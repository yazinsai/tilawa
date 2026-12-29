import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { loadReferenceIndex } from "@tilawa/core";
import type { ReferenceAssetV6, V6GateConfig } from "@tilawa/core";
import { MEL_BINS, RunningCmvnBuffer, createV6Verifier } from "../src/index.js";

const asset: ReferenceAssetV6 = JSON.parse(readFileSync(new URL("../../core/assets/ref-v6-45.json", import.meta.url), "utf8"));
const gate: V6GateConfig = JSON.parse(readFileSync(new URL("../../tilawa-core/src/models-v6.json", import.meta.url), "utf8")).gate;
const index = loadReferenceIndex(asset);
const tokens = asset.inventory.compact_tokens;
const at = (s: number, a: number, w: number) => index.words.findIndex((x) => x.surah === s && x.ayah === a && x.word === w);

/** The confirmed findings on word `wi` when its letter `k` is heard as `said`, `nats` likelier than as written. */
async function heard(wi: number, k: number, said: string, nats: number) {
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
      ids.forEach((id, i) => {
        const row = (2 * i + 1) * V;
        lp[row] = -14;
        lp[row + id] = i === k ? -0.001 - nats : -0.001;
        if (i === k) lp[row + tokens.indexOf(said) + 1] = -0.001;
      });
      return {
        verifier_phonemes: { data: lp, dims: [1, n, V] },
        verifier_holds: { data: new Float32Array(n * 3).fill(1), dims: [1, n, 3] },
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
    cmvn, index, gate,
  );
  return findings.filter((f) => f.gate.state === "confirmed").map((f) => `${f.errorClass} ${f.expectedToken}>${f.observedToken}`);
}

describe("و and ف said for each other", () => {
  it("reports a word's opening و heard as ف from 5 nats (36:28 وَمَا)", async () => {
    expect(await heard(at(36, 28, 1), 0, "ف", 6)).toEqual(["wrong_word و>ف"]);
    expect(await heard(at(36, 28, 1), 0, "ف", 4)).toEqual([]);
  });

  it("reports a word's opening ف heard as و (36:76 فَلَا)", async () => {
    expect(index.phonemes[index.words[at(36, 76, 1)].start]).toBe("ف");
    expect(await heard(at(36, 76, 1), 0, "و", 6)).toEqual(["wrong_word ف>و"]);
  });

  it("keeps the makharij bar for a near sound", async () => {
    const qul = at(112, 1, 1);
    expect(index.phonemes[index.words[qul].start]).toBe("ق");
    expect(await heard(qul, 0, "ك", 8)).toEqual([]);
  });
});
