import { readFileSync } from "node:fs";
import * as ortNode from "onnxruntime-node";
import * as ortWeb from "onnxruntime-web";
import { describe, expect, it } from "vitest";
import type { PhonemeEvidence } from "@tilawa/core";
import { Fbank } from "../src/fbank.js";
import { createListener } from "../src/listener.js";
import type { InferenceBackend, LoadedModel, ModelManifest, Tensor } from "../src/model.js";
import { ortBackend } from "../src/ort.js";
import type { OrtModule } from "../src/ort.js";
import { MEMORIZATION_CLASSES } from "../src/capabilities.js";
import { decodeWav } from "../src/wav.js";

/**
 * WASM vs Node regression: the same graph on onnxruntime-node (CPU EP) and onnxruntime-web (WASM, one thread) must
 * give the same outputs to float32 rounding, and the same decode. Any kernel or graph-optimization drift fails here.
 */
const fixture = (p: string) => new URL(`./fixtures/${p}`, import.meta.url).pathname;
const wav = decodeWav(readFileSync(fixture("tlog-clean-00010-630.wav")));
ortWeb.env.wasm.numThreads = 1;

async function backends(dir: string): Promise<{ manifest: ModelManifest; node: InferenceBackend; web: InferenceBackend }> {
  const manifest = JSON.parse(readFileSync(`${dir}/manifest.json`, "utf8")) as ModelManifest;
  const bytes = new Uint8Array(readFileSync(`${dir}/${manifest.file}`));
  const node = await ortBackend(ortNode as unknown as OrtModule, bytes, "onnxruntime-node", { executionProviders: ["cpu"], intraOpNumThreads: 1 });
  const web = await ortBackend(ortWeb as unknown as OrtModule, bytes, "onnxruntime-web/wasm", { executionProviders: ["wasm"] });
  return { manifest, node, web };
}

const zeros = (m: ModelManifest): Record<string, Tensor> =>
  Object.fromEntries(m.states.map((s) => {
    const n = s.shape.reduce((a, b) => a * b, 1);
    return [s.name, { type: s.dtype, data: s.dtype === "int64" ? new BigInt64Array(n) : new Float32Array(n), dims: s.shape }];
  }));

/** Streams the clip's fbank windows through both runtimes, each carrying its own state; worst |delta| per output. */
async function rawDelta(dir: string) {
  const { manifest: m, node, web } = await backends(dir);
  const feats = new Fbank().push(wav.samples);
  let sn = zeros(m), sw = zeros(m);
  const worst: Record<string, number> = {};
  for (let a = 0; a + m.window <= feats.length; a += m.shift) {
    const x = new Float32Array(m.window * m.fbank.mels);
    for (let i = 0; i < m.window; i++) x.set(feats[a + i], i * m.fbank.mels);
    const feed = { x: { type: "float32" as const, data: x, dims: [1, m.window, m.fbank.mels] } };
    const [on, ow] = await Promise.all([node.run({ ...feed, ...sn }), web.run({ ...feed, ...sw })]);
    for (const [k, t] of Object.entries(on)) {
      const a1 = Array.from(t.data as ArrayLike<number | bigint>, Number), b1 = Array.from(ow[k].data as ArrayLike<number | bigint>, Number);
      expect(b1.length).toBe(a1.length);
      let d = 0;
      for (let i = 0; i < a1.length; i++) d = Math.max(d, Math.abs(a1[i] - b1[i]));
      worst[k] = Math.max(worst[k] ?? 0, d);
    }
    sn = Object.fromEntries(m.states.map((s) => [s.name, on[`new_${s.name}`]]));
    sw = Object.fromEntries(m.states.map((s) => [s.name, ow[`new_${s.name}`]]));
  }
  await node.release();
  await web.release();
  return worst;
}

async function evidence(dir: string, runtime: "node" | "web"): Promise<PhonemeEvidence[]> {
  const { manifest, node, web } = await backends(dir);
  const backend = runtime === "node" ? node : web;
  await (runtime === "node" ? web : node).release();
  const model: LoadedModel = { manifest, backend, supported: MEMORIZATION_CLASSES };
  const listener = createListener(model, { posteriors: true });
  const out: PhonemeEvidence[] = [];
  for (let a = 0; a < wav.samples.length; a += 8000) {
    const e = await listener.push(wav.samples.subarray(a, a + 8000), wav.sampleRate);
    if (e) out.push(e);
  }
  const last = await listener.end();
  if (last) out.push(last);
  await backend.release();
  return out;
}

/** Outputs are log-probs/logits of O(1-30): 1e-4 absolute is float32 rounding through a few dozen ops, not drift. */
const TOL = 1e-4;

describe("onnxruntime-node vs onnxruntime-web (WASM) parity", () => {
  for (const dir of ["tiny", "tiny-v2"]) {
    it(`${dir}: every output and streaming state agree to float32 rounding`, async () => {
      const worst = await rawDelta(fixture(dir));
      console.info(`[parity] ${dir} max |node - wasm|:`, JSON.stringify(worst));
      expect(Object.keys(worst)).toContain("log_probs");
      for (const [k, d] of Object.entries(worst)) expect(d, k).toBeLessThan(TOL);
    });

    it(`${dir}: the listener decodes the same phonemes and posteriors on both`, async () => {
      const [a, b] = await Promise.all([evidence(fixture(dir), "node"), evidence(fixture(dir), "web")]);
      expect(b.flatMap((c) => c.phonemes)).toEqual(a.flatMap((c) => c.phonemes));
      expect(b.map((c) => c.posteriors!.ids)).toEqual(a.map((c) => c.posteriors!.ids));
      let worst = 0;
      a.forEach((c, i) => {
        const pa = c.posteriors!.probs, pb = b[i].posteriors!.probs;
        for (let j = 0; j < pa.length; j++) worst = Math.max(worst, Math.abs(pa[j] - pb[j]));
        if (c.heads) {
          const ia = c.heads.inter1!, ib = b[i].heads!.inter1!;
          for (let j = 0; j < ia.length; j++) worst = Math.max(worst, Math.abs(ia[j] - ib[j]));
        }
      });
      console.info(`[parity] ${dir} listener max |node - wasm| over posteriors${dir === "tiny-v2" ? " + inter1" : ""}: ${worst}`);
      // Probabilities are rounded to 1e-4 in evidence: at most one rounding step apart.
      expect(worst).toBeLessThanOrEqual(1e-4 + 1e-9);
    });
  }
});
