import { readFileSync } from "node:fs";
import * as ortNode from "onnxruntime-node";
import * as ortWeb from "onnxruntime-web";
import { describe, expect, it } from "vitest";
import { Fbank } from "../src/fbank.js";
import type { InferenceBackend, ModelManifest, Tensor } from "../src/model.js";
import { ortBackend } from "../src/ort.js";
import type { OrtModule } from "../src/ort.js";
import { createV6StreamListener } from "../src/v6-listener.js";
import { decodeWav } from "../src/wav.js";

/**
 * WASM vs Node regression for v6: the same stream and verifier graphs on onnxruntime-node (CPU) and
 * onnxruntime-web (WASM, 1 thread) must agree to float32 rounding across all 4 stream heads and all 3 verifier heads.
 */
const fixture = (p: string) => new URL(`./fixtures/${p}`, import.meta.url).pathname;
const wav = decodeWav(readFileSync(fixture("tlog-clean-00010-630.wav")));
ortWeb.env.wasm.numThreads = 1;

async function openBoth(onnxPath: string): Promise<{ node: InferenceBackend; web: InferenceBackend }> {
  const bytes = new Uint8Array(readFileSync(onnxPath));
  const node = await ortBackend(ortNode as unknown as OrtModule, bytes, "onnxruntime-node", { executionProviders: ["cpu"], intraOpNumThreads: 1 });
  const web = await ortBackend(ortWeb as unknown as OrtModule, bytes, "onnxruntime-web/wasm", { executionProviders: ["wasm"] });
  return { node, web };
}

const TOL = 1e-4;

describe("v6 onnxruntime-node vs onnxruntime-web (WASM) parity", () => {
  it("tiny-v6 stream: all 4 heads and state agree to float32 rounding and decode identically", async () => {
    const dir = fixture("tiny-v6");
    const m = JSON.parse(readFileSync(`${dir}/manifest.json`, "utf8")) as ModelManifest;
    const { node, web } = await openBoth(`${dir}/${m.file}`);
    try {
      const feats = new Fbank().push(wav.samples);
      const zeros = (): Record<string, Tensor> =>
        Object.fromEntries(m.stateShapes.map((shape, i) => {
          const n = shape.reduce((a, b) => a * b, 1);
          const dt = m.stateDtypes[i];
          return [m.inputNames[i + 1], dt === "int64" ? { type: "int64", data: new BigInt64Array(n), dims: shape } : { type: "float32", data: new Float32Array(n), dims: shape }];
        }));
      let sn = zeros(), sw = zeros();
      const worst: Record<string, number> = {};
      for (let a = 0; a + m.inputWindow10ms <= feats.length; a += m.stride10ms) {
        const x = new Float32Array(m.inputWindow10ms * 80);
        for (let i = 0; i < m.inputWindow10ms; i++) x.set(feats[a + i], i * 80);
        const feed = { [m.inputNames[0]]: { type: "float32" as const, data: x, dims: [1, m.inputWindow10ms, 80] } };
        const [on, ow] = await Promise.all([node.run({ ...feed, ...sn }), web.run({ ...feed, ...sw })]);
        for (const [k, t] of Object.entries(on)) {
          const a1 = Array.from(t.data as ArrayLike<number | bigint>, Number);
          const b1 = Array.from(ow[k].data as ArrayLike<number | bigint>, Number);
          expect(b1.length).toBe(a1.length);
          let d = 0;
          for (let i = 0; i < a1.length; i++) d = Math.max(d, Math.abs(a1[i] - b1[i]));
          worst[k] = Math.max(worst[k] ?? 0, d);
        }
        sn = Object.fromEntries(m.stateShapes.map((_, i) => [m.inputNames[i + 1], on[m.outputNames[i + 4]]]));
        sw = Object.fromEntries(m.stateShapes.map((_, i) => [m.inputNames[i + 1], ow[m.outputNames[i + 4]]]));
      }
      expect(Object.keys(worst)).toEqual(expect.arrayContaining(["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality", "state_out_0"]));
      for (const [k, d] of Object.entries(worst)) expect(d, k).toBeLessThan(TOL);

      const ln = createV6StreamListener(m, node);
      const lw = createV6StreamListener(m, web);
      const [cn, cw] = await Promise.all([
        (async () => [...(await ln.pushAudio(wav.samples, wav.sampleRate)), ...(await ln.end())])(),
        (async () => [...(await lw.pushAudio(wav.samples, wav.sampleRate)), ...(await lw.end())])(),
      ]);
      const pn = cn.flatMap((c) => c.evidence.phonemes);
      const pw = cw.flatMap((c) => c.evidence.phonemes);
      expect(pw.map(({ p, start, end }) => ({ p, start, end }))).toEqual(pn.map(({ p, start, end }) => ({ p, start, end })));
      for (let i = 0; i < pn.length; i++) expect(Math.abs(pw[i].conf - pn[i].conf)).toBeLessThan(TOL);
    } finally {
      await node.release();
      await web.release();
    }
  });

  it("tiny-v6 verifier: all 3 heads agree to float32 rounding", async () => {
    const dir = fixture("tiny-v6");
    const { node, web } = await openBoth(`${dir}/verifier.onnx`);
    try {
      const T = 64;
      const x = new Float32Array(T * 83);
      for (let i = 0; i < x.length; i++) x[i] = Math.sin(i * 0.13) * 0.5;
      const feed = { feats_83: { type: "float32" as const, data: x, dims: [1, T, 83] } };
      const [on, ow] = await Promise.all([node.run(feed), web.run(feed)]);
      expect(Object.keys(on)).toEqual(expect.arrayContaining(["verifier_phonemes", "verifier_holds", "verifier_quality"]));
      for (const k of ["verifier_phonemes", "verifier_holds", "verifier_quality"]) {
        const a1 = on[k].data as Float32Array;
        const b1 = ow[k].data as Float32Array;
        expect(b1.length).toBe(a1.length);
        let d = 0;
        for (let i = 0; i < a1.length; i++) d = Math.max(d, Math.abs(a1[i] - b1[i]));
        expect(d, k).toBeLessThan(TOL);
      }
    } finally {
      await node.release();
      await web.release();
    }
  });
});
