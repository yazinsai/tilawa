#!/usr/bin/env node
/**
 * End-to-end Tilawa v6 Latency (Stream + Verifier Combined) & Node-vs-WASM Parity Probe.
 *
 * Measures:
 *   1. Exact `onnxruntime-node` (1-thread CPU) vs `onnxruntime-web` (1-thread WASM) parity
 *      on real int8 Stream + Verifier ONNX graphs.
 *   2. Real end-to-end `createV6Session` latency with 20 ms live audio pushes:
 *      - stream chunk compute p50 / p95
 *      - verifier call compute p50 / p95
 *      - combined stream + verifier CPU RTF & WASM RTF (live memorization & full pronunciation)
 *      - live position-update latency p50 / p95
 *      - live confirmation delay (from `ev.timeMs` to live `confirmed` emission inside `pushAudio()`)
 */

import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { parseArgs } from "node:util";
import * as core from "../packages/core/dist/index.js";
import * as sdk from "../packages/sdk/dist/index.js";

const sdkRequire = createRequire(new URL("../packages/sdk/package.json", import.meta.url));
const ortNode = sdkRequire("onnxruntime-node");
const ortWeb = sdkRequire("onnxruntime-web");

const { values } = parseArgs({
  options: {
    "stream-dir": { type: "string" },
    verifier: { type: "string" },
    gate: { type: "string", default: "" },
    ref: { type: "string" },
    phrases: { type: "string" },
    clips: { type: "string" }, // JSON file: [{id, wavPath, passage?: {from, to}}]
    out: { type: "string" },
    "skip-wasm-session": { type: "boolean", default: false },
  },
});

function pct(arr, p) {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.max(0, Math.ceil((p / 100) * s.length) - 1));
  return +s[idx].toFixed(2);
}

function wrapTimedBackend(backend, timings) {
  return {
    kind: backend.kind,
    inputNames: backend.inputNames,
    outputNames: backend.outputNames,
    async run(feeds) {
      const t0 = performance.now();
      const out = await backend.run(feeds);
      timings.push(performance.now() - t0);
      return out;
    },
    release: () => backend.release(),
  };
}

const refAsset = JSON.parse(readFileSync(resolve(values.ref), "utf8"));
const refIdx = core.loadReferenceIndex(refAsset);
const phrases = values.phrases ? JSON.parse(readFileSync(resolve(values.phrases), "utf8")) : undefined;
const gateCfg = values.gate ? JSON.parse(readFileSync(resolve(values.gate), "utf8")) : core.defaultV6GateConfig();

const streamDir = resolve(values["stream-dir"]);
const streamManifest = JSON.parse(readFileSync(resolve(streamDir, "manifest.json"), "utf8"));
const streamBytes = new Uint8Array(readFileSync(resolve(streamDir, streamManifest.file)));
const verifierPath = resolve(values.verifier);
const verifierBytes = new Uint8Array(readFileSync(verifierPath));
const verifierMeta = JSON.parse(readFileSync(resolve(verifierPath, "..", "export.json"), "utf8"));
const verifierManifest = {
  schema: "tilawa.v6.verifier/1",
  id: verifierMeta.id || "v6-verifier",
  inventory: refIdx.inventoryId,
  vocabSize: verifierMeta.vocabSize || refAsset.inventory.size,
  tokens: refAsset.inventory.compact_tokens,
  frameMs: 20,
  inDim: verifierMeta.inDim || verifierMeta.in_dim || 83,
  streamShift10ms: 0,
};

const clips = JSON.parse(readFileSync(resolve(values.clips), "utf8"));

ortWeb.env.wasm.numThreads = 1;

async function makeBackends(runtime) {
  if (runtime === "node") {
    const stream = await sdk.ortBackend(ortNode, streamBytes, "onnxruntime-node", {
      executionProviders: ["cpu"],
      intraOpNumThreads: 1,
      interOpNumThreads: 1,
    });
    const ver = await sdk.ortBackend(ortNode, verifierBytes, "onnxruntime-node", {
      executionProviders: ["cpu"],
      intraOpNumThreads: 1,
      interOpNumThreads: 1,
    });
    return { stream, ver };
  }
  const stream = await sdk.ortBackend(ortWeb, streamBytes, "onnxruntime-web/wasm", {
    executionProviders: ["wasm"],
  });
  const ver = await sdk.ortBackend(ortWeb, verifierBytes, "onnxruntime-web/wasm", {
    executionProviders: ["wasm"],
  });
  return { stream, ver };
}

// 1. Exact Node vs WASM Parity on real audio (clip 0, up to first 6 seconds)
async function runParityCheck() {
  const wav = sdk.decodeWav(readFileSync(clips[0].wavPath));
  const maxSamples = Math.min(wav.samples.length, wav.sampleRate * 6);
  const sub = wav.samples.subarray(0, maxSamples);

  const nodeB = await makeBackends("node");
  const webB = await makeBackends("wasm");

  const lNode = sdk.createV6StreamListener(streamManifest, nodeB.stream, { topK: 5 });
  const lWeb = sdk.createV6StreamListener(streamManifest, webB.stream, { topK: 5 });
  const cNode = await lNode.pushAudio(sub, wav.sampleRate);
  cNode.push(...(await lNode.end()));
  const cWeb = await lWeb.pushAudio(sub, wav.sampleRate);
  cWeb.push(...(await lWeb.end()));

  const phNode = cNode.flatMap((c) => c.evidence.phonemes.map((p) => p.p)).join("");
  const phWeb = cWeb.flatMap((c) => c.evidence.phonemes.map((p) => p.p)).join("");
  let maxVadDiff = 0;
  let maxHoldsDiff = 0;
  let maxQualDiff = 0;
  for (let i = 0; i < Math.min(cNode.length, cWeb.length); i++) {
    for (let j = 0; j < cNode[i].vadProbs20ms.length; j++) {
      maxVadDiff = Math.max(maxVadDiff, Math.abs(cNode[i].vadProbs20ms[j] - cWeb[i].vadProbs20ms[j]));
    }
    for (let j = 0; j < cNode[i].prosodyHolds20ms.length; j++) {
      maxHoldsDiff = Math.max(maxHoldsDiff, Math.abs(cNode[i].prosodyHolds20ms[j] - cWeb[i].prosodyHolds20ms[j]));
    }
    for (let j = 0; j < cNode[i].signalQuality40ms.length; j++) {
      maxQualDiff = Math.max(maxQualDiff, Math.abs(cNode[i].signalQuality40ms[j] - cWeb[i].signalQuality40ms[j]));
    }
  }

  // Also test Verifier Node vs WASM parity on a real 1.2s CMVN crop from clip 0
  const crop = lNode.cmvn.slice(20, 140);
  let verMaxPhonDiff = 0;
  let verMaxHoldsDiff = 0;
  let verMaxQualDiff = 0;
  if (crop) {
    const inDim = verifierManifest.inDim;
    const inName = inDim === 83 ? "feats_83" : "feats_82";
    const T = crop.frames;
    const feats = new Float32Array(T * inDim);
    for (let t = 0; t < T; t++) {
      for (let d = 0; d < 82; d++) feats[t * inDim + d] = crop.data[t * 82 + d];
      if (inDim === 83) feats[t * inDim + 82] = t >= 20 && t < 100 ? 1 : 0;
    }
    const feed = {
      [inName]: { type: "float32", data: feats, dims: [1, T, inDim] },
      lengths_10ms: { type: "int64", data: BigInt64Array.from([BigInt(T)]), dims: [1] },
    };
    const [vn, vw] = await Promise.all([nodeB.ver.run(feed), webB.ver.run(feed)]);
    for (let i = 0; i < vn.verifier_phonemes.data.length; i++) {
      verMaxPhonDiff = Math.max(verMaxPhonDiff, Math.abs(vn.verifier_phonemes.data[i] - vw.verifier_phonemes.data[i]));
    }
    for (let i = 0; i < vn.verifier_holds.data.length; i++) {
      verMaxHoldsDiff = Math.max(verMaxHoldsDiff, Math.abs(vn.verifier_holds.data[i] - vw.verifier_holds.data[i]));
    }
    for (let i = 0; i < vn.verifier_quality.data.length; i++) {
      verMaxQualDiff = Math.max(verMaxQualDiff, Math.abs(vn.verifier_quality.data[i] - vw.verifier_quality.data[i]));
    }
  }

  await nodeB.stream.release();
  await nodeB.ver.release();
  await webB.stream.release();
  await webB.ver.release();

  return {
    clipId: clips[0].id,
    audioSec: +(maxSamples / wav.sampleRate).toFixed(2),
    streamPhonemesExactMatch: phNode === phWeb,
    streamPhonemeLenNode: phNode.length,
    streamPhonemeLenWasm: phWeb.length,
    streamMaxVadDiff: +maxVadDiff.toFixed(6),
    streamMaxHoldsDiff: +maxHoldsDiff.toFixed(6),
    streamMaxQualDiff: +maxQualDiff.toFixed(6),
    verifierMaxPhonLogProbDiff: +verMaxPhonDiff.toFixed(6),
    verifierMaxHoldsDiff: +verMaxHoldsDiff.toFixed(6),
    verifierMaxQualDiff: +verMaxQualDiff.toFixed(6),
  };
}

// 2. Real End-to-End createV6Session Latency Benchmark (20 ms live audio pushes)
async function runSessionBench(runtime, maxClips, withPron) {
  const { stream, ver } = await makeBackends(runtime);
  const streamTimes = [];
  const verifierTimes = [];
  const tStream = wrapTimedBackend(stream, streamTimes);
  const tVer = wrapTimedBackend(ver, verifierTimes);
  const verifier = sdk.createV6Verifier(verifierManifest, tVer);

  let totalAudioSec = 0;
  let totalPushWallMs = 0;
  let totalEndWallMs = 0;
  const posUpdateDelaysMs = [];
  const liveConfirmDelaysMs = [];
  let liveConfirmedCount = 0;
  let endConfirmedCount = 0;

  for (const c of clips.slice(0, maxClips)) {
    const wav = sdk.decodeWav(readFileSync(c.wavPath));
    totalAudioSec += wav.samples.length / wav.sampleRate;
    const session = sdk.createV6Session({
      index: refIdx,
      phrases,
      model: {
        manifest: {
          schema: 2,
          id: streamManifest.id,
          file: streamManifest.file,
          inventory: streamManifest.inventory,
          vocabSize: streamManifest.vocabSize,
          tokens: streamManifest.tokens,
          frameMs: 40,
          sampleRate: 16000,
        },
        backend: tStream,
      },
      streamManifest,
      verifier,
      gate: gateCfg,
      mode: c.passage ? "memorization" : "free",
      passage: c.passage ?? null,
      policy: { pronunciation: withPron },
      capabilities: { type: "capabilities", v: 1, supported: ["wrong_word", "omitted_word", "added_word", "skipped_passage"], unsupported: [] },
    });

    const pushSamples = Math.round(wav.sampleRate * 0.02); // 20 ms live mic frames
    for (let off = 0; off < wav.samples.length; off += pushSamples) {
      const endOff = Math.min(wav.samples.length, off + pushSamples);
      const audioPosMs = (endOff / wav.sampleRate) * 1000;
      const t0 = performance.now();
      const evs = await session.pushAudio(wav.samples.subarray(off, endOff), wav.sampleRate);
      const dt = performance.now() - t0;
      totalPushWallMs += dt;
      for (const e of evs) {
        if (e.type === "position" && e.state === "locked" && typeof e.timeMs === "number") {
          posUpdateDelaysMs.push(Math.max(0, audioPosMs - e.timeMs) + dt);
        }
        if (e.type === "checker" && e.state === "confirmed") {
          liveConfirmedCount++;
          if (typeof e.timeMs === "number") {
            liveConfirmDelaysMs.push(Math.max(0, audioPosMs - e.timeMs) + dt);
          }
        }
      }
    }
    const te0 = performance.now();
    const endEvs = await session.end();
    totalEndWallMs += performance.now() - te0;
    for (const e of endEvs) {
      if (e.type === "checker" && e.state === "confirmed") endConfirmedCount++;
    }
  }

  await stream.release();
  await ver.release();

  const totalWallSec = (totalPushWallMs + totalEndWallMs) / 1000;
  const pushWallSec = totalPushWallMs / 1000;
  return {
    runtime,
    clips: Math.min(maxClips, clips.length),
    withPronunciation: withPron,
    totalAudioSec: +totalAudioSec.toFixed(2),
    pushWallSec: +pushWallSec.toFixed(3),
    endWallSec: +(totalEndWallMs / 1000).toFixed(3),
    totalWallSec: +totalWallSec.toFixed(3),
    liveStreamPlusVetRtf: +(totalAudioSec / Math.max(1e-6, pushWallSec)).toFixed(2),
    combinedEndToEndRtf: +(totalAudioSec / Math.max(1e-6, totalWallSec)).toFixed(2),
    streamChunkCount: streamTimes.length,
    streamChunkMs: { p50: pct(streamTimes, 50), p95: pct(streamTimes, 95), max: pct(streamTimes, 100) },
    verifierCallCount: verifierTimes.length,
    verifierCallMs: { p50: pct(verifierTimes, 50), p95: pct(verifierTimes, 95), max: pct(verifierTimes, 100) },
    livePositionDelayMs: { count: posUpdateDelaysMs.length, p50: pct(posUpdateDelaysMs, 50), p95: pct(posUpdateDelaysMs, 95) },
    liveConfirmDelayMs: {
      liveConfirmed: liveConfirmedCount,
      endConfirmed: endConfirmedCount,
      p50: pct(liveConfirmDelaysMs, 50),
      p95: pct(liveConfirmDelaysMs, 95),
    },
  };
}

const parity = await runParityCheck();
const nodeMem = await runSessionBench("node", clips.length, false);
const nodeFull = await runSessionBench("node", clips.length, true);
const wasmMem = values["skip-wasm-session"] ? null : await runSessionBench("wasm", Math.min(3, clips.length), false);
const wasmFull = values["skip-wasm-session"] ? null : await runSessionBench("wasm", Math.min(3, clips.length), true);

const out = {
  schema: "tilawa.v6.latency-wasm-bench/1",
  streamId: streamManifest.id,
  streamBytes: streamBytes.byteLength,
  verifierBytes: verifierBytes.byteLength,
  parity,
  nodeMem,
  nodeFull,
  wasmMem,
  wasmFull,
};
writeFileSync(resolve(values.out), JSON.stringify(out, null, 2) + "\n");
console.log(JSON.stringify(out, null, 2));
