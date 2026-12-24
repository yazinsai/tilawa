/**
 * Browser bundle entry executed inside real Chromium via Playwright.
 * Exposes `window.__tilawaBench` for multi-clip WASM parity & 5-minute live streaming latency tests.
 */

import * as ort from "onnxruntime-web";
import * as core from "../packages/core/dist/index.js";
import * as sdk from "../packages/sdk/dist/index.js";

ort.env.wasm.wasmPaths = "/ort/";
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

function pct(arr, p) {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.max(0, Math.ceil((p / 100) * s.length) - 1));
  return +s[idx].toFixed(2);
}

async function fetchJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
  return r.json();
}

async function fetchBytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
  return new Uint8Array(await r.arrayBuffer());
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

let cachedAssets = null;
async function loadAssets() {
  if (cachedAssets) return cachedAssets;
  const [streamManifest, verifierMeta, refAsset, phrases, gateCfg, streamBytes, verifierBytes] = await Promise.all([
    fetchJson("/assets/stream-manifest.json"),
    fetchJson("/assets/verifier-export.json"),
    fetchJson("/assets/ref.json"),
    fetchJson("/assets/phrases.json"),
    fetchJson("/assets/gate.json"),
    fetchBytes("/assets/stream.onnx"),
    fetchBytes("/assets/verifier.onnx"),
  ]);
  const refIdx = core.loadReferenceIndex(refAsset);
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
  cachedAssets = { streamManifest, verifierManifest, refIdx, phrases, gateCfg, streamBytes, verifierBytes };
  return cachedAssets;
}

window.__tilawaBench = {
  async runMultiClipParity(clipsMeta, clipSec = 15) {
    const a = await loadAssets();
    const streamB = await sdk.ortBackend(ort, a.streamBytes, "onnxruntime-web/wasm", { executionProviders: ["wasm"] });
    const verB = await sdk.ortBackend(ort, a.verifierBytes, "onnxruntime-web/wasm", { executionProviders: ["wasm"] });
    const results = [];
    for (let ci = 0; ci < clipsMeta.length; ci++) {
      const wavBytes = await fetchBytes(`/clips/${ci}.wav`);
      const wav = sdk.decodeWav(wavBytes);
      const maxN = Math.min(wav.samples.length, Math.round(wav.sampleRate * clipSec));
      const sub = wav.samples.subarray(0, maxN);
      const listener = sdk.createV6StreamListener(a.streamManifest, streamB, { topK: 5 });
      const chunks = await listener.pushAudio(sub, wav.sampleRate);
      chunks.push(...(await listener.end()));
      const phonemes = chunks.flatMap((c) => c.evidence.phonemes.map((p) => p.p)).join("");
      const vad = [];
      const holds = [];
      const qual = [];
      for (const c of chunks) {
        for (let i = 0; i < c.vadProbs20ms.length; i++) vad.push(c.vadProbs20ms[i]);
        for (let i = 0; i < c.prosodyHolds20ms.length; i++) holds.push(c.prosodyHolds20ms[i]);
        for (let i = 0; i < c.signalQuality40ms.length; i++) qual.push(c.signalQuality40ms[i]);
      }
      // Run verifier on a 1.2s CMVN crop
      const crop = listener.cmvn.slice(20, 140);
      let verSummary = null;
      if (crop) {
        const inDim = a.verifierManifest.inDim;
        const inName = inDim === 83 ? "feats_83" : "feats_82";
        const T = crop.frames;
        const feats = new Float32Array(T * inDim);
        for (let t = 0; t < T; t++) {
          for (let d = 0; d < 82; d++) feats[t * inDim + d] = crop.data[t * 82 + d];
          if (inDim === 83) feats[t * inDim + 82] = t >= 20 && t < 100 ? 1 : 0;
        }
        const vo = await verB.run({
          [inName]: { type: "float32", data: feats, dims: [1, T, inDim] },
          lengths_10ms: { type: "int64", data: BigInt64Array.from([BigInt(T)]), dims: [1] },
        });
        verSummary = {
          ph: Array.from(vo.verifier_phonemes.data),
          holds: Array.from(vo.verifier_holds.data),
          qual: Array.from(vo.verifier_quality.data),
        };
      }
      results.push({
        id: clipsMeta[ci].id,
        audioSec: +(maxN / wav.sampleRate).toFixed(2),
        phonemes,
        vad,
        holds,
        qual,
        verSummary,
      });
    }
    await streamB.release();
    await verB.release();
    return results;
  },

  async runSessionBench(clipsMeta, withPron) {
    const a = await loadAssets();
    const streamTimes = [];
    const verTimes = [];
    const rawStream = await sdk.ortBackend(ort, a.streamBytes, "onnxruntime-web/wasm", { executionProviders: ["wasm"] });
    const rawVer = await sdk.ortBackend(ort, a.verifierBytes, "onnxruntime-web/wasm", { executionProviders: ["wasm"] });
    const tStream = wrapTimedBackend(rawStream, streamTimes);
    const tVer = wrapTimedBackend(rawVer, verTimes);
    const verifier = sdk.createV6Verifier(a.verifierManifest, tVer);

    let totalAudioSec = 0;
    let totalPushWallMs = 0;
    let totalEndWallMs = 0;
    const perClipEndMs = [];
    const liveConfirmDelaysMs = [];
    const warningsByClip = {};
    let liveConfirmed = 0;
    let endConfirmed = 0;

    for (let ci = 0; ci < clipsMeta.length; ci++) {
      const c = clipsMeta[ci];
      const wavBytes = await fetchBytes(`/clips/${ci}.wav`);
      const wav = sdk.decodeWav(wavBytes);
      totalAudioSec += wav.samples.length / wav.sampleRate;
      const session = sdk.createV6Session({
        index: a.refIdx,
        phrases: a.phrases,
        model: {
          manifest: {
            schema: 2,
            id: a.streamManifest.id,
            file: a.streamManifest.file,
            inventory: a.streamManifest.inventory,
            vocabSize: a.streamManifest.vocabSize,
            tokens: a.streamManifest.tokens,
            frameMs: 40,
            sampleRate: 16000,
          },
          backend: tStream,
        },
        streamManifest: a.streamManifest,
        verifier,
        gate: a.gateCfg,
        mode: c.passage ? "memorization" : "free",
        passage: c.passage ?? null,
        policy: { pronunciation: withPron },
        capabilities: { type: "capabilities", v: 1, supported: ["wrong_word", "omitted_word", "added_word", "skipped_passage"], unsupported: [] },
      });

      const confirmed = [];
      const pushSamples = Math.round(wav.sampleRate * 0.02);
      for (let off = 0; off < wav.samples.length; off += pushSamples) {
        const endOff = Math.min(wav.samples.length, off + pushSamples);
        const audioPosMs = (endOff / wav.sampleRate) * 1000;
        const t0 = performance.now();
        const evs = await session.pushAudio(wav.samples.subarray(off, endOff), wav.sampleRate);
        const dt = performance.now() - t0;
        totalPushWallMs += dt;
        for (const e of evs) {
          if (e.type === "checker" && e.state === "confirmed") {
            liveConfirmed++;
            confirmed.push({ errorClass: e.errorClass, location: e.location, confidence: +(e.confidence ?? 0).toFixed(5) });
            if (typeof e.timeMs === "number") {
              liveConfirmDelaysMs.push(Math.max(0, audioPosMs - e.timeMs) + dt);
            }
          }
        }
      }
      const te0 = performance.now();
      const endEvs = await session.end();
      const endDt = performance.now() - te0;
      totalEndWallMs += endDt;
      perClipEndMs.push(+endDt.toFixed(1));
      for (const e of endEvs) {
        if (e.type === "checker" && e.state === "confirmed") {
          endConfirmed++;
          confirmed.push({ errorClass: e.errorClass, location: e.location, confidence: +(e.confidence ?? 0).toFixed(5) });
        }
      }
      warningsByClip[c.id] = confirmed;
    }

    await rawStream.release();
    await rawVer.release();
    const pushWallSec = totalPushWallMs / 1000;
    const endWallSec = totalEndWallMs / 1000;
    const totalWallSec = pushWallSec + endWallSec;
    return {
      runtime: "chromium-wasm",
      userAgent: navigator.userAgent,
      clips: clipsMeta.length,
      withPronunciation: withPron,
      totalAudioSec: +totalAudioSec.toFixed(2),
      pushWallSec: +pushWallSec.toFixed(3),
      endWallSec: +endWallSec.toFixed(3),
      perClipEndMs,
      endWallPerClipP95Sec: +((pct(perClipEndMs, 95) || 0) / 1000).toFixed(3),
      totalWallSec: +totalWallSec.toFixed(3),
      liveStreamPlusVetRtf: +(totalAudioSec / Math.max(1e-6, pushWallSec)).toFixed(2),
      combinedEndToEndRtf: +(totalAudioSec / Math.max(1e-6, totalWallSec)).toFixed(2),
      streamChunkCount: streamTimes.length,
      streamChunkMs: { p50: pct(streamTimes, 50), p95: pct(streamTimes, 95), max: pct(streamTimes, 100) },
      verifierCallCount: verTimes.length,
      verifierCallMs: { p50: pct(verTimes, 50), p95: pct(verTimes, 95), max: pct(verTimes, 100) },
      liveConfirmDelayMs: {
        liveConfirmed,
        endConfirmed,
        p50: pct(liveConfirmDelaysMs, 50),
        p95: pct(liveConfirmDelaysMs, 95),
      },
      warningsByClip,
    };
  },
};
window.__tilawaReady = true;
