#!/usr/bin/env node
/**
 * Real Headless Chromium (Playwright) WASM Streaming Parity & Latency Probe for Tilawa v6.
 *
 * 1. Bundles `tools/v6_chromium_wasm_browser.mjs` with `esbuild` and serves it + ONNX + WAVs over localhost.
 * 2. Runs Node (`onnxruntime-node` CPU) AND real Chromium (`onnxruntime-web` WASM) on the same multi-clip
 *    real-phone audio (3 clips × 15s parity + 3 full 5-minute sessions with live pronunciation).
 * 3. Verifies multi-clip Node-vs-Chromium-WASM phoneme/verifier/warning parity and <2.0s end-of-session processing.
 */

import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import { dirname, extname, resolve } from "node:path";
import { parseArgs } from "node:util";
import * as core from "../packages/core/dist/index.js";
import * as sdk from "../packages/sdk/dist/index.js";

const sdkRequire = createRequire(new URL("../packages/sdk/package.json", import.meta.url));
const ortNode = sdkRequire("onnxruntime-node");
const esbuild = createRequire(import.meta.url)("esbuild");
const { chromium } = createRequire(import.meta.url)("playwright");

const { values } = parseArgs({
  options: {
    "stream-dir": { type: "string" },
    verifier: { type: "string" },
    gate: { type: "string", default: "" },
    ref: { type: "string" },
    phrases: { type: "string" },
    clips: { type: "string" },
    out: { type: "string" },
  },
});

const streamDir = resolve(values["stream-dir"]);
const streamManifest = JSON.parse(readFileSync(resolve(streamDir, "manifest.json"), "utf8"));
const streamOnnxPath = resolve(streamDir, streamManifest.file);
const verifierPath = resolve(values.verifier);
const verifierExportPath = resolve(verifierPath, "..", "export.json");
const verifierMeta = JSON.parse(readFileSync(verifierExportPath, "utf8"));
const refPath = resolve(values.ref);
const refAsset = JSON.parse(readFileSync(refPath, "utf8"));
const refIdx = core.loadReferenceIndex(refAsset);
const phrasesPath = resolve(values.phrases);
const phrases = JSON.parse(readFileSync(phrasesPath, "utf8"));
const gateCfg = values.gate ? JSON.parse(readFileSync(resolve(values.gate), "utf8")) : core.defaultV6GateConfig();
const clips = JSON.parse(readFileSync(resolve(values.clips), "utf8"));

const webDir = "/tmp/v6-chromium-web";
mkdirSync(resolve(webDir, "ort"), { recursive: true });

// Copy onnxruntime-web wasm + mjs assets
const ortWebDist = dirname(sdkRequire.resolve("onnxruntime-web"));
for (const fname of readdirSync(ortWebDist)) {
  if (fname.endsWith(".wasm") || fname.endsWith(".mjs")) {
    cpSync(resolve(ortWebDist, fname), resolve(webDir, "ort", fname));
  }
}

await esbuild.build({
  entryPoints: [resolve("tools/v6_chromium_wasm_browser.mjs")],
  bundle: true,
  format: "esm",
  platform: "browser",
  target: ["chrome120"],
  outfile: resolve(webDir, "bundle.js"),
  nodePaths: [resolve("packages/sdk/node_modules"), resolve("node_modules")],
});

writeFileSync(
  resolve(webDir, "index.html"),
  `<!doctype html><html><head><meta charset="utf-8"></head><body><script type="module" src="/bundle.js"></script></body></html>\n`,
);

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json",
  ".onnx": "application/octet-stream",
  ".wav": "audio/wav",
};

const server = http.createServer((req, res) => {
  const url = (req.url || "/").split("?")[0];
  let filePath = null;
  if (url === "/" || url === "/index.html") filePath = resolve(webDir, "index.html");
  else if (url === "/bundle.js") filePath = resolve(webDir, "bundle.js");
  else if (url.startsWith("/ort/")) filePath = resolve(webDir, url.slice(1));
  else if (url === "/assets/stream.onnx") filePath = streamOnnxPath;
  else if (url === "/assets/stream-manifest.json") filePath = resolve(streamDir, "manifest.json");
  else if (url === "/assets/verifier.onnx") filePath = verifierPath;
  else if (url === "/assets/verifier-export.json") filePath = verifierExportPath;
  else if (url === "/assets/ref.json") filePath = refPath;
  else if (url === "/assets/phrases.json") filePath = phrasesPath;
  else if (url === "/assets/gate.json") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(gateCfg));
    return;
  } else if (url.startsWith("/clips/") && url.endsWith(".wav")) {
    const idx = Number(url.slice("/clips/".length, -".wav".length));
    if (Number.isInteger(idx) && idx >= 0 && idx < clips.length) filePath = clips[idx].wavPath;
  }
  if (!filePath || !existsSync(filePath)) {
    res.writeHead(404);
    res.end("Not found");
    return;
  }
  res.writeHead(200, { "Content-Type": MIME[extname(filePath)] || "application/octet-stream" });
  res.end(readFileSync(filePath));
});

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

// 1. Run Node CPU reference on parity clips (3 clips × 15s) and full sessions (3 clips)
const streamBytes = new Uint8Array(readFileSync(streamOnnxPath));
const verifierBytes = new Uint8Array(readFileSync(verifierPath));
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

async function runNodeReference() {
  const sB = await sdk.ortBackend(ortNode, streamBytes, "onnxruntime-node", { executionProviders: ["cpu"], intraOpNumThreads: 1, interOpNumThreads: 1 });
  const vB = await sdk.ortBackend(ortNode, verifierBytes, "onnxruntime-node", { executionProviders: ["cpu"], intraOpNumThreads: 1, interOpNumThreads: 1 });
  const parityClips = [];
  for (let ci = 0; ci < clips.length; ci++) {
    const wav = sdk.decodeWav(readFileSync(clips[ci].wavPath));
    const maxN = Math.min(wav.samples.length, Math.round(wav.sampleRate * 15));
    const sub = wav.samples.subarray(0, maxN);
    const l = sdk.createV6StreamListener(streamManifest, sB, { topK: 5 });
    const chunks = await l.pushAudio(sub, wav.sampleRate);
    chunks.push(...(await l.end()));
    const phonemes = chunks.flatMap((c) => c.evidence.phonemes.map((p) => p.p)).join("");
    const vad = [], holds = [], qual = [];
    for (const c of chunks) {
      for (let i = 0; i < c.vadProbs20ms.length; i++) vad.push(c.vadProbs20ms[i]);
      for (let i = 0; i < c.prosodyHolds20ms.length; i++) holds.push(c.prosodyHolds20ms[i]);
      for (let i = 0; i < c.signalQuality40ms.length; i++) qual.push(c.signalQuality40ms[i]);
    }
    const crop = l.cmvn.slice(20, 140);
    let verSummary = null;
    if (crop) {
      const inDim = verifierManifest.inDim;
      const inName = inDim === 83 ? "feats_83" : "feats_82";
      const T = crop.frames;
      const feats = new Float32Array(T * inDim);
      for (let t = 0; t < T; t++) {
        for (let d = 0; d < 82; d++) feats[t * inDim + d] = crop.data[t * 82 + d];
        if (inDim === 83) feats[t * inDim + 82] = t >= 20 && t < 100 ? 1 : 0;
      }
      const vo = await vB.run({
        [inName]: { type: "float32", data: feats, dims: [1, T, inDim] },
        lengths_10ms: { type: "int64", data: BigInt64Array.from([BigInt(T)]), dims: [1] },
      });
      verSummary = { ph: Array.from(vo.verifier_phonemes.data), holds: Array.from(vo.verifier_holds.data), qual: Array.from(vo.verifier_quality.data) };
    }
    parityClips.push({ id: clips[ci].id, audioSec: +(maxN / wav.sampleRate).toFixed(2), phonemes, vad, holds, qual, verSummary });
  }

  // Full session warnings on Node CPU for exact end-to-end warning parity check
  const verifier = sdk.createV6Verifier(verifierManifest, vB);
  const warningsByClip = {};
  for (const c of clips) {
    const wav = sdk.decodeWav(readFileSync(c.wavPath));
    const sess = sdk.createV6Session({
      index: refIdx,
      phrases,
      model: { manifest: { schema: 2, id: streamManifest.id, file: streamManifest.file, inventory: streamManifest.inventory, vocabSize: streamManifest.vocabSize, tokens: streamManifest.tokens, frameMs: 40, sampleRate: 16000 }, backend: sB },
      streamManifest,
      verifier,
      gate: gateCfg,
      mode: c.passage ? "memorization" : "free",
      passage: c.passage ?? null,
      policy: { pronunciation: true },
      capabilities: { type: "capabilities", v: 1, supported: ["wrong_word", "omitted_word", "added_word", "skipped_passage"], unsupported: [] },
    });
    const confirmed = [];
    const pushN = Math.round(wav.sampleRate * 0.02);
    for (let off = 0; off < wav.samples.length; off += pushN) {
      const evs = await sess.pushAudio(wav.samples.subarray(off, Math.min(wav.samples.length, off + pushN)), wav.sampleRate);
      for (const e of evs) if (e.type === "checker" && e.state === "confirmed") confirmed.push({ errorClass: e.errorClass, location: e.location, confidence: +(e.confidence ?? 0).toFixed(5) });
    }
    for (const e of await sess.end()) if (e.type === "checker" && e.state === "confirmed") confirmed.push({ errorClass: e.errorClass, location: e.location, confidence: +(e.confidence ?? 0).toFixed(5) });
    warningsByClip[c.id] = confirmed;
  }
  await sB.release();
  await vB.release();
  return { parityClips, warningsByClip };
}

function maxArrDiff(a, b) {
  let m = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return +m.toFixed(6);
}

const nodeRef = await runNodeReference();

const browser = await chromium.launch({ headless: true, args: ["--no-sandbox", "--disable-dev-shm-usage"] });
const page = await browser.newPage();
page.on("pageerror", (err) => console.error("[chromium pageerror]", err));
page.on("console", (msg) => {
  if (msg.type() === "error") console.error("[chromium console.error]", msg.text());
});

await page.goto(`http://127.0.0.1:${port}/index.html`, { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => window.__tilawaReady === true, { timeout: 30000 });

const clipsMeta = clips.map((c) => ({ id: c.id, passage: c.passage ?? null }));
const chromeParityRaw = await page.evaluate((m) => window.__tilawaBench.runMultiClipParity(m, 15), clipsMeta);
const chromeFullBench = await page.evaluate((m) => window.__tilawaBench.runSessionBench(m, true), clipsMeta);

await browser.close();
server.close();

const wKey = (w) => `${w.errorClass}@${w.location ? `${w.location.surah}:${w.location.ayah}:${w.location.word}` : "none"}`;
const gateThrOf = (cls) => {
  const mapped = cls === "missing_shadda" ? "shadda" : cls === "vowel_length" ? "madd_natural" : cls;
  return gateCfg?.classes?.[mapped]?.confirmThreshold ?? null;
};

const parityByClip = nodeRef.parityClips.map((n, i) => {
  const c = chromeParityRaw[i];
  const nodeW = nodeRef.warningsByClip[n.id] || [];
  const chromeW = chromeFullBench.warningsByClip[n.id] || [];
  const nSet = new Map(nodeW.map((w) => [wKey(w), w]));
  const cSet = new Map(chromeW.map((w) => [wKey(w), w]));
  const warningDiffs = [];
  for (const [k, w] of nSet.entries()) {
    if (!cSet.has(k)) {
      const thr = gateThrOf(w.errorClass);
      warningDiffs.push({
        side: "node_only",
        key: k,
        confidence: w.confidence,
        confirmThreshold: thr,
        distFromThreshold: thr != null ? +Math.abs(w.confidence - thr).toFixed(5) : null,
      });
    }
  }
  for (const [k, w] of cSet.entries()) {
    if (!nSet.has(k)) {
      const thr = gateThrOf(w.errorClass);
      warningDiffs.push({
        side: "chromium_only",
        key: k,
        confidence: w.confidence,
        confirmThreshold: thr,
        distFromThreshold: thr != null ? +Math.abs(w.confidence - thr).toFixed(5) : null,
      });
    }
  }
  const exactSetMatch = warningDiffs.length === 0 && nodeW.length === chromeW.length;
  return {
    id: n.id,
    audioSec: n.audioSec,
    streamPhonemesExactMatch: n.phonemes === c.phonemes,
    streamPhonemeLenNode: n.phonemes.length,
    streamPhonemeLenChromium: c.phonemes.length,
    streamMaxVadDiff: maxArrDiff(n.vad, c.vad),
    streamMaxHoldsDiff: maxArrDiff(n.holds, c.holds),
    streamMaxQualDiff: maxArrDiff(n.qual, c.qual),
    verifierMaxPhonLogProbDiff: n.verSummary && c.verSummary ? maxArrDiff(n.verSummary.ph, c.verSummary.ph) : null,
    verifierMaxHoldsDiff: n.verSummary && c.verSummary ? maxArrDiff(n.verSummary.holds, c.verSummary.holds) : null,
    verifierMaxQualDiff: n.verSummary && c.verSummary ? maxArrDiff(n.verSummary.qual, c.verSummary.qual) : null,
    nodeSessionWarnings: nodeW.length,
    chromiumSessionWarnings: chromeW.length,
    sessionWarningsExactMatch: exactSetMatch,
    warningDiffs,
  };
});

delete chromeFullBench.warningsByClip;

const report = {
  schema: "tilawa.v6.chromium-wasm-bench/1",
  streamId: streamManifest.id,
  streamBytes: streamBytes.byteLength,
  verifierBytes: verifierBytes.byteLength,
  allClipsExactPhonemeMatch: parityByClip.every((x) => x.streamPhonemesExactMatch),
  allClipsExactWarningMatch: parityByClip.every((x) => x.sessionWarningsExactMatch),
  parityByClip,
  chromiumFullBench: chromeFullBench,
};

writeFileSync(resolve(values.out), JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify(report, null, 2));
