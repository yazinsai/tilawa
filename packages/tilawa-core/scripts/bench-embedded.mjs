#!/usr/bin/env node
/**
 * JS cost of the embedded engine per second of audio, per JS engine (ADR 0002).
 *
 *   npm run build && node scripts/bench-embedded.mjs [--runs 5] [--tier lite] [--engines node,jsc-nojit,qjs] [--chunk-ms 100] [--repeat 1]
 *
 * 1. Records: the bundle on Node with onnxruntime-node as its host, on a real recitation (Yā-Sīn 36:1–5, 28.6 s), in a
 *    memorization and a free session. It keeps every model output the engine reads (the recurrent states only by size)
 *    and the events, and checks they equal `@tilawa/core/node`'s on the same audio.
 * 2. Replays: the same bundle in each engine, its host returning the recorded outputs, so only JS is timed: fbank,
 *    listener decode, tracker, checker, and copying every output (states included) into fresh buffers as a host would.
 *    Each replay must reproduce the recorded events exactly.
 *
 * Needs the tier's model at `<--models-dir, default ~/.cache/tilawa>/<id>@<version>/model.onnx` and ffmpeg.
 * JavaScriptCore is macOS's built-in `jsc` (a shell) and `jscontext`, the JSContext an app embeds (built here with swiftc
 * from bench-embedded-jscontext.swift). QuickJS is `qjs` (`brew install quickjs`), QuickJS-ng `--qjs-ng <path>`.
 */
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { parseArgs } from "node:util";
import vm from "node:vm";
import * as ort from "onnxruntime-node";
import { build } from "esbuild";

const pkgDir = new URL("..", import.meta.url).pathname;
const { values: a } = parseArgs({
  options: {
    runs: { type: "string", default: "5" },
    tier: { type: "string", default: "lite" },
    engines: { type: "string", default: "node,jsc,jsc-nojit,jscontext,qjs,qjs-ng" },
    "chunk-ms": { type: "string", default: "100" },
    /** Recites the clip this many times in one session (a long session: does the cost per second grow?). */
    repeat: { type: "string", default: "1" },
    "models-dir": { type: "string", default: process.env.TILAWA_CACHE_DIR ?? join(homedir(), ".cache", "tilawa") },
    clip: { type: "string", default: join(pkgDir, "../../web/frontend/e2e/fixtures/multi_036_001_005.wav") },
    "qjs-ng": { type: "string", default: "/opt/homebrew/opt/quickjs-ng/bin/qjs" },
    out: { type: "string", default: join(tmpdir(), "tilawa-bench-embedded") },
  },
});
const runs = Number(a.runs);
const chunk = (16000 * Number(a["chunk-ms"])) / 1000;
const out = a.out;
mkdirSync(out, { recursive: true });
const bundlePath = join(pkgDir, "dist/embedded/tilawa-embedded.js");
const bundle = readFileSync(bundlePath, "utf8");
const refPath = join(pkgDir, "assets/ref-v6-45.json");
const JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc";
const ENGINES = {
  node: { cmd: [process.execPath], prelude: "node" },
  jsc: { cmd: [JSC], prelude: "jsc" },
  "jsc-nojit": { cmd: [JSC, "--useJIT=false"], prelude: "jsc" },
  jscontext: { cmd: [join(out, "jscontext")], prelude: "jscontext" },
  qjs: { cmd: ["qjs", "--std", "--script"], prelude: "qjs" },
  "qjs-ng": { cmd: [a["qjs-ng"], "--std", "--script"], prelude: "qjs" },
};
const MODES = { memorization: { surah: 36, fromAyah: 1, toAyah: 5 }, free: null };

// --- 1. Record --------------------------------------------------------------------------------------------------
const pcmPath = join(out, "clip-16k.f32");
execFileSync("ffmpeg", ["-v", "error", "-y", "-i", a.clip, "-ac", "1", "-ar", "16000", "-f", "f32le", pcmPath]);
const once = new Float32Array(readFileSync(pcmPath).buffer.slice(0));
const pcm = new Float32Array(once.length * Number(a.repeat));
for (let i = 0; i < Number(a.repeat); i++) pcm.set(once, i * once.length);
writeFileSync(pcmPath, pcm);
const seconds = pcm.length / 16000;

/** The session the harness runs too: the clip in `chunk`-sample pushes, then end(). */
async function session(tilawa, passage) {
  const s = passage ? tilawa.startMemorization(passage) : tilawa.startFreeRecitation();
  const events = [];
  s.subscribe((e) => events.push(e));
  for (let i = 0; i < pcm.length; i += chunk) s.pushAudio(pcm.subarray(i, i + chunk), 16000);
  await s.end();
  return JSON.stringify(events);
}

vm.runInThisContext(bundle, { filename: bundlePath });
const Tilawa = globalThis.Tilawa;
let ortMs = 0;
let rec = null;
const blobs = [];
let blobBytes = 0;
let ortSession = null;
const host = {
  backend: "onnxruntime-node",
  async loadModel(file) {
    const path = join(a["models-dir"], file.key);
    if (!existsSync(path)) throw new Error(`No model at ${path}`);
    ortSession = await ort.InferenceSession.create(path, { executionProviders: ["cpu"], intraOpNumThreads: 1, graphOptimizationLevel: "all" });
    return 1;
  },
  async run(_model, feeds) {
    const input = {};
    for (const f of feeds) input[f.name] = new ort.Tensor(f.type, f.type === "int64" ? new BigInt64Array(f.data) : new Float32Array(f.data), f.dims);
    const t0 = performance.now();
    const res = await ortSession.run(input);
    ortMs += performance.now() - t0;
    const fed = new Set(feeds.map((f) => f.name));
    const outs = Object.entries(res).map(([name, t]) => ({ name, type: t.type, dims: [...t.dims], data: t.data.buffer.slice(t.data.byteOffset, t.data.byteOffset + t.data.byteLength) }));
    rec?.push(outs.map((o) => {
      // A recurrent state goes back in unread: the replay only needs its size.
      if (name2state(o.name, fed)) return { name: o.name, type: o.type, dims: o.dims, bytes: o.data.byteLength, state: true };
      blobs.push(Buffer.from(o.data));
      blobBytes += o.data.byteLength;
      return { name: o.name, type: o.type, dims: o.dims, bytes: o.data.byteLength, offset: blobBytes - o.data.byteLength };
    }));
    return outs;
  },
  release: () => ortSession.release(),
  loadText: () => readFileSync(refPath, "utf8"),
};
const name2state = (name, fed) => name.startsWith("new_") && fed.has(name.slice(4));

const tilawa = await Tilawa.create({ tier: a.tier }, host);
const node = await import(join(pkgDir, "dist/node.js"));
const sdk = await node.createTilawa({ tier: a.tier, cacheDir: a["models-dir"] });
const index = { seconds, tier: a.tier, chunk, modes: {} };
for (const [mode, passage] of Object.entries(MODES)) {
  rec = [];
  ortMs = 0;
  const events = await session(tilawa, passage);
  const live = await session(sdk, passage);
  if (events !== live) throw new Error(`${mode}: the embedded bundle's events differ from @tilawa/core/node's`);
  index.modes[mode] = { passage, runs: rec, digest: digest(events), events: JSON.parse(events).length, ortMs };
  rec = null;
}
await tilawa.dispose();
await sdk.dispose();
writeFileSync(join(out, "outputs.bin"), Buffer.concat(blobs));
writeFileSync(join(out, "index.json"), JSON.stringify(index));

function digest(s) {
  return createHash("sha256").update(s).digest("hex").slice(0, 16);
}

// --- 2. Replay --------------------------------------------------------------------------------------------------
// Fbank alone, from the same source, in each engine.
await build({
  stdin: { contents: 'export { Fbank } from "./src/runtime/fbank.js"; export { createV6StreamListener } from "./src/runtime/v6-listener.js"; export { MODEL_REGISTRY } from "./src/registry.js";', resolveDir: pkgDir, loader: "ts" },
  bundle: true, format: "iife", globalName: "Probe", platform: "neutral", target: ["es2022", "safari15"], outfile: join(out, "probe.js"), logLevel: "warning",
});

const PRELUDES = {
  node: `const fs = require("node:fs"); const readText = (p) => fs.readFileSync(p, "utf8");
    const readBinary = (p) => { const b = fs.readFileSync(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
    const print = console.log; const now = () => performance.now();`,
  jsc: `const readText = (p) => readFile(p); const readBinary = (p) => readFile(p, "binary").buffer; const now = () => preciseTime() * 1000;`,
  qjs: `const readText = (p) => std.loadFile(p);
    const readBinary = (p) => { const f = std.open(p, "rb"); f.seek(0, std.SEEK_END); const n = f.tell(); f.seek(0, std.SEEK_SET);
      const b = new ArrayBuffer(n); f.read(b, 0, n); f.close(); return b; };
    const now = () => performance.now();`,
  jscontext: "", // the Swift runner defines now, print, readText and readBinary
};

/** Runs inside each engine after the prelude, the probe and the bundle; prints one JSON line. */
async function harness(dir, mode, evalMs) {
  const index = JSON.parse(readText(dir + "/index.json"));
  const m = index.modes[mode];
  const blob = readBinary(dir + "/outputs.bin");
  const pcm = new Float32Array(readBinary(dir + "/clip-16k.f32"));
  const ref = readText(dir + "/ref.json");
  let call = 0;
  let hostMs = 0;
  const host = {
    backend: "onnxruntime-node",
    loadModel: () => 1,
    loadText: () => ref,
    release() {},
    run() {
      const t0 = now();
      const outs = m.runs[call++].map((o) => ({ name: o.name, type: o.type, dims: o.dims, data: o.state ? new ArrayBuffer(o.bytes) : blob.slice(o.offset, o.offset + o.bytes) }));
      hostMs += now() - t0;
      return outs;
    },
  };
  let t = now();
  const tilawa = await Tilawa.create({ tier: index.tier }, host);
  const createMs = now() - t;
  t = now();
  const s = m.passage ? tilawa.startMemorization(m.passage) : tilawa.startFreeRecitation();
  const events = [];
  s.subscribe((e) => events.push(e));
  for (let i = 0; i < pcm.length; i += index.chunk) s.pushAudio(pcm.subarray(i, i + index.chunk), 16000);
  await s.end();
  const sessionMs = now() - t;
  const calls = call;
  const sessionHostMs = hostMs;
  // The parts, after the session: fbank alone, then the listener alone (fbank, model I/O and decode; no tracker or checker).
  const fb = new Probe.Fbank();
  t = now();
  for (let i = 0; i < pcm.length; i += index.chunk) fb.push(pcm.subarray(i, i + index.chunk));
  const fbankMs = now() - t;
  call = 0;
  const manifest = Probe.MODEL_REGISTRY.tiers.find((x) => x.tier === index.tier).manifest;
  const arrays = { float32: Float32Array, int64: BigInt64Array };
  const backend = { name: "replay", release() {}, async run() {
    const r = {};
    for (const o of host.run()) r[o.name] = { type: o.type, dims: o.dims, data: new arrays[o.type](o.data) };
    return r;
  } };
  const listener = Probe.createListener({ manifest, backend, supported: [] }, { posteriors: true });
  t = now();
  for (let i = 0; i < pcm.length; i += index.chunk) await listener.push(pcm.subarray(i, i + index.chunk), 16000);
  await listener.end();
  const listenerMs = now() - t;
  const json = JSON.stringify(events);
  print(JSON.stringify({ evalMs, createMs, sessionMs, fbankMs, listenerMs, hostMs: sessionHostMs, calls, listenerCalls: call, expected: m.runs.length, events: events.length, json }));
}

writeFileSync(join(out, "ref.json"), readFileSync(refPath));
const engines = a.engines.split(",");
if (engines.includes("jscontext"))
  execFileSync("swiftc", ["-O", join(pkgDir, "scripts/bench-embedded-jscontext.swift"), "-o", ENGINES.jscontext.cmd[0]]);
const results = {};
for (let r = 0; r < runs; r++) {
  for (const mode of Object.keys(MODES)) {
    for (const name of engines) {
      const e = ENGINES[name];
      const file = join(out, `run-${e.prelude}-${mode}.js`);
      writeFileSync(file, [
        PRELUDES[e.prelude],
        readFileSync(join(out, "probe.js"), "utf8"),
        "var __t0 = now();",
        bundle,
        "var __evalMs = now() - __t0;",
        `(${harness})(${JSON.stringify(out)}, ${JSON.stringify(mode)}, __evalMs).catch((e) => print("ERROR " + e + "\\n" + e.stack));`,
      ].join("\n"));
      const stdout = execFileSync(e.cmd[0], [...e.cmd.slice(1), file], { maxBuffer: 256 << 20 }).toString().trim().split("\n").at(-1);
      if (!stdout.startsWith("{")) throw new Error(`${name} ${mode}: ${stdout}`);
      const res = JSON.parse(stdout);
      if (res.calls !== res.expected || res.listenerCalls !== res.expected || digest(res.json) !== index.modes[mode].digest)
        throw new Error(`${name} ${mode}: replay differs from the recording (${res.calls}/${res.expected} runs, ${res.events} events)`);
      delete res.json;
      ((results[mode] ??= {})[name] ??= []).push(res);
      process.stderr.write(`run ${r + 1}/${runs} ${mode} ${name}: ${(res.sessionMs / seconds).toFixed(1)} ms/s\n`);
    }
  }
}

// --- Report -----------------------------------------------------------------------------------------------------
const med = (xs) => [...xs].sort((x, y) => x - y)[Math.floor(xs.length / 2)];
const fmt = (xs) => `${med(xs).toFixed(1)} (${Math.min(...xs).toFixed(1)}–${Math.max(...xs).toFixed(1)})`;
console.log(`\n${a.tier} tier, ${seconds.toFixed(1)} s clip, ${a["chunk-ms"]} ms pushes, median (min–max) of ${runs} runs. ms of JS per audio second unless noted.`);
console.log(`ORT inference (onnxruntime-node, 1 thread, this machine): ${Object.entries(index.modes).map(([m, x]) => `${m} ${(x.ortMs / seconds).toFixed(1)} ms/s`).join(", ")}\n`);
console.log("| mode | engine | session (all JS) | fbank | without fbank | listener (incl. fbank) | tracker + checker | host copies | bundle eval (ms) | create (ms) |");
console.log("|---|---|---|---|---|---|---|---|---|---|");
for (const [mode, byEngine] of Object.entries(results))
  for (const [name, rs] of Object.entries(byEngine)) {
    const per = (f) => rs.map((x) => f(x) / seconds);
    console.log(`| ${mode} | ${name} | ${fmt(per((x) => x.sessionMs))} | ${fmt(per((x) => x.fbankMs))} | ${fmt(per((x) => x.sessionMs - x.fbankMs))} | ${fmt(per((x) => x.listenerMs))} | ${fmt(per((x) => x.sessionMs - x.listenerMs))} | ${fmt(per((x) => x.hostMs))} | ${fmt(rs.map((x) => x.evalMs))} | ${fmt(rs.map((x) => x.createMs))} |`);
  }
writeFileSync(join(out, "results.json"), JSON.stringify({ index: { ...index, modes: Object.fromEntries(Object.entries(index.modes).map(([k, v]) => [k, { ...v, runs: v.runs.length }])) }, results }, null, 1));
