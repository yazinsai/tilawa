/**
 * Device floor (B1) + thermal RTF benchmark for a Tilawa-v2 streaming export (PLAN-v2 Phase 5.6, bench-v2 §3.2).
 *
 * Streams `--duration-s` of audio features hop by hop through the ONNX graph, carrying its streaming state, and
 * reports chunk inference p50/p95/p99 ms, end-to-end latency (algorithmic hop + lookahead, queueing, compute), RTF,
 * peak memory and the thermal drift ratio (mean compute of the last 10% of hops / the first 10%, warmup excluded).
 * Features are deterministic synthetic log-mels (seeded) or, with `--wav`, the SDK fbank of a real 16 kHz WAV,
 * looped to the duration. Compute is input-independent to first order, so synthetic is the default floor run.
 *
 *   node tools/v2_device_bench.mjs --model <export dir> [--runtime wasm|node] [--duration-s 600] [--realtime]
 *        [--wav <16k wav>] [--threads 1] [--warmup 3] [--seed 1] [--out bench.json]
 *
 * `--realtime` waits for each hop's wall-clock arrival, as a microphone would: use it for thermal runs. `--wav` needs
 * the research SDK built (`pnpm --filter @tilawa/core build && pnpm --filter @tilawa/sdk build`).
 *
 * Phones (Snapdragon 7xx Android Chrome; iPhone XR/11 Safari): serve the repo root on the LAN, e.g.
 *   python3 -m http.server 8000 --bind 0.0.0.0
 * copy the export dir under a served folder (.scratch/ is gitignored, never commit models), then open
 *   http://<mac-ip>:8000/tools/v2_device_bench.html?model=../.scratch/models/full-c16-int8/&duration=600&realtime=1
 * on the phone, screen on, unplugged, and save the JSON it prints. Single-threaded WASM is the floor (no COOP/COEP).
 */

// wasm-feature-detect's SIMD probe: a module using v128 validates only where WASM SIMD is supported.
const SIMD_PROBE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);
export const wasmSimd = () => WebAssembly.validate(SIMD_PROBE);

/** mulberry32: a deterministic PRNG so synthetic runs are identical across devices. */
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Log-mel-like frames: a slow per-band envelope plus noise, in the fbank's natural range (about -15..5). */
export function syntheticFrames(n, mels, seed = 1) {
  const r = rng(seed), out = [];
  for (let t = 0; t < n; t++) {
    const f = new Float32Array(mels);
    for (let m = 0; m < mels; m++) f[m] = -6 + 4 * Math.sin(t / 37 + m / 9) + 3 * (r() - 0.5) - m / 20;
    out.push(f);
  }
  return out;
}

export function percentile(xs, q) {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.ceil(q * s.length) - 1))];
}

const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);

/**
 * Runtime-neutral core, shared by the CLI and the browser page. `ort` is onnxruntime-node or onnxruntime-web,
 * `frames` the feature frames to loop over (default synthetic), `memory()` returns current bytes by kind.
 */
export async function bench({ ort, bytes, manifest, durationS = 600, frames, realtime = false, warmup = 3,
  threads = 1, ep = 'wasm', memory = () => ({}), seed = 1, onProgress = () => {} }) {
  const m = manifest, mels = m.fbank.mels, hopMs = m.shift * 10, lookaheadMs = (m.window - m.shift) * 10;
  const session = await ort.InferenceSession.create(bytes, { executionProviders: [ep], intraOpNumThreads: threads, graphOptimizationLevel: 'all' });
  const zeros = () => Object.fromEntries(m.states.map((s) => {
    const n = s.shape.reduce((a, b) => a * b, 1);
    return [s.name, new ort.Tensor(s.dtype, s.dtype === 'int64' ? new BigInt64Array(n) : new Float32Array(n), s.shape)];
  }));
  const hops = Math.max(1, Math.floor((durationS * 1000) / hopMs));
  const src = frames ?? syntheticFrames(m.window + m.shift * Math.min(hops, 256), mels, seed);
  const window = (h) => {
    const x = new Float32Array(m.window * mels);
    for (let i = 0; i < m.window; i++) x.set(src[(h * m.shift + i) % src.length], i * mels);
    return new ort.Tensor('float32', x, [1, m.window, mels]);
  };
  let states = zeros();
  const step = async (h) => {
    const out = await session.run({ x: window(h), ...states });
    states = Object.fromEntries(m.states.map((s) => [s.name, out[`new_${s.name}`]]));
    return out;
  };
  for (let i = 0; i < warmup; i++) await step(i);
  states = zeros();

  const compute = [], e2e = [], peak = {};
  const now = () => performance.now();
  const start = now();
  let done = 0, last;
  for (let h = 0; h < hops; h++) {
    const arrive = (h + 1) * hopMs; // ms after start the hop's last sample exists
    if (realtime) { const wait = start + arrive - now(); if (wait > 0) await new Promise((r) => setTimeout(r, wait)); }
    const t0 = now();
    last = await step(h);
    const ms = now() - t0;
    compute.push(ms);
    // Queue as a microphone would: a hop starts once it has arrived and the previous hop is done.
    done = Math.max(arrive, realtime ? t0 - start : done) + ms;
    e2e.push(done - arrive + hopMs + lookaheadMs);
    for (const [k, v] of Object.entries(memory())) peak[k] = Math.max(peak[k] ?? 0, v);
    if (h % 50 === 0) onProgress(h, hops);
  }
  const tenth = Math.max(1, Math.floor(hops / 10));
  const early = mean(compute.slice(0, tenth)), late = mean(compute.slice(-tenth));
  const total = compute.reduce((a, b) => a + b, 0);
  const lp = last?.log_probs?.data;
  await session.release?.();
  const r3 = (x) => (x === null ? null : Math.round(x * 1000) / 1000);
  return {
    schema: 'tilawa.v2.device-bench/1',
    model: { id: m.id, format: m.format, chunk: m.chunk, bytes: m.bytes, sha256: m.sha256 },
    config: { durationS, hops, hopMs, lookaheadMs, realtime, warmup, threads, ep, seed, features: frames ? 'wav' : 'synthetic' },
    chunkMs: { p50: r3(percentile(compute, 0.5)), p95: r3(percentile(compute, 0.95)), p99: r3(percentile(compute, 0.99)), max: r3(Math.max(...compute)), mean: r3(mean(compute)) },
    algorithmicLatencyMs: hopMs + lookaheadMs,
    e2eLatencyMs: { p50: r3(percentile(e2e, 0.5)), p95: r3(percentile(e2e, 0.95)), p99: r3(percentile(e2e, 0.99)) },
    hopLatencyMs: r3(hopMs + percentile(compute, 0.95)),
    rtf: Math.round((total / (hops * hopMs)) * 1e6) / 1e6,
    wallS: r3((now() - start) / 1000),
    thermal: { earlyMeanMs: r3(early), lateMeanMs: r3(late), driftRatio: r3(late / early), hopsPerTenth: tenth },
    peakMemoryMb: Object.fromEntries(Object.entries(peak).map(([k, v]) => [k, r3(v / 1e6)])),
    outputChecksum: lp ? r3(Array.from(lp).reduce((a, b) => a + b, 0)) : null,
    note: 'hopLatencyMs = hop + p95 compute (the PLAN-v2 480 ms c16 / 600 ms c24 bar); e2e adds lookahead and queueing.',
  };
}

async function cli() {
  const { parseArgs } = await import('node:util');
  const { readFileSync, writeFileSync } = await import('node:fs');
  const { createRequire } = await import('node:module');
  const { join } = await import('node:path');
  const { pathToFileURL } = await import('node:url');
  const { values: v } = parseArgs({ options: {
    model: { type: 'string' }, runtime: { type: 'string', default: 'wasm' }, 'duration-s': { type: 'string', default: '600' },
    wav: { type: 'string' }, realtime: { type: 'boolean', default: false }, threads: { type: 'string', default: '1' },
    warmup: { type: 'string', default: '3' }, seed: { type: 'string', default: '1' }, out: { type: 'string' },
  } });
  if (!v.model || !['wasm', 'node'].includes(v.runtime)) throw new Error('--model <dir> is required; --runtime wasm|node');
  const sdk = new URL('../packages/sdk/', import.meta.url);
  const req = createRequire(new URL('package.json', sdk));
  const ort = await import(pathToFileURL(req.resolve(v.runtime === 'wasm' ? 'onnxruntime-web' : 'onnxruntime-node')).href);
  const threads = Number(v.threads);
  if (v.runtime === 'wasm') ort.env.wasm.numThreads = threads;
  const manifest = JSON.parse(readFileSync(join(v.model, 'manifest.json'), 'utf8'));
  const bytes = new Uint8Array(readFileSync(join(v.model, manifest.file)));
  let frames;
  if (v.wav) {
    const { Fbank, decodeWav } = await import(new URL('dist/node.js', sdk).href);
    const wav = decodeWav(readFileSync(v.wav));
    if (wav.sampleRate !== 16000) throw new Error('--wav must be 16 kHz');
    frames = new Fbank().push(wav.samples);
  }
  const result = await bench({
    ort, bytes, manifest, frames, durationS: Number(v['duration-s']), realtime: v.realtime, threads,
    warmup: Number(v.warmup), seed: Number(v.seed), ep: v.runtime === 'wasm' ? 'wasm' : 'cpu',
    memory: () => { const u = process.memoryUsage(); return { rss: u.rss, heapUsed: u.heapUsed, arrayBuffers: u.arrayBuffers }; },
    onProgress: (h, n) => process.stderr.write(`\r${h}/${n} hops`),
  });
  result.host = { runtime: v.runtime === 'wasm' ? 'onnxruntime-web/wasm' : 'onnxruntime-node/cpu', node: process.version,
    platform: `${process.platform}-${process.arch}`, wasmSimd: wasmSimd() };
  process.stderr.write('\n');
  const text = JSON.stringify(result, null, 2);
  if (v.out) writeFileSync(v.out, text + '\n');
  console.log(text);
}

if (typeof process !== 'undefined' && process.argv?.[1] && import.meta.url === (await import('node:url')).pathToFileURL(process.argv[1]).href) await cli();
