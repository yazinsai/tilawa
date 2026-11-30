/** Device bench on the 40 KB tiny-v2 fixture, onnxruntime-web WASM and onnxruntime-node. No network, no GPU.
 * Needs `pnpm install` (and, for the --wav case, `pnpm --filter @tilawa/core build && pnpm --filter @tilawa/sdk build`).
 * Run: node --test tools/test_v2_device_bench.mjs
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { bench, percentile, syntheticFrames, wasmSimd } from './v2_device_bench.mjs';

const fixture = fileURLToPath(new URL('../packages/sdk/test/fixtures/tiny-v2', import.meta.url));
const wav = fileURLToPath(new URL('../packages/sdk/test/fixtures/tlog-clean-00010-630.wav', import.meta.url));
const script = fileURLToPath(new URL('./v2_device_bench.mjs', import.meta.url));
const req = createRequire(new URL('../packages/sdk/package.json', import.meta.url));
const manifest = JSON.parse(readFileSync(`${fixture}/manifest.json`, 'utf8'));
const bytes = new Uint8Array(readFileSync(`${fixture}/${manifest.file}`));
const ortWeb = await import(pathToFileURL(req.resolve('onnxruntime-web')).href);
const ortNode = await import(pathToFileURL(req.resolve('onnxruntime-node')).href);
ortWeb.env.wasm.numThreads = 1;

test('helpers: percentile, deterministic synthetic features, SIMD probe', () => {
  assert.equal(percentile([5, 1, 3, 2, 4], 0.5), 3);
  assert.equal(percentile([5, 1, 3, 2, 4], 0.99), 5);
  assert.equal(percentile([], 0.5), null);
  assert.deepEqual(syntheticFrames(3, 80, 7), syntheticFrames(3, 80, 7));
  assert.notDeepEqual(syntheticFrames(3, 80, 7), syntheticFrames(3, 80, 8));
  assert.equal(typeof wasmSimd(), 'boolean');
});

test('WASM streaming bench reports latency, RTF, memory and thermal drift', async () => {
  let peak = 0;
  const r = await bench({ ort: ortWeb, bytes, manifest, durationS: 6.4, ep: 'wasm',
    memory: () => ({ rss: (peak += 1e6) }) });
  assert.equal(r.config.hops, 20); // 6.4 s / 320 ms
  assert.equal(r.config.hopMs, 320);
  assert.equal(r.algorithmicLatencyMs, 450); // 320 ms hop + 130 ms lookahead (window 45, shift 32)
  assert.ok(r.chunkMs.p50 > 0 && r.chunkMs.p50 <= r.chunkMs.p95 && r.chunkMs.p95 <= r.chunkMs.p99);
  assert.ok(r.e2eLatencyMs.p50 >= 450);
  assert.ok(Math.abs(r.hopLatencyMs - (320 + r.chunkMs.p95)) < 1e-6);
  assert.ok(r.rtf > 0 && r.rtf < 1);
  assert.equal(r.thermal.hopsPerTenth, 2);
  assert.ok(Number.isFinite(r.thermal.driftRatio) && r.thermal.driftRatio > 0);
  assert.equal(r.peakMemoryMb.rss, 20);
  assert.ok(Number.isFinite(r.outputChecksum));
});

test('same graph, same synthetic input: node CPU and WASM agree, and reruns are deterministic', async () => {
  const run = (ort, ep) => bench({ ort, bytes, manifest, durationS: 3.2, ep, warmup: 1 });
  const [a, b, c] = [await run(ortWeb, 'wasm'), await run(ortNode, 'cpu'), await run(ortWeb, 'wasm')];
  assert.equal(a.outputChecksum, c.outputChecksum);
  assert.ok(Math.abs(a.outputChecksum - b.outputChecksum) < 1e-2, `${a.outputChecksum} vs ${b.outputChecksum}`);
});

test('realtime pacing holds hops to the wall clock', async () => {
  const r = await bench({ ort: ortWeb, bytes, manifest, durationS: 0.96, realtime: true, warmup: 0 });
  assert.equal(r.config.hops, 3);
  assert.ok(r.wallS >= 0.9, `wall ${r.wallS}s`);
});

test('CLI: node runtime with real audio features, JSON on stdout', { skip: !existsSync(new URL('../packages/sdk/dist/node.js', import.meta.url)) && 'SDK not built' }, () => {
  const out = JSON.parse(execFileSync('node', [script, '--model', fixture, '--runtime', 'node', '--duration-s', '3.2', '--wav', wav],
    { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }));
  assert.equal(out.schema, 'tilawa.v2.device-bench/1');
  assert.equal(out.config.features, 'wav');
  assert.equal(out.host.runtime, 'onnxruntime-node/cpu');
  assert.equal(out.model.sha256, manifest.sha256);
});
