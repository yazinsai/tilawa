/** Integration test: real frozen SDK + tiny ONNX fixture, no network or GPU.
 * Build the SDK first: cd packages/tilawa-core && npm ci && npm run build
 * Run: node --test tools/test_v2_phase0_replay.mjs
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { replay } from './v2_phase0_replay.mjs';
const sdkDir = fileURLToPath(new URL('../packages/tilawa-core', import.meta.url));
const audio = `${sdkDir}/test/fixtures/tlog-clean-00010-630.wav`;
const modelDir = `${sdkDir}/test/fixtures/tiny`;
const job = { id: 'fixture', suite: 'fixture', mode: 'free', clockOffsetMs: 12000, partialSession: true };

test('production hash guard rejects tiny/non-rc1 model', async () => {
  await assert.rejects(replay({ sdkDir, audio, modelDir, job, tier: 'full' }), /differ from frozen/);
});
test('20ms real ONNX replay retains session clock, evidence and every position', async () => {
  const result = await replay({ sdkDir, audio, modelDir, job, tier: 'full', allowFixture: true });
  assert.ok(result.durationS > 1);
  assert.equal(result.clockOffsetMs, 12000);
  assert.equal(result.partialSession, true);
  assert.equal(result.flags.pushMs, 20);
  assert.equal(result.flags.vad, false);
  assert.ok(result.evidence.length > 0);
  assert.ok(result.events.some(x => x.event.type === 'position'));
  assert.equal(result.events[0].event.type, 'capabilities');
  assert.ok(result.events.every(x => x.emittedAtMs <= result.durationS * 1000 + 1));
  assert.ok(result.events.some(x => x.duringEnd));
  assert.deepEqual(result.policy.confirm, { after: 'delay', ms: 2500 });
});
