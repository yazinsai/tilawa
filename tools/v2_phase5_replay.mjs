/**
 * Phase 5 frozen replay: one recording through the research engine (packages/core + packages/sdk built at the frozen
 * commit) with a Tilawa-v2 model and ref-v3. Called by modal/v2_phase5_eval.py. Only audio, mode and passage reach the
 * engine, never labels. `decoded` is the listener's phoneme stream for PER; evidence itself is not kept.
 *
 *   node tools/v2_phase5_replay.mjs <config.json> <out.json>
 *   config: { engineDir, audio, modelDir, job: { id, suite, mode, passage, policy }, pushMs? }
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export async function replay({ engineDir, audio, modelDir, job, pushMs = 20 }) {
  const load = (p) => import(pathToFileURL(join(engineDir, p)).href);
  const [sdk, core] = await Promise.all([load('packages/sdk/dist/node.js'), load('packages/core/dist/index.js')]);
  const asset = (p) => JSON.parse(readFileSync(join(engineDir, 'packages/core/assets', p), 'utf8'));
  const reference = core.loadReferenceIndex(asset('ref-v3.json'));
  const model = await sdk.loadNodeModel(modelDir, { threads: 1 });
  const engine = sdk.createEngine({ reference, phrases: asset('phrases-v1.json'), model, recordEvidence: true });
  const wav = sdk.decodeWav(readFileSync(audio));
  if (wav.sampleRate !== 16000) throw new Error('Expected pre-normalized 16 kHz WAV');
  const session = job.mode === 'memorization'
    ? engine.startMemorization(job.passage, job.policy ?? {})
    : engine.startFreeRecitation(job.policy ?? {});
  const events = [];
  let ending = false;
  session.subscribe((event) => events.push({ duringEnd: ending, event }));
  const push = Math.round((pushMs * 16000) / 1000);
  const started = performance.now();
  for (let i = 0; i < wav.samples.length; i += push) await session.pushAudio(wav.samples.subarray(i, i + push), 16000);
  ending = true;
  await session.end();
  const runtimeMs = performance.now() - started;
  const lock = events.find((r) => r.event.type === 'position' && r.event.state === 'locked');
  return {
    schema: 'tilawa.v2.phase5-replay/1', id: job.id, suite: job.suite, nodeVersion: process.version,
    model: model.manifest.id, referenceVersion: reference.version, durationS: wav.samples.length / 16000,
    mode: session.mode, passage: session.passage, pushMs, events,
    decoded: session.evidence().flatMap((c) => c.phonemes.map((p) => p.p)).join(''),
    finalMistakes: session.mistakes(), firstLockS: lock ? lock.event.timeMs / 1000 : null, runtimeMs,
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [config, output] = process.argv.slice(2);
  const result = await replay(JSON.parse(readFileSync(config, 'utf8')));
  writeFileSync(output, JSON.stringify(result, (_k, v) => (ArrayBuffer.isView(v) ? Array.from(v) : v)));
}
