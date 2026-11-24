/** Frozen SDK streaming replay. Called by Modal; no training/research engine imports. */
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { isDeepStrictEqual } from 'node:util';

export async function replay({ sdkDir, audio, job, tier, modelDir, allowFixture = false }) {
  const { createTilawa, readWav } = await import(pathToFileURL(join(sdkDir, 'dist/node.js')).href);
  const registry = JSON.parse(readFileSync(join(sdkDir, 'src/runtime/models-v1.json')));
  const entry = registry.tiers.find(x => x.tier === tier);
  const manifest = JSON.parse(readFileSync(join(modelDir, 'manifest.json')));
  const sha = createHash('sha256').update(readFileSync(join(modelDir, manifest.file))).digest('hex');
  if (!allowFixture && (entry.sha256 !== sha || manifest.id !== entry.id || !isDeepStrictEqual(manifest, entry.manifest))) {
    throw new Error('Model bytes/manifest differ from frozen rc.1 registry');
  }
  const tilawa = await createTilawa({ modelDir, tier, threads: 1, recordEvidence: true });
  try {
    const wav = await readWav(audio);
    if (wav.sampleRate !== 16000) throw new Error('Expected pre-normalized 16kHz WAV');
    const policy = job.policy ?? {};
    const session = job.mode === 'memorization'
      ? tilawa.startMemorization(job.passage, policy)
      : tilawa.startFreeRecitation(policy);
    const events = [];
    let ending = false;
    session.subscribe(event => events.push({ emittedAtMs: session.now(), duringEnd: ending, event }));
    const started = performance.now();
    for (let i = 0; i < wav.samples.length; i += 320) {
      await session.pushAudio(wav.samples.subarray(i, i + 320), 16000);
    }
    ending = true;
    await session.end();
    const evidence = session.evidence();
    return {
      schema: 'tilawa.v2.baseline-replay/1', recordedAt: new Date().toISOString(),
      nodeVersion: process.version, onnxruntimeNodeVersion: '1.30.0', id: job.id, suite: job.suite, tier,
      durationS: wav.samples.length / 16000, clockOffsetMs: job.clockOffsetMs,
      partialSession: job.partialSession, model: tilawa.model, policy: session.policy,
      mode: session.mode, passage: session.passage, events, evidence,
      finalMistakes: session.mistakes(), runtimeMs: performance.now() - started,
      flags: { pushMs: 20, vad: false, threads: 1, originalVad: job.originalReport?.session.vad ?? false },
      limitation: job.partialSession ? 'Replay begins at saved audio start; original prehistory is unavailable.' : null,
    };
  } finally {
    await tilawa.dispose();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [config, output] = process.argv.slice(2);
  const result = await replay(JSON.parse(readFileSync(config)));
  writeFileSync(output, JSON.stringify(result, (_key, value) => ArrayBuffer.isView(value) ? Array.from(value) : value));
}
