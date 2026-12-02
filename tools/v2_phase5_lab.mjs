/** Decode only the requested lab split, using the manifest's actual per-variant audio paths.
 * Writes a derived manifest beside the evidence, never into the read-only lab volume.
 * node tools/v2_phase5_lab.mjs <manifest> <model-dir> <listener> <out> [practice|exam]
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export async function decodeLab(manifestPath, modelDir, listener, out, split = 'exam') {
  if (!['practice', 'exam'].includes(split)) throw new Error('split must be practice or exam');
  const base = dirname(resolve(manifestPath));
  const source = JSON.parse(readFileSync(manifestPath, 'utf8'));
  const sdk = await import('../packages/sdk/dist/node.js');
  const core = await import('../packages/core/dist/index.js');
  const model = await sdk.loadNodeModel(resolve(modelDir), { threads: 1 });
  const asset = p => JSON.parse(readFileSync(new URL(`../packages/core/assets/${p}`, import.meta.url), 'utf8'));
  const reference = core.loadReferenceIndex(asset('ref-v3.json'));
  const engine = sdk.createEngine({ reference, model, phrases: asset('phrases-v1.json'), recordEvidence: true });
  const sessions = [];
  mkdirSync(out, { recursive: true });
  try {
    for (const row of source.sessions.filter(e => e.split === split)) {
      const session = typeof row.session === 'string'
        ? JSON.parse(readFileSync(resolve(base, row.session), 'utf8')) : row.session;
      const evidence = {}, audio = {};
      for (const [variant, path] of Object.entries(row.audio ?? {})) {
        const wav = sdk.decodeWav(readFileSync(resolve(base, path)));
        const session = engine.startFreeRecitation();
        for (let at = 0; at < wav.samples.length; at += 3200) {
          await session.pushAudio(wav.samples.subarray(at, at + 3200), wav.sampleRate);
        }
        await session.end();
        const cells = session.evidence();
        const rows = cells.map(c => c.posteriors);
        const last = rows.at(-1);
        if (!last || rows.some(r => !r || r.k !== last.k)) {
          throw new Error(`${row.id}/${variant}: invalid listener posterior stream`);
        }
        const dst = `${sessions.length}.${variant}.evidence.json`;
        writeFileSync(join(out, dst), JSON.stringify({ inventory: model.manifest.inventory,
          frameMs: model.manifest.frameMs, nFrames: last.startFrame + last.nFrames,
          phonemes: cells.flatMap(c => c.phonemes), cells,
          posteriors: { k: last.k, ids: rows.flatMap(r => Array.from(r.ids)), probs: rows.flatMap(r => Array.from(r.probs)) } }));
        evidence[variant] = dst;
        audio[variant] = resolve(base, path);
      }
      if (!Object.keys(evidence).length) throw new Error(`${row.id}: no audio variants in lab manifest`);
      sessions.push({ ...row, session, audio, evidence: { [listener]: evidence } });
    }
    if (!sessions.length) throw new Error(`no ${split} sessions in lab manifest`);
    writeFileSync(join(out, 'manifest.json'), JSON.stringify({ ...source, sessions }));
    if (existsSync(join(base, 'checks-v1.json'))) writeFileSync(join(out, 'checks-v1.json'), readFileSync(join(base, 'checks-v1.json')));
  } finally {
    await model.backend.release();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await decodeLab(...process.argv.slice(2));
}
