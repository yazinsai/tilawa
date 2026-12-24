// The events @tilawa/core/node produces for the fixture clips, one JSON line per event: what the Android SDK must reproduce.
//   node scripts/expected-events.mjs            # after `npm run build` in packages/tilawa-core
// tiny-v6: the tiny v6 fixture (stream + verifier). lite: the registry's v6 lite model + verifier, from ~/.cache/tilawa.
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";

const core = new URL("../../tilawa-core/", import.meta.url);
const { createTilawa } = await import(new URL("dist/node.js", core).href);
const { readWav } = await import(new URL("dist/runtime/node.js", core).href);
const path = (url, base = core) => fileURLToPath(new URL(url, base));
const silence = await readWav(path("test/fixtures/tlog-clean-00010-630.wav")); // 5.9 s, 16 kHz, near-silent
const yasin = await readWav(path("../../web/frontend/e2e/fixtures/multi_036_001_005.wav")); // Yā-Sīn 36:1–5, 28.6 s, 44.1 kHz
const CHUNK_MS = 100; // as a microphone delivers it; the Kotlin tests push the same

for (const stale of ["tiny-yasin-free.jsonl", "tiny-v2-yasin-free.jsonl"]) {
  rmSync(path(`../tilawa/src/sharedTest/fixtures/expected/${stale}`, import.meta.url), { force: true });
}

async function events(options, clip, passage) {
  const t = await createTilawa({ telemetry: false, ...options });
  const s = passage ? t.startMemorization(passage) : t.startFreeRecitation();
  const out = [];
  s.subscribe((e) => out.push(JSON.stringify(e)));
  const chunk = (clip.sampleRate * CHUNK_MS) / 1000;
  for (let a = 0; a < clip.samples.length; a += chunk) s.pushAudio(clip.samples.subarray(a, a + chunk), clip.sampleRate);
  await s.end();
  await t.dispose();
  return out.join("\n") + "\n";
}

const write = (to, text) => {
  const file = path(to, import.meta.url);
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, text);
  console.log(`${to}: ${text.split("\n").length - 1} events`);
};

write("../tilawa/src/sharedTest/fixtures/expected/tiny-v6-yasin-free.jsonl", await events({ modelDir: path("test/fixtures/tiny-v6") }, yasin));
const lite = { tier: "lite" };
write("../tilawa/src/sharedTest/fixtures/expected/lite-silence-free.jsonl", await events(lite, silence));
write("../tilawa/src/sharedTest/fixtures/expected/lite-yasin-free.jsonl", await events(lite, yasin));
// Ayah 3 cut out (9.8–15.9 s) in a memorization of 36:1–5: a skipped_passage, suspected then confirmed.
const at = (ms) => (yasin.sampleRate * ms) / 1000;
const skip3 = { sampleRate: yasin.sampleRate, samples: new Float32Array([...yasin.samples.subarray(0, at(9800)), ...yasin.samples.subarray(at(15900))]) };
write("../tilawa/src/sharedTest/fixtures/expected/lite-yasin-skip3-36-1-5.jsonl", await events(lite, skip3, { surah: 36, fromAyah: 1, toAyah: 5 }));
