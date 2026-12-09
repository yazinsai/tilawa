#!/usr/bin/env node
/**
 * Writes what `@tilawa/core/node` produces for the Swift tests to match:
 * - tiny-v2-events.json, tiny-v2-evidence.json: the tiny v2 fixture model (random weights, extra heads) on the
 *   tilawa-core fixture clip, events and evidence, so every model output the engine reads is compared;
 * - lite-events.json: the real v3 lite model (the default) (from ~/.cache/tilawa, or the registry) on Yā-Sīn 36:1–5.
 * Both push the clip in 100 ms chunks at its own rate, as the Swift tests do. Build packages/tilawa-core first.
 */
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createTilawa, readWav } from "../../tilawa-core/dist/node.js";

const repo = (p) => fileURLToPath(new URL(`../../../${p}`, import.meta.url));
const write = (file, text) => writeFileSync(new URL(`../Tests/TilawaTests/Fixtures/${file}`, import.meta.url), text);
const lines = (list) => `[\n${list.map((e) => JSON.stringify(e)).join(",\n")}\n]\n`;

async function recite(clipPath, options) {
  const clip = await readWav(repo(clipPath));
  const tilawa = await createTilawa({ telemetry: false, ...options });
  const session = tilawa.startFreeRecitation();
  const events = [];
  session.subscribe((e) => events.push(e));
  const chunk = clip.sampleRate / 10;
  for (let i = 0; i < clip.samples.length; i += chunk) session.pushAudio(clip.samples.subarray(i, i + chunk), clip.sampleRate);
  await session.end();
  const evidence = session.evidence();
  await tilawa.dispose();
  return { events, evidence };
}

const tiny = await recite("packages/tilawa-core/test/fixtures/tlog-clean-00010-630.wav", { modelDir: repo("packages/tilawa-core/test/fixtures/tiny-v2"), recordEvidence: true });
write("tiny-v2-events.json", lines(tiny.events));
write("tiny-v2-evidence.json", JSON.stringify(tiny.evidence) + "\n");
const lite = await recite("web/frontend/e2e/fixtures/multi_036_001_005.wav", { tier: "lite" });
write("lite-events.json", lines(lite.events));
console.log(`tiny-v2: ${tiny.events.length} events, ${tiny.evidence.length} evidence blocks; lite: ${lite.events.length} events`);
