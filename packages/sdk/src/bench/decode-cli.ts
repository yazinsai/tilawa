/**
 * `pnpm decode --model <dir> --wavs <dir> --out <dir>`: every WAV through a free-recitation session on onnxruntime-node,
 * writing its evidence as `<out>/<name>.evidence.json`, the same way `bench:help` does for the help clips. Used for
 * student decodes of the lead-in audio (`tools/leadin_build.py audio`).
 */
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, resolve } from "node:path";
import { parseArgs } from "node:util";
import { loadReferenceIndex } from "@tilawa/core";
import type { PhraseAsset, ReferenceAsset, ReferenceAssetV3 } from "@tilawa/core";
import { loadNodeModel } from "../node.js";
import { measureLatency } from "../latency.js";
import { createEngine } from "../session.js";
import { decodeWav } from "../wav.js";

const { values } = parseArgs({ options: {
  model: { type: "string" },
  ref: { type: "string", description: "explicit reference asset JSON override (default: ref-v3.json for tilawa-atomic-v3, else ref-v2.json)" },
  wavs: { type: "string" },
  out: { type: "string" },
  push: { type: "string", default: "20", description: "ms per push" },
  "evidence-ms": { type: "string" },
} });
if (!values.model || !values.wavs || !values.out) throw new Error("--model, --wavs and --out are required");
const asset = (p: string) => JSON.parse(readFileSync(new URL(`../../../core/assets/${p}`, import.meta.url), "utf8"));
const phrases = asset("phrases-v1.json") as PhraseAsset;
const out = resolve(values.out);
mkdirSync(out, { recursive: true });
const model = await loadNodeModel(resolve(values.model));
const refAsset = values.ref
  ? JSON.parse(readFileSync(resolve(values.ref), "utf8"))
  : asset(model.manifest.inventory === "tilawa-atomic-v3" ? "ref-v3.json" : "ref-v2.json");
const reference = loadReferenceIndex(refAsset as ReferenceAsset | ReferenceAssetV3);
const engine = createEngine({ reference, phrases, model, recordEvidence: true });
const wavs = readdirSync(resolve(values.wavs)).filter((f) => f.endsWith(".wav")).sort();
let done = 0;
for (const f of wavs) {
  const dst = resolve(out, `${basename(f, ".wav")}.evidence.json`);
  if (existsSync(dst)) continue;
  const wav = decodeWav(readFileSync(resolve(values.wavs, f)));
  const s = engine.startFreeRecitation({ evidenceMs: values["evidence-ms"] ? Number(values["evidence-ms"]) : undefined });
  await measureLatency(s, wav.samples, wav.sampleRate, Number(values.push));
  const fbankFrames = 1 + Math.floor((wav.samples.length - 400) / 160);
  const nFrames = Math.floor((Math.floor((fbankFrames - 7) / 2) + 1) / 2);
  const rows = s.evidence().flatMap((e) => (e.posteriors ? [e.posteriors] : []));
  const posteriors = rows.length ? { k: rows[0].k, ids: rows.flatMap((r) => Array.from(r.ids)), probs: rows.flatMap((r) => Array.from(r.probs)) } : undefined;
  const cells = s.evidence().some(e => e.heads) ? s.evidence() : undefined;
  writeFileSync(dst, JSON.stringify({ inventory: reference.inventoryId, frameMs: model.manifest.frameMs, nFrames, phonemes: s.evidence().flatMap((e) => e.phonemes), ...(posteriors && { posteriors }), ...(cells && { cells }) }));
  if (++done % 25 === 0) console.log(`${done}/${wavs.length}`);
}
console.log(`${wavs.length} wavs -> ${out}`);
