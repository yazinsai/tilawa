#!/usr/bin/env node
// Builds the immutable /v6/ asset tree that server/assets.ts serves (ASSETS_V6_DIR, dist/v6):
//
//   models/<id>/<version>/model.onnx      v6 stream model from @tilawa/core MODEL_REGISTRY
//   models/<id>/<version>/manifest.json   that tier's manifest, from the registry
//   models/<vid>/<vver>/verifier.onnx     mandatory v6 local acoustic verifier
//   reference/ref-v6-45.json              the v6 reference (local packages/tilawa-core/assets when hashes match)
//   runtime/ort/<version>/ort-wasm-*      the onnxruntime-web files @tilawa/core/web loads
//   manifest.json                         every file above: path, bytes, sha256
//
// Run after `vite build` (which empties dist/). Usage:
//   node scripts/prepare-assets.mjs [--set v6] --models-dir ../../.scratch/v6/release-3.0.0-models [--out dist/v6]
import { createHash } from "node:crypto";
import { createReadStream, createWriteStream, existsSync } from "node:fs";
import { copyFile, mkdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { dirname, join, resolve, sep } from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const frontend = resolve(here, "..");
const core = resolve(frontend, "../../packages/tilawa-core");

export class AssetError extends Error {}

export async function sha256File(path) {
  const h = createHash("sha256");
  for await (const chunk of createReadStream(path)) h.update(chunk);
  return h.digest("hex");
}

/** The onnxruntime-web version this package locks, checked against what's installed. */
export async function lockedOrtVersion(dir = frontend) {
  const lock = JSON.parse(await readFile(join(dir, "package-lock.json"), "utf8"));
  const version = lock.packages?.["node_modules/onnxruntime-web"]?.version;
  if (!version) throw new AssetError("onnxruntime-web is not in package-lock.json");
  const installed = JSON.parse(await readFile(join(dir, "node_modules/onnxruntime-web/package.json"), "utf8")).version;
  if (installed !== version)
    throw new AssetError(`node_modules has onnxruntime-web ${installed} but the lock says ${version}: run npm ci`);
  return { version, dist: join(dir, "node_modules/onnxruntime-web/dist") };
}

/** The .wasm/.mjs files onnxruntime-web/all (what @tilawa/core/web imports) fetches at runtime. */
export async function ortRuntimeFiles(dist) {
  const names = new Set();
  for (const bundle of ["ort.all.bundle.min.mjs", "ort.all.min.mjs"]) {
    const p = join(dist, bundle);
    if (!existsSync(p)) continue;
    for (const m of (await readFile(p, "utf8")).matchAll(/ort-wasm-simd-threaded[\w.]*?\.(?:mjs|wasm)/g)) names.add(m[0]);
  }
  const files = [...names].filter((n) => existsSync(join(dist, n))).sort();
  if (!files.some((f) => f.endsWith(".wasm"))) throw new AssetError(`No onnxruntime-web wasm files found in ${dist}`);
  return files;
}

function modelCandidates(dir, tier) {
  const short = tier.version.replace(/^\d+-/, "");
  return [
    join(dir, `${tier.id}.onnx`),
    join(dir, `${tier.id}-${tier.version}.onnx`),
    ...[`${tier.id}-${short}`, `${tier.id}-${tier.version}`, join(tier.id, tier.version)].map((d) => join(dir, d, tier.manifest.file)),
  ];
}

function modelUrl(base, id, version, file) {
  if (/\{(id|version|file)\}/.test(base))
    return base.replaceAll("{id}", id).replaceAll("{version}", version).replaceAll("{file}", file);
  return `${base.replace(/\/?$/, "/")}models/${id}/${version}/${file}`;
}

function referenceUrl(base, ref) {
  const name = ref.rel.split("/").pop();
  if (/\{(id|version|file)\}/.test(base)) return `${base.replace(/\/[^/]*$/, "")}/${name}`;
  return `${base.replace(/\/?$/, "/")}${ref.rel}`;
}

async function download(url, dest, log) {
  log(`  downloading ${url}`);
  let res;
  try {
    res = await fetch(url);
  } catch (e) {
    throw new AssetError(`Could not download ${url}: ${e?.cause?.message ?? e?.message ?? e}`);
  }
  if (!res.ok || !res.body) throw new AssetError(`${res.status} ${res.statusText} downloading ${url}`);
  await mkdir(dirname(dest), { recursive: true });
  const part = `${dest}.part`;
  try {
    await pipeline(Readable.fromWeb(res.body), createWriteStream(part));
  } catch (e) {
    await rm(part, { force: true });
    throw new AssetError(`Download of ${url} failed: ${e?.message ?? e}`);
  }
  await rename(part, dest);
}

/** Puts `src` at `out/rel` unless the identical file is already there; different bytes there fail. */
async function place(out, rel, src, expected, written) {
  const dest = join(out, rel);
  const bytes = (await stat(src)).size;
  const sha256 = expected?.sha256 ?? (await sha256File(src));
  if (existsSync(dest)) {
    const have = await sha256File(dest);
    if (have !== sha256) throw new AssetError(`${rel} already exists with different bytes (${have}); asset files are immutable`);
  } else {
    await mkdir(dirname(dest), { recursive: true });
    await copyFile(src, `${dest}.part`);
    await rename(`${dest}.part`, dest);
  }
  written.push({ path: rel.split(sep).join("/"), bytes, sha256 });
}

async function placeText(out, rel, text, written) {
  const tmp = join(out, `.${rel.split(/[/\\]/).join("_")}.tmp`);
  await mkdir(out, { recursive: true });
  await writeFile(tmp, text);
  try {
    await place(out, rel, tmp, null, written);
  } finally {
    await rm(tmp, { force: true });
  }
}

async function verify(path, want, what) {
  const { size } = await stat(path);
  if (size !== want.bytes) throw new AssetError(`${what}: ${path} is ${size} bytes, the registry says ${want.bytes}`);
  const got = await sha256File(path);
  if (got !== want.sha256) throw new AssetError(`${what}: sha256 mismatch for ${path}\n  expected ${want.sha256}\n  got      ${got}`);
}

export async function defaults(set = "v6") {
  if (set !== "v6") throw new AssetError(`Unknown --set ${set}: use v6`);
  const registry = JSON.parse(await readFile(join(core, "src/models-v6.json"), "utf8"));
  const { REFERENCES, MODEL_REGISTRY } = await import("@tilawa/core");
  for (const t of registry.tiers)
    if (MODEL_REGISTRY.tiers.find((x) => x.tier === t.tier)?.sha256 !== t.sha256)
      throw new AssetError(`packages/tilawa-core/dist is stale: rebuild it (tier ${t.tier})`);
  if (MODEL_REGISTRY.verifier?.sha256 !== registry.verifier?.sha256)
    throw new AssetError("packages/tilawa-core/dist is stale: rebuild it (verifier)");
  const ref = REFERENCES[registry.tiers[0].manifest.inventory];
  return {
    registry,
    reference: { path: join(core, "assets", ref.path.split("/").pop()), rel: ref.path, bytes: ref.bytes, sha256: ref.sha256 },
    ort: await lockedOrtVersion(),
  };
}

/**
 * @param {{ out: string, set?: "v6", modelsDir?: string, modelsUrl?: string, tiers?: string[], registry?: any,
 *           reference?: { path: string, rel: string, bytes: number, sha256: string },
 *           ort?: { version: string, dist: string }, log?: (s: string) => void }} o
 */
export async function prepare(o) {
  const log = o.log ?? ((s) => console.log(s));
  if (!o.modelsDir === !o.modelsUrl) throw new AssetError("Pass exactly one of --models-dir or --models-url");
  const d = o.registry && o.reference && o.ort ? o : { ...(await defaults(o.set ?? "v6")), ...o };
  const out = resolve(o.out);
  const written = [];

  const tiers = d.registry.tiers.filter((t) => !o.tiers || o.tiers.includes(t.tier));
  if (!tiers.length) throw new AssetError(`No tiers match ${o.tiers}`);
  for (const t of tiers) {
    if (t.manifest.sha256 !== t.sha256 || t.manifest.bytes !== t.bytes) throw new AssetError(`Registry tier ${t.tier} disagrees with its manifest`);
    const rel = join("models", t.id, t.version);
    log(`model ${t.id}@${t.version} (${t.tier})`);
    let src;
    let cleanup = null;
    if (o.modelsDir) {
      src = modelCandidates(resolve(o.modelsDir), t).find((p) => existsSync(p));
      if (!src) throw new AssetError(`No model for ${t.id}@${t.version} in ${o.modelsDir} (tried ${modelCandidates(o.modelsDir, t).join(", ")})`);
    } else {
      src = cleanup = join(out, `.download-${t.id}-${t.version}.onnx`);
    }
    try {
      if (o.modelsUrl) await download(modelUrl(o.modelsUrl, t.id, t.version, t.manifest.file), src, log);
      await verify(src, t, `${t.id}@${t.version}`);
      await place(out, join(rel, t.manifest.file), src, t, written);
    } finally {
      if (cleanup) await rm(cleanup, { force: true });
    }
    await placeText(out, join(rel, "manifest.json"), `${JSON.stringify(t.manifest, null, 1)}\n`, written);
  }

  // v6 verifier is mandatory (fail closed if missing or checksum differs).
  const v = d.registry.verifier;
  if (v) {
    const vRel = join("models", v.id, v.version);
    const vFile = v.file;
    let vSrc = null;
    let vCleanup = null;
    if (o.modelsDir) {
      const dir = resolve(o.modelsDir);
      const candidates = [
        join(dir, `${v.id}.onnx`),
        join(dir, `${v.id}-${v.version}.onnx`),
        join(dir, v.id, v.version, vFile),
        join(dir, `${v.id}-${v.version}`, vFile),
        join(dir, vFile),
      ];
      vSrc = candidates.find((p) => existsSync(p)) ?? null;
      if (!vSrc) throw new AssetError(`No verifier for ${v.id}@${v.version} in ${o.modelsDir} (tried ${candidates.join(", ")})`);
    } else if (o.modelsUrl) {
      vSrc = vCleanup = join(out, `.download-${v.id}-${v.version}.onnx`);
    }
    try {
      if (o.modelsUrl) await download(modelUrl(o.modelsUrl, v.id, v.version, vFile), vSrc, log);
      await verify(vSrc, v, `${v.id}@${v.version}`);
      log(`verifier ${v.id}@${v.version}`);
      await place(out, join(vRel, vFile), vSrc, v, written);
    } finally {
      if (vCleanup) await rm(vCleanup, { force: true });
    }
  }

  log(`reference ${d.reference.rel}`);
  let refSrc = d.reference.path;
  let refCleanup = null;
  const localMatches = existsSync(refSrc) && (await stat(refSrc)).size === d.reference.bytes && (await sha256File(refSrc)) === d.reference.sha256;
  if (!localMatches) {
    const name = d.reference.rel.split("/").pop();
    if (o.modelsDir) {
      const candidate = [join(resolve(o.modelsDir), name), join(resolve(o.modelsDir), d.reference.rel)].find((p) => existsSync(p));
      if (candidate) refSrc = candidate;
    } else if (o.modelsUrl) {
      refSrc = refCleanup = join(out, `.download-${name}`);
    }
  }
  try {
    if (refCleanup) await download(referenceUrl(o.modelsUrl, d.reference), refSrc, log);
    await verify(refSrc, d.reference, "reference");
    await place(out, d.reference.rel, refSrc, d.reference, written);
  } finally {
    if (refCleanup) await rm(refCleanup, { force: true });
  }

  log(`runtime onnxruntime-web ${d.ort.version}`);
  for (const f of await ortRuntimeFiles(d.ort.dist)) await place(out, join("runtime/ort", d.ort.version, f), join(d.ort.dist, f), null, written);

  written.sort((a, b) => a.path.localeCompare(b.path));
  const manifest = { schema: 1, ort: d.ort.version, files: written };
  await writeFile(join(out, "manifest.json"), `${JSON.stringify(manifest, null, 1)}\n`);
  log(`wrote ${written.length} files to ${out}`);
  return manifest;
}

function parseArgs(argv) {
  const o = { set: "v6" };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const v = () => {
      if (i + 1 >= argv.length) throw new AssetError(`${a} needs a value`);
      return argv[++i];
    };
    if (a === "--set") o.set = v();
    else if (a === "--models-dir") o.modelsDir = v();
    else if (a === "--models-url") o.modelsUrl = v();
    else if (a === "--out") o.out = v();
    else if (a === "--tiers") o.tiers = v().split(",");
    else throw new AssetError(`Unknown argument ${a}`);
  }
  o.out ??= join(frontend, "dist", o.set);
  return o;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try {
    await prepare(parseArgs(process.argv.slice(2)));
  } catch (e) {
    console.error(`prepare-assets: ${e instanceof AssetError ? e.message : e?.stack ?? e}`);
    process.exit(1);
  }
}
