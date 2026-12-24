#!/usr/bin/env node
/**
 * Copies the independently redesigned v6 engine (packages/core, packages/sdk in this repo) into this package from one pinned commit.
 *
 *   node scripts/sync-engine.mjs [--repo <checkout>] [--commit <sha>] [--check]
 *
 * Research `packages/core/src/*.ts` -> `src/engine/`, research `packages/sdk/src/*.ts` -> `src/runtime/`.
 * Research-only dirs (bench, relabel, review, e2e, buckets, fixtures, sdk/bench) are not copied.
 * `assets/` carries ONLY `ref-v6-45.json` and `phrases-v1.json`; stale files in `src/engine/`, `src/runtime/`,
 * `assets/`, and `test/fixtures/tiny*` are removed automatically.
 *
 * `src/engine/SOURCE.json` records {repo, commit, files: {path: sha256}}: every file this script writes, keyed by
 * its path in this package, hashed as written. `--check` rewrites nothing and exits 1 if any file differs.
 */
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync, existsSync } from "node:fs";
import { dirname, join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";

import { COMMIT, REPO } from "./pin.mjs";

const pkg = join(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const opt = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
};
const repo = opt("--repo") ?? process.env.TILAWA_RESEARCH_REPO ?? join(pkg, "../..");
const commit = opt("--commit") ?? COMMIT;
const check = args.includes("--check");

const git = (...a) => execFileSync("git", ["-C", repo, ...a], { maxBuffer: 64 << 20 });
const ls = (dir) =>
  git("ls-tree", "--name-only", commit, `${dir}/`).toString().split("\n").filter(Boolean).map((p) => p.slice(dir.length + 1));
const show = (path) => git("show", `${commit}:${path}`);

/**
 * Losslessly packs `ref-v6-45.json` (~8.29 MB -> ~2.27 MB) into dictionary-indexed form
 * (`dict` + `packedAyahs`), matching `tools/pack_ref_v6.py` with identical `loadReferenceIndex()` output.
 */
function packRefV6(text) {
  const doc = JSON.parse(text);
  if (doc.dict && doc.packedAyahs) return text;
  const trimZeros = (s) => (!s || /^0+$/.test(s) ? "" : s);
  const eqArr = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const wordDict = [];
  const indexOf = new Map();
  const packedAyahs = [];
  for (const ayah of doc.ayahs) {
    const { w: wList, p, o, holds, waqf: waqfAll, iso: isoAll } = ayah;
    const wmAll = ayah.wm ?? new Array(wList.length).fill(0);
    const wIndices = [];
    for (let i = 0; i < wList.length; i++) {
      const oStart = o[i];
      const oEnd = i + 1 < o.length ? o[i + 1] : p.length;
      const seg = p.slice(oStart, oEnd);
      const gem = trimZeros(holds.gem.slice(oStart, oEnd));
      const nasal = trimZeros(holds.nasal.slice(oStart, oEnd));
      const madd = trimZeros(holds.madd.slice(oStart, oEnd));
      const qalq = trimZeros(holds.qalqalah_ctx.slice(oStart, oEnd));
      const taf = trimZeros(holds.tafkheem_ctx.slice(oStart, oEnd));
      const wq = waqfAll[i];
      const iso = isoAll[i];
      const wm = Number(wmAll[i] ?? 0);
      const wqEnc = eqArr(wq, [seg]) ? 0 : wq;
      const isoEnc = eqArr(iso, wq) ? 0 : eqArr(iso, [seg]) ? 1 : iso;
      const rec = [wList[i], seg, gem, nasal, madd, qalq, taf, wqEnc, isoEnc, wm];
      while (rec.length > 2 && (rec[rec.length - 1] === "" || rec[rec.length - 1] === 0)) rec.pop();
      const key = JSON.stringify(rec);
      let idx = indexOf.get(key);
      if (idx === undefined) {
        idx = wordDict.length;
        indexOf.set(key, idx);
        wordDict.push(rec);
      }
      wIndices.push(idx);
    }
    const lastSeg = o.length ? p.slice(o[o.length - 1]) : "";
    const we = ayah.we ?? "";
    const row = we && we !== lastSeg ? [ayah.s, ayah.a, wIndices, we] : [ayah.s, ayah.a, wIndices];
    packedAyahs.push(row);
  }
  const out = {};
  for (const [k, v] of Object.entries(doc)) {
    if (k === "ayahs") continue;
    out[k] = v;
  }
  out.dict = wordDict;
  out.packedAyahs = packedAyahs;
  return JSON.stringify(out);
}

/** [source path in research, destination in this package, rewrite] */
const plan = [];
const toEngine = (s) => s.replaceAll(/from "@tilawa\/core"/g, 'from "../engine/index.js"');
for (const f of ls("packages/core/src")) if (f.endsWith(".ts")) plan.push([`packages/core/src/${f}`, `src/engine/${f}`, null]);
for (const f of ls("packages/sdk/src")) {
  if (f.endsWith(".ts")) plan.push([`packages/sdk/src/${f}`, `src/runtime/${f}`, toEngine]);
}
plan.push(["packages/core/assets/phrases-v1.json", "src/engine/phrases-v1.json", null]);
plan.push(["packages/core/assets/ref-v6-45.json", "assets/ref-v6-45.json", packRefV6]);
plan.push(["packages/core/assets/phrases-v1.json", "assets/phrases-v1.json", null]);
// Deterministic test inputs (not shipped).
plan.push(["packages/core/src/fixtures/index.ts", "test/fixtures/synthetic.ts",
  (s) => s.replaceAll(/from "\.\.\/([a-z0-9-]+\.js)"/g, 'from "../../src/engine/$1"')]);
for (const f of [
  "tiny-v6/manifest.json",
  "tiny-v6/model.onnx",
  "tiny-v6/verifier.onnx",
  "tiny-v6/verifier-manifest.json",
  "tiny-v6/reference.json",
  "fbank-reference.json",
  "tlog-clean-00010-630.wav",
]) {
  plan.push([`packages/sdk/test/fixtures/${f}`, `test/fixtures/${f}`, null]);
}

const sha = (b) => createHash("sha256").update(b).digest("hex");
const files = {};
const outputs = new Map();
for (const [src, dst, rewrite] of plan) {
  let bytes = show(src);
  if (rewrite) bytes = Buffer.from(rewrite(bytes.toString("utf8")), "utf8");
  if (dst.startsWith("src/runtime/") && dst.endsWith(".ts") && bytes.includes("@tilawa/")) throw new Error(`${src}: unrewritten @tilawa import`);
  outputs.set(dst, bytes);
  files[dst] = sha(bytes);
}
const source = Buffer.from(JSON.stringify({ repo: REPO, commit, files: Object.fromEntries(Object.entries(files).sort()) }, null, 2) + "\n");
outputs.set("src/engine/SOURCE.json", source);

const managed = (dir) => (existsSync(join(pkg, dir)) ? readdirSync(join(pkg, dir), { recursive: true, withFileTypes: true })
  .filter((e) => e.isFile()).map((e) => relative(pkg, join(e.parentPath, e.name)).split(sep).join("/")) : []);
const stale = [
  ...managed("src/engine"),
  ...managed("src/runtime"),
  ...managed("assets"),
  ...managed("test/fixtures/tiny"),
  ...managed("test/fixtures/tiny-v2"),
  ...managed("test/fixtures/tiny-v6"),
].filter((p) => !outputs.has(p));

if (check) {
  const bad = [...outputs].filter(([p, b]) => !existsSync(join(pkg, p)) || !readFileSync(join(pkg, p)).equals(b)).map(([p]) => p);
  for (const p of [...bad, ...stale]) console.error(`differs: ${p}`);
  if (bad.length || stale.length) process.exit(1);
  console.log(`${outputs.size} files match ${commit.slice(0, 8)}`);
} else {
  for (const p of stale) rmSync(join(pkg, p));
  for (const d of ["test/fixtures/tiny", "test/fixtures/tiny-v2"]) rmSync(join(pkg, d), { recursive: true, force: true });
  for (const [p, b] of outputs) {
    mkdirSync(dirname(join(pkg, p)), { recursive: true });
    writeFileSync(join(pkg, p), b);
  }
  console.log(`wrote ${outputs.size} files from ${commit.slice(0, 8)}${stale.length ? `, removed ${stale.length}` : ""}`);
}
