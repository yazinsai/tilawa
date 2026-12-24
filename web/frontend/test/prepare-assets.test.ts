import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
// @ts-expect-error plain .mjs script
import { defaults, prepare } from "../scripts/prepare-assets.mjs";

const sha = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");
let dir: string;

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), "v6-assets-"));
});
afterEach(() => rm(dir, { recursive: true, force: true }));

async function fixture(modelBytes = Buffer.from("fake onnx bytes"), verifierBytes = Buffer.from("fake verifier bytes")) {
  const good = Buffer.from("fake onnx bytes");
  const goodV = Buffer.from("fake verifier bytes");
  await mkdir(join(dir, "models"), { recursive: true });
  await writeFile(join(dir, "models/tilawa-v6-lite-int8.onnx"), modelBytes);
  await writeFile(join(dir, "models/tilawa-v6-verifier-int8.onnx"), verifierBytes);
  await mkdir(join(dir, "ort"), { recursive: true });
  await writeFile(join(dir, "ort/ort.all.bundle.min.mjs"), 'x="ort-wasm-simd-threaded.jsep.mjs";y="ort-wasm-simd-threaded.jsep.wasm"');
  await writeFile(join(dir, "ort/ort-wasm-simd-threaded.jsep.mjs"), "mjs");
  await writeFile(join(dir, "ort/ort-wasm-simd-threaded.jsep.wasm"), "wasm");
  await writeFile(join(dir, "ort/ort-wasm-simd-threaded.wasm"), "not needed");
  const ref = Buffer.from('{"version":"ref-v6-45"}');
  await writeFile(join(dir, "ref-v6-45.json"), ref);
  const manifest = { id: "tilawa-v6-lite-int8", file: "model.onnx", bytes: good.length, sha256: sha(good) };
  return {
    out: join(dir, "out"),
    modelsDir: join(dir, "models"),
    registry: {
      schema: 2,
      tiers: [{ tier: "lite", id: "tilawa-v6-lite-int8", version: "1", bytes: good.length, sha256: sha(good), manifest }],
      verifier: { id: "tilawa-v6-verifier-int8", version: "1", file: "verifier.onnx", bytes: goodV.length, sha256: sha(goodV) },
    },
    reference: { path: join(dir, "ref-v6-45.json"), rel: "reference/ref-v6-45.json", bytes: ref.length, sha256: sha(ref) },
    ort: { version: "1.30.0", dist: join(dir, "ort") },
    log: () => {},
  };
}

it("lays out v6 stream, verifier, reference and runtime, and lists every file", async () => {
  const o = await fixture();
  const manifest = await prepare(o);
  expect(manifest.files.map((f: { path: string }) => f.path)).toEqual([
    "models/tilawa-v6-lite-int8/1/manifest.json",
    "models/tilawa-v6-lite-int8/1/model.onnx",
    "models/tilawa-v6-verifier-int8/1/verifier.onnx",
    "reference/ref-v6-45.json",
    "runtime/ort/1.30.0/ort-wasm-simd-threaded.jsep.mjs",
    "runtime/ort/1.30.0/ort-wasm-simd-threaded.jsep.wasm",
  ]);
  const model = await readFile(join(o.out, "models/tilawa-v6-lite-int8/1/model.onnx"));
  expect(sha(model)).toBe(o.registry.tiers[0].sha256);
  const verifier = await readFile(join(o.out, "models/tilawa-v6-verifier-int8/1/verifier.onnx"));
  expect(sha(verifier)).toBe(o.registry.verifier.sha256);
  expect(JSON.parse(await readFile(join(o.out, "models/tilawa-v6-lite-int8/1/manifest.json"), "utf8"))).toEqual(o.registry.tiers[0].manifest);
  const listed = JSON.parse(await readFile(join(o.out, "manifest.json"), "utf8"));
  for (const f of listed.files) expect(sha(await readFile(join(o.out, f.path)))).toBe(f.sha256);
  expect(await prepare(o)).toEqual(manifest);
});

it("fails loudly on a model or verifier that doesn't match the registry", async () => {
  const o = await fixture(Buffer.from("tampered onnx b"));
  await expect(prepare(o)).rejects.toThrow(/sha256 mismatch/);
  const o2 = await fixture(undefined, Buffer.from("tampered verifier b"));
  await expect(prepare(o2)).rejects.toThrow(/sha256 mismatch/);
});

it("refuses to overwrite an immutable file with different bytes", async () => {
  const o = await fixture();
  await mkdir(join(o.out, "reference"), { recursive: true });
  await writeFile(join(o.out, "reference/ref-v6-45.json"), "older");
  await expect(prepare(o)).rejects.toThrow(/immutable/);
});

it("takes the v6 registry and reference from the built SDK", async () => {
  const v6 = await defaults("v6");
  expect(v6.reference.rel).toBe("reference/ref-v6-45.json");
  expect(v6.registry.tiers.map((t: { id: string }) => t.id)).toEqual(["tilawa-v6-lite-int8"]);
  expect(v6.registry.verifier.id).toBe("tilawa-v6-verifier-int8");
  await expect(defaults("v3")).rejects.toThrow(/Unknown --set/);
});
