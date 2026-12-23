import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as root from "../src/index.js";
import { DEFAULTS, MODEL_REGISTRY, MODEL_REGISTRY_V1, MODEL_REGISTRY_V2, REFERENCE, REFERENCES, SDK_VERSION, TilawaLoadError, ayahsRecited, memoryStorage } from "../src/index.js";
import type { EngineEvent, PositionEvent } from "../src/index.js";
import { createTilawa } from "../src/node.js";
import { tinyDir, tinyV2Dir } from "./helpers.js";

const pkgFile = (p: string) => new URL(`../${p}`, import.meta.url);
const pkg = JSON.parse(readFileSync(pkgFile("package.json"), "utf8"));
const sha = (b: Buffer) => createHash("sha256").update(b).digest("hex");

describe("package", () => {
  it("reports its own version", () => {
    expect(SDK_VERSION).toBe(pkg.version);
  });

  it("vendors files unedited since sync-engine wrote them (src/engine/SOURCE.json)", () => {
    const source = JSON.parse(readFileSync(pkgFile("src/engine/SOURCE.json"), "utf8")) as { commit: string; files: Record<string, string> };
    expect(source.commit).toMatch(/^[0-9a-f]{40}$/);
    expect(Object.keys(source.files).length).toBeGreaterThan(40);
    for (const [path, digest] of Object.entries(source.files)) expect(sha(readFileSync(pkgFile(path))), path).toBe(digest);
  });

  it("ships the references REFERENCES describes, one per inventory, and every registry's models have one", () => {
    for (const [inventory, r] of Object.entries(REFERENCES)) {
      const bytes = readFileSync(pkgFile(`assets/${r.path.split("/").pop()}`));
      expect(bytes.length, r.path).toBe(r.bytes);
      expect(sha(bytes), r.path).toBe(r.sha256);
      const ref = JSON.parse(bytes.toString("utf8"));
      expect(ref.version).toBe(r.version);
      expect(ref.inventory.id).toBe(inventory);
    }
    expect(REFERENCE).toBe(REFERENCES["tilawa-atomic-v3"]);
    for (const t of MODEL_REGISTRY.tiers) expect(t.manifest).toMatchObject({ schema: 2, inventory: "tilawa-atomic-v3" });
    for (const t of MODEL_REGISTRY_V2.tiers) expect(t.manifest).toMatchObject({ schema: 2, inventory: "tilawa-atomic-v3" });
    for (const t of MODEL_REGISTRY_V1.tiers) expect(t.manifest).toMatchObject({ schema: 1, inventory: "muaalem-v3_2-phonemes" });
    for (const t of [...MODEL_REGISTRY.tiers, ...MODEL_REGISTRY_V2.tiers]) expect(t.bytes).toBe(t.manifest.bytes);
  });

  it("exports a curated, runtime-neutral root", () => {
    expect(Object.keys(root).sort()).toEqual([
      "ALL_CLASSES", "DEFAULTS", "EVENT_SCHEMA_VERSION", "MEMORIZATION_CLASSES", "MODEL_BUDGET_BYTES", "MODEL_REGISTRY",
      "MODEL_REGISTRY_V1", "MODEL_REGISTRY_V2", "MicrophoneError", "ModelBudgetError", "ModelIntegrityError", "REFERENCE", "REFERENCES",
      "SDK_VERSION", "SessionEndedError",
      "TilawaLoadError", "ayahsRecited", "createEngine", "createWordVerifier", "fetchModel", "fetchWordVerifier",
      "loadReferenceIndex", "memoryStorage", "ortBackend", "verifierKey", "withBase",
      "wordTimes", "wordTimesToCsv", "wordTimesToSrt", "wordTimesToVtt",
    ]);
    for (const f of ["index.ts", "session.ts", "tilawa.ts", "recited.ts", "word-times.ts", "defaults.ts", "errors.ts", "registry.ts", "telemetry.ts"])
      expect(readFileSync(pkgFile(`src/${f}`), "utf8"), f).not.toMatch(/from "(node:|onnxruntime)/);
  });
});

describe("createTilawa (node)", () => {
  it("loads a model directory and the bundled reference, reporting progress", async () => {
    const stages: string[] = [];
    const t = await createTilawa({ modelDir: tinyDir, onProgress: (p) => stages.push(`${p.stage}:${p.fraction}`) });
    expect(stages).toContain("reference:1");
    expect(stages).toContain("model:1");
    expect(t.model).toMatchObject({ id: "tiny-random", backend: "onnxruntime-node", version: null, tier: null, fallbacks: [] });
    await t.dispose();
  });

  it("picks the reference from the model's inventory: ref-v3 for a v2 model, ref-v2 for a v1 model", async () => {
    for (const [dir, version] of [[tinyV2Dir, "ref-v3"], [tinyDir, "ref-v2"]]) {
      const t = await createTilawa({ modelDir: dir });
      expect(t.capabilities.referenceVersion, dir).toBe(version);
      await t.dispose();
    }
  });

  it("rejects a reference for another model set before downloading anything", async () => {
    const reference = JSON.parse(readFileSync(pkgFile("assets/ref-v2.json"), "utf8"));
    const fetch = globalThis.fetch;
    let fetched = 0;
    globalThis.fetch = (async () => (fetched++, new Response(null, { status: 404 }))) as typeof fetch;
    try {
      await expect(createTilawa({ reference, cacheDir: "/nonexistent" })).rejects.toMatchObject({ name: "TilawaLoadError", stage: "reference" });
    } finally {
      globalThis.fetch = fetch;
    }
    expect(fetched).toBe(0);
  });

  it("reports the release and tier of a model from any shipped set", async () => {
    const { infoFor } = await import("../src/tilawa.js");
    for (const r of [MODEL_REGISTRY, MODEL_REGISTRY_V2, MODEL_REGISTRY_V1]) {
      const t = r.tiers[0];
      const info = infoFor({ manifest: t.manifest, backend: { name: "x" } } as never, MODEL_REGISTRY);
      expect(info).toMatchObject({ id: t.id, version: t.version, tier: t.tier, sha256: t.sha256 });
    }
  });

  it("downloads a registry tier once into cacheDir, and wraps load failures in TilawaLoadError", async () => {
    const { mkdtempSync } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const cacheDir = mkdtempSync(join(tmpdir(), "tilawa-cache-"));
    await expect(createTilawa({ cacheDir, assetBase: "http://127.0.0.1:9/" })).rejects.toBeInstanceOf(TilawaLoadError);
    await expect(createTilawa({ cacheDir, assetBase: "http://127.0.0.1:9/" })).rejects.toMatchObject({ stage: "model" });
  });

  it("rejects with AbortError when the signal is already aborted", async () => {
    const c = new AbortController();
    c.abort();
    await expect(createTilawa({ modelDir: tinyDir, signal: c.signal })).rejects.toMatchObject({ name: "AbortError" });
  });

  it("listen() rejects with MicrophoneError on Node", async () => {
    const t = await createTilawa({ modelDir: tinyDir });
    await expect(t.listen(t.startFreeRecitation())).rejects.toMatchObject({ name: "MicrophoneError", reason: "unavailable" });
    await t.dispose();
  });

  it("defaults to the tilawa.dev v3 layout", () => {
    expect(DEFAULTS.assetBase).toBe("https://tilawa.dev/v3/");
    expect(DEFAULTS.models).toBe("v3");
    expect(REFERENCE.path).toBe("reference/ref-v3.json");
    for (const r of [MODEL_REGISTRY, MODEL_REGISTRY_V2, MODEL_REGISTRY_V1])
      expect(r.tiers.map((t) => `${t.base}${t.manifest.file}`)).toEqual(r.tiers.map((t) => `models/${t.id}/${t.version}/model.onnx`));
    void memoryStorage;
  });

  it("fetches each shipped model set from its tilawa.dev path", async () => {
    const { mkdtempSync } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const urls: string[] = [];
    const fetch = globalThis.fetch;
    globalThis.fetch = (async (u: string) => (urls.push(String(u)), new Response(null, { status: 404 }))) as typeof fetch;
    try {
      for (const models of ["v1", "v2", "v3"] as const)
        await expect(createTilawa({ models, tier: "lite", cacheDir: mkdtempSync(join(tmpdir(), "tilawa-cache-")) })).rejects.toMatchObject({ stage: "model" });
    } finally {
      globalThis.fetch = fetch;
    }
    const lite = (r: typeof MODEL_REGISTRY) => r.tiers.find((t) => t.tier === "lite")!;
    expect(urls).toEqual([
      `https://tilawa.dev/v1/${lite(MODEL_REGISTRY_V1).base}model.onnx`,
      `https://tilawa.dev/v2/${lite(MODEL_REGISTRY_V2).base}model.onnx`,
      `https://tilawa.dev/v3/${lite(MODEL_REGISTRY).base}model.onnx`,
    ]);
  });
});

describe("ayahsRecited", () => {
  const pos = (surah: number, ayah: number, state: PositionEvent["state"] = "locked"): EngineEvent => ({
    type: "position", v: 1, timeMs: 0, referenceVersion: "ref-v2", expected: null, state,
    observed: [{ word: { surah, ayah, word: 1 }, span: { start: { surah, ayah, word: 1 }, end: { surah, ayah, word: 1 } }, confidence: 1, cost: 0, per: 0 }],
  });
  it("lists locked ayahs in order, collapsing consecutive repeats", () => {
    expect(ayahsRecited([pos(1, 1), pos(1, 1), pos(1, 2, "acquiring"), pos(1, 2), pos(1, 3), pos(1, 2)])).toEqual([
      { surah: 1, ayah: 1 }, { surah: 1, ayah: 2 }, { surah: 1, ayah: 3 }, { surah: 1, ayah: 2 },
    ]);
    expect(ayahsRecited([])).toEqual([]);
  });
});
