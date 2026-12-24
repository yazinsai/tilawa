import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as root from "../src/index.js";
import { DEFAULTS, MODEL_REGISTRY, REFERENCE, REFERENCES, SDK_VERSION, TilawaLoadError, ayahsRecited, memoryStorage } from "../src/index.js";
import type { EngineEvent, PositionEvent } from "../src/index.js";
import { createTilawa } from "../src/node.js";
import { tinyV6Dir } from "./helpers.js";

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
    expect(Object.keys(source.files).length).toBeGreaterThan(35);
    for (const [path, digest] of Object.entries(source.files)) expect(sha(readFileSync(pkgFile(path))), path).toBe(digest);
  });

  it("ships only the v6 reference REFERENCES describes and every registry model matches it", () => {
    expect(Object.keys(REFERENCES)).toEqual(["tilawa-hafs-v6-45"]);
    for (const [inventory, r] of Object.entries(REFERENCES)) {
      const bytes = readFileSync(pkgFile(`assets/${r.path.split("/").pop()}`));
      expect(bytes.length, r.path).toBe(r.bytes);
      expect(sha(bytes), r.path).toBe(r.sha256);
      const ref = JSON.parse(bytes.toString("utf8"));
      expect(ref.version).toBe(r.version);
      expect(ref.inventory.id).toBe(inventory);
    }
    expect(REFERENCE).toBe(REFERENCES["tilawa-hafs-v6-45"]);
    expect(MODEL_REGISTRY.schema).toBe(2);
    for (const t of MODEL_REGISTRY.tiers) {
      expect(t.manifest).toMatchObject({ schema: 3, inventory: "tilawa-hafs-v6-45", vocabSize: 45 });
      expect(t.bytes).toBe(t.manifest.bytes);
    }
    expect(MODEL_REGISTRY.verifier).toMatchObject({ id: "tilawa-v6-verifier-int8" });
    expect(MODEL_REGISTRY.verifier.manifest).toMatchObject({ schema: "tilawa.v6.verifier/1", inventory: "tilawa-hafs-v6-45", vocabSize: 45 });
    expect(MODEL_REGISTRY.gate.schema).toBe("tilawa.v6.gate/1");
  });

  it("exports a curated, runtime-neutral v6-only root", () => {
    expect(Object.keys(root).sort()).toEqual([
      "ALL_CLASSES", "DEFAULTS", "EVENT_SCHEMA_VERSION", "MEMORIZATION_CLASSES", "MODEL_BUDGET_BYTES", "MODEL_REGISTRY",
      "MicrophoneError", "ModelBudgetError", "ModelIntegrityError", "REFERENCE", "REFERENCES",
      "SDK_VERSION", "SessionEndedError", "TilawaLoadError", "ayahsRecited", "createEngine",
      "createV6StreamListener", "createV6Verifier", "defaultV6GateConfig", "evaluateV6Gate",
      "fetchModel", "fetchV6Verifier", "loadReferenceIndex", "memoryStorage", "modelKey",
      "ortBackend", "pageRange", "verifierKey", "withBase",
      "wordTimes", "wordTimesToCsv", "wordTimesToSrt", "wordTimesToVtt",
    ]);
    for (const f of ["index.ts", "session.ts", "tilawa.ts", "recited.ts", "word-times.ts", "defaults.ts", "errors.ts", "registry.ts", "telemetry.ts"])
      expect(readFileSync(pkgFile(`src/${f}`), "utf8"), f).not.toMatch(/from "(node:|onnxruntime)/);
  });
});

describe("createTilawa (node)", () => {
  it("loads a v6 model directory (stream + verifier) and the bundled ref-v6-45, reporting progress", async () => {
    const stages: string[] = [];
    const t = await createTilawa({ modelDir: tinyV6Dir, onProgress: (p) => stages.push(`${p.stage}:${p.fraction}`) });
    expect(stages).toContain("reference:1");
    expect(stages).toContain("model:1");
    expect(t.capabilities.referenceVersion).toBe("ref-v6-45");
    expect(t.model).toMatchObject({ id: "tiny-v6-random", backend: "onnxruntime-node", version: null, tier: null, fallbacks: [] });
    expect(t.model.verifier?.id).toBe("tiny-v6-verifier-random");
    await t.dispose();
  });

  it("rejects a reference for another inventory before downloading anything", async () => {
    const reference = { ...JSON.parse(readFileSync(pkgFile("assets/ref-v6-45.json"), "utf8")), inventory: { id: "wrong-inventory", tokens: "" } };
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

  it("reports the release, tier, and verifier of the shipped v6 registry", async () => {
    const { infoFor } = await import("../src/tilawa.js");
    const t = MODEL_REGISTRY.tiers[0];
    const v = MODEL_REGISTRY.verifier;
    const info = infoFor({ manifest: t.manifest, backend: { name: "x" }, verifier: { manifest: v.manifest } } as never, MODEL_REGISTRY);
    expect(info).toMatchObject({
      id: t.id,
      version: t.version,
      tier: t.tier,
      sha256: t.sha256,
      verifier: { id: v.id, version: v.version, sha256: v.sha256 },
    });
  });

  it("downloads the v6 registry tier once into cacheDir, and wraps load failures in TilawaLoadError", async () => {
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
    await expect(createTilawa({ modelDir: tinyV6Dir, signal: c.signal })).rejects.toMatchObject({ name: "AbortError" });
  });

  it("listen() rejects with MicrophoneError on Node", async () => {
    const t = await createTilawa({ modelDir: tinyV6Dir });
    await expect(t.listen(t.startFreeRecitation())).rejects.toMatchObject({ name: "MicrophoneError", reason: "unavailable" });
    await t.dispose();
  });

  it("defaults to the tilawa.dev v6 layout", () => {
    expect(DEFAULTS.assetBase).toBe("https://tilawa.dev/v6/");
    expect(REFERENCE.path).toBe("reference/ref-v6-45.json");
    expect(MODEL_REGISTRY.tiers.map((t) => `${t.base}${t.manifest.file}`)).toEqual(
      MODEL_REGISTRY.tiers.map((t) => `models/${t.id}/${t.version}/${t.manifest.file}`),
    );
    void memoryStorage;
  });

  it("fetches the v6 stream model from tilawa.dev/v6/", async () => {
    const { mkdtempSync } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const urls: string[] = [];
    const fetch = globalThis.fetch;
    globalThis.fetch = (async (u: string) => (urls.push(String(u)), new Response(null, { status: 404 }))) as typeof fetch;
    try {
      await expect(createTilawa({ tier: "lite", cacheDir: mkdtempSync(join(tmpdir(), "tilawa-cache-")) })).rejects.toMatchObject({ stage: "model" });
    } finally {
      globalThis.fetch = fetch;
    }
    const lite = MODEL_REGISTRY.tiers.find((t) => t.tier === "lite")!;
    expect(urls).toEqual([`https://tilawa.dev/v6/${lite.base}${lite.manifest.file}`]);
  });

  it("rejects a model directory without a verifier (fail-closed)", async () => {
    const { cpSync, mkdtempSync, rmSync } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const dir = mkdtempSync(join(tmpdir(), "tilawa-noverifier-"));
    try {
      cpSync(tinyV6Dir, dir, { recursive: true });
      rmSync(join(dir, "verifier.onnx"));
      await expect(createTilawa({ modelDir: dir })).rejects.toMatchObject({ name: "TilawaLoadError", stage: "reference" });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("ayahsRecited", () => {
  const pos = (surah: number, ayah: number, state: PositionEvent["state"] = "locked"): EngineEvent => ({
    type: "position", v: 1, timeMs: 0, referenceVersion: "ref-v6-45", expected: null, state,
    observed: [{ word: { surah, ayah, word: 1 }, span: { start: { surah, ayah, word: 1 }, end: { surah, ayah, word: 1 } }, confidence: 1, cost: 0, per: 0 }],
  });
  it("lists locked ayahs in order, collapsing consecutive repeats", () => {
    expect(ayahsRecited([pos(1, 1), pos(1, 1), pos(1, 2, "acquiring"), pos(1, 2), pos(1, 3), pos(1, 2)])).toEqual([
      { surah: 1, ayah: 1 }, { surah: 1, ayah: 2 }, { surah: 1, ayah: 3 }, { surah: 1, ayah: 2 },
    ]);
    expect(ayahsRecited([])).toEqual([]);
  });
});
