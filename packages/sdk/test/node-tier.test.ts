import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { defaultV6GateConfig } from "@tilawa/core";
import { ALL_CLASSES } from "../src/capabilities.js";
import type { ModelManifest } from "../src/model.js";
import type { ModelRegistry } from "../src/models.js";
import { loadNodeTier, readWav } from "../src/node.js";
import { createV6StreamListener } from "../src/v6-listener.js";
import type { V6VerifierManifest } from "../src/v6-verifier.js";

const dir = new URL("./fixtures/tiny-v6/", import.meta.url);
const manifest = JSON.parse(readFileSync(new URL("manifest.json", dir), "utf8")) as ModelManifest;
const vManifest = JSON.parse(readFileSync(new URL("verifier-manifest.json", dir), "utf8")) as V6VerifierManifest & { file: string; bytes: number; sha256: string };
const streamOnnx = readFileSync(new URL("model.onnx", dir));
const verifierOnnx = readFileSync(new URL("verifier.onnx", dir));

const registry: ModelRegistry = {
  schema: 2,
  tiers: [{
    tier: "lite",
    id: manifest.id,
    version: "t1",
    base: "https://cdn/tiny-v6/stream/",
    bytes: manifest.bytes!,
    sha256: manifest.sha256!,
    supported: ALL_CLASSES,
    manifest,
  }],
  verifier: {
    id: vManifest.id,
    version: "t1",
    base: "https://cdn/tiny-v6/verifier/",
    file: vManifest.file,
    bytes: vManifest.bytes,
    sha256: vManifest.sha256,
    manifest: vManifest,
  },
  gate: defaultV6GateConfig(),
};

describe("v6 node tier loading", () => {
  it("downloads both stream and verifier into the cache directory once, then runs from disk", async () => {
    const cacheDir = mkdtempSync(join(tmpdir(), "tilawa-v6-models-"));
    try {
      const fetched: string[] = [];
      const fetch = async (url: string) => {
        fetched.push(url);
        if (url.endsWith("model.onnx")) return new Response(streamOnnx);
        if (url.endsWith("verifier.onnx")) return new Response(verifierOnnx);
        return new Response("missing", { status: 404 });
      };
      const a = await loadNodeTier({ tier: "lite", registry, cacheDir, fetch });
      const b = await loadNodeTier({ tier: "lite", registry, cacheDir, fetch });
      expect(fetched).toEqual([
        "https://cdn/tiny-v6/stream/model.onnx",
        "https://cdn/tiny-v6/verifier/verifier.onnx",
      ]);
      expect(a.verifier).toBeDefined();
      expect(a.gate).toBeDefined();
      const wav = await readWav(new URL("./fixtures/tlog-clean-00010-630.wav", import.meta.url).pathname);
      const l = createV6StreamListener(a.manifest, a.backend);
      const chunks = [
        ...(await l.pushAudio(wav.samples, wav.sampleRate)),
        ...(await l.end()),
      ];
      expect(chunks.length).toBeGreaterThan(0);
      expect(chunks[0].evidence.inventory).toBe("tilawa-hafs-v6-45");
      await a.backend.release();
      await b.backend.release();
    } finally {
      rmSync(cacheDir, { recursive: true, force: true });
    }
  });
});
