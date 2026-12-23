/** `@tilawa/core/node`: onnxruntime-node, models cached on disk, WAV input, the bundled reference. */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import * as ort from "onnxruntime-node";
import { fetchModel, fetchWordVerifier, verifierKey } from "./runtime/models.js";
import { fsStorage, loadNodeModel, loadNodeTier as loadRuntimeNodeTier, readWav } from "./runtime/node.js";
import { MODEL_REGISTRY } from "./registry.js";
import { ortBackend } from "./runtime/ort.js";
import type { OrtModule } from "./runtime/ort.js";
import { createWordVerifier } from "./runtime/word-verifier.js";
import type { ReferenceAsset, ReferenceAssetV3 } from "./engine/index.js";
import { MicrophoneError } from "./errors.js";
import { createTilawaWith, infoFor } from "./tilawa.js";
import type { Platform, Tilawa, TilawaOptions } from "./tilawa.js";
import type { TelemetryStore } from "./telemetry.js";

export { fsStorage, loadNodeModel, readWav };

/** Downloads a registry tier into `cacheDir` on first use, then loads it. `registry` defaults to `MODEL_REGISTRY` (v3). */
export const loadNodeTier = (o: Parameters<typeof loadRuntimeNodeTier>[0]) =>
  loadRuntimeNodeTier({ ...o, registry: o.registry ?? MODEL_REGISTRY });
export { decodeWav } from "./runtime/wav.js";
export { startMicrophone } from "./node-microphone.js";
export type { NodeMicrophoneOptions } from "./node-microphone.js";
export type { Microphone, MicrophoneOptions, Tilawa, TilawaOptions, LoadProgress, TilawaModelInfo } from "./tilawa.js";

export interface NodeTilawaOptions extends TilawaOptions {
  /** Downloaded models live here. Default `$TILAWA_CACHE_DIR`, else `~/.cache/tilawa`. */
  cacheDir?: string;
  /** Load `manifest.json` + its ONNX file from this directory instead of the registry. */
  modelDir?: string;
}

/** Model (downloaded once into `cacheDir`) + the reference shipped in this package, then a ready `Tilawa`. */
export function createTilawa(options: NodeTilawaOptions = {}): Promise<Tilawa> {
  return createTilawaWith(node, options);
}

const node: Platform<NodeTilawaOptions> = {
  autoTier: () => "full",
  async loadModel(o, ctx) {
    const attachVerifier = async (model: Awaited<ReturnType<typeof loadNodeModel>>, localDir?: string) => {
      const vSpec = o.wordVerifier === undefined ? ctx.registry.verifier : undefined;
      if (!vSpec || vSpec.inventory !== model.manifest.inventory) return;
      try {
        if (localDir) {
          const cand = ["word-verifier.onnx", `${vSpec.id}.onnx`].map((f) => join(localDir, f)).find((p) => existsSync(p));
          if (!cand) return;
          const vBackend = await ortBackend(ort as unknown as OrtModule, cand, "onnxruntime-node", {
            executionProviders: ["cpu"],
            intraOpNumThreads: o.threads ?? 1,
          });
          model.wordVerifier = createWordVerifier(vSpec, vBackend);
          return;
        }
        const storage = o.storage ?? fsStorage(cacheDirOf(o));
        const vf = await fetchWordVerifier({ verifier: vSpec, storage, fetch: ctx.fetch });
        const source = o.storage ? vf.bytes : join(cacheDirOf(o), verifierKey(vSpec));
        const vBackend = await ortBackend(ort as unknown as OrtModule, source, "onnxruntime-node", {
          executionProviders: ["cpu"],
          intraOpNumThreads: o.threads ?? 1,
        });
        model.wordVerifier = createWordVerifier(vSpec, vBackend);
      } catch {
        // Optional on older mirrors or test fixtures without the v5 word verifier.
      }
    };
    if (o.modelDir) {
      const model = await loadNodeModel(o.modelDir, { threads: o.threads });
      await attachVerifier(model, o.modelDir);
      ctx.progress("model", 1, 1, true);
      return { model, info: infoFor(model, ctx.registry) };
    }
    const onProgress = (n: number, total: number) => ctx.progress("model", n, total, false);
    if (o.storage) {
      // A custom store: onnxruntime-node takes the bytes.
      const { tier, bytes, fromCache } = await fetchModel({ tier: ctx.tier, registry: ctx.registry, storage: o.storage, fetch: ctx.fetch, onProgress });
      ctx.progress("model", bytes.length, bytes.length, fromCache);
      const backend = await ortBackend(ort as unknown as OrtModule, bytes, "onnxruntime-node", {
        executionProviders: o.providers ?? ["cpu"],
        intraOpNumThreads: o.threads ?? 1,
      });
      const model = { manifest: tier.manifest, backend, supported: tier.supported };
      await attachVerifier(model);
      return { model, info: infoFor(model, ctx.registry) };
    }
    const cacheDir = cacheDirOf(o);
    const { bytes, fromCache } = await fetchModel({ tier: ctx.tier, registry: ctx.registry, storage: fsStorage(cacheDir), fetch: ctx.fetch, onProgress });
    ctx.progress("model", bytes.length, bytes.length, fromCache);
    const model = await loadNodeTier({ tier: ctx.tier, registry: ctx.registry, cacheDir, threads: o.threads });
    await attachVerifier(model);
    return { model, info: infoFor(model, ctx.registry) };
  },
  async loadReference(_o, ctx, ref) {
    const bytes = await readFile(new URL(`../assets/${ref.path.split("/").pop()}`, import.meta.url));
    ctx.progress("reference", bytes.length, bytes.length, true);
    return JSON.parse(bytes.toString("utf8")) as ReferenceAsset | ReferenceAssetV3;
  },
  async listen() {
    throw new MicrophoneError("unavailable", "listen() is web only: on Node, use startMicrophone(session), or push PCM with session.pushAudio(samples, sampleRate)");
  },
  telemetry: (o) => ({ platform: "node", app: packageName(process.cwd()), store: fileStore(cacheDirOf(o)) }),
};

const cacheDirOf = (o: NodeTilawaOptions) => o.cacheDir ?? process.env.TILAWA_CACHE_DIR ?? join(homedir(), ".cache", "tilawa");

/** The `name` in the nearest package.json at or above `dir`, else "node". */
function packageName(dir: string): string {
  for (;;) {
    try {
      const name = JSON.parse(readFileSync(join(dir, "package.json"), "utf8")).name;
      if (typeof name === "string" && name) return name;
    } catch {
      /* none here */
    }
    const up = dirname(dir);
    if (up === dir) return "node";
    dir = up;
  }
}

/** One small file per key in the model cache directory. */
const fileStore = (dir: string): TelemetryStore => ({
  get(key) {
    try {
      return readFileSync(join(dir, key), "utf8").trim();
    } catch {
      return null;
    }
  },
  set(key, value) {
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, key), value);
  },
});
