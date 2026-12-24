/** Node entry: onnxruntime-node, v6 models from a directory or registry cache, WAV input. */
import { mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { dirname, join, relative, sep } from "node:path";
import * as ort from "onnxruntime-node";
import type { V6GateConfig } from "../engine/index.js";
import { ALL_CLASSES } from "./capabilities.js";
import type { LoadedModel, ModelManifest } from "./model.js";
import { fetchModel, fetchV6Verifier } from "./models.js";
import type { FetchModelOptions, ModelRegistry, ModelStorage } from "./models.js";
import type { OrtModule } from "./ort.js";
import { ortBackend } from "./ort.js";
import { createV6Verifier } from "./v6-verifier.js";
import type { V6VerifierManifest } from "./v6-verifier.js";
import { decodeWav } from "./wav.js";

export * from "./index.js";
export { decodeWav };

export interface LoadNodeModelOptions {
  threads?: number;
  providers?: string[];
  verifierPath?: string;
  verifierManifest?: V6VerifierManifest;
  gate?: V6GateConfig;
  shift10ms?: number;
}

/** Loads a v6 stream `manifest.json` + ONNX file (and optional sibling verifier + gate) from `dir`. */
export async function loadNodeModel(dir: string, options: LoadNodeModelOptions = {}): Promise<LoadedModel> {
  const manifest = JSON.parse(await readFile(join(dir, "manifest.json"), "utf8")) as ModelManifest & { supported?: LoadedModel["supported"] };
  const providers = options.providers ?? ["cpu"];
  const threads = options.threads ?? 1;
  const backend = await ortBackend(ort as unknown as OrtModule, join(dir, manifest.file), "onnxruntime-node", {
    executionProviders: providers,
    intraOpNumThreads: threads,
  });

  let verifier: LoadedModel["verifier"];
  if (options.verifierPath) {
    const vManifest: V6VerifierManifest = options.verifierManifest ?? {
      schema: "tilawa.v6.verifier/1",
      id: "tilawa-v6-verifier-int8",
      inventory: manifest.inventory,
      vocabSize: manifest.vocabSize,
      tokens: manifest.tokens,
      frameMs: 20,
      inDim: 83,
      streamShift10ms: 0,
    };
    const vBackend = await ortBackend(ort as unknown as OrtModule, options.verifierPath, "onnxruntime-node", {
      executionProviders: providers,
      intraOpNumThreads: threads,
    });
    verifier = createV6Verifier(vManifest, vBackend);
    const releaseStream = backend.release.bind(backend);
    backend.release = async () => {
      await vBackend.release();
      await releaseStream();
    };
  }

  return {
    manifest,
    backend,
    supported: manifest.supported ?? ALL_CLASSES,
    ...(verifier && { verifier }),
    ...(options.gate && { gate: options.gate }),
    ...(options.shift10ms !== undefined && { shift10ms: options.shift10ms }),
  };
}

export async function readWav(path: string) {
  return decodeWav(new Uint8Array(await readFile(path)));
}

/** Model files under `dir`, one path per versioned key. */
export function fsStorage(dir: string): ModelStorage {
  const path = (k: string) => join(dir, k);
  return {
    async get(k) {
      try {
        return new Uint8Array(await readFile(path(k)));
      } catch {
        return null;
      }
    },
    async put(k, b) {
      await mkdir(dirname(path(k)), { recursive: true });
      await writeFile(path(k), b);
    },
    async delete(k) {
      await rm(path(k), { force: true });
    },
    async keys() {
      const out: string[] = [];
      for (const e of await readdir(dir, { recursive: true, withFileTypes: true }).catch(() => [])) {
        if (e.isFile()) out.push(relative(dir, join(e.parentPath, e.name)).split(sep).join("/"));
      }
      return out;
    },
  };
}

/** Downloads a v6 registry tier + mandatory verifier into `cacheDir` on first use, then loads both. */
export async function loadNodeTier(
  o: Omit<FetchModelOptions, "storage"> & { cacheDir: string; threads?: number; providers?: string[] },
): Promise<LoadedModel> {
  const storage = fsStorage(o.cacheDir);
  const { tier } = await fetchModel({ ...o, storage });
  const { verifier: vSpec } = await fetchV6Verifier({ verifier: o.registry.verifier, storage, fetch: o.fetch });
  const providers = o.providers ?? ["cpu"];
  const threads = o.threads ?? 1;
  const streamPath = join(o.cacheDir, `${tier.id}@${tier.version}`, tier.manifest.file);
  const verifierPath = join(o.cacheDir, `${vSpec.id}@${vSpec.version}`, vSpec.file);
  const backend = await ortBackend(ort as unknown as OrtModule, streamPath, "onnxruntime-node", {
    executionProviders: providers,
    intraOpNumThreads: threads,
  });
  const vBackend = await ortBackend(ort as unknown as OrtModule, verifierPath, "onnxruntime-node", {
    executionProviders: providers,
    intraOpNumThreads: threads,
  });
  const releaseStream = backend.release.bind(backend);
  backend.release = async () => {
    await vBackend.release();
    await releaseStream();
  };
  return {
    manifest: tier.manifest,
    backend,
    supported: tier.supported,
    verifier: createV6Verifier(vSpec.manifest, vBackend),
    gate: o.registry.gate,
    shift10ms: tier.manifest.shift10ms,
  };
}
