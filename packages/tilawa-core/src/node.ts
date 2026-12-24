/** `@tilawa/core/node`: onnxruntime-node, v6 models cached on disk, WAV input, bundled ref-v6-45 reference. */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import * as ort from "onnxruntime-node";
import type { ReferenceAsset, ReferenceAssetV6, V6GateConfig } from "./engine/index.js";
import { fetchModel, fetchV6Verifier, verifierKey } from "./runtime/models.js";
import { fsStorage, loadNodeModel, loadNodeTier as loadRuntimeNodeTier, readWav } from "./runtime/node.js";
import { MODEL_REGISTRY } from "./registry.js";
import { ortBackend } from "./runtime/ort.js";
import type { OrtModule } from "./runtime/ort.js";
import { createV6Verifier } from "./runtime/v6-verifier.js";
import type { V6VerifierManifest } from "./runtime/v6-verifier.js";
import { MicrophoneError } from "./errors.js";
import { createTilawaWith, infoFor } from "./tilawa.js";
import type { Platform, Tilawa, TilawaOptions } from "./tilawa.js";
import type { TelemetryStore } from "./telemetry.js";

export { fsStorage, loadNodeModel, readWav };

/** Downloads the v6 Lite stream + verifier into `cacheDir` on first use, then loads both. */
export const loadNodeTier = (o: Omit<Parameters<typeof loadRuntimeNodeTier>[0], "registry"> & { registry?: Parameters<typeof loadRuntimeNodeTier>[0]["registry"] }) =>
  loadRuntimeNodeTier({ ...o, registry: o.registry ?? MODEL_REGISTRY });
export { decodeWav } from "./runtime/wav.js";
export { startMicrophone } from "./node-microphone.js";
export type { NodeMicrophoneOptions } from "./node-microphone.js";
export type { Microphone, MicrophoneOptions, Tilawa, TilawaOptions, LoadProgress, TilawaModelInfo } from "./tilawa.js";

export interface NodeTilawaOptions extends TilawaOptions {
  /** Downloaded models live here. Default `$TILAWA_CACHE_DIR`, else `~/.cache/tilawa`. */
  cacheDir?: string;
  /** Load v6 `manifest.json`, ONNX stream, verifier (`verifier.onnx`) and optional `gate.json` from this directory. */
  modelDir?: string;
}

/** Model + verifier (downloaded once into `cacheDir`) + bundled `ref-v6-45`, then a ready `Tilawa`. */
export function createTilawa(options: NodeTilawaOptions = {}): Promise<Tilawa> {
  return createTilawaWith(node, options);
}

const node: Platform<NodeTilawaOptions> = {
  autoTier: () => "lite",
  async loadModel(o, ctx) {
    const providers = o.providers ?? ["cpu"];
    const threads = o.threads ?? 1;
    if (o.modelDir) {
      const vPath = ["verifier.onnx", "tilawa-v6-verifier-int8.onnx"]
        .map((f) => join(o.modelDir!, f))
        .find((p) => existsSync(p));
      const vmPath = join(o.modelDir, "verifier-manifest.json");
      const vManifest = vmPath && existsSync(vmPath)
        ? (JSON.parse(readFileSync(vmPath, "utf8")) as V6VerifierManifest)
        : undefined;
      const gPath = join(o.modelDir, "gate.json");
      const gate = existsSync(gPath)
        ? (JSON.parse(readFileSync(gPath, "utf8")) as V6GateConfig)
        : ctx.registry.gate;
      const model = await loadNodeModel(o.modelDir, {
        threads,
        providers,
        ...(vPath && { verifierPath: vPath, verifierManifest: vManifest }),
        gate,
      });
      ctx.progress("model", 1, 1, true);
      return { model, info: infoFor(model, ctx.registry) };
    }

    const tier = ctx.registry.tiers.find((t) => t.tier === ctx.tier);
    const vSpec = ctx.registry.verifier;
    const totalBytes = (tier?.bytes ?? 0) + vSpec.bytes;
    let streamLoaded = 0;
    let verifierLoaded = 0;
    const emitProgress = (fromCache: boolean) =>
      ctx.progress("model", streamLoaded + verifierLoaded, totalBytes, fromCache);

    if (o.storage) {
      const fStream = await fetchModel({
        tier: ctx.tier,
        registry: ctx.registry,
        storage: o.storage,
        fetch: ctx.fetch,
        onProgress: (n) => { streamLoaded = n; emitProgress(false); },
      });
      streamLoaded = fStream.bytes.length;
      const fVerifier = await fetchV6Verifier({
        verifier: vSpec,
        storage: o.storage,
        fetch: ctx.fetch,
        onProgress: (n) => { verifierLoaded = n; emitProgress(false); },
      });
      verifierLoaded = fVerifier.bytes.length;
      emitProgress(fStream.fromCache && fVerifier.fromCache);
      const backend = await ortBackend(ort as unknown as OrtModule, fStream.bytes, "onnxruntime-node", {
        executionProviders: providers,
        intraOpNumThreads: threads,
      });
      const vBackend = await ortBackend(ort as unknown as OrtModule, fVerifier.bytes, "onnxruntime-node", {
        executionProviders: providers,
        intraOpNumThreads: threads,
      });
      const releaseStream = backend.release.bind(backend);
      backend.release = async () => {
        await vBackend.release();
        await releaseStream();
      };
      const model = {
        manifest: fStream.tier.manifest,
        backend,
        supported: fStream.tier.supported,
        verifier: createV6Verifier(vSpec.manifest, vBackend),
        gate: ctx.registry.gate,
        shift10ms: fStream.tier.manifest.shift10ms,
      };
      return { model, info: infoFor(model, ctx.registry) };
    }

    const cacheDir = cacheDirOf(o);
    const storage = fsStorage(cacheDir);
    const fStream = await fetchModel({
      tier: ctx.tier,
      registry: ctx.registry,
      storage,
      fetch: ctx.fetch,
      onProgress: (n) => { streamLoaded = n; emitProgress(false); },
    });
    streamLoaded = fStream.bytes.length;
    const fVerifier = await fetchV6Verifier({
      verifier: vSpec,
      storage,
      fetch: ctx.fetch,
      onProgress: (n) => { verifierLoaded = n; emitProgress(false); },
    });
    verifierLoaded = fVerifier.bytes.length;
    emitProgress(fStream.fromCache && fVerifier.fromCache);

    const streamPath = join(cacheDir, `${fStream.tier.id}@${fStream.tier.version}`, fStream.tier.manifest.file);
    const verifierPath = join(cacheDir, verifierKey(vSpec));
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
    const model = {
      manifest: fStream.tier.manifest,
      backend,
      supported: fStream.tier.supported,
      verifier: createV6Verifier(vSpec.manifest, vBackend),
      gate: ctx.registry.gate,
      shift10ms: fStream.tier.manifest.shift10ms,
    };
    return { model, info: infoFor(model, ctx.registry) };
  },
  async loadReference(_o, ctx, ref) {
    const bytes = await readFile(new URL(`../assets/${ref.path.split("/").pop()}`, import.meta.url));
    ctx.progress("reference", bytes.length, bytes.length, true);
    return JSON.parse(bytes.toString("utf8")) as ReferenceAsset | ReferenceAssetV6;
  },
  async listen() {
    throw new MicrophoneError("unavailable", "listen() is web only: on Node, use startMicrophone(session), or push PCM with session.pushAudio(samples, sampleRate)");
  },
  telemetry: (o) => ({ platform: "node", app: packageName(process.cwd()), store: fileStore(cacheDirOf(o)) }),
};

const cacheDirOf = (o: NodeTilawaOptions) => o.cacheDir ?? process.env.TILAWA_CACHE_DIR ?? join(homedir(), ".cache", "tilawa");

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

const fileStore = (dir: string): TelemetryStore => ({
  get(key) {
    try {
      return readFileSync(join(dir, key), "utf8").trim();
    } catch {
      return null;
    }
  },
  set(key, value) {
    mkdirSync(dirname(join(dir, key)), { recursive: true });
    writeFileSync(join(dir, key), value);
  },
});
