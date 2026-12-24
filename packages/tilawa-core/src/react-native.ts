/**
 * `@tilawa/core/react-native`: onnxruntime-react-native (v6 Lite stream + mandatory verifier).
 * The app pushes PCM from its own recorder with `session.pushAudio(samples, sampleRate)`.
 */
import * as ort from "onnxruntime-react-native";
import { fetchModel, fetchV6Verifier, memoryStorage, verifierKey } from "./runtime/models.js";
import type { ModelStorage } from "./runtime/models.js";
import { ortBackend } from "./runtime/ort.js";
import type { OrtModule } from "./runtime/ort.js";
import { createV6Verifier } from "./runtime/v6-verifier.js";
import { loadNativeModel as loadRuntimeNativeModel } from "./runtime/react-native.js";
import type { NativeModelOptions } from "./runtime/react-native.js";
import { MODEL_REGISTRY } from "./registry.js";
import { MicrophoneError } from "./errors.js";
import { createTilawaWith, fetchReference, infoFor, tierKey } from "./tilawa.js";
import type { Platform, Tilawa, TilawaOptions } from "./tilawa.js";

/** Loads v6 Lite stream + verifier with onnxruntime-react-native. `registry` defaults to `MODEL_REGISTRY` (v6). */
export const loadNativeModel = (o: Omit<NativeModelOptions, "registry"> & { registry?: NativeModelOptions["registry"] }) =>
  loadRuntimeNativeModel({ ...o, registry: o.registry ?? MODEL_REGISTRY });
export type { NativeModelOptions } from "./runtime/react-native.js";
export type { Tilawa, TilawaOptions, LoadProgress, TilawaModelInfo } from "./tilawa.js";

export interface NativeModelStorage extends ModelStorage {
  /** The byte size stored at `key`, or null. With `pathOf`, a cached model loads from file without being read into JS. */
  size?(key: string): Promise<number | null>;
}

export interface NativeTilawaOptions extends TilawaOptions {
  storage?: NativeModelStorage;
  /** Path the storage keeps a key at: onnxruntime-react-native loads files faster than bytes across the bridge. */
  pathOf?: (key: string) => string;
}

/** v6 Lite stream + verifier + reference, then a ready `Tilawa`. */
export function createTilawa(options: NativeTilawaOptions = {}): Promise<Tilawa> {
  return createTilawaWith(native, options);
}

const shared: NativeModelStorage = memoryStorage();

const native: Platform<NativeTilawaOptions> = {
  autoTier: () => "lite",
  async loadModel(o, ctx) {
    const storage = o.storage ?? shared;
    const ortOpts = { executionProviders: o.providers ?? ["cpu"], intraOpNumThreads: o.threads ?? 1 };
    const tier = ctx.registry.tiers.find((t) => t.tier === ctx.tier);
    if (!tier) throw new Error(`No ${ctx.tier} tier in the model registry`);
    const vSpec = ctx.registry.verifier;
    const sKey = tierKey(tier);
    const vKey = verifierKey(vSpec);
    const totalBytes = tier.bytes + vSpec.bytes;
    let streamLoaded = 0;
    let verifierLoaded = 0;
    const emitProgress = (fromCache: boolean) =>
      ctx.progress("model", streamLoaded + verifierLoaded, totalBytes, fromCache);

    let streamSrc: string | Uint8Array;
    let streamCached = false;
    if (o.pathOf && (await storage.size?.(sKey)) === tier.bytes) {
      streamSrc = o.pathOf(sKey);
      streamLoaded = tier.bytes;
      streamCached = true;
    } else {
      const f = await fetchModel({
        tier: ctx.tier,
        registry: ctx.registry,
        storage,
        fetch: ctx.fetch,
        onProgress: (n) => { streamLoaded = n; emitProgress(false); },
      });
      streamSrc = o.pathOf ? o.pathOf(sKey) : f.bytes;
      streamLoaded = f.bytes.length;
      streamCached = f.fromCache;
    }

    let verifierSrc: string | Uint8Array;
    let verifierCached = false;
    if (o.pathOf && (await storage.size?.(vKey)) === vSpec.bytes) {
      verifierSrc = o.pathOf(vKey);
      verifierLoaded = vSpec.bytes;
      verifierCached = true;
    } else {
      const vf = await fetchV6Verifier({
        verifier: vSpec,
        storage,
        fetch: ctx.fetch,
        onProgress: (n) => { verifierLoaded = n; emitProgress(false); },
      });
      verifierSrc = o.pathOf ? o.pathOf(vKey) : vf.bytes;
      verifierLoaded = vf.bytes.length;
      verifierCached = vf.fromCache;
    }

    emitProgress(streamCached && verifierCached);
    const backend = await ortBackend(ort as unknown as OrtModule, streamSrc, "onnxruntime-react-native", ortOpts);
    const vBackend = await ortBackend(ort as unknown as OrtModule, verifierSrc, "onnxruntime-react-native", ortOpts);
    const releaseStream = backend.release.bind(backend);
    backend.release = async () => {
      await vBackend.release();
      await releaseStream();
    };
    const model = {
      manifest: tier.manifest,
      backend,
      supported: tier.supported,
      verifier: createV6Verifier(vSpec.manifest, vBackend),
      gate: ctx.registry.gate,
      shift10ms: tier.manifest.shift10ms,
    };
    return { model, info: infoFor(model, ctx.registry) };
  },
  loadReference: (o, ctx, ref) => fetchReference(ctx, o.storage ?? shared, ref),
  async listen() {
    throw new MicrophoneError("unavailable", "No microphone helper on React Native: push PCM with session.pushAudio(samples, sampleRate)");
  },
  telemetry: () => ({
    platform: "react-native",
    app: (globalThis as { expo?: { modules?: { ExpoApplication?: { applicationId?: string } } } }).expo?.modules?.ExpoApplication?.applicationId || "react-native",
  }),
};
