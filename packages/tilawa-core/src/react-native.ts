/**
 * `@tilawa/core/react-native`: onnxruntime-react-native. Not advertised until validated on devices (issue 03).
 * The app pushes PCM from its own recorder with `session.pushAudio(samples, sampleRate)`.
 */
import * as ort from "onnxruntime-react-native";
import { fetchModel, fetchWordVerifier, memoryStorage, verifierKey } from "./runtime/models.js";
import type { ModelStorage } from "./runtime/models.js";
import { ortBackend } from "./runtime/ort.js";
import type { OrtModule } from "./runtime/ort.js";
import { createWordVerifier } from "./runtime/word-verifier.js";
import { loadNativeModel as loadRuntimeNativeModel } from "./runtime/react-native.js";
import type { NativeModelOptions } from "./runtime/react-native.js";
import { MODEL_REGISTRY } from "./registry.js";
import { MicrophoneError } from "./errors.js";
import { createTilawaWith, fetchReference, holding, infoFor, tierKey } from "./tilawa.js";
import type { Platform, Tilawa, TilawaOptions } from "./tilawa.js";

/** Loads a tier with onnxruntime-react-native. `registry` defaults to `MODEL_REGISTRY` (v3). */
export const loadNativeModel = (o: NativeModelOptions) => loadRuntimeNativeModel({ ...o, registry: o.registry ?? MODEL_REGISTRY });
export type { NativeModelOptions } from "./runtime/react-native.js";
export type { Tilawa, TilawaOptions, LoadProgress, TilawaModelInfo } from "./tilawa.js";

export interface NativeModelStorage extends ModelStorage {
  /** The byte size stored at `key`, or null. With `pathOf`, a cached model then loads from its file without being read into JS. */
  size?(key: string): Promise<number | null>;
}

export interface NativeTilawaOptions extends TilawaOptions {
  storage?: NativeModelStorage;
  /** Path the storage keeps a key at: onnxruntime-react-native loads files faster than bytes across the bridge. */
  pathOf?: (key: string) => string;
}

/** Model + reference (cached in `storage`; in memory if none is given), then a ready `Tilawa`. */
export function createTilawa(options: NativeTilawaOptions = {}): Promise<Tilawa> {
  return createTilawaWith(native, options);
}

const shared: NativeModelStorage = memoryStorage();

const native: Platform<NativeTilawaOptions> = {
  // Contract §2: mobile without WebGPU runs the lite tier.
  autoTier: () => "lite",
  async loadModel(o, ctx) {
    const storage = o.storage ?? shared;
    const ortOpts = { executionProviders: o.providers ?? ["cpu"], intraOpNumThreads: o.threads ?? 1 };
    const attachVerifier = async (model: Awaited<ReturnType<typeof loadNativeModel>>) => {
      const vSpec = o.wordVerifier === undefined ? ctx.registry.verifier : undefined;
      if (!vSpec || vSpec.inventory !== model.manifest.inventory) return;
      const vKey = verifierKey(vSpec);
      try {
        if (o.pathOf && storage.size) {
          if ((await storage.size(vKey)) === vSpec.bytes) {
            const vBackend = await ortBackend(ort as unknown as OrtModule, o.pathOf(vKey), "onnxruntime-react-native", ortOpts);
            model.wordVerifier = createWordVerifier(vSpec, vBackend);
          }
          return;
        }
        const vf = await fetchWordVerifier({ verifier: vSpec, storage, fetch: ctx.fetch });
        const source = o.pathOf ? o.pathOf(vKey) : vf.bytes;
        const vBackend = await ortBackend(ort as unknown as OrtModule, source, "onnxruntime-react-native", ortOpts);
        model.wordVerifier = createWordVerifier(vSpec, vBackend);
      } catch {
        // Optional when offline without the verifier bundled or on older mirrors.
      }
    };
    const tier = ctx.registry.tiers.find((t) => t.tier === ctx.tier);
    if (tier && o.pathOf && (await storage.size?.(tierKey(tier))) === tier.bytes) {
      // Same as loadNativeModel's cache hit (a length check), minus reading the bytes ORT never uses.
      ctx.progress("model", tier.bytes, tier.bytes, true);
      const backend = await ortBackend(ort as unknown as OrtModule, o.pathOf(tierKey(tier)), "onnxruntime-react-native", ortOpts);
      const model = { manifest: tier.manifest, backend, supported: tier.supported };
      await attachVerifier(model);
      return { model, info: infoFor(model, ctx.registry) };
    }
    const fetched = await fetchModel({
      tier: ctx.tier,
      registry: ctx.registry,
      storage,
      fetch: ctx.fetch,
      onProgress: (n, total) => ctx.progress("model", n, total, false),
    });
    ctx.progress("model", fetched.bytes.length, fetched.bytes.length, fetched.fromCache);
    const model = await loadNativeModel({
      tier: ctx.tier,
      registry: ctx.registry,
      storage: holding(tierKey(fetched.tier), fetched.bytes),
      pathOf: o.pathOf,
      providers: o.providers,
      threads: o.threads,
    });
    await attachVerifier(model);
    return { model, info: infoFor(model, ctx.registry) };
  },
  loadReference: (o, ctx, ref) => fetchReference(ctx, o.storage ?? shared, ref),
  async listen() {
    throw new MicrophoneError("unavailable", "No microphone helper on React Native: push PCM with session.pushAudio(samples, sampleRate)");
  },
  // Expo exposes the bundle id / package name without a native import; other apps pass `telemetry.app`.
  telemetry: () => ({
    platform: "react-native",
    app: (globalThis as { expo?: { modules?: { ExpoApplication?: { applicationId?: string } } } }).expo?.modules?.ExpoApplication?.applicationId || "react-native",
  }),
};
