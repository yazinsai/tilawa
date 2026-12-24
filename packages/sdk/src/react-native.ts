/**
 * React Native entry: onnxruntime-react-native. The app supplies model storage (e.g. react-native-fs or Expo
 * FileSystem behind `ModelStorage`) and the microphone, pushing PCM into `session.pushAudio` at whatever rate it
 * records; the listener resamples to 16 kHz.
 */
import * as ort from "onnxruntime-react-native";
import type { LoadedModel } from "./model.js";
import { fetchModel, fetchV6Verifier, modelKey, verifierKey } from "./models.js";
import type { ModelRegistry, ModelStorage, TierName } from "./models.js";
import type { OrtModule } from "./ort.js";
import { ortBackend } from "./ort.js";
import { createV6Verifier } from "./v6-verifier.js";

export * from "./index.js";

export interface NativeModelOptions {
  tier?: TierName;
  registry: ModelRegistry;
  storage: ModelStorage;
  /** Path the storage keeps each model at: onnxruntime-react-native loads files faster than bytes across the bridge. */
  pathOf?: (key: string) => string;
  /** e.g. ["nnapi", "cpu"] on Android, ["coreml", "cpu"] on iOS. Default CPU. */
  providers?: string[];
  threads?: number;
  allowOverBudget?: boolean;
  onProgress?: (loaded: number, total: number) => void;
}

export async function loadNativeModel(o: NativeModelOptions): Promise<LoadedModel> {
  const { tier, bytes } = await fetchModel({
    tier: o.tier ?? "lite",
    registry: o.registry,
    storage: o.storage,
    allowOverBudget: o.allowOverBudget,
    onProgress: o.onProgress,
  });
  const { verifier: vSpec, bytes: vBytes } = await fetchV6Verifier({
    verifier: o.registry.verifier,
    storage: o.storage,
  });
  const sKey = modelKey(tier);
  const vKey = verifierKey(vSpec);
  const providers = o.providers ?? ["cpu"];
  const threads = o.threads ?? 1;
  const backend = await ortBackend(ort as unknown as OrtModule, o.pathOf ? o.pathOf(sKey) : bytes, "onnxruntime-react-native", {
    executionProviders: providers,
    intraOpNumThreads: threads,
  });
  const vBackend = await ortBackend(ort as unknown as OrtModule, o.pathOf ? o.pathOf(vKey) : vBytes, "onnxruntime-react-native", {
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
