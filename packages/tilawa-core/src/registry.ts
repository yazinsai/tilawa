/** The shipped model sets. Runtime-neutral. */
import type { ModelRegistry } from "./runtime/models.js";
import { MODEL_REGISTRY as MODEL_REGISTRY_V1 } from "./runtime/registry.js";
import v2 from "./models-v2.json" with { type: "json" };

/** The v2 tiers (`tilawa-atomic-v3`, `ref-v3`), the default. `base` is relative; resolve it with `withBase`. */
export const MODEL_REGISTRY = v2 as unknown as ModelRegistry;
/** The 1.0 tiers (`spliced-clean`, `ref-v2`), served from `https://tilawa.dev/v1/`. */
export { MODEL_REGISTRY_V1 };

export type ModelSet = "v1" | "v2";
export const MODEL_SETS: Readonly<Record<ModelSet, { registry: ModelRegistry; assetBase: string }>> = Object.freeze({
  v2: { registry: MODEL_REGISTRY, assetBase: "https://tilawa.dev/v2/" },
  v1: { registry: MODEL_REGISTRY_V1, assetBase: "https://tilawa.dev/v1/" },
});
