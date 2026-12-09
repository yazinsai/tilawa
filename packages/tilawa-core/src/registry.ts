/** The shipped model sets. Runtime-neutral. */
import type { ReferenceFile } from "./defaults.js";
import type { ModelRegistry } from "./runtime/models.js";
import { MODEL_REGISTRY as MODEL_REGISTRY_V1 } from "./runtime/registry.js";
import v2 from "./models-v2.json" with { type: "json" };
import v3 from "./models-v3.json" with { type: "json" };

/** The v3 tiers (`tilawa-atomic-v3`, `ref-v3`), the default. `base` is relative; resolve it with `withBase`. */
export const MODEL_REGISTRY = v3 as unknown as ModelRegistry;
/** The 2.0 tiers (`tilawa-atomic-v3`, `ref-v3`), served from `https://tilawa.dev/v2/`. */
export const MODEL_REGISTRY_V2 = v2 as unknown as ModelRegistry;
/** The 1.0 tiers (`spliced-clean`, `ref-v2`), served from `https://tilawa.dev/v1/`. */
export { MODEL_REGISTRY_V1 };

/** The immutable `ref-v3.json` served under `https://tilawa.dev/v2/` (before the 6-ayah v3 fix). */
const V2_REFERENCES: Readonly<Record<string, Readonly<ReferenceFile>>> = Object.freeze({
  "tilawa-atomic-v3": Object.freeze({
    version: "ref-v3",
    path: "reference/ref-v3.json",
    bytes: 8_517_218,
    sha256: "e99a307aec4fd5d5d5bf8f3ad0d9dcb7f6f92c92f3e98c56a0ece874482d1c37",
  }),
});

export type ModelSet = "v1" | "v2" | "v3";
export const MODEL_SETS: Readonly<
  Record<ModelSet, { registry: ModelRegistry; assetBase: string; references?: Readonly<Record<string, Readonly<ReferenceFile>>> }>
> = Object.freeze({
  v3: { registry: MODEL_REGISTRY, assetBase: "https://tilawa.dev/v3/" },
  v2: { registry: MODEL_REGISTRY_V2, assetBase: "https://tilawa.dev/v2/", references: V2_REFERENCES },
  v1: { registry: MODEL_REGISTRY_V1, assetBase: "https://tilawa.dev/v1/" },
});
