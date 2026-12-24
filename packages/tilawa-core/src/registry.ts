/** The shipped v6 Lite model registry. Runtime-neutral. */
import type { ModelRegistry } from "./runtime/models.js";
import v6 from "./models-v6.json" with { type: "json" };

/** The v6 Lite stream + verifier + calibrated gate (`tilawa-hafs-v6-45`, `ref-v6-45`). Resolve `base` with `withBase`. */
export const MODEL_REGISTRY = v6 as unknown as ModelRegistry;
