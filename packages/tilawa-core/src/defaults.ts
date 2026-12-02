import type { CheckerPolicy } from "./engine/index.js";

/** A reference asset: fetched from `<assetBase><path>`, also in `assets/`. */
export interface ReferenceFile {
  version: string;
  path: string;
  bytes: number;
  sha256: string;
}

/** The reference each model inventory is built against. `createTilawa` picks it from the model's manifest. */
export const REFERENCES: Readonly<Record<string, Readonly<ReferenceFile>>> = Object.freeze({
  "tilawa-atomic-v3": Object.freeze({
    version: "ref-v3",
    path: "reference/ref-v3.json",
    bytes: 8_517_218,
    sha256: "e99a307aec4fd5d5d5bf8f3ad0d9dcb7f6f92c92f3e98c56a0ece874482d1c37",
  }),
  "muaalem-v3_2-phonemes": Object.freeze({
    version: "ref-v2",
    path: "reference/ref-v2.json",
    bytes: 4_749_281,
    sha256: "f236384ea91e81ad554ba2777bc4073c3ff41e34120343a8a474571c577b7727",
  }),
});

/** The reference the default (v2) models are built against. */
export const REFERENCE = REFERENCES["tilawa-atomic-v3"];

/** What `createTilawa` and sessions use when an option is left out. */
export const DEFAULTS = Object.freeze({
  /** Models at `models/<id>/<version>/model.onnx`, the reference at `reference/ref-v3.json`, ORT wasm at `runtime/ort/<ortVersion>/`. */
  assetBase: "https://tilawa.dev/v2/",
  /** `"v1"` loads the 1.0 models from `https://tilawa.dev/v1/` instead. */
  models: "v2" as "v1" | "v2",
  tier: "auto" as "full" | "lite" | "auto",
  /** Cache API cache (web) holding model and reference bytes. */
  cacheName: "tilawa-models",
  /** `listen()` gates audio with the VAD only when asked. */
  vad: false,
  policy: Object.freeze({
    countSelfCorrections: false,
    confirm: Object.freeze({ after: "delay", ms: 2500 }) as Readonly<CheckerPolicy["confirm"] & object>,
    minConfidence: 0.6,
  }),
});
