import type { CheckerPolicy } from "./engine/index.js";

/** A reference asset: fetched from `<assetBase><path>`, also in `assets/`. */
export interface ReferenceFile {
  version: string;
  path: string;
  bytes: number;
  sha256: string;
}

/** The reference each v6 model inventory is built against. */
export const REFERENCES: Readonly<Record<string, Readonly<ReferenceFile>>> = Object.freeze({
  "tilawa-hafs-v6-45": Object.freeze({
    version: "ref-v6-45",
    path: "reference/ref-v6-45.json",
    bytes: 2_274_422,
    sha256: "09d628ac59dde4dd5f2c6cb159a3019f1ac95761c012d2eea347991aadc8ee08",
  }),
});

/** The default v6 reference (`ref-v6-45`). */
export const REFERENCE = REFERENCES["tilawa-hafs-v6-45"];

/** What `createTilawa` and sessions use when an option is left out. */
export const DEFAULTS = Object.freeze({
  /** Models at `models/<id>/<version>/...`, reference at `reference/ref-v6-45.json`, ORT wasm at `runtime/ort/<ortVersion>/`. */
  assetBase: "https://tilawa.dev/v6/",
  tier: "lite" as const,
  /** Cache API cache (web) holding model, verifier and reference bytes. */
  cacheName: "tilawa-models-v6",
  /** `listen()` gates audio with the VAD only when asked. */
  vad: false,
  policy: Object.freeze({
    countSelfCorrections: false,
    confirm: Object.freeze({ after: "delay", ms: 2500 }) as Readonly<CheckerPolicy["confirm"] & object>,
    minConfidence: 0.6,
  }),
});
