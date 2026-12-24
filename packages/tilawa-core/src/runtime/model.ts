import type { ErrorClass, V6GateConfig } from "../engine/index.js";
import type { V6StreamManifest } from "./v6-listener.js";
import type { V6Verifier } from "./v6-verifier.js";

export type ModelManifest = V6StreamManifest;

export interface Tensor {
  type: "float32" | "int64";
  data: Float32Array | BigInt64Array;
  dims: readonly number[];
}

/** One ONNX session, whatever the runtime. */
export interface InferenceBackend {
  readonly name: string;
  run(feeds: Record<string, Tensor>): Promise<Record<string, Tensor>>;
  release(): Promise<void>;
}

export interface LoadedModel {
  manifest: V6StreamManifest;
  backend: InferenceBackend;
  /** Error classes this model's evidence supports; the rest are reported `unsupported`. */
  supported: ErrorClass[];
  /** Tilawa v6 local acoustic verifier (required for production verification & Pronunciation Mode). */
  verifier?: V6Verifier;
  /** Calibrated v6 confirmation gate parameters (required for production sessions). */
  gate?: V6GateConfig;
  /** Calibrated 10 ms offset mapping 40 ms stream frames to audio-aligned CMVN frames. */
  shift10ms?: number;
  /** Optional grouped alias retained for research harness callers. */
  v6Stream?: {
    manifest: V6StreamManifest;
    verifier?: V6Verifier;
    gate?: V6GateConfig;
    shift10ms?: number;
  };
}
