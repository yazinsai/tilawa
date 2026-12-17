import type { ErrorClass, PhonemeEvidence } from "../engine/index.js";
import type { WordVerifier } from "./word-verifier.js";

export interface StateSpec {
  name: string;
  shape: number[];
  dtype: "float32" | "int64";
}

/** One output head of a Tilawa-v2 multi-head graph (`modal/v2_student_export.py`). */
export interface HeadSpec {
  name: string;
  shape: number[];
  dtype: "float32";
  /** 40 for the CTC heads, 20 for the aux heads. */
  frameMs: number;
  kind: "log_probs" | "logits" | "logit";
}

/**
 * `manifest.json` next to each exported model: schema 1 from `modal/student_export.py` (single head), schema 2 from
 * `modal/v2_student_export.py` (multi-head, `ref-v3`). The listener detects the extra heads from the graph's outputs.
 */
export interface ModelManifest {
  schema: 1 | 2;
  id: string;
  format: string;
  arch: "zipformer2-streaming-ctc" | "zipformer2-streaming-v2-multihead";
  /** Must equal the reference index inventory id. */
  inventory: string;
  /** Token `i + 1` is `tokens[i]`; 0 is the CTC blank. */
  tokens: string;
  blank: 0;
  sampleRate: number;
  frameMs: number;
  fbank: { mels: number; padValue: number };
  /** Fbank frames per call and frames to advance by. */
  window: number;
  shift: number;
  states: StateSpec[];
  /** Schema 2: the `|` word-boundary id (1 in `tilawa-atomic-v3`). */
  wordBoundary?: number;
  /** Schema 2: stride of the 20 ms aux heads. */
  auxFrameMs?: number;
  /** Schema 2: every output head, by name. */
  heads?: Record<string, HeadSpec>;
  /** Schema 2: verified clean-room training source provenance carried from `corpus-v2.json`. */
  trainingSources?: (string | { id: string; license?: string; manifestSha256?: string | null })[];
  file: string;
  bytes: number;
  sha256: string;
}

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
  manifest: ModelManifest;
  backend: InferenceBackend;
  /** Error classes this model's evidence supports; the rest are reported `unsupported`. */
  supported: ErrorClass[];
  /** Declared fp32 KD teacher; primary streaming outputs are preserved. */
  insertionTeacher?: { decode(samples: Float32Array, k: number): Promise<PhonemeEvidence> };
  /** Tilawa v5 local word-level acoustic verifier (`LocalWordMicroscope`) for Pronunciation Mode. */
  wordVerifier?: WordVerifier;
}
