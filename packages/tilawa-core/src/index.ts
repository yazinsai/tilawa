/**
 * `@tilawa/core`: the runtime-neutral engine. Platform entries (`/web`, `/node`, `/react-native`) add `createTilawa`.
 * Curated: everything public is named here; the vendored research modules stay internal.
 */

// Engine and sessions
export { createEngine } from "./session.js";
export type {
  AudioTap,
  CapabilityEvent,
  DeclaredPassage,
  Engine,
  EngineEvent,
  EngineOptions,
  MemorizationPassage,
  ResolvedSessionPolicy,
  Session,
  Refinements,
  SessionPolicy,
  SessionState,
  TilawaSession,
} from "./session.js";
export type { Microphone, MicrophoneOptions, LoadProgress, Tilawa, TilawaModelInfo, TilawaOptions } from "./tilawa.js";
export type { TelemetryEvent, TelemetryOptions, TelemetryPayload, TelemetryStore } from "./telemetry.js";
export type { ListenerOptions } from "./runtime/listener.js";
export type { VadOptions } from "./runtime/audio.js";

// Events (schema v1)
export { EVENT_SCHEMA_VERSION } from "./engine/index.js";
export type {
  CheckerEvent,
  CheckerState,
  ErrorClass,
  MaddDetail,
  MemorizationErrorClass,
  PositionCandidate,
  PositionEvent,
  PronunciationConfig,
  PronunciationErrorClass,
  TrackerState,
  WordRef,
  WordSpan,
} from "./engine/index.js";
export { ALL_CLASSES, MEMORIZATION_CLASSES } from "./runtime/capabilities.js";
export { ayahsRecited } from "./recited.js";
export { wordTimes, wordTimesToCsv, wordTimesToSrt, wordTimesToVtt } from "./word-times.js";
export type { SubtitleOptions, WordTime, WordTimesReference } from "./word-times.js";

// Evidence (pushEvidence / evidence())
export type { DecodedPhoneme, PhonemeEvidence, TopKPosteriors } from "./engine/index.js";

// Reference
export { loadReferenceIndex } from "./engine/index.js";
export type { AyahRef, PhraseAsset, ReferenceAsset, ReferenceAssetV3, ReferenceIndex } from "./engine/index.js";

// Models
export { withBase } from "./runtime/registry.js";
export { MODEL_REGISTRY, MODEL_REGISTRY_V2, MODEL_REGISTRY_V1 } from "./registry.js";
export type { ModelSet } from "./registry.js";
export { MODEL_BUDGET_BYTES, fetchModel, fetchWordVerifier, memoryStorage, verifierKey } from "./runtime/models.js";
export type { FetchModelOptions, FetchWordVerifierOptions, FetchedModel, FetchedWordVerifier, ModelRegistry, ModelStorage, ModelTier, TierName } from "./runtime/models.js";
export { createWordVerifier } from "./runtime/word-verifier.js";
export type { WordVerifier, WordVerifierSpec } from "./runtime/word-verifier.js";
export { ortBackend } from "./runtime/ort.js";
export type { OrtModule } from "./runtime/ort.js";
export type { InferenceBackend, LoadedModel, ModelManifest, StateSpec, Tensor } from "./runtime/model.js";

// Defaults, version, errors
export { DEFAULTS, REFERENCE, REFERENCES } from "./defaults.js";
export type { ReferenceFile } from "./defaults.js";
export { SDK_VERSION } from "./version.js";
export { MicrophoneError, ModelBudgetError, ModelIntegrityError, SessionEndedError, TilawaLoadError } from "./errors.js";
export type { LoadStage, MicrophoneErrorReason } from "./errors.js";
