/**
 * `@tilawa/core` 3.0: runtime-neutral Tilawa v6 engine. Platform entries (`/web`, `/node`, `/react-native`) add `createTilawa`.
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
  MemorizationRange,
  ResolvedSessionPolicy,
  Session,
  Refinements,
  SessionPolicy,
  SessionState,
  TilawaSession,
} from "./session.js";
export type { Microphone, MicrophoneOptions, LoadProgress, Tilawa, TilawaModelInfo, TilawaOptions } from "./tilawa.js";
export type { TelemetryEvent, TelemetryOptions, TelemetryPayload, TelemetryStore } from "./telemetry.js";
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
export { loadReferenceIndex, pageRange } from "./engine/index.js";
export type { AyahRef, HoldsStrings, PageAsset, PhraseAsset, ReferenceAsset, ReferenceAssetV6, ReferenceCapabilities, ReferenceIndex } from "./engine/index.js";

// v6 Gate & Models
export { defaultV6GateConfig, evaluateV6Gate } from "./engine/index.js";
export type { V6DecisionClass, V6GateConfig, V6GateFeatures, V6GateResult, V6LogisticClassParams } from "./engine/index.js";
export { withBase } from "./runtime/registry.js";
export { MODEL_REGISTRY } from "./registry.js";
export { MODEL_BUDGET_BYTES, fetchModel, fetchV6Verifier, memoryStorage, modelKey, verifierKey } from "./runtime/models.js";
export type {
  FetchModelOptions,
  FetchV6VerifierOptions,
  FetchedModel,
  FetchedV6Verifier,
  ModelRegistry,
  ModelStorage,
  ModelTier,
  TierName,
  V6VerifierSpec,
} from "./runtime/models.js";
export { createV6StreamListener } from "./runtime/v6-listener.js";
export type { V6StreamChunk, V6StreamListener, V6StreamManifest } from "./runtime/v6-listener.js";
export { createV6Verifier } from "./runtime/v6-verifier.js";
export type { V6Verifier, V6VerifierManifest } from "./runtime/v6-verifier.js";
export { ortBackend } from "./runtime/ort.js";
export type { OrtModule } from "./runtime/ort.js";
export type { InferenceBackend, LoadedModel, ModelManifest, Tensor } from "./runtime/model.js";

// Defaults, version, errors
export { DEFAULTS, REFERENCE, REFERENCES } from "./defaults.js";
export type { ReferenceFile } from "./defaults.js";
export { SDK_VERSION } from "./version.js";
export { MicrophoneError, ModelBudgetError, ModelIntegrityError, SessionEndedError, TilawaLoadError } from "./errors.js";
export type { LoadStage, MicrophoneErrorReason } from "./errors.js";
