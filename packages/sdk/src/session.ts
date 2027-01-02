import { EVENT_SCHEMA_VERSION } from "@tilawa/core";
import type {
  AyahRef,
  CapabilityEvent,
  CheckerEvent,
  CheckerPolicy,
  CheckerRefinements,
  EngineEvent,
  PhonemeEvidence,
  PhraseAsset,
  PronunciationConfig,
  ReferenceIndex,
  TrackerRefinements,
  WordRef,
} from "@tilawa/core";
import { capabilities } from "./capabilities.js";
import type { LoadedModel } from "./model.js";
import { createV6Session } from "./v6-session.js";

export interface SessionPolicy {
  /** A self-correction (or a recovered skip) goes `suspected` then `resolved`; count it as a mistake? Default false. */
  countSelfCorrections?: boolean;
  /** When a suspected wrong or added word is confirmed. Default 2.5 s after it. */
  confirm?: CheckerPolicy["confirm"];
  /** Opt in to earlier confirmation of omissions in a declared passage once this many later words are heard correctly. */
  confirmOmission?: CheckerPolicy["confirmOmission"];
  /** Below this mean decoder confidence an error ends `uncertain`. Default 0.6. */
  minConfidence?: number;
  /**
   * Free recitation: where the reader probably is, such as the page on screen. Finds the place sooner and settles
   * look-alike ayahs; a reader who starts elsewhere is still found. Ignored when a passage is declared.
   */
  near?: MemorizationRange;
  /** Evidence cell size in ms (default: one CTC frame = 40 ms). */
  evidenceMs?: number;
  /** Refinements of the tracker and checker rules: all on by default unless set `false`. */
  refinements?: Refinements;
  /**
   * Opt-in Pronunciation Mode (v6 local acoustic verifier): in addition to memorization mistakes, checks aligned words
   * for makharij, harakat, shadda, madd and tajweed (`tafkheem`, `ghunna`, `qalqalah`). Pass `true` for calibrated
   * defaults or a {@link PronunciationConfig} to filter classes. Default `false`.
   */
  pronunciation?: boolean | PronunciationConfig;
}

export type { PronunciationConfig };

export interface Refinements extends CheckerRefinements, TrackerRefinements {}

export interface MemorizationPassage {
  surah: number;
  fromAyah: number;
  toAyah: number;
}

/** An inclusive ayah range in mushaf order, which can span consecutive surahs. */
export interface MemorizationRange {
  from: AyahRef;
  to: AyahRef;
}

export interface EngineOptions {
  reference: ReferenceIndex;
  phrases?: PhraseAsset;
  model: LoadedModel;
  /** Keep every evidence chunk the listener produced, for `Session.evidence()` (benchmarks, bug reports). */
  recordEvidence?: boolean;
  /** Require both a loaded `V6Verifier` and calibrated `V6GateConfig` (default true in production). */
  requireVerifier?: boolean;
}

export interface Session {
  readonly mode: "memorization" | "free";
  /** The declared passage's first and last words; null in free recitation. */
  readonly passage: { from: WordRef; to: WordRef } | null;
  readonly capabilities: CapabilityEvent;
  /** Called with every event, starting with `capabilities`. Returns an unsubscribe function. */
  subscribe(listener: (event: EngineEvent) => void): () => void;
  /** Microphone or file audio at any sample rate. */
  pushAudio(samples: Float32Array, sampleRate: number): Promise<EngineEvent[]>;
  /** Drains the listener and decides every open error with full acoustic verification. */
  end(): Promise<EngineEvent[]>;
  /** Evidence from another listener, bypassing the model (tests/replays only; do not mix with `pushAudio`). */
  pushEvidence(evidence: PhonemeEvidence): EngineEvent[];
  endEvidence(): EngineEvent[];
  /** Confirmed errors, plus resolved ones when the policy counts self-corrections. */
  mistakes(): CheckerEvent[];
  /** The evidence so far, when the engine records it; otherwise empty. */
  evidence(): PhonemeEvidence[];
}

export interface Engine {
  startMemorization(passage: MemorizationPassage | MemorizationRange, policy?: SessionPolicy): Session;
  startFreeRecitation(policy?: SessionPolicy): Session;
}

export function createEngine(options: EngineOptions): Engine {
  const { reference: index, phrases, model } = options;
  const streamManifest = model.v6Stream?.manifest ?? model.manifest;
  const verifier = model.verifier ?? model.v6Stream?.verifier;
  const gate = model.gate ?? model.v6Stream?.gate;
  const shift10ms = model.shift10ms ?? model.v6Stream?.shift10ms;

  if (streamManifest.schema !== 3) {
    throw new Error(`Unsupported model manifest schema ${String((streamManifest as { schema?: unknown }).schema)}: Tilawa v6 requires schema 3`);
  }
  if (streamManifest.inventory !== index.inventoryId) {
    throw new Error(`Model inventory ${streamManifest.inventory} does not match reference ${index.inventoryId}`);
  }
  if (streamManifest.tokens.length !== streamManifest.vocabSize - 1) {
    throw new Error(`Model token length ${streamManifest.tokens.length} does not match vocabSize - 1 (${streamManifest.vocabSize - 1})`);
  }
  const expectedTokens = [...index.tokens].join("");
  if (streamManifest.tokens !== expectedTokens) {
    throw new Error(`Model token ordering does not match reference ${index.inventoryId}`);
  }
  if (verifier) {
    if (verifier.manifest.inventory !== index.inventoryId || verifier.manifest.vocabSize !== streamManifest.vocabSize) {
      throw new Error(`Verifier inventory ${verifier.manifest.inventory}/${verifier.manifest.vocabSize} does not match stream ${streamManifest.inventory}/${streamManifest.vocabSize}`);
    }
    if (verifier.manifest.tokens !== expectedTokens) {
      throw new Error(`Verifier token ordering does not match reference ${index.inventoryId}`);
    }
  }
  if (options.requireVerifier) {
    if (!verifier) throw new Error("Tilawa v6 requires a loaded acoustic verifier");
    if (!gate) throw new Error("Tilawa v6 requires a calibrated confirmation gate");
  }

  const caps: CapabilityEvent = {
    type: "capabilities",
    v: EVENT_SCHEMA_VERSION,
    modelVersion: streamManifest.id,
    referenceVersion: index.version,
    ...capabilities(model.supported),
  };

  function declare(p: MemorizationPassage | MemorizationRange) {
    const legacy = "surah" in p;
    const { from, to } = legacy ? {
      from: { surah: p.surah, ayah: p.fromAyah },
      to: { surah: p.surah, ayah: p.toAyah },
    } : p;
    if (!from || !to) throw new RangeError("A memorization range needs both ayah endpoints");
    const words = (ayah: AyahRef) => index.words.filter((w) => w.surah === ayah.surah && w.ayah === ayah.ayah && w.end > w.start);
    const first = words(from)[0];
    const last = words(to).at(-1);
    if (!first || !last || to.surah < from.surah || (to.surah === from.surah && to.ayah < from.ayah)) {
      const label = legacy ? `${p.surah}:${p.fromAyah}-${p.toAyah}` : `${from.surah}:${from.ayah}-${to.surah}:${to.ayah}`;
      throw new RangeError(`No passage ${label}`);
    }
    const ref = (w: WordRef): WordRef => ({ surah: w.surah, ayah: w.ayah, word: w.word });
    return { from: ref(first), to: ref(last) };
  }

  function start(mode: Session["mode"], passage: Session["passage"], policy: SessionPolicy = {}): Session {
    return createV6Session({
      index,
      phrases,
      model,
      streamManifest,
      verifier,
      gate,
      shift10ms,
      mode,
      passage,
      policy,
      capabilities: caps,
      recordEvidence: options.recordEvidence,
    });
  }

  return {
    startMemorization(passage, policy) {
      return start("memorization", declare(passage), policy);
    },
    startFreeRecitation(policy) {
      return start("free", null, policy);
    },
  };
}
