/** Shared `createTilawa` plumbing (contract §2); each platform entry supplies its loaders. Runtime-neutral. */
import { loadReferenceIndex } from "./engine/index.js";
import type { PhraseAsset, ReferenceAsset, ReferenceAssetV3 } from "./engine/index.js";
import phrasesV1 from "./engine/phrases-v1.json" with { type: "json" };
import type { VadOptions } from "./runtime/audio.js";
import type { LoadedModel } from "./runtime/model.js";
import type { WordVerifier } from "./runtime/word-verifier.js";
import { withBase } from "./runtime/registry.js";
import { verifierKey } from "./runtime/models.js";
import type { ModelRegistry, ModelStorage, TierName } from "./runtime/models.js";
import { MODEL_SETS } from "./registry.js";
import type { ModelSet } from "./registry.js";
import { DEFAULTS, REFERENCES } from "./defaults.js";
import type { ReferenceFile } from "./defaults.js";
import { ModelBudgetError, ModelIntegrityError, SessionEndedError, TilawaLoadError, abortError, isAbortError } from "./errors.js";
import type { LoadStage } from "./errors.js";
import { createEngine, internals } from "./session.js";
import type { CapabilityEvent, EngineEvent, MemorizationPassage, MemorizationRange, SessionPolicy, TilawaSession } from "./session.js";
import { sha256Hex } from "./util.js";
import { createTelemetry } from "./telemetry.js";
import type { Telemetry, TelemetryDefaults, TelemetryOptions } from "./telemetry.js";

export const BUNDLED_PHRASES = phrasesV1 as PhraseAsset;

export interface LoadProgress {
  stage: LoadStage;
  loaded: number;
  total: number;
  /** 0..1 within the stage. */
  fraction: number;
  fromCache: boolean;
}

export interface TilawaOptions {
  /** Default "auto": `full`, unless the device reports under 4 GB of memory, or is mobile without WebGPU (`lite`). */
  tier?: TierName | "auto";
  /** Default "v3". "v2" loads the 2.0 models from `https://tilawa.dev/v2/`; "v1" loads the 1.0 models (`ref-v2`) from `https://tilawa.dev/v1/`. */
  models?: ModelSet;
  /** Mirror of `https://tilawa.dev/v3/` (the default; `/v2/` with `models: "v2"`, `/v1/` with `models: "v1"`). */
  assetBase?: string;
  /**
   * The reference asset for the model's inventory (`@tilawa/core/assets/ref-v3.json` for v3 and v2 models, `ref-v2.json`
   * for v1), for offline use; otherwise fetched from `assetBase` (bundled on Node).
   */
  reference?: ReferenceAsset | ReferenceAssetV3;
  /** Default: the bundled `phrases-v1`. */
  phrases?: PhraseAsset;
  /** A model you loaded yourself. The app keeps ownership: `dispose()` won't release it. */
  model?: LoadedModel;
  /**
   * Tilawa v5 local word verifier (`LocalWordMicroscope`, 2.2 MB) for Pronunciation Mode.
   * Default: loaded automatically alongside v3 models when present. Pass `false` to skip, or a pre-loaded `WordVerifier`.
   */
  wordVerifier?: false | WordVerifier;
  /** Where model (and, on web, reference) bytes are cached. */
  storage?: ModelStorage;
  /** ONNX Runtime execution providers. Default `["wasm"]` on the web, `["cpu"]` on Node and React Native. */
  providers?: string[];
  threads?: number;
  /** Where onnxruntime-web's `.wasm`/`.mjs` files are served. Default `<assetBase>runtime/ort/<ortVersion>/`. */
  wasmPaths?: string;
  onProgress?: (p: LoadProgress) => void;
  /** Cancels the download; `createTilawa` then rejects with an `AbortError`. */
  signal?: AbortSignal;
  /** Keep every session's evidence for `session.evidence()` (bug reports, benchmarks). Default false. */
  recordEvidence?: boolean;
  /**
   * Anonymous usage counts and errors, sent to tilawa.dev (docs/telemetry.md): never audio, text or positions.
   * On by default; `false` turns it off (or `TILAWA_TELEMETRY=0` on Node).
   */
  telemetry?: false | TelemetryOptions;
}

export interface TilawaModelInfo {
  id: string;
  /** Null for a model passed in that isn't in the registry. */
  version: string | null;
  sha256: string | null;
  tier: TierName | null;
  backend: string;
  /** Why each earlier execution provider was skipped (web). */
  fallbacks: string[];
  /** Active Tilawa v5 local word verifier for Pronunciation Mode, when loaded. */
  wordVerifier?: { id: string; version: string; sha256: string } | null;
}

export interface MicrophoneOptions {
  /** Gate the audio with the energy VAD. Default off: the session clock then matches the wall clock. */
  vad?: VadOptions | boolean;
  /** Raw input level in dBFS, about every 20 ms; for a meter. */
  onLevel?: (db: number) => void;
  onEvents?: (events: EngineEvent[]) => void;
  /** A failed push (inference error). Default: logged, except `SessionEndedError`. */
  onError?: (e: unknown) => void;
  /**
   * Web: a context + stream acquired by `prepareMicrophone()` inside the user's tap. iOS Safari only starts audio
   * created or resumed during a user gesture, so call `prepareMicrophone()` synchronously in the click handler when
   * anything async (such as the first model download) happens before `listen()`. `listen()` takes ownership.
   */
  prepared?: PreparedMicrophone;
}

/** Web only: see `prepareMicrophone()` in `@tilawa/core/web`. */
export interface PreparedMicrophone {
  readonly context: AudioContext;
  readonly stream: Promise<MediaStream>;
  /** Releases the context and tracks if `listen()` is never called. */
  release(): void;
}

export interface Microphone {
  readonly sampleRate: number;
  /** True while the VAD hears speech (or its hangover); always true without the VAD. */
  readonly speaking: boolean;
  /** Stops the tracks, then ends the session: its final events. */
  stop(): Promise<EngineEvent[]>;
}

export interface Tilawa {
  startFreeRecitation(policy?: SessionPolicy): TilawaSession;
  startMemorization(passage: MemorizationPassage | MemorizationRange, policy?: SessionPolicy): TilawaSession;
  /** Microphone → session (web). Rejects with `MicrophoneError`. */
  listen(session: TilawaSession, options?: MicrophoneOptions): Promise<Microphone>;
  readonly capabilities: CapabilityEvent;
  readonly model: TilawaModelInfo;
  /** Disposes every open session and releases the ONNX session. */
  dispose(): Promise<void>;
}

export interface LoadContext {
  assetBase: string;
  registry: ModelRegistry;
  tier: TierName;
  signal?: AbortSignal;
  fetch: (url: string) => Promise<Response>;
  progress(stage: LoadStage, loaded: number, total: number, fromCache: boolean): void;
}

export interface Platform<O extends TilawaOptions> {
  autoTier(): TierName;
  loadModel(o: O, ctx: LoadContext): Promise<{ model: LoadedModel; info: TilawaModelInfo }>;
  loadReference(o: O, ctx: LoadContext, ref: ReferenceFile): Promise<ReferenceAsset | ReferenceAssetV3>;
  listen(session: TilawaSession, options?: MicrophoneOptions): Promise<Microphone>;
  /** Telemetry's platform name and default app and store. */
  telemetry?(o: O): TelemetryDefaults;
}

const passThrough = (e: unknown) =>
  isAbortError(e) || e instanceof ModelIntegrityError || e instanceof ModelBudgetError || e instanceof TilawaLoadError;
const asLoadError = (stage: LoadStage, e: unknown) => (passThrough(e) ? e : new TilawaLoadError(stage, e));

/** The registry entry a model came from (`registry`, or either shipped set), when it came from one. */
export function infoFor(model: LoadedModel, registry: ModelRegistry, fallbacks: string[] = []): TilawaModelInfo {
  const t = [registry, ...Object.values(MODEL_SETS).map((s) => s.registry)].flatMap((r) => r.tiers)
    .find((x) => x.id === model.manifest.id && x.sha256 === model.manifest.sha256);
  return {
    id: model.manifest.id,
    version: t?.version ?? null,
    sha256: model.manifest.sha256 ?? null,
    tier: t?.tier ?? null,
    backend: model.backend.name,
    fallbacks,
    ...(model.wordVerifier
      ? {
          wordVerifier: {
            id: model.wordVerifier.spec.id,
            version: model.wordVerifier.spec.version,
            sha256: model.wordVerifier.spec.sha256,
          },
        }
      : {}),
  };
}

export async function createTilawaWith<O extends TilawaOptions>(platform: Platform<O>, o: O): Promise<Tilawa> {
  const telemetry = createTelemetry(o.telemetry, () => platform.telemetry?.(o) ?? { platform: "unknown", app: "unknown" });
  try {
    return await load(platform, o, telemetry);
  } catch (e) {
    if (!isAbortError(e)) telemetry.error(e);
    telemetry.close();
    throw e;
  }
}

async function load<O extends TilawaOptions>(platform: Platform<O>, o: O, telemetry: Telemetry): Promise<Tilawa> {
  const signal = o.signal;
  if (signal?.aborted) throw abortError(signal);
  const set = MODEL_SETS[o.models ?? DEFAULTS.models];
  if (!set) throw new TypeError(`Unknown models "${o.models}": use "v3", "v2" or "v1"`);
  const assetBase = (o.assetBase ?? set.assetBase).replace(/\/?$/, "/");
  const requested = o.tier ?? DEFAULTS.tier;
  const ctx: LoadContext = {
    assetBase,
    registry: withBase(set.registry, assetBase),
    tier: requested === "auto" ? platform.autoTier() : requested,
    signal,
    fetch: (url) => fetch(url, signal ? { signal } : undefined),
    progress: (stage, loaded, total, fromCache) =>
      o.onProgress?.({ stage, loaded, total, fraction: total > 0 ? Math.min(1, loaded / total) : 1, fromCache }),
  };
  const stage = async <T>(name: LoadStage, f: () => Promise<T>) => {
    try {
      return await f();
    } catch (e) {
      throw asLoadError(name, e);
    }
  };
  // The reference follows the model's inventory. It loads alongside the model from the inventory the model should have,
  // and again if the loaded model has another (a Node `modelDir`).
  const loadReference = (inventory: string | undefined) =>
    o.reference ? Promise.resolve(o.reference) : stage("reference", async () => {
      const ref = inventory === undefined ? undefined : (set.references?.[inventory] ?? REFERENCES[inventory]);
      if (!ref) throw new Error(`No reference for model inventory ${inventory}`);
      return platform.loadReference(o, ctx, ref);
    });
  const expected = o.model?.manifest.inventory ?? ctx.registry.tiers.find((t) => t.tier === ctx.tier)?.manifest.inventory;
  // Fail before downloading a model the given reference can't serve (a 1.0 app passing ref-v2 without `models: "v1"`).
  if (o.reference && expected && o.reference.inventory.id !== expected)
    throw new TilawaLoadError("reference", new Error(`The reference is for ${o.reference.inventory.id}, the model for ${expected}: pass the matching reference, or models: "v1" for ref-v2`));
  const [m, first] = await Promise.allSettled([
    o.model ? Promise.resolve({ model: o.model, info: infoFor(o.model, ctx.registry) }) : stage("model", () => platform.loadModel(o, ctx)),
    loadReference(expected),
  ]);
  const owned = !o.model && m.status === "fulfilled" ? m.value.model : null;
  const ownsVerifier = Boolean(owned && owned.wordVerifier && owned.wordVerifier !== o.wordVerifier);
  const fail = async (e: unknown) => {
    if (ownsVerifier) await owned?.wordVerifier?.release().catch(() => {});
    await owned?.backend.release().catch(() => {});
    throw e;
  };
  if (m.status === "rejected") return fail(m.reason);
  const { model: loadedModel, info: rawInfo } = m.value;
  const model: LoadedModel =
    o.wordVerifier && typeof o.wordVerifier === "object"
      ? { ...loadedModel, wordVerifier: o.wordVerifier }
      : loadedModel;
  const info: TilawaModelInfo =
    model.wordVerifier && !rawInfo.wordVerifier
      ? {
          ...rawInfo,
          wordVerifier: {
            id: model.wordVerifier.spec.id,
            version: model.wordVerifier.spec.version,
            sha256: model.wordVerifier.spec.sha256,
          },
        }
      : rawInfo;
  const r = model.manifest.inventory === expected ? first : (await Promise.allSettled([loadReference(model.manifest.inventory)]))[0];
  if (r.status === "rejected") return fail(r.reason);
  if (signal?.aborted) return fail(abortError(signal));

  let engine;
  try {
    engine = createEngine({
      reference: loadReferenceIndex(r.value),
      phrases: o.phrases ?? BUNDLED_PHRASES,
      model,
      recordEvidence: o.recordEvidence,
      info: {
        backend: info.backend,
        ...(info.tier && { tier: info.tier }),
        ...(info.version && { modelRelease: info.version }),
        ...(info.sha256 && { modelSha256: info.sha256 }),
      },
    });
  } catch (e) {
    return fail(new TilawaLoadError("reference", e));
  }

  telemetry.model = { id: info.id, version: info.version };
  const sessions = new Set<TilawaSession>();
  let disposed = false;
  const track = (s: TilawaSession) => {
    sessions.add(s);
    telemetry.send({ type: "session_start", mode: s.mode });
    const hooks = internals.get(s)!;
    hooks.onFail((e) => telemetry.error(e));
    hooks.onClose(() => {
      sessions.delete(s);
      telemetry.send({ type: "session_end", mode: s.mode, durationMs: Math.round(s.now()) });
    });
    return s;
  };
  const live = () => {
    if (disposed) throw new Error("This Tilawa instance was disposed");
  };
  return {
    startFreeRecitation: (policy) => (live(), track(engine.startFreeRecitation(policy))),
    startMemorization: (passage, policy) => (live(), track(engine.startMemorization(passage, policy))),
    listen: (session, options) =>
      platform.listen(session, options).catch((e) => {
        if (!(e instanceof SessionEndedError)) telemetry.error(e);
        throw e;
      }),
    get capabilities() {
      return engine.capabilities;
    },
    model: info,
    async dispose() {
      if (disposed) return;
      disposed = true;
      for (const s of [...sessions]) s.dispose();
      telemetry.close();
      if (ownsVerifier) await owned?.wordVerifier?.release().catch(() => {});
      if (owned) await owned.backend.release();
    },
  };
}

/** The reference from `<assetBase><ref.path>`, kept in `storage` once verified. */
export async function fetchReference(ctx: LoadContext, storage: ModelStorage, ref: ReferenceFile): Promise<ReferenceAsset | ReferenceAssetV3> {
  const key = ref.path;
  let bytes = await storage.get(key);
  let fromCache = true;
  if (!bytes || bytes.length !== ref.bytes) {
    if (bytes) await storage.delete(key);
    fromCache = false;
    const url = ctx.assetBase + ref.path;
    const res = await ctx.fetch(url);
    if (!res.ok) throw new Error(`${res.status} fetching ${url}`);
    bytes = await readBody(res, ref.bytes, (n) => ctx.progress("reference", n, ref.bytes, false));
    if (bytes.length !== ref.bytes) throw new ModelIntegrityError(`Truncated ${key}: ${bytes.length} of ${ref.bytes} bytes`);
    const digest = await sha256Hex(bytes);
    if (digest !== null && digest !== ref.sha256) throw new ModelIntegrityError(`Checksum mismatch for ${key}`);
    await storage.put(key, bytes);
  }
  ctx.progress("reference", bytes.length, bytes.length, fromCache);
  return JSON.parse(new TextDecoder().decode(bytes)) as ReferenceAsset | ReferenceAssetV3;
}

async function readBody(res: Response, total: number, onProgress: (n: number) => void): Promise<Uint8Array> {
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const parts: Uint8Array[] = [];
  let n = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    n += value.length;
    if (n > total) throw new ModelIntegrityError(`Download larger than the expected ${total} bytes`);
    onProgress(n);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) out.set(p, o), (o += p.length);
  return out;
}

/** A storage that already holds `bytes` at `key`, so a research loader takes the cached path. */
export function holding(key: string, bytes: Uint8Array): ModelStorage {
  return {
    get: async (k) => (k === key ? bytes : null),
    put: async () => {},
    delete: async () => {},
    keys: async () => [key],
  };
}

export const tierKey = (t: ModelRegistry["tiers"][number]) => `${t.id}@${t.version}/${t.manifest.file}`;
export { verifierKey };
