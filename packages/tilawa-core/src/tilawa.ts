/** Shared `createTilawa` plumbing for Tilawa v6 (3.0); each platform entry supplies its loaders. Runtime-neutral. */
import { loadReferenceIndex } from "./engine/index.js";
import type { PhraseAsset, ReferenceAsset, ReferenceAssetV6, V6GateConfig } from "./engine/index.js";
import phrasesV1 from "./engine/phrases-v1.json" with { type: "json" };
import type { VadOptions } from "./runtime/audio.js";
import type { LoadedModel } from "./runtime/model.js";
import { withBase } from "./runtime/registry.js";
import { modelKey, verifierKey } from "./runtime/models.js";
import type { ModelRegistry, ModelStorage, TierName } from "./runtime/models.js";
import type { V6Verifier } from "./runtime/v6-verifier.js";
import { MODEL_REGISTRY } from "./registry.js";
import { DEFAULTS, REFERENCES } from "./defaults.js";
import type { ReferenceFile } from "./defaults.js";
import { ModelBudgetError, ModelIntegrityError, SessionEndedError, TilawaLoadError, abortError, isAbortError } from "./errors.js";
import type { LoadStage } from "./errors.js";
import { createAudioQueue, createQueuedEngine, internals } from "./session.js";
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
  /** Model tier. Tilawa v6 ships `"lite"`. */
  tier?: TierName;
  /** Mirror of `https://tilawa.dev/v6/`. */
  assetBase?: string;
  /**
   * The v6 reference asset (`@tilawa/core/assets/ref-v6-45.json`), for offline use; otherwise fetched from
   * `assetBase` (bundled on Node).
   */
  reference?: ReferenceAsset | ReferenceAssetV6;
  /** Default: the bundled `phrases-v1`. */
  phrases?: PhraseAsset;
  /** A model you loaded yourself. The app keeps ownership: `dispose()` won't release it. */
  model?: LoadedModel;
  /** Optional pre-loaded v6 acoustic verifier override. */
  verifier?: V6Verifier;
  /** Optional calibrated v6 confirmation gate override. */
  gate?: V6GateConfig;
  /** Where model, verifier and reference bytes are cached. */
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
  /** Active Tilawa v6 local acoustic verifier. */
  verifier?: { id: string; version: string | null; sha256: string | null } | null;
}

export interface MicrophoneOptions {
  /** Gate the audio with the energy VAD. Default off: the session clock then matches the wall clock. */
  vad?: VadOptions | boolean;
  /** Raw input level in dBFS, about every 20 ms; for a meter. */
  onLevel?: (db: number) => void;
  onEvents?: (events: EngineEvent[]) => void;
  /**
   * A failed push (inference error), or a `MicrophoneError` when the microphone goes away mid-take: capture has then
   * stopped and the session is still active. Default: logged, except `SessionEndedError`.
   */
  onError?: (e: unknown) => void;
  /** Web: a context + stream acquired by `prepareMicrophone()` inside the user's tap. */
  prepared?: PreparedMicrophone;
}

/** Web only: see `prepareMicrophone()` in `@tilawa/core/web`. */
export interface PreparedMicrophone {
  readonly context: AudioContext;
  readonly stream: Promise<MediaStream>;
  release(): void;
}

export interface Microphone {
  readonly sampleRate: number;
  readonly speaking: boolean;
  stop(): Promise<EngineEvent[]>;
}

export interface Tilawa {
  startFreeRecitation(policy?: SessionPolicy): TilawaSession;
  startMemorization(passage: MemorizationPassage | MemorizationRange, policy?: SessionPolicy): TilawaSession;
  listen(session: TilawaSession, options?: MicrophoneOptions): Promise<Microphone>;
  readonly capabilities: CapabilityEvent;
  readonly model: TilawaModelInfo;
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
  loadReference(o: O, ctx: LoadContext, ref: ReferenceFile): Promise<ReferenceAsset | ReferenceAssetV6>;
  listen(session: TilawaSession, options?: MicrophoneOptions): Promise<Microphone>;
  /** Serialize model operations across instances when they share a runtime. */
  runAudio?: ReturnType<typeof createAudioQueue>;
  telemetry?(o: O): TelemetryDefaults;
}

const passThrough = (e: unknown) =>
  isAbortError(e) || e instanceof ModelIntegrityError || e instanceof ModelBudgetError || e instanceof TilawaLoadError;
const asLoadError = (stage: LoadStage, e: unknown) => (passThrough(e) ? e : new TilawaLoadError(stage, e));

/** The registry entry a model came from, when it came from one. */
export function infoFor(model: LoadedModel, registry: ModelRegistry, fallbacks: string[] = []): TilawaModelInfo {
  const t = [registry, MODEL_REGISTRY].flatMap((r) => r.tiers)
    .find((x) => x.id === model.manifest.id && x.sha256 === model.manifest.sha256);
  const vSpec = [registry.verifier, MODEL_REGISTRY.verifier]
    .find((x) => model.verifier && x.id === model.verifier.manifest.id);
  return {
    id: model.manifest.id,
    version: t?.version ?? null,
    sha256: model.manifest.sha256 ?? null,
    tier: t?.tier ?? null,
    backend: model.backend.name,
    fallbacks,
    ...(model.verifier
      ? {
          verifier: {
            id: model.verifier.manifest.id,
            version: vSpec?.version ?? null,
            sha256: vSpec?.sha256 ?? null,
          },
        }
      : { verifier: null }),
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
  const assetBase = (o.assetBase ?? DEFAULTS.assetBase).replace(/\/?$/, "/");
  const tier = o.tier ?? platform.autoTier();
  const ctx: LoadContext = {
    assetBase,
    registry: withBase(MODEL_REGISTRY, assetBase),
    tier,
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
  const loadReference = (inventory: string | undefined) =>
    o.reference ? Promise.resolve(o.reference) : stage("reference", async () => {
      const ref = inventory === undefined ? undefined : REFERENCES[inventory];
      if (!ref) throw new Error(`No reference for model inventory ${inventory}`);
      return platform.loadReference(o, ctx, ref);
    });
  const expected = o.model?.manifest.inventory ?? ctx.registry.tiers.find((t) => t.tier === ctx.tier)?.manifest.inventory;
  if (o.reference && expected && o.reference.inventory.id !== expected)
    throw new TilawaLoadError("reference", new Error(`The reference is for ${o.reference.inventory.id}, the model for ${expected}`));

  const [m, first] = await Promise.allSettled([
    o.model ? Promise.resolve({ model: o.model, info: infoFor(o.model, ctx.registry) }) : stage("model", () => platform.loadModel(o, ctx)),
    loadReference(expected),
  ]);
  const owned = !o.model && m.status === "fulfilled" ? m.value.model : null;
  const runAudio = platform.runAudio ?? createAudioQueue();
  const release = async () => {
    await owned?.backend.release();
  };
  const fail = async (e: unknown) => {
    if (owned) await runAudio(release).catch(() => {});
    throw e;
  };
  if (m.status === "rejected") return fail(m.reason);
  const { model: loadedModel, info: rawInfo } = m.value;
  const model: LoadedModel = {
    ...loadedModel,
    ...(o.verifier && { verifier: o.verifier }),
    ...(o.gate && { gate: o.gate }),
  };
  const info = o.verifier ? infoFor(model, ctx.registry, rawInfo.fallbacks) : rawInfo;
  const r = model.manifest.inventory === expected ? first : (await Promise.allSettled([loadReference(model.manifest.inventory)]))[0];
  if (r.status === "rejected") return fail(r.reason);
  if (signal?.aborted) return fail(abortError(signal));

  // Production registry loads require BOTH verifier and calibrated gate (fail closed).
  const requireVerifier = !o.model;
  let engine;
  try {
    engine = createQueuedEngine({
      reference: loadReferenceIndex(r.value),
      phrases: o.phrases ?? BUNDLED_PHRASES,
      model,
      recordEvidence: o.recordEvidence,
      requireVerifier,
      info: {
        backend: info.backend,
        ...(info.tier && { tier: info.tier }),
        ...(info.version && { modelRelease: info.version }),
        ...(info.sha256 && { modelSha256: info.sha256 }),
      },
    }, runAudio);
  } catch (e) {
    return fail(new TilawaLoadError("reference", e));
  }

  telemetry.model = { id: info.id, version: info.version };
  const sessions = new Set<TilawaSession>();
  let disposal: Promise<void> | undefined;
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
    if (disposal) throw new Error("This Tilawa instance was disposed");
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
      if (disposal) return disposal;
      disposal = Promise.resolve().then(() => runAudio(release));
      for (const s of [...sessions]) s.dispose();
      telemetry.close();
      return disposal;
    },
  };
}

/** The reference from `<assetBase><ref.path>`, verified by length and SHA-256 (even on cache hits). */
export async function fetchReference(ctx: LoadContext, storage: ModelStorage, ref: ReferenceFile): Promise<ReferenceAsset | ReferenceAssetV6> {
  const key = ref.path;
  let bytes = await storage.get(key);
  let fromCache = false;
  if (bytes && bytes.length === ref.bytes) {
    const cachedDigest = await sha256Hex(bytes);
    if (cachedDigest === null || cachedDigest === ref.sha256) fromCache = true;
  }
  if (!fromCache) {
    if (bytes) await storage.delete(key);
    const url = ctx.assetBase + ref.path;
    const res = await ctx.fetch(url);
    if (!res.ok) throw new Error(`${res.status} fetching ${url}`);
    bytes = await readBody(res, ref.bytes, (n) => ctx.progress("reference", n, ref.bytes, false));
    if (bytes.length !== ref.bytes) throw new ModelIntegrityError(`Truncated ${key}: ${bytes.length} of ${ref.bytes} bytes`);
    const digest = await sha256Hex(bytes);
    if (digest !== null && digest !== ref.sha256) throw new ModelIntegrityError(`Checksum mismatch for ${key}`);
    await storage.put(key, bytes);
  }
  ctx.progress("reference", bytes!.length, bytes!.length, fromCache);
  return JSON.parse(new TextDecoder().decode(bytes!)) as ReferenceAsset | ReferenceAssetV6;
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

/** A storage holding pre-fetched `bytes` at one or more keys. */
export function holding(entries: Record<string, Uint8Array>): ModelStorage {
  return {
    get: async (k) => entries[k] ?? null,
    put: async () => {},
    delete: async () => {},
    keys: async () => Object.keys(entries),
  };
}

export const tierKey = modelKey;
export { verifierKey };
