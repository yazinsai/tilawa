/** `@tilawa/core/web`: onnxruntime-web (WASM SIMD), Cache API storage, microphone capture. */
import * as ort from "onnxruntime-web/all";
import { fetchModel, fetchV6Verifier, memoryStorage, verifierKey } from "./runtime/models.js";
import type { ModelStorage } from "./runtime/models.js";
import { cacheStorage, loadWebModel as loadRuntimeWebModel } from "./runtime/web.js";
import type { WebModelOptions, WebProvider } from "./runtime/web.js";
import { MODEL_REGISTRY } from "./registry.js";
import { Resampler, Vad } from "./runtime/audio.js";
import { MicrophoneError, SessionEndedError } from "./errors.js";
import { createTilawaWith, fetchReference, holding, tierKey } from "./tilawa.js";
import type { Microphone, MicrophoneOptions, Platform, PreparedMicrophone, Tilawa, TilawaOptions } from "./tilawa.js";
import type { TelemetryStore } from "./telemetry.js";
import { createAudioQueue, internals } from "./session.js";
import type { EngineEvent, TilawaSession } from "./session.js";
import { DEFAULTS } from "./defaults.js";

export { cacheStorage };

/** Loads v6 Lite stream + verifier with onnxruntime-web and warms up. `registry` defaults to `MODEL_REGISTRY` (v6). */
export const loadWebModel = (o: Omit<WebModelOptions, "registry"> & { registry?: WebModelOptions["registry"] } = {}) =>
  runAudio(() => loadRuntimeWebModel({ ...o, registry: o.registry ?? MODEL_REGISTRY }));
export type { WebModelOptions, WebProvider } from "./runtime/web.js";
export { decodeWav } from "./runtime/wav.js";
export type { Microphone, MicrophoneOptions, PreparedMicrophone, Tilawa, TilawaOptions, LoadProgress, TilawaModelInfo } from "./tilawa.js";

export interface WebTilawaOptions extends TilawaOptions {
  providers?: WebProvider[];
}

/** v6 Lite stream + verifier + reference (cached in Cache API), then a ready `Tilawa`. */
export function createTilawa(options: WebTilawaOptions = {}): Promise<Tilawa> {
  return createTilawaWith(web, options);
}

const defaultStorage = (): ModelStorage =>
  typeof caches !== "undefined" ? cacheStorage(DEFAULTS.cacheName) : memoryStorage();

// The v6 encoder and verifier use the same ONNX Runtime in this page or worker.
const runAudio = createAudioQueue();
const web: Platform<WebTilawaOptions> = {
  runAudio,
  autoTier: () => "lite",
  async loadModel(o, ctx) {
    const storage = o.storage ?? defaultStorage();
    const tierSpec = ctx.registry.tiers.find((t) => t.tier === ctx.tier);
    const vSpec = ctx.registry.verifier;
    const totalBytes = (tierSpec?.bytes ?? 0) + vSpec.bytes;
    let streamLoaded = 0;
    let verifierLoaded = 0;
    const emitProgress = (fromCache: boolean) =>
      ctx.progress("model", streamLoaded + verifierLoaded, totalBytes, fromCache);

    const fetched = await fetchModel({
      tier: ctx.tier,
      registry: ctx.registry,
      storage,
      fetch: ctx.fetch,
      onProgress: (n) => { streamLoaded = n; emitProgress(false); },
    });
    streamLoaded = fetched.bytes.length;
    const vf = await fetchV6Verifier({
      verifier: vSpec,
      storage,
      fetch: ctx.fetch,
      onProgress: (n) => { verifierLoaded = n; emitProgress(false); },
    });
    verifierLoaded = vf.bytes.length;
    const allCached = fetched.fromCache && vf.fromCache;
    emitProgress(allCached);

    ctx.progress("warmup", 0, 1, allCached);
    const version = (ort.env as { versions?: { web?: string } }).versions?.web;
    const model = await loadWebModel({
      tier: ctx.tier,
      registry: ctx.registry,
      storage: holding({
        [tierKey(fetched.tier)]: fetched.bytes,
        [verifierKey(vSpec)]: vf.bytes,
      }),
      providers: o.providers ?? ["wasm"],
      threads: o.threads,
      wasmPaths: o.wasmPaths ?? (version ? `${ctx.assetBase}runtime/ort/${version}/` : undefined),
    });
    ctx.progress("warmup", 1, 1, allCached);
    const t = fetched.tier;
    return {
      model,
      info: {
        id: t.id,
        version: t.version,
        sha256: t.sha256,
        tier: t.tier,
        backend: model.backend.name,
        fallbacks: model.fallbacks,
        verifier: { id: vSpec.id, version: vSpec.version, sha256: vSpec.sha256 },
      },
    };
  },
  loadReference: (o, ctx, ref) => fetchReference(ctx, o.storage ?? defaultStorage(), ref),
  listen: startMicrophone,
  telemetry: () => ({ platform: "web", app: globalThis.location?.hostname || "web", store: localStore }),
};

const localStore: TelemetryStore = {
  get(key) {
    try {
      return globalThis.localStorage?.getItem(key) ?? null;
    } catch {
      return null;
    }
  },
  set(key, value) {
    try {
      globalThis.localStorage?.setItem(key, value);
    } catch {
      /* the id then lasts this page load */
    }
  },
};

const CONSTRAINTS: MediaStreamConstraints = {
  audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
};

const WORKLET = `registerProcessor("tilawa-tap", class extends AudioWorkletProcessor {
  process(inputs) { const c = inputs[0] && inputs[0][0]; if (c) this.port.postMessage(c.slice(0)); return true; }
});`;

function micApi() {
  const nav = globalThis.navigator;
  if (!nav?.mediaDevices?.getUserMedia) {
    if (globalThis.isSecureContext === false)
      throw new MicrophoneError("insecure-context", "The microphone needs a secure context (https or localhost)");
    throw new MicrophoneError("unavailable", "No microphone API in this environment");
  }
  return nav.mediaDevices;
}

export function prepareMicrophone(): PreparedMicrophone {
  const devices = micApi();
  const context = new AudioContext();
  void context.resume().catch(() => {});
  const stream = devices.getUserMedia(CONSTRAINTS);
  stream.catch(() => {});
  let released = false;
  return {
    context,
    stream,
    release() {
      if (released) return;
      released = true;
      void stream.then((s) => s.getTracks().forEach((t) => t.stop()), () => {});
      void context.close().catch(() => {});
    },
  };
}

export async function startMicrophone(session: TilawaSession, o: MicrophoneOptions = {}): Promise<Microphone> {
  if (session.state !== "active") {
    o.prepared?.release();
    throw new SessionEndedError("listen() on a session that has ended");
  }
  let stream: MediaStream | undefined;
  let ctx: AudioContext | undefined;
  try {
    if (o.prepared) {
      ctx = o.prepared.context;
      stream = await o.prepared.stream;
    } else {
      const devices = micApi();
      stream = await devices.getUserMedia(CONSTRAINTS);
      ctx = new AudioContext();
    }
    if (ctx.state === "suspended") await ctx.resume().catch(() => {});
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    try {
      await ctx.audioWorklet.addModule(url);
    } finally {
      URL.revokeObjectURL(url);
    }
    if (session.state !== "active") throw new SessionEndedError("The session ended during microphone startup");
    if (stream.getTracks().some((t) => t.readyState === "ended")) throw microphoneLost();
    return attachMicrophone(ctx, stream, session, o);
  } catch (e) {
    if (o.prepared) o.prepared.release();
    else releaseCapture(ctx, stream);
    if (e instanceof SessionEndedError) throw e;
    throw microphoneError(e);
  }
}

function releaseCapture(ctx?: AudioContext, stream?: MediaStream): void {
  stream?.getTracks().forEach((t) => t.stop());
  void ctx?.close().catch(() => {});
}

function attachMicrophone(ctx: AudioContext, stream: MediaStream, session: TilawaSession, o: MicrophoneOptions): Microphone {
  const vadOptions = o.vad === true ? {} : o.vad ?? DEFAULTS.vad;
  const onError = o.onError ?? ((e: unknown) => {
    if (!(e instanceof SessionEndedError)) console.error("@tilawa/core: listening failed", e);
  });
  const source = ctx.createMediaStreamSource(stream);
  const tap = new AudioWorkletNode(ctx, "tilawa-tap");
  const resampler = new Resampler(ctx.sampleRate, 16000);
  const vad = vadOptions === false ? null : new Vad(vadOptions);
  const mute = ctx.createGain();
  mute.gain.value = 0;
  source.connect(tap);
  tap.connect(mute).connect(ctx.destination);

  let pending: Promise<unknown> = Promise.resolve();
  let levelAcc = 0, levelN = 0;
  let stopped = false;

  const stopTracks = () => {
    if (stopped) return;
    stopped = true;
    tap.port.onmessage = null;
    releaseCapture(ctx, stream);
  };

  // The browser ends a track itself when the device is unplugged or the permission withdrawn, never for our own
  // stop(). From then on only silence would arrive. The session stays open: the app can listen again or end it.
  const onLost = () => {
    if (stopped) return;
    stopTracks();
    onError(microphoneLost());
  };
  stream.getTracks().forEach((t) => t.addEventListener("ended", onLost));

  tap.port.onmessage = (ev: MessageEvent<Float32Array>) => {
    if (stopped || session.state !== "active") return;
    const raw = ev.data;
    for (let i = 0; i < raw.length; i++) levelAcc += raw[i] * raw[i];
    levelN += raw.length;
    if (levelN >= ctx.sampleRate / 50) {
      o.onLevel?.(10 * Math.log10(levelAcc / levelN + 1e-12));
      levelAcc = levelN = 0;
    }
    const pcm = resampler.push(raw);
    const gated = vad ? vad.push(pcm) : pcm;
    if (!gated.length) return;
    pending = session.pushAudio(gated, 16000).then((events) => events.length && o.onEvents?.(events), onError);
  };
  const hooks = internals.get(session);
  hooks?.setVad(!!vad);
  hooks?.onClose(stopTracks);
  return {
    sampleRate: ctx.sampleRate,
    get speaking() {
      return vad?.active ?? true;
    },
    async stop() {
      stopTracks();
      await pending;
      if (session.state === "disposed") return [];
      const events = await session.end();
      if (events.length) o.onEvents?.(events);
      return events;
    },
  };
}

const microphoneLost = () =>
  new MicrophoneError("unavailable", "The microphone stopped: it was unplugged, or its permission was withdrawn");

function microphoneError(e: unknown): MicrophoneError {
  if (e instanceof MicrophoneError) return e;
  const name = (e as { name?: string })?.name;
  if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError")
    return new MicrophoneError("denied", "Microphone permission denied", { cause: e });
  return new MicrophoneError("unavailable", (e as Error)?.message || "No microphone found", { cause: e });
}
