/**
 * `@tilawa/core/embedded`: the v6 engine as one script for a native app's JS engine (JavaScriptCore on iOS/macOS,
 * QuickJS on Android). Evaluating `dist/embedded/tilawa-embedded.js` defines the global `Tilawa`
 * (`Tilawa.create`, `Tilawa.version`). The native host downloads and caches files, runs ONNX Runtime and records audio.
 */
import type { ErrorClass, V6GateConfig } from "./engine/index.js";
import { MicrophoneError } from "./errors.js";
import { ALL_CLASSES } from "./runtime/capabilities.js";
import type { InferenceBackend, LoadedModel, ModelManifest, Tensor } from "./runtime/model.js";
import { createV6Verifier } from "./runtime/v6-verifier.js";
import type { V6VerifierManifest } from "./runtime/v6-verifier.js";
import { createTilawaWith, infoFor, tierKey, verifierKey } from "./tilawa.js";
import type { Platform, Tilawa, TilawaOptions } from "./tilawa.js";
import { SDK_VERSION } from "./version.js";
import type { TelemetryStore } from "./telemetry.js";

export type { Tilawa };
export const version = SDK_VERSION;
export { createRecorder } from "./report/recorder.js";
export { encodeReport } from "./report/artifact.js";

globalThis.queueMicrotask ??= (f) => void Promise.resolve().then(f);

export interface HostTensor {
  name: string;
  type: string;
  dims: number[];
  data: ArrayBuffer;
}

export interface HostFile {
  url: string;
  key: string;
  bytes: number;
  sha256: string;
}

export interface HostModelFile extends HostFile {
  threads?: number;
  providers?: string[];
}

export type ModelHandle = unknown;
type Maybe<T> = T | Promise<T>;

export interface Host {
  loadModel(file: HostModelFile): Maybe<ModelHandle>;
  run(model: ModelHandle, feeds: HostTensor[]): Maybe<HostTensor[]>;
  release(model: ModelHandle): Maybe<void>;
  loadText(file: HostFile): Maybe<string>;
  platform?: string;
  app?: string;
  backend?: string;
  store?: TelemetryStore;
  fetch?: (request: { url: string; method: string; headers: Record<string, string>; body: string | null }) => Maybe<{ status: number; body?: string }>;
}

export interface EmbeddedOptions extends TilawaOptions {
  /** Custom v6 stream manifest outside the registry (test fixtures / local builds). */
  manifest?: ModelManifest & { supported?: ErrorClass[] };
  /** Matching custom v6 verifier manifest when `manifest` is supplied. */
  verifierManifest?: V6VerifierManifest & { file: string; bytes: number; sha256: string };
  /** Matching custom gate when `manifest` is supplied. */
  gate?: V6GateConfig;
}

export async function create(options: EmbeddedOptions, host: Host): Promise<Tilawa> {
  const tilawa = await createTilawaWith(platform(host), withHostTelemetry(options ?? {}, host));
  void tilawa.capabilities;
  return tilawa;
}

function platform(host: Host): Platform<EmbeddedOptions> {
  return {
    autoTier: () => "lite",
    telemetry: () => ({ platform: host.platform ?? "embedded", app: host.app ?? "unknown" }),
    async loadModel(o, ctx) {
      const tier = o.manifest ? undefined : ctx.registry.tiers.find((t) => t.tier === ctx.tier);
      const manifest = o.manifest ?? tier?.manifest;
      if (!manifest) throw new Error(`No ${ctx.tier} tier in the model registry`);
      const sKey = tier ? tierKey(tier) : `${manifest.id}/${manifest.file}`;
      const sFile: HostModelFile = {
        url: tier ? tier.base + manifest.file : ctx.assetBase + sKey,
        key: sKey,
        bytes: manifest.bytes ?? 0,
        sha256: manifest.sha256 ?? "",
        ...(o.threads !== undefined && { threads: o.threads }),
        ...(o.providers && { providers: o.providers }),
      };
      const backend = hostBackend(host, await host.loadModel(sFile));

      const vSpec = o.verifierManifest
        ? {
            id: o.verifierManifest.id,
            version: "custom",
            base: ctx.assetBase + `${o.verifierManifest.id}/`,
            file: o.verifierManifest.file,
            bytes: o.verifierManifest.bytes,
            sha256: o.verifierManifest.sha256,
            manifest: o.verifierManifest,
          }
        : ctx.registry.verifier;
      const vKey = o.verifierManifest ? `${o.verifierManifest.id}/${o.verifierManifest.file}` : verifierKey(vSpec);
      const vFile: HostModelFile = {
        url: vSpec.base + vSpec.file,
        key: vKey,
        bytes: vSpec.bytes,
        sha256: vSpec.sha256,
        ...(o.threads !== undefined && { threads: o.threads }),
        ...(o.providers && { providers: o.providers }),
      };
      const vBackend = hostBackend(host, await host.loadModel(vFile));
      const releaseStream = backend.release.bind(backend);
      backend.release = async () => {
        await vBackend.release();
        await releaseStream();
      };

      const model: LoadedModel = {
        manifest,
        backend,
        supported: tier?.supported ?? o.manifest?.supported ?? ALL_CLASSES,
        verifier: createV6Verifier(vSpec.manifest, vBackend),
        gate: o.gate ?? ctx.registry.gate,
        shift10ms: manifest.shift10ms,
      };
      return { model, info: infoFor(model, ctx.registry) };
    },
    loadReference: async (_o, ctx, ref) =>
      JSON.parse(await host.loadText({ url: ctx.assetBase + ref.path, key: ref.path, bytes: ref.bytes, sha256: ref.sha256 })),
    async listen() {
      throw new MicrophoneError("unavailable", "The host records audio: push it with session.pushAudio(samples, sampleRate)");
    },
  };
}

const ARRAYS: Record<string, new (b: ArrayBuffer) => Float32Array | BigInt64Array | Uint8Array> = {
  float32: Float32Array,
  int64: BigInt64Array,
};

const bytesOf = (a: ArrayBufferView) =>
  a.byteOffset === 0 && a.byteLength === a.buffer.byteLength ? (a.buffer as ArrayBuffer) : (a.buffer.slice(a.byteOffset, a.byteOffset + a.byteLength) as ArrayBuffer);

function hostBackend(host: Host, model: ModelHandle): InferenceBackend {
  return {
    name: host.backend ?? "onnxruntime-native",
    async run(feeds) {
      const out = await host.run(model, Object.entries(feeds).map(([name, t]) => ({ name, type: t.type, dims: [...t.dims], data: bytesOf(t.data) })));
      const res: Record<string, Tensor> = {};
      for (const t of out) res[t.name] = { type: t.type as Tensor["type"], dims: t.dims, data: new (ARRAYS[t.type] ?? Uint8Array)(t.data) as Tensor["data"] };
      return res;
    },
    release: async () => void (await host.release(model)),
  };
}

function withHostTelemetry(o: EmbeddedOptions, host: Host): EmbeddedOptions {
  const extra = { ...(host.store !== undefined && { store: host.store }), ...(host.fetch && { fetch: fetchVia(host.fetch) as unknown as typeof globalThis.fetch }) };
  const t = o.telemetry;
  if (!Object.keys(extra).length || (t !== undefined && (typeof t !== "object" || t === null))) return o;
  return { ...o, telemetry: { ...(t as object), ...extra } };
}

function fetchVia(send: NonNullable<Host["fetch"]>) {
  return async (url: string, init: { method?: string; headers?: Record<string, string>; body?: unknown } = {}) => {
    const body = init.body === undefined || init.body === null ? null : typeof init.body === "string" ? init.body : JSON.stringify(init.body);
    const r = await send({ url, method: init.method ?? "GET", headers: { ...init.headers }, body });
    const text = r.body ?? "";
    return { ok: r.status >= 200 && r.status < 300, status: r.status, text: async () => text, json: async () => JSON.parse(text) };
  };
}
