/**
 * `@tilawa/core/embedded`: the whole engine as one script for a native app's own JS engine (JavaScriptCore on iOS and
 * macOS, QuickJS on Android). Evaluating `dist/embedded/tilawa-embedded.js` defines the global `Tilawa`
 * (`Tilawa.create`, `Tilawa.version`). The native host downloads and caches files, runs ONNX Runtime and records audio;
 * everything else runs here, unchanged. The host contract: `docs/adr/0002-native-sdks-embed-the-js-engine.md`.
 */
import type { ErrorClass } from "./engine/index.js";
import { MicrophoneError } from "./errors.js";
import { MEMORIZATION_CLASSES } from "./runtime/capabilities.js";
import type { InferenceBackend, LoadedModel, ModelManifest, Tensor } from "./runtime/model.js";
import { createWordVerifier } from "./runtime/word-verifier.js";
import { createTilawaWith, infoFor, tierKey, verifierKey } from "./tilawa.js";
import type { Platform, Tilawa, TilawaOptions } from "./tilawa.js";
import { SDK_VERSION } from "./version.js";
import type { TelemetryStore } from "./telemetry.js";

export type { Tilawa };
export const version = SDK_VERSION;
// Reporting (docs/reporting.md): `createRecorder(session, options)` and `encodeReport(report)` as in
// `@tilawa/core/report`. The host uploads the files itself. A recorder needs the host's `setTimeout` and `clearTimeout`.
export { createRecorder } from "./report/recorder.js";
export { encodeReport } from "./report/artifact.js";

// The session rethrows a subscriber's error on a microtask; QuickJS has no `queueMicrotask`.
globalThis.queueMicrotask ??= (f) => void Promise.resolve().then(f);

/** A tensor crossing to or from the host. `data` holds the elements, little-endian; `type` is ONNX's element type name. */
export interface HostTensor {
  name: string;
  type: string;
  dims: number[];
  data: ArrayBuffer;
}

/** A file the host keeps in its cache under `key`, downloaded from `url` when missing; it must match `bytes` and `sha256`. */
export interface HostFile {
  url: string;
  key: string;
  bytes: number;
  sha256: string;
}

export interface HostModelFile extends HostFile {
  /** From the options; the host's own defaults otherwise (CPU, one thread). */
  threads?: number;
  providers?: string[];
}

/** Whatever the host uses to name an open model: a number, a string or an object. */
export type ModelHandle = unknown;

type Maybe<T> = T | Promise<T>;

/** What the native app gives the engine. Every function may return its result or a promise of it. */
export interface Host {
  /** Ensures the model file is cached and verified, opens an ONNX Runtime session on it and returns its handle. */
  loadModel(file: HostModelFile): Maybe<ModelHandle>;
  /** One inference: the outputs, all of them, in any order. */
  run(model: ModelHandle, feeds: HostTensor[]): Maybe<HostTensor[]>;
  /** Closes the session `loadModel` opened. */
  release(model: ModelHandle): Maybe<void>;
  /** Ensures the file is cached and verified, and returns its text (the reference, UTF-8 JSON). */
  loadText(file: HostFile): Maybe<string>;
  /** Telemetry's platform, e.g. "ios", "android", "macos", "flutter-ios". Default "embedded". */
  platform?: string;
  /** Telemetry's app id: the bundle id or package name. */
  app?: string;
  /** Shown as the model's `backend`. Default "onnxruntime-native". */
  backend?: string;
  /** Telemetry's persistent key-value store (UserDefaults, SharedPreferences). Passed through unchanged. */
  store?: TelemetryStore;
  /** Telemetry's HTTP request: resolves with the response status and body. */
  fetch?: (request: { url: string; method: string; headers: Record<string, string>; body: string | null }) => Maybe<{ status: number; body?: string }>;
}

/** `createTilawa`'s options, as plain data: the functions among them come from the host. Unknown fields pass through. */
export interface EmbeddedOptions extends TilawaOptions {
  /**
   * A model outside the registry (a lab or pre-release model, a test fixture): its `manifest.json`, as Node's `modelDir`
   * reads it. The host is asked for `<id>/<file>`.
   */
  manifest?: ModelManifest & { supported?: ErrorClass[] };
}

/** `createTilawa` on the host: the same `Tilawa`, sessions and events as `@tilawa/core`. */
export async function create(options: EmbeddedOptions, host: Host): Promise<Tilawa> {
  const tilawa = await createTilawaWith(platform(host), withHostTelemetry(options ?? {}, host));
  // The first session builds the engine's whole-Quran tables: 1.5 s (JavaScriptCore without a JIT) to 2.5 s (QuickJS)
  // on an M4. Reading the capabilities starts a session, so that wait lands here, while the app shows loading.
  void tilawa.capabilities;
  return tilawa;
}

function platform(host: Host): Platform<EmbeddedOptions> {
  return {
    // Contract §2: mobile without WebGPU runs the lite tier. A desktop host passes `tier: "full"`.
    autoTier: () => "lite",
    telemetry: () => ({ platform: host.platform ?? "embedded", app: host.app ?? "unknown" }),
    async loadModel(o, ctx) {
      const tier = o.manifest ? undefined : ctx.registry.tiers.find((t) => t.tier === ctx.tier);
      const manifest = o.manifest ?? tier?.manifest;
      if (!manifest) throw new Error(`No ${ctx.tier} tier in the model registry`);
      const key = tier ? tierKey(tier) : `${manifest.id}/${manifest.file}`;
      const file: HostModelFile = { url: tier ? tier.base + manifest.file : ctx.assetBase + key, key, bytes: manifest.bytes, sha256: manifest.sha256 };
      if (o.threads !== undefined) file.threads = o.threads;
      if (o.providers) file.providers = o.providers;
      const backend = hostBackend(host, await host.loadModel(file));
      const model: LoadedModel = { manifest, backend, supported: tier?.supported ?? o.manifest?.supported ?? MEMORIZATION_CLASSES };
      const vSpec = !o.manifest && o.wordVerifier === undefined ? ctx.registry.verifier : undefined;
      if (vSpec && vSpec.inventory === manifest.inventory) {
        try {
          const vFile: HostModelFile = {
            url: vSpec.base + vSpec.file,
            key: verifierKey(vSpec),
            bytes: vSpec.bytes,
            sha256: vSpec.sha256,
            ...(o.threads !== undefined && { threads: o.threads }),
            ...(o.providers && { providers: o.providers }),
          };
          model.wordVerifier = createWordVerifier(vSpec, hostBackend(host, await host.loadModel(vFile)));
        } catch {
          // Optional on mirrors/tests that do not serve the v5 word verifier yet.
        }
      }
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

/** The elements' own bytes: the whole buffer when the array spans it (every tensor the listener makes does). */
const bytesOf = (a: ArrayBufferView) =>
  a.byteOffset === 0 && a.byteLength === a.buffer.byteLength ? (a.buffer as ArrayBuffer) : (a.buffer.slice(a.byteOffset, a.byteOffset + a.byteLength) as ArrayBuffer);

function hostBackend(host: Host, model: ModelHandle): InferenceBackend {
  return {
    name: host.backend ?? "onnxruntime-native",
    async run(feeds) {
      const out = await host.run(model, Object.entries(feeds).map(([name, t]) => ({ name, type: t.type, dims: [...t.dims], data: bytesOf(t.data) })));
      const res: Record<string, Tensor> = {};
      // An element type the engine doesn't read yet (a later model's extra head) arrives as raw bytes.
      for (const t of out) res[t.name] = { type: t.type as Tensor["type"], dims: t.dims, data: new (ARRAYS[t.type] ?? Uint8Array)(t.data) as Tensor["data"] };
      return res;
    },
    release: async () => void (await host.release(model)),
  };
}

/** Puts the host's telemetry functions into `options.telemetry`, unless telemetry is turned off with a non-object. */
function withHostTelemetry(o: EmbeddedOptions, host: Host): EmbeddedOptions {
  const extra = { ...(host.store !== undefined && { store: host.store }), ...(host.fetch && { fetch: fetchVia(host.fetch) as unknown as typeof globalThis.fetch }) };
  const t = o.telemetry;
  if (!Object.keys(extra).length || (t !== undefined && (typeof t !== "object" || t === null))) return o;
  return { ...o, telemetry: { ...(t as object), ...extra } };
}

/** A `fetch` (the subset telemetry uses) over the host's HTTP function. */
function fetchVia(send: NonNullable<Host["fetch"]>) {
  return async (url: string, init: { method?: string; headers?: Record<string, string>; body?: unknown } = {}) => {
    const body = init.body === undefined || init.body === null ? null : typeof init.body === "string" ? init.body : JSON.stringify(init.body);
    const r = await send({ url, method: init.method ?? "GET", headers: { ...init.headers }, body });
    const text = r.body ?? "";
    return { ok: r.status >= 200 && r.status < 300, status: r.status, text: async () => text, json: async () => JSON.parse(text) };
  };
}
