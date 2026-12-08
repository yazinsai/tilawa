/**
 * Anonymous usage telemetry (docs/telemetry.md): session counts and lengths and errors, never audio, text or
 * positions. Runtime-neutral: each platform entry supplies its defaults. Nothing here throws or blocks a session.
 */
import { uuid } from "./util.js";
import { SDK_VERSION } from "./version.js";

export const TELEMETRY_ENDPOINT = "https://tilawa.dev/api/v1/telemetry";

/** Keeps the anonymous install id between runs. Sync or async. */
export interface TelemetryStore {
  get(key: string): string | null | Promise<string | null>;
  set(key: string, value: string): void | Promise<void>;
}

export interface TelemetryOptions {
  /** Default `https://tilawa.dev/api/v1/telemetry`. */
  endpoint?: string;
  /** Your app: web hostname, bundle id or package name. Defaults per platform. */
  app?: string;
  /** Where the anonymous install id is kept. Defaults per platform; without one it lasts until the app restarts. */
  store?: TelemetryStore;
  fetch?: typeof globalThis.fetch;
}

export type TelemetryEvent =
  | { type: "session_start"; mode: "free" | "memorization" }
  | { type: "session_end"; mode: "free" | "memorization"; durationMs: number }
  | { type: "error"; code: string; message: string; stack?: string };

/** One POST body. */
export interface TelemetryPayload {
  installId: string;
  app: string;
  platform: string;
  sdkVersion: string;
  model: { id: string; version: string | null } | null;
  events: TelemetryEvent[];
}

/** What a platform entry fills in when the app doesn't. */
export interface TelemetryDefaults {
  platform: string;
  app: string;
  store?: TelemetryStore;
}

export interface Telemetry {
  model: TelemetryPayload["model"];
  send(event: TelemetryEvent): void;
  error(e: unknown): void;
  /** Sends what is queued and stops listening for page hide. */
  close(): void;
}

const ID_KEY = "tilawa.telemetry.installId";
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const FLUSH_MS = 10_000;
const MAX_EVENTS = 100;

const OFF: Telemetry = { model: null, send() {}, error() {}, close() {} };

/** Shared by every instance without a store, so one app run counts as one install. */
let memoryId: string | null = null;

type Env = Record<string, string | undefined>;
const envOf = (): Env => (globalThis as { process?: { env?: Env } }).process?.env ?? {};

export function createTelemetry(option: false | TelemetryOptions | undefined, defaults: TelemetryDefaults): Telemetry {
  try {
    if (option === false) return OFF;
    const env = envOf();
    if (/^(0|false|off|no)$/i.test(env.TILAWA_TELEMETRY ?? "")) return OFF;
    // Test runners and CI never reach the network: there only an injected fetch is used.
    const quiet = !!env.CI || !!env.VITEST || env.NODE_ENV === "test";
    const doFetch = option?.fetch ?? (quiet ? undefined : globalThis.fetch?.bind(globalThis));
    if (typeof doFetch !== "function") return OFF;
    return live(doFetch, option?.endpoint ?? TELEMETRY_ENDPOINT, {
      platform: defaults.platform,
      app: clip(option?.app || defaults.app, 128) || "unknown",
      store: option?.store ?? defaults.store,
    });
  } catch {
    return OFF;
  }
}

function live(doFetch: typeof globalThis.fetch, endpoint: string, d: TelemetryDefaults): Telemetry {
  let installId: Promise<string> | null = null;
  let queue: TelemetryEvent[] = [];
  let timer: ReturnType<typeof setTimeout> | null = null;
  let soon = false;

  const flush = () => {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    if (!queue.length) return;
    const events = queue;
    queue = [];
    const model = t.model;
    void (installId ??= readId(d.store))
      .then((id) => {
        const payload: TelemetryPayload = { installId: id, app: d.app, platform: d.platform, sdkVersion: SDK_VERSION, model, events };
        // text/plain keeps it a CORS "simple" request (no preflight); keepalive lets it outlive a closing page.
        return doFetch(endpoint, {
          method: "POST",
          headers: { "content-type": "text/plain" },
          body: JSON.stringify(payload),
          keepalive: true,
          signal: globalThis.AbortSignal?.timeout?.(10_000),
        });
      })
      .catch(() => {}); // ponytail: a failed batch is dropped, not retried
  };

  const doc = (globalThis as { document?: { visibilityState?: string; addEventListener?: Function; removeEventListener?: Function } }).document;
  const onHide = () => doc?.visibilityState === "hidden" && flush();
  doc?.addEventListener?.("visibilitychange", onHide);

  const t: Telemetry = {
    model: null,
    send(event) {
      try {
        if (queue.length >= MAX_EVENTS) queue.shift();
        queue.push(event);
        // Ends and errors go at once, batched per tick (a Node script may exit right after); starts wait a little.
        if (event.type !== "session_start") {
          if (!soon) {
            soon = true;
            queueMicrotask(() => {
              soon = false;
              flush();
            });
          }
        } else if (timer === null) {
          timer = setTimeout(flush, FLUSH_MS);
          (timer as { unref?: () => void }).unref?.();
        }
      } catch {
        /* never let telemetry break a session */
      }
    },
    error(e) {
      try {
        t.send({ type: "error", ...describeError(e) });
      } catch {
        /* as above */
      }
    },
    close() {
      try {
        doc?.removeEventListener?.("visibilitychange", onHide);
        flush();
      } catch {
        /* as above */
      }
    },
  };
  return t;
}

async function readId(store: TelemetryStore | undefined): Promise<string> {
  if (!store) return (memoryId ??= uuid());
  try {
    const kept = await store.get(ID_KEY);
    if (kept && UUID.test(kept)) return kept;
    const id = uuid();
    await store.set(ID_KEY, id);
    return id;
  } catch {
    return (memoryId ??= uuid());
  }
}

const clip = (s: string, n: number) => (s.length > n ? s.slice(0, n) : s);

/** Directories in paths and URLs can name the user (`/Users/<name>/…`, `C:\Users\<name>\…`): keep the file name only. */
export const scrubPaths = (s: string) => s.replace(/(?:[a-z][a-z0-9+.-]*:\/\/[^\s/]*|[A-Za-z]:)?(?:[\\/][^\s\\/()'"`]+)+[\\/]/g, "…/");

/** `code` is the error's name plus its stage or reason (`TilawaLoadError:model`); message and stack are trimmed. */
export function describeError(e: unknown): { code: string; message: string; stack?: string } {
  const err = e instanceof Error ? e : null;
  const detail = (e as { stage?: unknown; reason?: unknown } | null)?.stage ?? (e as { reason?: unknown } | null)?.reason;
  const name = err?.name || typeof e;
  const code = clip(typeof detail === "string" ? `${name}:${detail}` : name, 100);
  const message = clip(scrubPaths(err ? err.message : String(e)), 500);
  // A load error's own stack is the wrapper's; its cause's says where it failed.
  const source = err?.cause instanceof Error ? err.cause : err;
  const lines = source?.stack?.split("\n").filter((l) => /^\s*at |@/.test(l)).slice(0, 10).map((l) => l.trim());
  const stack = lines?.length ? clip(scrubPaths(lines.join("\n")), 2000) : undefined;
  return stack ? { code, message, stack } : { code, message };
}
