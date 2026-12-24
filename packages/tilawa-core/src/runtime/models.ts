import type { ErrorClass, V6GateConfig } from "../engine/index.js";
import type { V6StreamManifest } from "./v6-listener.js";
import type { V6VerifierManifest } from "./v6-verifier.js";

/** Device storage budget for cached Tilawa model files (200 MB). */
export const MODEL_BUDGET_BYTES = 200 * 1024 * 1024;

export type TierName = "lite";

export interface ModelTier {
  tier: TierName;
  id: string;
  /** Versioned separately from the SDK; a new version replaces the cached one. */
  version: string;
  /** URL prefix of the model files; `manifest.file` is fetched from here. */
  base: string;
  bytes: number;
  sha256: string;
  supported: ErrorClass[];
  manifest: V6StreamManifest;
  note?: string;
}

export interface V6VerifierSpec {
  id: string;
  version: string;
  /** URL prefix of the verifier ONNX file; `file` is fetched from here. */
  base: string;
  file: string;
  bytes: number;
  sha256: string;
  manifest: V6VerifierManifest;
}

export interface ModelRegistry {
  schema: 2;
  tiers: ModelTier[];
  /** Mandatory Tilawa v6 local acoustic verifier (int8 ONNX). */
  verifier: V6VerifierSpec;
  /** Mandatory calibrated v6 confirmation gate parameters paired with this stream + verifier. */
  gate: V6GateConfig;
}

/** Persistent bytes by key: Cache API on web, a directory on Node, an app-provided store on React Native. */
export interface ModelStorage {
  get(key: string): Promise<Uint8Array | null>;
  put(key: string, bytes: Uint8Array): Promise<void>;
  delete(key: string): Promise<void>;
  keys(): Promise<string[]>;
}

export class ModelBudgetError extends Error {}
export class ModelIntegrityError extends Error {}

export interface FetchModelOptions {
  tier: TierName;
  registry: ModelRegistry;
  storage: ModelStorage;
  fetch?: (url: string) => Promise<Response>;
  onProgress?: (loaded: number, total: number) => void;
  allowOverBudget?: boolean;
  budgetBytes?: number;
}

export interface FetchedModel {
  tier: ModelTier;
  bytes: Uint8Array;
  fromCache: boolean;
}

export const modelKey = (t: ModelTier) => `${t.id}@${t.version}/${t.manifest.file}`;
export const verifierKey = (v: V6VerifierSpec) => `${v.id}@${v.version}/${v.file}`;

export async function fetchModel(o: FetchModelOptions): Promise<FetchedModel> {
  const tier = o.registry.tiers.find((t) => t.tier === o.tier);
  if (!tier) throw new Error(`No ${o.tier} tier in the model registry`);
  const key = modelKey(tier);
  const budget = o.budgetBytes ?? MODEL_BUDGET_BYTES;
  const others = o.registry.tiers.filter((t) => t.tier !== o.tier);
  const held = (await o.storage.keys()).filter((k) => k !== key);
  const heldOther = others.filter((t) => held.includes(modelKey(t))).reduce((n, t) => n + t.bytes, 0);
  if (!o.allowOverBudget && tier.bytes + heldOther > budget)
    throw new ModelBudgetError(`${tier.id}@${tier.version} (${mb(tier.bytes)}) plus cached tiers (${mb(heldOther)}) exceeds the ${mb(budget)} model budget`);

  const cached = await o.storage.get(key);
  if (cached && cached.length === tier.bytes) {
    const cachedDigest = await sha256(cached);
    if (cachedDigest === null || cachedDigest === tier.sha256) return { tier, bytes: cached, fromCache: true };
  }
  if (cached) await o.storage.delete(key);

  const fetchFn = o.fetch ?? ((u: string) => fetch(u));
  const res = await fetchFn(tier.base + tier.manifest.file);
  if (!res.ok) throw new Error(`${res.status} fetching ${tier.base + tier.manifest.file}`);
  const bytes = await readAll(res, tier.bytes, o.onProgress);
  if (bytes.length !== tier.bytes) throw new ModelIntegrityError(`Truncated ${key}: ${bytes.length} of ${tier.bytes} bytes`);
  const digest = await sha256(bytes);
  if (digest !== null && digest !== tier.sha256) throw new ModelIntegrityError(`Checksum mismatch for ${key}`);

  for (const k of held) if (k.startsWith(`${tier.id}@`)) await o.storage.delete(k);
  await o.storage.put(key, bytes);
  return { tier, bytes, fromCache: false };
}

export interface FetchV6VerifierOptions {
  verifier: V6VerifierSpec;
  storage: ModelStorage;
  fetch?: (url: string) => Promise<Response>;
  onProgress?: (loaded: number, total: number) => void;
}

export interface FetchedV6Verifier {
  verifier: V6VerifierSpec;
  bytes: Uint8Array;
  fromCache: boolean;
}

/** Fetches and SHA-256-verifies the Tilawa v6 local acoustic verifier ONNX into `storage`. */
export async function fetchV6Verifier(o: FetchV6VerifierOptions): Promise<FetchedV6Verifier> {
  const v = o.verifier;
  const key = verifierKey(v);
  const cached = await o.storage.get(key);
  if (cached && cached.length === v.bytes) {
    const cachedDigest = await sha256(cached);
    if (cachedDigest === null || cachedDigest === v.sha256) return { verifier: v, bytes: cached, fromCache: true };
  }
  if (cached) await o.storage.delete(key);

  const fetchFn = o.fetch ?? ((u: string) => fetch(u));
  const res = await fetchFn(v.base + v.file);
  if (!res.ok) throw new Error(`${res.status} fetching ${v.base + v.file}`);
  const bytes = await readAll(res, v.bytes, o.onProgress);
  if (bytes.length !== v.bytes) throw new ModelIntegrityError(`Truncated ${key}: ${bytes.length} of ${v.bytes} bytes`);
  const digest = await sha256(bytes);
  if (digest !== null && digest !== v.sha256) throw new ModelIntegrityError(`Checksum mismatch for ${key}`);

  const held = (await o.storage.keys()).filter((k) => k !== key && k.startsWith(`${v.id}@`));
  for (const k of held) await o.storage.delete(k);
  await o.storage.put(key, bytes);
  return { verifier: v, bytes, fromCache: false };
}

const mb = (n: number) => `${(n / 1024 / 1024).toFixed(1)} MB`;

async function readAll(res: Response, total: number, onProgress?: (loaded: number, total: number) => void): Promise<Uint8Array> {
  if (!res.body || !onProgress) return new Uint8Array(await res.arrayBuffer());
  const out = new Uint8Array(total);
  let n = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (n + value.length > total) throw new ModelIntegrityError(`Download larger than the expected ${total} bytes`);
    out.set(value, n);
    n += value.length;
    onProgress(n, total);
  }
  return out.subarray(0, n);
}

/** Null where WebCrypto is missing (plain-http LAN pages, React Native); the length check still applies. */
async function sha256(bytes: Uint8Array): Promise<string | null> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) return null;
  const d = new Uint8Array(await subtle.digest("SHA-256", bytes as Uint8Array<ArrayBuffer>));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
}

export function memoryStorage(): ModelStorage {
  const m = new Map<string, Uint8Array>();
  return {
    get: async (k) => m.get(k) ?? null,
    put: async (k, b) => void m.set(k, b),
    delete: async (k) => void m.delete(k),
    keys: async () => [...m.keys()],
  };
}
