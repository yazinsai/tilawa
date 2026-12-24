import type { ModelRegistry } from "./models.js";

/** Resolves relative tier and verifier base URLs in a v6 `ModelRegistry` against `base`. */
export function withBase(r: ModelRegistry, base: string): ModelRegistry {
  const root = base.endsWith("/") ? base : `${base}/`;
  const resolve = (u: string) => (/^[a-z]+:/.test(u) ? u : root + u);
  return {
    ...r,
    tiers: r.tiers.map((t) => ({ ...t, base: resolve(t.base) })),
    verifier: { ...r.verifier, base: resolve(r.verifier.base) },
  };
}
