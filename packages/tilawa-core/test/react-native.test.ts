import { describe, expect, it, vi } from "vitest";
import type { ReferenceAssetV3 } from "../src/engine/index.js";
import { asset } from "./helpers.js";

const created: unknown[] = [];
vi.mock("onnxruntime-react-native", () => ({
  Tensor: class {},
  InferenceSession: { create: async (model: unknown) => (created.push(model), { run: async () => ({}), release: async () => {} }) },
}));

const { createTilawa } = await import("../src/react-native.js");
const { MODEL_REGISTRY } = await import("../src/registry.js");
const lite = MODEL_REGISTRY.tiers.find((t) => t.tier === "lite")!;
const key = `${lite.id}@${lite.version}/${lite.manifest.file}`;
const reference = asset<ReferenceAssetV3>("ref-v3.json");

describe("@tilawa/core/react-native", () => {
  it("loads a cached model from its path without reading it into JS", async () => {
    const get = vi.fn(async () => null);
    const storage = { get, put: async () => {}, delete: async () => {}, keys: async () => [key], size: async (k: string) => (k === key ? lite.bytes : null) };
    const tilawa = await createTilawa({ tier: "lite", reference, storage, pathOf: (k) => `/models/${k}` });
    expect(get).not.toHaveBeenCalled();
    expect(created).toEqual([`/models/${key}`]);
    expect(tilawa.model).toMatchObject({ id: lite.id, tier: "lite", backend: "onnxruntime-react-native" });
    await tilawa.dispose();
  });

  it("also loads the cached v5 word verifier from pathOf when present", async () => {
    created.length = 0;
    const v = MODEL_REGISTRY.verifier!;
    const vKey = `${v.id}@${v.version}/${v.file}`;
    const get = vi.fn(async () => null);
    const storage = {
      get, put: async () => {}, delete: async () => {},
      keys: async () => [key, vKey],
      size: async (k: string) => (k === key ? lite.bytes : k === vKey ? v.bytes : null),
    };
    const tilawa = await createTilawa({ tier: "lite", reference, storage, pathOf: (k) => `/models/${k}` });
    expect(get).not.toHaveBeenCalled();
    expect(created).toEqual([`/models/${key}`, `/models/${vKey}`]);
    expect(tilawa.model.wordVerifier).toEqual({ id: v.id, version: v.version, sha256: v.sha256 });
    await tilawa.dispose();
  });
});
