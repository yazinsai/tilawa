import { describe, expect, it, vi } from "vitest";
import type { ReferenceAsset } from "../src/engine/index.js";
import { asset } from "./helpers.js";

const created: unknown[] = [];
vi.mock("onnxruntime-react-native", () => ({
  Tensor: class {},
  InferenceSession: { create: async (model: unknown) => (created.push(model), { run: async () => ({}), release: async () => {} }) },
}));

const { createTilawa } = await import("../src/react-native.js");
const { MODEL_REGISTRY } = await import("../src/runtime/registry.js");
const lite = MODEL_REGISTRY.tiers.find((t) => t.tier === "lite")!;
const key = `${lite.id}@${lite.version}/${lite.manifest.file}`;
const reference = asset<ReferenceAsset>("ref-v2.json");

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
});
