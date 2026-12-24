import { describe, expect, it, vi } from "vitest";
import type { ReferenceAssetV6 } from "../src/engine/index.js";
import { asset } from "./helpers.js";

const created: unknown[] = [];
vi.mock("onnxruntime-react-native", () => ({
  Tensor: class {},
  InferenceSession: { create: async (model: unknown) => (created.push(model), { run: async () => ({}), release: async () => {} }) },
}));

const { createTilawa } = await import("../src/react-native.js");
const { MODEL_REGISTRY } = await import("../src/registry.js");
const lite = MODEL_REGISTRY.tiers.find((t) => t.tier === "lite")!;
const v = MODEL_REGISTRY.verifier;
const key = `${lite.id}@${lite.version}/${lite.manifest.file}`;
const vKey = `${v.id}@${v.version}/${v.file}`;
const reference = asset<ReferenceAssetV6>("ref-v6-45.json");

describe("@tilawa/core/react-native", () => {
  it("loads cached v6 stream and verifier from pathOf without reading them into JS", async () => {
    created.length = 0;
    const get = vi.fn(async () => null);
    const storage = {
      get, put: async () => {}, delete: async () => {},
      keys: async () => [key, vKey],
      size: async (k: string) => (k === key ? lite.bytes : k === vKey ? v.bytes : null),
    };
    const tilawa = await createTilawa({ tier: "lite", reference, storage, pathOf: (k) => `/models/${k}` });
    expect(get).not.toHaveBeenCalled();
    expect(created).toEqual([`/models/${key}`, `/models/${vKey}`]);
    expect(tilawa.model).toMatchObject({
      id: lite.id,
      tier: "lite",
      backend: "onnxruntime-react-native",
      verifier: { id: v.id, version: v.version, sha256: v.sha256 },
    });
    await tilawa.dispose();
  });
});
