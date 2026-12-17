import { readFileSync } from "node:fs";
import { join } from "node:path";
import vm from "node:vm";
import * as ort from "onnxruntime-node";
import { describe, expect, it, vi } from "vitest";
import { create, type EmbeddedOptions, type Host, type HostFile, type HostTensor } from "../src/embedded.js";
import { MODEL_REGISTRY, REFERENCE, SDK_VERSION } from "../src/index.js";
import type { EngineEvent, Tilawa } from "../src/index.js";
import { createTilawa } from "../src/node.js";
import { createRecorder, encodeReport } from "../src/report/index.js";
import { createTilawaWith } from "../src/tilawa.js";
import { tinyDir, tinyV2Dir, wav } from "./helpers.js";

// To see the options `create` hands to createTilawa.
vi.mock("../src/tilawa.js", async (importOriginal) => {
  const m = await importOriginal<typeof import("../src/tilawa.js")>();
  return { ...m, createTilawaWith: vi.fn(m.createTilawaWith) };
});

const { bundle } = (await import(new URL("../scripts/build-embedded.mjs", import.meta.url).href)) as { bundle(): Promise<string> };
const source = await bundle();
const clip = await wav();
const asset = (key: string) => readFileSync(new URL(`../assets/${key.split("/").pop()}`, import.meta.url), "utf8");

type Reporting = Pick<typeof import("../src/embedded.js"), "createRecorder" | "encodeReport">;

/**
 * The bundle in a fresh realm holding only ECMAScript's own globals, as a native app's JavaScriptCore or QuickJS does,
 * plus `globals` (the timers the native SDKs install for a recorder).
 */
function load(globals: object = {}) {
  const realm = vm.createContext({ ...globals });
  vm.runInContext(source, realm);
  const F32 = vm.runInContext("Float32Array", realm) as Float32ArrayConstructor;
  return { realm, Tilawa: realm.Tilawa as Reporting & { version: string; create(o: EmbeddedOptions, h: Host): Promise<Tilawa> }, f32: (a: Float32Array) => new F32(a) };
}

/** A host over onnxruntime-node standing in for the native ONNX Runtime: the model file from `dir`. */
function ortHost(dir: string) {
  const asked: HostFile[] = [];
  let session: ort.InferenceSession;
  let released = false;
  const host: Host = {
    backend: "onnxruntime-node",
    async loadModel(file) {
      asked.push(file);
      session = await ort.InferenceSession.create(join(dir, file.key.split("/").pop()!), { executionProviders: ["cpu"], intraOpNumThreads: 1, graphOptimizationLevel: "all" });
      return 7;
    },
    async run(model, feeds: HostTensor[]) {
      if (model !== 7) throw new Error(`run on model ${String(model)}`);
      const input = Object.fromEntries(feeds.map((f) =>
        [f.name, new ort.Tensor(f.type as "float32", f.type === "int64" ? new BigInt64Array(f.data) : new Float32Array(f.data), f.dims)]));
      const out = await session.run(input);
      return Object.entries(out).map(([name, t]) => ({ name, type: t.type, dims: [...t.dims], data: (t.data as Float32Array).slice().buffer }));
    },
    release: () => ((released = true), session.release()),
    loadText: (file) => (asked.push(file), asset(file.key)),
  };
  return { host, asked: () => JSON.parse(JSON.stringify(asked)) as HostFile[], released: () => released };
}

/** Free recitation of the fixture clip in 3000-sample pushes: the events and the evidence (every model output read), as JSON. */
async function recite(t: Tilawa, f32 = (a: Float32Array) => a) {
  const s = t.startFreeRecitation();
  const events: EngineEvent[] = [];
  s.subscribe((e) => events.push(e));
  for (let a = 0; a < clip.samples.length; a += 3000) s.pushAudio(f32(clip.samples.subarray(a, a + 3000)), clip.sampleRate);
  await s.end();
  return { events: JSON.stringify(events), evidence: JSON.stringify(s.evidence()) };
}

describe("@tilawa/core/embedded", () => {
  it("is one script that defines the global Tilawa in a bare realm", () => {
    expect(source).not.toMatch(/^\s*(import|export)\s/m);
    const { realm, Tilawa } = load();
    expect(Object.keys(realm).sort()).toEqual(["Tilawa", "queueMicrotask"]);
    expect(Tilawa.version).toBe(SDK_VERSION);
    expect(typeof Tilawa.create).toBe("function");
  });

  it.each([["v1", tinyDir], ["v2 multi-head", tinyV2Dir]])("runs a %s session as @tilawa/core/node does, inference on the host", async (_, dir) => {
    const manifest = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
    const { Tilawa, f32 } = load();
    const { host, asked, released } = ortHost(dir);
    const t = await Tilawa.create({ manifest, recordEvidence: true }, host);
    const node = await createTilawa({ modelDir: dir, recordEvidence: true });
    const embedded = await recite(t, f32);
    expect(embedded).toEqual(await recite(node));
    expect(JSON.parse(embedded.events)[0]).toMatchObject({ type: "capabilities", modelVersion: manifest.id, sdkVersion: SDK_VERSION, backend: "onnxruntime-node" });
    const evidence = JSON.parse(embedded.evidence) as { posteriors: { nFrames: number }; heads?: unknown }[];
    // Every 40 ms frame of the clip was inferred on the host and decoded here.
    const frames = evidence.reduce((n, e) => n + e.posteriors.nFrames, 0);
    expect(frames * 40).toBeGreaterThan((clip.samples.length / clip.sampleRate) * 1000 - 1000);
    // The multi-head model's extra outputs reach the engine through the host.
    expect(evidence.some((e) => e.heads)).toBe(!!manifest.heads);
    expect(asked()).toContainEqual({ url: `https://tilawa.dev/v3/${manifest.id}/${manifest.file}`, key: `${manifest.id}/${manifest.file}`, bytes: manifest.bytes, sha256: manifest.sha256 });
    await t.dispose();
    await node.dispose();
    expect(released()).toBe(true);
  });

  it("asks the host for the registry's lite model and its reference, and fails a push the host fails", async () => {
    const asked: HostFile[] = [];
    const { Tilawa, f32 } = load();
    const t = await Tilawa.create({ threads: 2 }, {
      loadModel: (file) => (asked.push(file), "lite"),
      run: () => Promise.reject(new Error("inference failed")),
      release: () => {},
      loadText: (file) => (asked.push(file), asset(file.key)),
    });
    const lite = MODEL_REGISTRY.tiers.find((x) => x.tier === "lite")!;
    const v = MODEL_REGISTRY.verifier!;
    expect(JSON.parse(JSON.stringify(asked))).toEqual([
      { url: `https://tilawa.dev/v3/${lite.base}${lite.manifest.file}`, key: `${lite.id}@${lite.version}/${lite.manifest.file}`, bytes: lite.bytes, sha256: lite.sha256, threads: 2 },
      { url: `https://tilawa.dev/v3/${REFERENCE.path}`, key: REFERENCE.path, bytes: REFERENCE.bytes, sha256: REFERENCE.sha256 },
      { url: `https://tilawa.dev/v3/${v.base}${v.file}`, key: `${v.id}@${v.version}/${v.file}`, bytes: v.bytes, sha256: v.sha256, threads: 2 },
    ]);
    expect(t.model).toMatchObject({ id: lite.id, version: lite.version, tier: "lite", backend: "onnxruntime-native" });
    const s = t.startFreeRecitation();
    await expect(s.pushAudio(f32(new Float32Array(16000)), 16000)).rejects.toThrow("inference failed");
    expect(s.state).toBe("ended");
    await t.dispose();
  });

  it("carries the host's store and fetch into options.telemetry, unless telemetry is off", async () => {
    const manifest = JSON.parse(readFileSync(join(tinyDir, "manifest.json"), "utf8"));
    const store = { get: () => null, set() {} };
    const sent: unknown[] = [];
    const host: Host = { ...ortHost(tinyDir).host, store, fetch: (r) => (sent.push(r), { status: 202, body: '{"ok":true}' }) };
    const passed = async (telemetry: unknown) => {
      await (await create({ manifest, telemetry: telemetry as EmbeddedOptions["telemetry"] }, host)).dispose();
      return (vi.mocked(createTilawaWith).mock.lastCall![1] as EmbeddedOptions).telemetry;
    };
    const telemetry = (await passed({ app: "com.example.app" })) as { fetch: (url: string, init: object) => Promise<Response> };
    expect(telemetry).toMatchObject({ app: "com.example.app", store });
    const res = await telemetry.fetch("https://t.example/e", { method: "POST", headers: { "content-type": "application/json" }, body: "[]" });
    expect(sent).toEqual([{ url: "https://t.example/e", method: "POST", headers: { "content-type": "application/json" }, body: "[]" }]);
    expect([res.ok, res.status, await res.json()]).toEqual([true, 202, { ok: true }]);
    expect(await passed(false)).toBe(false);
  });

  it("records the same report.json and audio.wav as @tilawa/core/report", async () => {
    const manifest = JSON.parse(readFileSync(join(tinyDir, "manifest.json"), "utf8"));
    const consent = { policy: "test-report", version: "1", send: true, training: false, publicDataset: false } as const;
    /** A recorded session's report, with the ids and the session's start time (fresh on every run) blanked. */
    async function report(t: Tilawa, { createRecorder, encodeReport }: Reporting, f32 = (a: Float32Array) => a) {
      const s = t.startFreeRecitation();
      const recorder = createRecorder(s, { source: "dev.tilawa.test", consent, clock: () => 0 });
      for (let a = 0; a < clip.samples.length; a += 3000) s.pushAudio(f32(clip.samples.subarray(a, a + 3000)), clip.sampleRate);
      await s.end();
      const { json, wav } = encodeReport(await recorder.report({ kind: "false_warning", atMs: 1000, claim: { answer: "no" } }));
      recorder.dispose();
      const r = JSON.parse(json);
      Object.assign(r, { reportId: "-", sessionId: "-" });
      r.session.startedAt = "-";
      for (const i of r.incidents) i.id = "-";
      return { report: r, wav: Buffer.from(wav) };
    }
    const { Tilawa, f32 } = load({ setTimeout, clearTimeout });
    const t = await Tilawa.create({ manifest }, ortHost(tinyDir).host);
    const node = await createTilawa({ modelDir: tinyDir });
    const embedded = await report(t, Tilawa, f32);
    const js = await report(node, { createRecorder, encodeReport });
    expect(embedded.report).toEqual(js.report);
    expect(embedded.wav.equals(js.wav)).toBe(true);
    expect(embedded.report.audio).toMatchObject({ startMs: 0, durationMs: 5888, truncatedStart: false, truncatedEnd: true });
    expect(embedded.report.observations.events.length).toBeGreaterThan(1);
    await t.dispose();
    await node.dispose();
  });

  it("reports a session through the host's fetch as the host's platform and app", async () => {
    const manifest = JSON.parse(readFileSync(join(tinyDir, "manifest.json"), "utf8"));
    const sent: { url: string; body: string | null }[] = [];
    const host: Host = { ...ortHost(tinyDir).host, platform: "ios", app: "com.example.app", fetch: (r) => (sent.push(r), { status: 202 }) };
    const t = await create({ manifest }, host);
    const s = t.startFreeRecitation();
    s.pushAudio(clip.samples.subarray(0, clip.sampleRate), clip.sampleRate);
    await s.end();
    await t.dispose();
    await vi.waitFor(() => expect(sent.length).toBeGreaterThan(0));
    const payload = JSON.parse(sent.at(-1)!.body!);
    expect(sent[0].url).toBe("https://tilawa.dev/api/v1/telemetry");
    expect(payload).toMatchObject({ platform: "ios", app: "com.example.app", sdkVersion: SDK_VERSION });
    expect(sent.flatMap((r) => JSON.parse(r.body!).events.map((e: { type: string }) => e.type))).toEqual(["session_start", "session_end"]);
  });
});
