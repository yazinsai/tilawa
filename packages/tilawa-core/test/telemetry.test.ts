import { afterEach, describe, expect, it, vi } from "vitest";
import { SDK_VERSION } from "../src/index.js";
import type { TelemetryPayload, TelemetryStore } from "../src/index.js";
import { createTilawa, loadNodeModel } from "../src/node.js";
import { createTelemetry, describeError, scrubPaths } from "../src/telemetry.js";
import { tinyTilawa, tinyV6Dir, wav } from "./helpers.js";

const clip = await wav();
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

function capture() {
  const bodies: TelemetryPayload[] = [];
  const fetch = vi.fn(async (_url: string, init: RequestInit) => {
    bodies.push(JSON.parse(init.body as string));
    return new Response(null, { status: 204 });
  });
  const events = () => bodies.flatMap((b) => b.events);
  return { fetch, bodies, events };
}

const memoryStore = (): TelemetryStore & { data: Map<string, string> } => {
  const data = new Map<string, string>();
  return { data, get: (k) => data.get(k) ?? null, set: (k, v) => void data.set(k, v) };
};

const settle = () => new Promise((r) => setTimeout(r, 0));

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe("telemetry", () => {
  it("sends session starts and ends with the recitation time, the app and an anonymous install id", async () => {
    const { fetch, bodies, events } = capture();
    const store = memoryStore();
    const t = await tinyTilawa({ telemetry: { fetch: fetch as never, app: "com.example.hifz", store, endpoint: "https://t.test/api/v1/telemetry" } });
    const s = t.startMemorization({ surah: 1, fromAyah: 1, toAyah: 7 });
    await s.pushAudio(clip.samples.subarray(0, 32000), 16000);
    await s.end();
    await settle();

    // The start goes as it happens (no timers), so a session cut off mid-way still counts.
    expect(fetch).toHaveBeenCalledTimes(2);
    const [url, init] = fetch.mock.calls[0];
    expect(url).toBe("https://t.test/api/v1/telemetry");
    expect(init).toMatchObject({ method: "POST", keepalive: true, headers: { "content-type": "text/plain" } });
    const body = bodies[0];
    expect(Object.keys(body).sort()).toEqual(["app", "events", "installId", "model", "platform", "sdkVersion"]);
    expect(body).toMatchObject({ app: "com.example.hifz", platform: "node", sdkVersion: SDK_VERSION, model: { id: "tiny-v6-random", version: null } });
    expect(body.installId).toMatch(UUID);
    expect(store.data.get("tilawa.telemetry.installId")).toBe(body.installId);
    expect(events()).toEqual([
      { type: "session_start", mode: "memorization" },
      { type: "session_end", mode: "memorization", durationMs: 2000 },
    ]);

    // The same store keeps the same id; a disposed session still counts as ended.
    const again = await tinyTilawa({ telemetry: { fetch: fetch as never, store, platform: "flutter-web" } });
    again.startFreeRecitation();
    await again.dispose();
    await t.dispose();
    await settle();
    expect(bodies.at(-1)!.installId).toBe(body.installId);
    expect(bodies.at(-1)!.app).toBe("@tilawa/core"); // the nearest package.json
    expect(bodies.at(-1)!.platform).toBe("flutter-web"); // a wrapper names itself
    expect(bodies.slice(2).flatMap((b) => b.events)).toEqual([
      { type: "session_start", mode: "free" },
      { type: "session_end", mode: "free", durationMs: 0 },
    ]);
  });

  it("reports a failed load as an error event without local paths", async () => {
    const { fetch, events } = capture();
    await expect(createTilawa({ modelDir: "/Users/someone/models/missing", telemetry: { fetch: fetch as never, store: memoryStore() } })).rejects.toThrow();
    await settle();
    const [error] = events();
    expect(error).toMatchObject({ type: "error", code: "TilawaLoadError:model" });
    expect(JSON.stringify(error)).not.toContain("someone");
  });

  it("reports an inference failure surfaced through the session", async () => {
    const { fetch, events } = capture();
    const model = await loadNodeModel(tinyV6Dir);
    const broken = { ...model, backend: { ...model.backend, name: model.backend.name, run: async () => { throw new Error("kernel failed"); } } };
    const t = await createTilawa({ model: broken, telemetry: { fetch: fetch as never, store: memoryStore() } });
    const s = t.startFreeRecitation();
    await expect(s.pushAudio(clip.samples.subarray(0, 32000), 16000)).rejects.toThrow("kernel failed");
    await settle();
    expect(events()).toContainEqual(expect.objectContaining({ type: "error", code: "Error", message: "kernel failed" }));
    await t.dispose();
    await model.backend.release();
  });

  it("sends nothing with telemetry: false, with TILAWA_TELEMETRY=0, or by default under a test runner", async () => {
    const global = vi.fn(async () => new Response(null));
    vi.stubGlobal("fetch", global);
    const t = await tinyTilawa({ telemetry: false });
    t.startFreeRecitation().dispose();
    await t.dispose();

    const { fetch } = capture();
    vi.stubEnv("TILAWA_TELEMETRY", "0");
    const off = await tinyTilawa({ telemetry: { fetch: fetch as never } });
    off.startFreeRecitation().dispose();
    await off.dispose();
    vi.unstubAllEnvs();

    // VITEST is set here, so the default (global) fetch is never used.
    const quiet = await tinyTilawa();
    quiet.startFreeRecitation().dispose();
    await quiet.dispose();
    await settle();
    expect(global).not.toHaveBeenCalled();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("never throws into the app when sending fails", async () => {
    const fetch = vi.fn(async () => {
      throw new Error("offline");
    });
    const store: TelemetryStore = { get: () => { throw new Error("no storage"); }, set: () => {} };
    const t = await tinyTilawa({ telemetry: { fetch: fetch as never, store } });
    const s = t.startFreeRecitation();
    await s.pushAudio(clip.samples.subarray(0, 16000), 16000);
    await s.end();
    await t.dispose();
    await settle();
    expect(fetch).toHaveBeenCalled();
  });

  it("trims errors to a code, a message and a short stack, with directories dropped", () => {
    expect(scrubPaths("open '/Users/name/.cache/tilawa/model.onnx'")).toBe("open '…/model.onnx'");
    expect(scrubPaths("at f (C:\\Users\\name\\app\\x.js:1:2)")).toBe("at f (…/x.js:1:2)");
    const e = Object.assign(new Error("denied by /home/name/x"), { name: "MicrophoneError", reason: "denied" });
    const d = describeError(e);
    expect(d.code).toBe("MicrophoneError:denied");
    expect(d.message).toBe("denied by …/x");
    expect(d.stack?.split("\n").length).toBeLessThanOrEqual(10);
    expect(describeError("boom")).toEqual({ code: "string", message: "boom" });
  });

  it.each([
    // Spaces in a directory name, quoted or not.
    ["open '/Users/Jane Smith/.cache/tilawa/model.onnx'", "open '…/model.onnx'"],
    ['mkdir "C:\\Users\\John Doe\\AppData\\tilawa"', 'mkdir "…/tilawa"'],
    ["open '/Users/Jane Smith'", "open '…'"],
    ['open "C:\\Users\\John Doe"', 'open "…"'],
    ["failed at /Users/Jane Smith/app/x.js:1:2", "failed at …/x.js:1:2"],
    ["at f (C:\\Users\\John Doe\\app\\x.js:1:2)", "at f (…/x.js:1:2)"],
    ["open 'file:///Users/Jane Smith/app/model.onnx'", "open '…/model.onnx'"],
    // A home directory at the end, with no slash after it.
    ["no such directory /Users/jane", "no such directory …"],
    ["no such directory C:\\Users\\jane", "no such directory …"],
    ["cache /home/jane/", "cache …/"],
    // URLs: scheme, host and the last segment; no query, fragment or credentials.
    ["fetch https://cdn.example.com/models/v2/model.onnx?X-Amz-Signature=abc&X-Amz-Credential=jane#frag failed", "fetch https://cdn.example.com/…/model.onnx failed"],
    ["GET https://user:pw@api.example.com/u/jane?token=t", "GET https://api.example.com/…/jane"],
    ["https://example.com/a?b=1", "https://example.com/a"],
    ["at f (https://cdn.example.com/app/main.js:10:5)", "at f (https://cdn.example.com/…/main.js:10:5)"],
    ["f@file:///Users/jane/app/x.js:1:2", "f@…/x.js:1:2"],
    // Left alone: no absolute path in it.
    ["model/v2 failed: 3 / 4 frames", "model/v2 failed: 3 / 4 frames"],
    ["copied /a/b/c to /d/e/f", "copied …/c to …/f"],
  ])("scrubPaths(%j)", (input, out) => {
    expect(scrubPaths(input)).toBe(out);
  });

  it("evaluates the platform's defaults only when telemetry is on, and never throws from them", async () => {
    const defaults = vi.fn((): never => {
      throw new Error("ENOENT: uv_cwd");
    });
    createTelemetry(false, defaults).send({ type: "session_start", mode: "free" });
    expect(defaults).not.toHaveBeenCalled();
    const { fetch } = capture();
    const t = createTelemetry({ fetch: fetch as never }, defaults);
    expect(defaults).toHaveBeenCalled();
    t.send({ type: "session_start", mode: "free" });
    t.close();
    await settle();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("createTilawa({ telemetry: false }) works where the platform defaults would throw (cwd deleted)", async () => {
    vi.spyOn(process, "cwd").mockImplementation(() => {
      throw new Error("ENOENT: uv_cwd");
    });
    try {
      const t = await tinyTilawa({ telemetry: false });
      await t.dispose();
    } finally {
      vi.restoreAllMocks();
    }
  });
});
