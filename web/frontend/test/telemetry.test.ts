import { afterAll, describe, expect, test } from "vitest";
import { randomUUID } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

process.env.HELP_ADMIN_TOKEN = "admin-test-token";
const { createTelemetry, isLocalApp, parseTelemetry } = await import("../server/telemetry");

const roots: string[] = [];
afterAll(() => Promise.all(roots.map((r) => rm(r, { recursive: true, force: true }))));

const DAY = 86_400_000;
async function setup(perHour = 600) {
  const root = await mkdtemp(join(tmpdir(), "tilawa-telemetry-"));
  roots.push(root);
  const clock = { t: Date.parse("2026-12-01T12:00:00Z") };
  const t = createTelemetry({ dbPath: join(root, "telemetry.db"), perHour, now: () => clock.t });
  return { ...t, clock };
}

const batch = (patch: Record<string, unknown> = {}) => ({
  installId: randomUUID(),
  app: "hifz.example",
  platform: "web",
  sdkVersion: "2.1.0",
  model: { id: "tilawa-v2-lite-c16-l128-int8", version: "1" },
  events: [{ type: "session_start", mode: "free" }, { type: "session_end", mode: "free", durationMs: 120_000 }],
  ...patch,
});
const post = (api: { request: Function }, body: unknown, headers: Record<string, string> = {}) =>
  api.request("/", { method: "POST", body: typeof body === "string" ? body : JSON.stringify(body), headers: { "content-type": "text/plain", ...headers } });

describe("POST /api/v1/telemetry", () => {
  test("stores a valid batch and answers 204 with open CORS; the preflight is open too", async () => {
    const { api, stats } = await setup();
    const res = await post(api, batch());
    expect(res.status).toBe(204);
    expect(res.headers.get("access-control-allow-origin")).toBe("*");
    const pre = await api.request("/", { method: "OPTIONS", headers: { origin: "https://hifz.example" } });
    expect(pre.status).toBe(204);
    expect(pre.headers.get("access-control-allow-methods")).toBe("POST");
    expect(stats(7)).toMatchObject([{ app: "hifz.example", sessions: 1, users: 1, totalMs: 120_000 }]);
  });

  test("rejects malformed batches at the boundary", async () => {
    const { api, stats } = await setup();
    const bad: [unknown, string][] = [
      ["not json", "json"],
      [[], "body"],
      [batch({ installId: "nope" }), "installId"],
      [batch({ app: "has spaces" }), "app"],
      [batch({ app: "x".repeat(129) }), "app"],
      [batch({ platform: "Web!" }), "platform"],
      [batch({ model: { id: "a b" } }), "model"],
      [batch({ events: [] }), "events"],
      [batch({ events: Array(101).fill({ type: "session_start", mode: "free" }) }), "events"],
      [batch({ events: [{ type: "session_start", mode: "karaoke" }] }), "event.mode"],
      [batch({ events: [{ type: "session_end", mode: "free", durationMs: -1 }] }), "event.durationMs"],
      [batch({ events: [{ type: "session_end", mode: "free", durationMs: 1.5 }] }), "event.durationMs"],
      [batch({ events: [{ type: "error", code: "", message: "x" }] }), "event.error"],
      [batch({ events: [{ type: "error", code: "E", message: "x", stack: "s".repeat(2001) }] }), "event.stack"],
    ];
    for (const [body, field] of bad) {
      const res = await post(api, body);
      expect(res.status, field).toBe(400);
      expect(await res.json(), field).toEqual({ error: "invalid", field });
    }
    expect((await post(api, "x".repeat(65 * 1024))).status).toBe(413);
    expect(stats(7, true)).toEqual([]);
  });

  test("skips event types it doesn't know (newer SDKs) and keeps the rest", () => {
    const parsed = parseTelemetry(batch({ events: [{ type: "future_thing" }, { type: "session_start", mode: "memorization" }] }));
    expect(parsed.ok && parsed.rows.map((r) => r.type)).toEqual(["session_start"]);
  });

  test("rate-limits per IP without storing it", async () => {
    const { api } = await setup(2);
    const from = (ip: string) => post(api, batch(), { "cf-connecting-ip": ip });
    expect((await from("1.1.1.1")).status).toBe(204);
    expect((await from("1.1.1.1")).status).toBe(204);
    expect((await from("1.1.1.1")).status).toBe(429);
    expect((await from("2.2.2.2")).status).toBe(204);
  });
});

describe("stats", () => {
  test("per app: sessions, users, recitation time, median, errors; windowed; localhost hidden by default", async () => {
    const { record, stats, errors, clock } = await setup();
    const ingest = (b: ReturnType<typeof batch>) => {
      const p = parseTelemetry(b);
      if (!p.ok) throw new Error(p.error);
      record(p.rows);
    };
    const a = randomUUID();
    const b = randomUUID();
    const end = (ms: number) => [{ type: "session_start", mode: "free" }, { type: "session_end", mode: "free", durationMs: ms }];
    // 40 days ago: outside both windows' 7-day view, inside nothing (30 days).
    clock.t -= 40 * DAY;
    ingest(batch({ installId: a, events: end(999_000) }));
    // 10 days ago: inside 30 days only.
    clock.t += 30 * DAY;
    ingest(batch({ installId: a, events: end(60_000) }));
    // Today.
    clock.t += 10 * DAY;
    ingest(batch({ installId: a, events: [...end(60_000), ...end(180_000)] }));
    ingest(batch({ installId: b, events: [...end(300_000), { type: "error", code: "TilawaLoadError:model", message: "404", stack: "at x" }] }));
    ingest(batch({ installId: b, app: "com.example.hifz", platform: "react-native", events: [{ type: "error", code: "TilawaLoadError:model", message: "404" }] }));
    ingest(batch({ app: "localhost", events: end(5_000) }));
    ingest(batch({ app: "127.0.0.1", events: [{ type: "error", code: "Error", message: "dev only" }] }));

    expect(stats(7)).toEqual([
      { app: "hifz.example", sessions: 3, users: 2, totalMs: 540_000, medianMs: 180_000, errors: 1 },
      { app: "com.example.hifz", sessions: 0, users: 1, totalMs: 0, medianMs: null, errors: 1 },
    ]);
    expect(stats(30)[0]).toEqual({ app: "hifz.example", sessions: 4, users: 2, totalMs: 600_000, medianMs: 120_000, errors: 1 });
    expect(stats(7, true).map((s) => s.app).sort()).toEqual(["127.0.0.1", "com.example.hifz", "hifz.example", "localhost"]);

    expect(errors(7)).toEqual([
      { code: "TilawaLoadError:model", message: "404", count: 2, apps: expect.stringMatching(/hifz\.example/), lastAt: clock.t, stack: "at x" },
    ]);
    expect(errors(7, true)).toHaveLength(2);
  });

  test("isLocalApp", () => {
    for (const a of ["localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]", "app.localhost", "localhost:5173"]) expect(isLocalApp(a), a).toBe(true);
    for (const a of ["tilawa.dev", "com.example.hifz", "@scope/app", "localhost.example.com", "node"]) expect(isLocalApp(a), a).toBe(false);
  });
});

describe("/admin/stats", () => {
  test("needs admin, then shows the table and the error groups (escaped)", async () => {
    const { api, page } = await setup();
    await post(api, batch({ app: "hifz.example", events: [{ type: "session_start", mode: "free" }, { type: "error", code: "E<x>", message: "<script>" }] }));
    const anon = await page.request("/");
    expect(anon.status).toBe(302);
    expect(anon.headers.get("location")).toBe("/admin/login");
    const res = await page.request("/?days=30", { headers: { authorization: "Bearer admin-test-token" } });
    expect(res.status).toBe(200);
    const html = await res.text();
    expect(html).toContain("hifz.example");
    expect(html).toContain('aria-current="page">30 days');
    expect(html).toContain("E&lt;x&gt;");
    expect(html).not.toContain("<script>");
  });
});
