import { afterAll, describe, expect, test } from "vitest";
import { randomUUID } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

process.env.HELP_ADMIN_TOKEN = "admin-test-token";
const { createFeedback } = await import("../server/feedback");

const roots: string[] = [];
afterAll(() => Promise.all(roots.map((r) => rm(r, { recursive: true, force: true }))));

async function setup(patch: Partial<NonNullable<Parameters<typeof createFeedback>[0]>> = {}) {
  const root = await mkdtemp(join(tmpdir(), "tilawa-feedback-"));
  roots.push(root);
  return createFeedback({ dbPath: join(root, "feedback.db"), perHour: 100, globalPerHour: 1000, minFreeBytes: 0, now: () => Date.parse("2026-12-24T12:00:00Z"), ...patch });
}
const note = (patch: Record<string, unknown> = {}) => ({ id: randomUUID(), message: "The page turns too early", appVersion: "1.2.9", os: "ios 27.2", lang: "en", ...patch });
const post = (api: { request: Function }, body: unknown, ip = "1.1.1.1") =>
  api.request("/", { method: "POST", body: typeof body === "string" ? body : JSON.stringify(body), headers: { "content-type": "application/json", "cf-connecting-ip": ip } });
const admin = { headers: { authorization: "Bearer admin-test-token" } };

describe("app feedback", () => {
  test("a note is stored and shown to an admin, escaped; nobody else can read it", async () => {
    const { api, page } = await setup();
    expect((await post(api, note({ message: "خط أكبر <script>" }))).status).toBe(201);
    const html = await (await page.request("/", admin)).text();
    expect(html).toContain("خط أكبر &lt;script&gt;");
    expect(html).toContain("1.2.9 · ios 27.2 · en");
    const anon = await page.request("/");
    expect(anon.status).toBe(302);
    expect((await api.request("/")).status).toBe(404);
  });

  test("a retry of the same note keeps one copy, with the latest wording", async () => {
    const { api, list } = await setup();
    const n = note();
    await post(api, n);
    expect((await post(api, { ...n, message: "Edited" })).status).toBe(201);
    expect(list().map((x) => x.message)).toEqual(["Edited"]);
  });

  test("rejects what the app would never send", async () => {
    const { api, list } = await setup();
    const bad: [unknown, string][] = [
      ["not json", "body"],
      [note({ id: "x" }), "id"],
      [note({ message: "  " }), "message"],
      [note({ message: "x".repeat(4001) }), "message"],
      [note({ appVersion: undefined }), "appVersion"],
      [note({ os: "<b>" }), "os"],
      [note({ lang: 1 }), "lang"],
    ];
    for (const [body, field] of bad) {
      const res = await post(api, body);
      expect(res.status, field).toBe(400);
      expect(await res.json()).toEqual({ error: "invalid", field });
    }
    expect((await post(api, "x".repeat(33 * 1024))).status).toBe(413);
    expect(list()).toEqual([]);
  });

  test("limits each sender, and everyone together", async () => {
    const { api } = await setup({ perHour: 1, globalPerHour: 2 });
    expect((await post(api, note(), "1.1.1.1")).status).toBe(201);
    expect((await post(api, note(), "1.1.1.1")).status).toBe(429);
    expect((await post(api, note(), "2.2.2.2")).status).toBe(201);
    expect((await post(api, note(), "3.3.3.3")).status).toBe(429);
  });
});
