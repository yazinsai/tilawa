// Notes readers write in the Tilawa app (Settings → Send feedback): POST /api/v1/feedback, and the /admin/feedback page.
// Stored in SQLite under the storage volume and kept. No IPs are stored: the per-IP rate limit is in memory only.
import { mkdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { Hono } from "hono";
import { bodyLimit } from "hono/body-limit";
import { escapeHtml, isAdmin, isStoredId } from "./auth.js";
import { ipHash } from "./help/ip.js";
import { freeBytes, tokenBucket } from "./help/v2.js";

export interface FeedbackConfig {
  dbPath: string;
  /** Notes per IP per hour. */
  perHour: number;
  /** Notes per hour from everyone together, so many IPs can't flood the disk. */
  globalPerHour: number;
  /** New notes get 507 below this much free disk. */
  minFreeBytes: number;
  now: () => number;
}

export function feedbackConfigFromEnv(env = process.env): FeedbackConfig {
  // STORAGE_DIR is the 0.x reports directory; its parent is the storage volume (as in telemetry.ts).
  const storage = env.STORAGE_DIR ? join(env.STORAGE_DIR, "..") : "./storage";
  return {
    dbPath: resolve(env.FEEDBACK_DB ?? join(storage, "feedback.db")),
    perHour: 20,
    globalPerHour: 500,
    minFreeBytes: Number(env.HELP_MIN_FREE_BYTES ?? 1024 ** 3),
    now: Date.now,
  };
}

export interface Feedback {
  /** Made by the app per note, so a retry updates the note instead of adding a second one. */
  id: string;
  message: string;
  appVersion: string;
  /** Such as "ios 27.2". */
  os: string;
  /** The app's language. */
  lang: string;
}

/** The app's text box stops at the same length. */
const MAX_MESSAGE = 4000;
const SHORT = /^[A-Za-z0-9 ._+-]{1,64}$/;

export function parseFeedback(body: unknown): { ok: true; feedback: Feedback } | { ok: false; field: string } {
  if (typeof body !== "object" || body === null) return { ok: false, field: "body" };
  const { id, message, appVersion, os, lang } = body as Record<string, unknown>;
  if (typeof id !== "string" || !isStoredId(id)) return { ok: false, field: "id" };
  if (typeof message !== "string" || !message.trim() || message.length > MAX_MESSAGE) return { ok: false, field: "message" };
  if (typeof appVersion !== "string" || !SHORT.test(appVersion)) return { ok: false, field: "appVersion" };
  if (typeof os !== "string" || !SHORT.test(os)) return { ok: false, field: "os" };
  if (typeof lang !== "string" || !SHORT.test(lang)) return { ok: false, field: "lang" };
  return { ok: true, feedback: { id, message: message.trim(), appVersion, os, lang } };
}

const PAGE_SIZE = 200;
type Stored = Feedback & { ts: number };

export function createFeedback(config: FeedbackConfig = feedbackConfigFromEnv()) {
  let db: DatabaseSync | null = null;
  const open = () => {
    if (!db) {
      mkdirSync(dirname(config.dbPath), { recursive: true });
      db = new DatabaseSync(config.dbPath);
      db.exec(`PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS feedback (
  id TEXT PRIMARY KEY, ts INTEGER NOT NULL, message TEXT NOT NULL, app_version TEXT NOT NULL, os TEXT NOT NULL, lang TEXT NOT NULL
);`);
    }
    return db;
  };

  const record = (f: Feedback) =>
    open()
      .prepare(
        "INSERT INTO feedback (id, ts, message, app_version, os, lang) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (id) DO UPDATE SET message = excluded.message",
      )
      .run(f.id, config.now(), f.message, f.appVersion, f.os, f.lang);
  /** Newest first. */
  const list = () =>
    open()
      .prepare("SELECT id, ts, message, app_version AS appVersion, os, lang FROM feedback ORDER BY ts DESC LIMIT ?")
      .all(PAGE_SIZE) as unknown as Stored[];

  const take = tokenBucket(config.perHour, config.now);
  const takeAll = tokenBucket(config.globalPerHour, config.now);
  const api = new Hono();
  api.post(
    "/",
    bodyLimit({ maxSize: 32 * 1024, onError: (c) => c.json({ error: "too_large" }, 413) }),
    async (c) => {
      const parsed = parseFeedback(await c.req.json().catch(() => null));
      if (!parsed.ok) return c.json({ error: "invalid", field: parsed.field }, 400);
      const wait = take(ipHash(c)) || takeAll("all");
      if (wait) return c.json({ error: "rate_limited" }, 429, { "Retry-After": String(wait) });
      if ((await freeBytes(dirname(config.dbPath))) < config.minFreeBytes) return c.json({ error: "storage_full" }, 507);
      record(parsed.feedback);
      return c.json({ id: parsed.feedback.id }, 201);
    },
  );

  const page = new Hono();
  page.get("/", (c) => (isAdmin(c) ? c.html(feedbackPage(list())) : c.redirect("/admin/login")));

  return { api, page, list };
}

function feedbackPage(notes: Stored[]): string {
  const items = notes
    .map(
      (n) => `<li><p dir="auto">${escapeHtml(n.message)}</p>
<small>${new Date(n.ts).toISOString().slice(0, 16).replace("T", " ")} UTC · ${escapeHtml(n.appVersion)} · ${escapeHtml(n.os)} · ${escapeHtml(n.lang)}</small></li>`,
    )
    .join("");
  return `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>App feedback</title>
<style>
body{font:15px/1.45 system-ui,sans-serif;background:#faf8f3;color:#2c2416;margin:0 auto;padding:16px;max-width:720px}
h1{font-size:1.15rem;margin:0 0 .75rem}
a{color:#8b6d3f;font-size:.85rem;font-weight:400}
ol{list-style:none;padding:0;margin:0;display:grid;gap:.5rem}
li{background:#fff;border:1px solid #ece5d8;border-radius:8px;padding:.6rem .75rem}
p{margin:0 0 .3rem;white-space:pre-wrap;overflow-wrap:anywhere}
small{color:#8a7e6b}
</style></head><body>
<h1>App feedback <a href="/admin">← Admin</a></h1>
${notes.length ? `<ol>${items}</ol>${notes.length === PAGE_SIZE ? `<p><small>The latest ${PAGE_SIZE}.</small></p>` : ""}` : "<p>No feedback yet.</p>"}
</body></html>`;
}
