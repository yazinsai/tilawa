// SDK telemetry (docs/telemetry.md): POST /api/v1/telemetry from @tilawa/core, and the /admin/stats page.
// Stored in SQLite under the storage volume. No IPs are stored: the per-IP rate limit is in memory only.
import { mkdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { Hono } from "hono";
import { bodyLimit } from "hono/body-limit";
import { escapeHtml, isAdmin } from "./auth.js";
import { ipHash } from "./help/ip.js";
import { freeBytes, tokenBucket } from "./help/v2.js";

export interface TelemetryConfig {
  dbPath: string;
  /** Batches per IP per hour. */
  perHour: number;
  /** Rows per hour from everyone together, so many IPs can't flood the disk. */
  globalRowsPerHour: number;
  /** Rows older than this are deleted. */
  retentionMs: number;
  /** New rows get 507 below this much free disk. */
  minFreeBytes: number;
  now: () => number;
}

export function telemetryConfigFromEnv(env = process.env): TelemetryConfig {
  // STORAGE_DIR is the 0.x reports directory; its parent is the storage volume (as admin.ts reads diagnostics).
  const storage = env.STORAGE_DIR ? join(env.STORAGE_DIR, "..") : "./storage";
  return {
    dbPath: resolve(env.TELEMETRY_DB ?? join(storage, "telemetry.db")),
    perHour: Number(env.TELEMETRY_PER_HOUR ?? 600),
    // 10k rows (~5k sessions) an hour caps a week at ~1.7M rows, which /admin/stats scans in ~1s (0.7µs a row).
    globalRowsPerHour: Number(env.TELEMETRY_GLOBAL_ROWS_PER_HOUR ?? 10_000),
    retentionMs: Number(env.TELEMETRY_RETENTION_DAYS ?? 90) * 86_400_000,
    minFreeBytes: Number(env.TELEMETRY_MIN_FREE_BYTES ?? env.HELP_MIN_FREE_BYTES ?? 1024 ** 3),
    now: Date.now,
  };
}

type Mode = "free" | "memorization";
export interface TelemetryRow {
  installId: string;
  app: string;
  platform: string;
  sdk: string;
  model: string | null;
  type: "session_start" | "session_end" | "error";
  mode: Mode | null;
  durationMs: number | null;
  code: string | null;
  message: string | null;
  stack: string | null;
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const APP = /^[A-Za-z0-9@/._:~+-]{1,128}$/; // hostnames, bundle ids, npm names
const SHORT = /^[A-Za-z0-9._+-]{1,64}$/;
const PLATFORM = /^[a-z0-9-]{1,32}$/;
const MODES = new Set(["free", "memorization"]);
const MAX_EVENTS = 100;
const MAX_DURATION_MS = 86_400_000;
const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const str = (v: unknown, max: number): v is string => typeof v === "string" && v.length > 0 && v.length <= max;

/** Parses one SDK batch. Unknown event types are skipped (newer SDKs); malformed known ones reject the batch. */
export function parseTelemetry(body: unknown): { ok: true; rows: TelemetryRow[] } | { ok: false; error: string } {
  if (!isObj(body)) return { ok: false, error: "body" };
  const { installId, app, platform, sdkVersion, model, events } = body;
  if (typeof installId !== "string" || !UUID.test(installId)) return { ok: false, error: "installId" };
  if (typeof app !== "string" || !APP.test(app)) return { ok: false, error: "app" };
  if (typeof platform !== "string" || !PLATFORM.test(platform)) return { ok: false, error: "platform" };
  if (typeof sdkVersion !== "string" || !SHORT.test(sdkVersion)) return { ok: false, error: "sdkVersion" };
  let modelId: string | null = null;
  if (model !== null && model !== undefined) {
    if (!isObj(model) || typeof model.id !== "string" || !SHORT.test(model.id)) return { ok: false, error: "model" };
    if (model.version !== null && model.version !== undefined && (typeof model.version !== "string" || !SHORT.test(model.version)))
      return { ok: false, error: "model" };
    modelId = model.version ? `${model.id}@${model.version}` : model.id;
  }
  if (!Array.isArray(events) || events.length === 0 || events.length > MAX_EVENTS) return { ok: false, error: "events" };
  const base = { installId, app, platform, sdk: sdkVersion, model: modelId, mode: null, durationMs: null, code: null, message: null, stack: null };
  const rows: TelemetryRow[] = [];
  for (const e of events) {
    if (!isObj(e)) return { ok: false, error: "event" };
    if (e.type === "session_start" || e.type === "session_end") {
      if (typeof e.mode !== "string" || !MODES.has(e.mode)) return { ok: false, error: "event.mode" };
      if (e.type === "session_start") {
        rows.push({ ...base, type: e.type, mode: e.mode as Mode });
        continue;
      }
      const d = e.durationMs;
      if (typeof d !== "number" || !Number.isInteger(d) || d < 0 || d > MAX_DURATION_MS) return { ok: false, error: "event.durationMs" };
      rows.push({ ...base, type: e.type, mode: e.mode as Mode, durationMs: d });
    } else if (e.type === "error") {
      if (!str(e.code, 100) || typeof e.message !== "string" || e.message.length > 500) return { ok: false, error: "event.error" };
      if (e.stack !== undefined && (typeof e.stack !== "string" || e.stack.length > 2000)) return { ok: false, error: "event.stack" };
      rows.push({ ...base, type: "error", code: e.code, message: e.message, stack: e.stack ?? null });
    }
  }
  return { ok: true, rows };
}

/** Developers' own machines: kept, but out of the stats unless asked for. */
export const isLocalApp = (app: string) =>
  /^(?:localhost|127(?:\.\d{1,3}){3}|0\.0\.0\.0|\[?::1\]?)(?::\d+)?$/i.test(app) || /\.localhost(?::\d+)?$/i.test(app);

export interface AppStats {
  app: string;
  sessions: number;
  users: number;
  totalMs: number;
  medianMs: number | null;
  /** The median is of the latest `MEDIAN_SAMPLE` sessions only. */
  medianApprox: boolean;
  errors: number;
}
export interface Stats {
  /** The `TOP_APPS` apps with the most sessions. */
  apps: AppStats[];
  /** Every other app, summed; null when there are none. */
  others: { apps: number; sessions: number; totalMs: number; errors: number } | null;
  /** All apps; `users` counts each install once. */
  total: { sessions: number; users: number; totalMs: number; errors: number };
}
export interface ErrorGroup {
  code: string;
  message: string;
  count: number;
  /** One app that hit it (the first by name), and how many did. */
  app: string;
  appCount: number;
  lastAt: number;
  stack: string | null;
}

const TOP_APPS = 50;
const MEDIAN_SAMPLE = 1000;

const SCHEMA = `
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS events (
  ts INTEGER NOT NULL, local INTEGER NOT NULL, install_id TEXT NOT NULL, app TEXT NOT NULL, platform TEXT NOT NULL,
  sdk TEXT NOT NULL, model TEXT, type TEXT NOT NULL, mode TEXT, duration_ms INTEGER, code TEXT, message TEXT, stack TEXT
);
CREATE INDEX IF NOT EXISTS events_ts ON events (ts);
CREATE INDEX IF NOT EXISTS events_type_app_ts ON events (type, app, ts);`;

export function createTelemetry(config: TelemetryConfig = telemetryConfigFromEnv()) {
  let db: DatabaseSync | null = null;
  let prunedAt = -Infinity;
  // Opened on first use, so routes that never touch telemetry never create the file. Prunes on open, then hourly.
  const open = () => {
    if (!db) {
      mkdirSync(dirname(config.dbPath), { recursive: true });
      db = new DatabaseSync(config.dbPath);
      db.exec(SCHEMA);
    }
    const t = config.now();
    if (t - prunedAt >= 3_600_000) {
      prunedAt = t;
      db.prepare("DELETE FROM events WHERE ts < ?").run(t - config.retentionMs);
    }
    return db;
  };

  const record = (rows: TelemetryRow[]) => {
    const d = open();
    const insert = d.prepare(
      "INSERT INTO events (ts, local, install_id, app, platform, sdk, model, type, mode, duration_ms, code, message, stack) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
    );
    const ts = config.now();
    d.exec("BEGIN");
    try {
      for (const r of rows)
        insert.run(ts, isLocalApp(r.app) ? 1 : 0, r.installId, r.app, r.platform, r.sdk, r.model, r.type, r.mode, r.durationMs, r.code, r.message, r.stack);
      d.exec("COMMIT");
    } catch (e) {
      d.exec("ROLLBACK");
      throw e;
    }
  };

  // ponytail: one scan of the window per page view; a daily rollup table once real traffic nears the global cap.
  /**
   * Over the last `days`: the top apps by sessions (sessions, distinct installs, recitation time, median, errors), the
   * rest summed, and totals. All aggregated in SQL, so the reply stays small however many rows or apps there are.
   */
  const stats = (days: number, includeLocal = false): Stats => {
    const d = open();
    const args = [config.now() - days * 86_400_000, includeLocal ? 1 : 0] as const;
    const where = "ts >= ? AND (? OR local = 0)";
    const counts = "SUM(type = 'session_start') AS sessions, COUNT(DISTINCT install_id) AS users, COALESCE(SUM(duration_ms), 0) AS totalMs, SUM(type = 'error') AS errors";
    const top = d.prepare(`SELECT app, ${counts} FROM events WHERE ${where} GROUP BY app ORDER BY sessions DESC, users DESC, app LIMIT ?`)
      .all(...args, TOP_APPS) as Record<string, number | string>[];
    const all = d.prepare(`SELECT COUNT(DISTINCT app) AS apps, ${counts} FROM events WHERE ${where}`).get(...args) as Record<string, number | null>;
    const sample = d.prepare(
      `SELECT duration_ms AS ms FROM events WHERE type = 'session_end' AND app = ? AND ${where} ORDER BY ts DESC LIMIT ?`,
    );
    const apps = top.map((r): AppStats => {
      const lengths = (sample.all(r.app, ...args, MEDIAN_SAMPLE + 1) as { ms: number }[]).map((x) => x.ms);
      const medianApprox = lengths.length > MEDIAN_SAMPLE;
      return {
        app: String(r.app), sessions: Number(r.sessions), users: Number(r.users), totalMs: Number(r.totalMs),
        medianMs: median(lengths.slice(0, MEDIAN_SAMPLE)), medianApprox, errors: Number(r.errors),
      };
    });
    const total = { sessions: Number(all.sessions ?? 0), users: Number(all.users ?? 0), totalMs: Number(all.totalMs ?? 0), errors: Number(all.errors ?? 0) };
    const sum = (k: "sessions" | "totalMs" | "errors") => total[k] - apps.reduce((n, a) => n + a[k], 0);
    const rest = Number(all.apps ?? 0) - apps.length;
    return { apps, others: rest > 0 ? { apps: rest, sessions: sum("sessions"), totalMs: sum("totalMs"), errors: sum("errors") } : null, total };
  };

  const errors = (days: number, includeLocal = false, limit = 50): ErrorGroup[] => {
    const since = config.now() - days * 86_400_000;
    return open().prepare(
      `SELECT code, message, COUNT(*) AS count, MIN(app) AS app, COUNT(DISTINCT app) AS appCount, MAX(ts) AS lastAt, MAX(stack) AS stack
       FROM events WHERE type = 'error' AND ts >= ? AND (? OR local = 0)
       GROUP BY code, message ORDER BY count DESC, lastAt DESC LIMIT ?`,
    ).all(since, includeLocal ? 1 : 0, limit) as unknown as ErrorGroup[];
  };

  const take = tokenBucket(config.perHour, config.now);
  const takeRows = tokenBucket(config.globalRowsPerHour, config.now);
  const cors = { "Access-Control-Allow-Origin": "*", "Cache-Control": "no-store" };
  const api = new Hono();
  api.options("/", (c) =>
    c.body(null, 204, { ...cors, "Access-Control-Allow-Methods": "POST", "Access-Control-Allow-Headers": "Content-Type", "Access-Control-Max-Age": "86400" }),
  );
  api.post(
    "/",
    async (c, next) => {
      const wait = take(ipHash(c));
      if (wait) return c.json({ error: "rate_limited" }, 429, { ...cors, "Retry-After": String(wait) });
      await next();
    },
    bodyLimit({ maxSize: 64 * 1024, onError: (c) => c.json({ error: "too_large" }, 413, cors) }),
    async (c) => {
      let body: unknown;
      try {
        body = JSON.parse(await c.req.text()); // sent as text/plain, so browsers skip the CORS preflight
      } catch (err) {
        // A streamed body over the limit surfaces here, as in help/v2.ts.
        const e = err as { name?: string; cause?: { name?: string } };
        if (e?.name === "BodyLimitError" || e?.cause?.name === "BodyLimitError") return c.json({ error: "too_large" }, 413, cors);
        return c.json({ error: "invalid", field: "json" }, 400, cors);
      }
      const parsed = parseTelemetry(body);
      if (!parsed.ok) return c.json({ error: "invalid", field: parsed.error }, 400, cors);
      if (!parsed.rows.length) return c.body(null, 204, cors);
      if ((await freeBytes(dirname(config.dbPath))) < config.minFreeBytes) return c.json({ error: "storage_full" }, 507, cors);
      const wait = takeRows("all", parsed.rows.length);
      if (wait) return c.json({ error: "rate_limited" }, 429, { ...cors, "Retry-After": String(wait) });
      record(parsed.rows);
      return c.body(null, 204, cors);
    },
  );

  const page = new Hono();
  page.get("/", (c) => {
    if (!isAdmin(c)) return c.redirect("/admin/login");
    const days = c.req.query("days") === "30" ? 30 : 7;
    const local = c.req.query("local") === "1";
    return c.html(statsPage(days, local, stats(days, local), errors(days, local), config.now()));
  });

  return { api, page, stats, errors, record, config };
}

function median(values: number[]): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const m = sorted.length >> 1;
  return sorted.length % 2 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2;
}

const minutes = (ms: number | null) => (ms === null ? "–" : ms < 600_000 ? (ms / 60_000).toFixed(1) : Math.round(ms / 60_000).toLocaleString("en"));
const num = (n: number) => n.toLocaleString("en");

function ago(ms: number): string {
  const m = Math.round(ms / 60_000);
  if (m < 60) return `${m}m ago`;
  const h = Math.round(m / 60);
  return h < 48 ? `${h}h ago` : `${Math.round(h / 24)}d ago`;
}

function statsPage(days: number, local: boolean, { apps, others, total }: Stats, errs: ErrorGroup[], now: number): string {
  const q = (d: number, l: boolean) => `/admin/stats?days=${d}${l ? "&local=1" : ""}`;
  const approx = `title="Median of the latest ${num(MEDIAN_SAMPLE)} sessions"`;
  const body = apps
    .map(
      (a) => `<tbody><tr class="app"><th colspan="6" scope="rowgroup">${escapeHtml(a.app)}</th></tr>
<tr><td>${num(a.sessions)}</td><td>${num(a.users)}</td><td>${a.users ? (a.sessions / a.users).toFixed(1) : "–"}</td><td>${minutes(a.totalMs)}</td><td${a.medianApprox ? ` ${approx}>≈` : ">"}${minutes(a.medianMs)}</td><td class="${a.errors ? "bad" : ""}">${num(a.errors)}</td></tr></tbody>`,
    )
    .join("") + (others
      ? `<tbody><tr class="app"><th colspan="6" scope="rowgroup" class="muted">${num(others.apps)} more apps</th></tr>
<tr><td>${num(others.sessions)}</td><td>–</td><td>–</td><td>${minutes(others.totalMs)}</td><td>–</td><td class="${others.errors ? "bad" : ""}">${num(others.errors)}</td></tr></tbody>`
      : "");
  const errList = errs
    .map(
      (e) => `<li><div class="err"><b>${num(e.count)}×</b> <code>${escapeHtml(e.code)}</code> <span class="muted">${escapeHtml(ago(now - e.lastAt))} · ${escapeHtml(e.app)}${e.appCount > 1 ? ` +${num(e.appCount - 1)} more` : ""}</span></div>
<div class="msg">${escapeHtml(e.message)}</div>${e.stack ? `<details><summary>stack</summary><pre>${escapeHtml(e.stack)}</pre></details>` : ""}</li>`,
    )
    .join("");
  return `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SDK usage</title>
<style>
:root{--ink:#2c2416;--muted:#8a7e6b;--line:#ece5d8;--bg:#faf8f3;--card:#fff;--accent:#8b6d3f;--bad:#9b2c2c}
*{box-sizing:border-box}
body{font:14px/1.4 system-ui,sans-serif;background:var(--bg);color:var(--ink);margin:0 auto;padding:16px;max-width:860px}
h1{font-size:1.15rem;margin:0}
h2{font-size:1rem;margin:1.5rem 0 .5rem}
header{display:flex;flex-wrap:wrap;align-items:baseline;gap:.25rem .75rem;margin-bottom:.75rem}
nav{display:flex;gap:.35rem;flex-wrap:wrap}
nav a{padding:.2rem .55rem;border:1px solid var(--line);border-radius:999px;color:var(--ink);text-decoration:none;font-size:.85rem;background:var(--card)}
nav a[aria-current]{background:var(--ink);border-color:var(--ink);color:#fff}
.totals{display:grid;grid-template-columns:repeat(4,1fr);gap:.5rem;margin:.5rem 0 1rem}
.totals div{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.45rem .6rem}
.totals b{display:block;font-size:1.15rem;font-variant-numeric:tabular-nums}
.totals span,.muted{color:var(--muted);font-size:.8rem}
table{width:100%;table-layout:fixed;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
thead th{font-size:.68rem;text-transform:uppercase;color:var(--muted);font-weight:600;padding:.4rem .4rem;text-align:right;background:#f5f0e8}
td{padding:.1rem .4rem .45rem;text-align:right;font-variant-numeric:tabular-nums}
tr.app th{text-align:left;padding:.45rem .4rem 0;font-weight:600;word-break:break-all;border-top:1px solid var(--line)}
tbody:first-of-type tr.app th{border-top:0}
td.bad{color:var(--bad);font-weight:600}
.empty{color:var(--muted);padding:1rem 0}
ol{list-style:none;padding:0;margin:0;display:grid;gap:.5rem}
li{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.5rem .6rem}
code{font-size:.85em;background:#f5f0e8;padding:0 .25rem;border-radius:4px;word-break:break-all}
.msg{margin-top:.2rem;word-break:break-word}
details{margin-top:.3rem}summary{cursor:pointer;color:var(--muted);font-size:.8rem}
pre{white-space:pre-wrap;word-break:break-all;font-size:.75rem;margin:.3rem 0 0;color:var(--muted)}
a.back{color:var(--accent);font-size:.85rem}
</style></head><body>
<header><h1>SDK usage</h1><a class="back" href="/admin">← Admin</a></header>
<nav aria-label="Period and filter">
<a href="${q(7, local)}"${days === 7 ? ' aria-current="page"' : ""}>7 days</a>
<a href="${q(30, local)}"${days === 30 ? ' aria-current="page"' : ""}>30 days</a>
<a href="${q(days, !local)}"${local ? ' aria-current="true"' : ""}>${local ? "Hide localhost" : "Show localhost"}</a>
</nav>
<div class="totals">
<div><b>${num(total.sessions)}</b><span>sessions</span></div>
<div><b>${num(total.users)}</b><span>users</span></div>
<div><b>${minutes(total.totalMs)}</b><span>minutes</span></div>
<div><b>${num(total.errors)}</b><span>errors</span></div>
</div>
${apps.length ? `<table>
<thead><tr><th scope="col" title="Sessions started">Sess</th><th scope="col" title="Unique anonymous installs">Users</th><th scope="col" title="Sessions per user">Per user</th><th scope="col" title="Total recitation minutes">Min</th><th scope="col" title="Median session minutes">Median</th><th scope="col" title="Error events">Errors</th></tr></thead>
${body}
</table>${apps.some((a) => a.medianApprox) ? `<p class="muted">≈ median of the latest ${num(MEDIAN_SAMPLE)} sessions.</p>` : ""}` : `<p class="empty">No sessions in the last ${days} days.</p>`}
<h2>Recent errors</h2>
${errs.length ? `<ol>${errList}</ol>` : `<p class="empty">No errors in the last ${days} days.</p>`}
</body></html>`;
}
