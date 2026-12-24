import { serveStatic } from "@hono/node-server/serve-static";
import { Hono } from "hono";
import { compress } from "hono/compress";
import { adminApp } from "./admin.js";
import { createBlog } from "./blog.js";
import { createApps } from "./apps.js";
import { createAppLanding } from "./app-landing.js";
import { createAssets } from "./assets.js";
import { diagnosticsApp } from "./diagnostics.js";
import { createFeedback, feedbackConfigFromEnv } from "./feedback.js";
import { helpApi } from "./help/index.js";
import { createLegal } from "./legal.js";
import { configFromEnv, createHelpV2 } from "./help/v2.js";
import { reportsApp } from "./reports.js";
import { createTelemetry, telemetryConfigFromEnv } from "./telemetry.js";

// Stored user data and admin pages: never cached, never embeddable cross-origin.
const DATA_PATH = /^\/(?:api\/(?:reports|diagnostics|v1\/feedback)|admin|help\/api)(?:\/|$)/;
const isHelp = (path: string) => path === "/help" || path.startsWith("/help/");
// The hero's data and fonts: they change only with a deploy, so a day fresh and a week to revalidate in the background.
const HERO_DATA = /^\/(?:mushaf\.json|field\.json|quran-text\.txt|quran\.json|fonts\/)/;

export function createApp(env = process.env) {
  const app = new Hono();
  const helpV2 = createHelpV2(configFromEnv(env));
  const telemetry = createTelemetry(telemetryConfigFromEnv(env));
  const feedback = createFeedback(feedbackConfigFromEnv(env));

  // Text responses go out compressed. The SDK assets (byte ranges, set headers) go as they are.
  const gzip = compress();
  app.use("*", (c, next) => (/^\/v\d+\//.test(c.req.path) ? next() : gzip(c, next)));

  app.use("*", async (c, next) => {
    await next();
    const path = c.req.path;
    c.header("X-Content-Type-Options", "nosniff");
    if (/^\/v\d+\//.test(path)) return; // assets set their own cache/CORP/CORS headers
    const data = DATA_PATH.test(path);
    if (data) {
      c.header("Cache-Control", "no-store");
      c.header("Cross-Origin-Resource-Policy", "same-origin");
    }
    if (path === "/blog" || path.startsWith("/blog/")) {
      // No COEP: posts embed images from RankFirst's CDN.
      c.header("Cache-Control", "public, max-age=300");
      return;
    }
    if (isHelp(path)) {
      if (!data) c.header("Cache-Control", "no-cache");
      // Opt-in cross-origin isolation for /help (the V1 SDK runs inference there).
      // /help self-hosts its fonts and bundles the SDK (dist/help + dist/assets), so
      // COEP require-corp has nothing cross-origin to block.
      if (env.HELP_ISOLATION === "1") {
        c.header("Cross-Origin-Opener-Policy", "same-origin");
        c.header("Cross-Origin-Embedder-Policy", "require-corp");
      }
      return;
    }
    // COOP/COEP for SharedArrayBuffer on the demo.
    c.header("Cross-Origin-Opener-Policy", "same-origin");
    c.header("Cross-Origin-Embedder-Policy", "require-corp");
    if (path === "/sw.js" || path === "/index.html" || path === "/" || path === "/ar/") {
      c.header("Cache-Control", "no-cache, no-store, must-revalidate");
    } else if (path.startsWith("/assets/")) {
      c.header("Cache-Control", "public, max-age=31536000, immutable");
    } else if (HERO_DATA.test(path)) {
      c.header("Cache-Control", "public, max-age=86400, stale-while-revalidate=604800");
    }
  });

  app.get("/api/health", (c) => c.json({ ok: true }));

  // Cache-bust endpoint to clear stale service workers
  app.get("/api/clear-cache", (c) => {
    c.header("Clear-Site-Data", '"cache", "storage"');
    return c.json({ cleared: true });
  });

  app.route("/api/reports", reportsApp);
  app.route("/api/diagnostics", diagnosticsApp);
  app.route("/api/v1/telemetry", telemetry.api);
  app.route("/admin/stats", telemetry.page);
  app.route("/api/v1/feedback", feedback.api);
  app.route("/admin/feedback", feedback.page);
  app.route("/admin", adminApp);

  // Immutable SDK assets (models / reference / runtime): /v6/ is the 3.0 set the demo uses.
  app.route("/v1", createAssets(env.ASSETS_V1_DIR ?? "./dist/v1"));
  app.route("/v2", createAssets(env.ASSETS_V2_DIR ?? "./dist/v2"));
  app.route("/v3", createAssets(env.ASSETS_V3_DIR ?? "./dist/v3"));
  app.route("/v6", createAssets(env.ASSETS_V6_DIR ?? "./dist/v6"));

  // Mistake-recording site: static page in dist/help, API here. v2 first.
  app.route("/help/api/v2", helpV2.app);
  app.route("/help/api", helpApi);
  // The Arabic home page.
  app.get("/ar", (c) => c.redirect("/ar/", 301));
  app.get("/ar/", serveStatic({ root: "./dist", path: "ar/index.html" }));

  app.get("/help", (c) => c.redirect("/help/", 301));
  app.get("/help/", serveStatic({ root: "./dist", path: "help/index.html" }));

  app.route("/", createLegal());
  app.route("/", createApps());
  app.route("/", createAppLanding());
  app.route("/", createBlog({ apiKey: env.RANKFIRST_API_KEY, webhookSecret: env.RANKFIRST_WEBHOOK_SECRET, apiUrl: env.RANKFIRST_API_URL }));

  // Serve static files from Vite build
  app.use("/*", serveStatic({ root: "./dist" }));

  // SPA fallback
  app.get("/*", serveStatic({ root: "./dist", path: "index.html" }));

  return { app, helpV2, telemetry };
}
