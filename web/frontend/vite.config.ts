import { createReadStream, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defaultClientConditions, defineConfig, type Plugin } from "vite";

const root = path.dirname(fileURLToPath(import.meta.url));

/**
 * Dev server only: serve the prepared assets (`npm run assets:v2` → dist/v2, `assets:v1` → dist/v1) at /v2/ and /v1/,
 * as server/assets.ts does in production. `vite build` empties dist/, so prepare the assets after building.
 */
function sdkAssets(set: "v1" | "v2"): Plugin {
  const dir = path.resolve(root, process.env[`ASSETS_${set.toUpperCase()}_DIR`] ?? `dist/${set}`);
  return {
    name: `tilawa-${set}-assets`,
    apply: "serve",
    configureServer(server) {
      server.middlewares.use(`/${set}`, (req, res, next) => {
        const file = path.resolve(dir, decodeURIComponent((req.url ?? "/").split("?")[0]).replace(/^\/+/, ""));
        if (!file.startsWith(dir + path.sep)) return next();
        let size: number;
        try {
          const s = statSync(file);
          if (!s.isFile()) return next();
          size = s.size;
        } catch {
          return next();
        }
        const type = file.endsWith(".wasm") ? "application/wasm" : file.endsWith(".mjs") ? "text/javascript" : file.endsWith(".json") ? "application/json" : "application/octet-stream";
        res.setHeader("Content-Type", type);
        res.setHeader("Content-Length", String(size));
        res.setHeader("Cross-Origin-Resource-Policy", "cross-origin");
        createReadStream(file).pipe(res);
      });
    },
  };
}

/**
 * Build only: the home pages preload the Quran font the mushaf canvas paints with, so it downloads beside the
 * JavaScript instead of waiting for CSS. The hashed filename comes from the emitted bundle.
 */
function preloadFonts(): Plugin {
  const pages = ["/index.html", "/ar/index.html"];
  const quranFont = /\/amiri-quran-arabic-400-normal-[\w-]+\.woff2$/;
  return {
    name: "tilawa-preload-fonts",
    apply: "build",
    transformIndexHtml: {
      order: "post",
      handler(_, { path: page, bundle }) {
        if (!pages.includes(page)) return [];
        const asset = Object.keys(bundle ?? {}).find((f) => quranFont.test(`/${f}`));
        return asset ? [{ tag: "link", attrs: { rel: "preload", href: `/${asset}`, as: "font", type: "font/woff2", crossorigin: "" }, injectTo: "head" as const }] : [];
      },
    },
  };
}

/** Dev server only: answer GET /api/transliteration/:surah from the same module the production server uses. */
function transliterationRoute(): Plugin {
  return {
    name: "tilawa-transliteration",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use("/api/transliteration", async (req, res, next) => {
        const m = /^\/([^/?]+)\/?(?:\?.*)?$/.exec(req.url ?? "");
        if (!m || req.method !== "GET") return next();
        const { transliterationReply } = await server.ssrLoadModule("/server/transliteration.ts");
        const r = transliterationReply(decodeURIComponent(m[1]), req.headers["if-none-match"]);
        res.statusCode = r.status;
        for (const [k, v] of Object.entries(r.headers)) res.setHeader(k, v as string);
        res.end(r.body);
      });
    },
  };
}

export default defineConfig({
  plugins: [sdkAssets("v2"), sdkAssets("v1"), preloadFonts(), transliterationRoute()],
  resolve: {
    // No alias: @tilawa/core and its subpaths resolve to the built package (file:../../packages/tilawa-core → dist).
    // packages/tilawa-core has its own dev copy of onnxruntime-web: use this app's.
    dedupe: ["onnxruntime-web"],
    // onnxruntime-web's non-bundled build: its .mjs/.wasm load from /v2/runtime/ort/<version>/ (the SDK's
    // wasmPaths) instead of being inlined into our bundle and copied into dist/assets.
    conditions: ["onnxruntime-web-use-extern-wasm", ...defaultClientConditions],
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  server: {
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
  build: {
    rollupOptions: {
      // BUILD_ONLY=help builds just /help.
      input:
        process.env.BUILD_ONLY === "help"
          ? { help: path.join(root, "help/index.html") }
          : { main: path.join(root, "index.html"), ar: path.join(root, "ar/index.html"), help: path.join(root, "help/index.html") },
    },
  },
});
