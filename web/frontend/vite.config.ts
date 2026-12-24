import { createReadStream, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defaultClientConditions, defineConfig, type Plugin } from "vite";

const root = path.dirname(fileURLToPath(import.meta.url));

/**
 * Dev server only: serve the prepared assets (`npm run assets:v6` → dist/v6, plus legacy `v3`/`v2`/`v1` if present)
 * at /v6/, /v3/, /v2/, and /v1/, as server/assets.ts does in production. `vite build` empties dist/, so prepare the assets after building.
 */
function sdkAssets(set: "v1" | "v2" | "v3" | "v6"): Plugin {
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
  const quranFont = /\/digital-khatt-v2-[\w-]+\.woff2$/;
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

export default defineConfig({
  plugins: [sdkAssets("v6"), sdkAssets("v3"), sdkAssets("v2"), sdkAssets("v1"), preloadFonts()],
  resolve: {
    // No alias: @tilawa/core and its subpaths resolve to the built package (file:../../packages/tilawa-core → dist).
    // packages/tilawa-core has its own dev copy of onnxruntime-web: use this app's.
    dedupe: ["onnxruntime-web"],
    // onnxruntime-web's non-bundled build: its .mjs/.wasm load from /v6/runtime/ort/<version>/ (the SDK's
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
