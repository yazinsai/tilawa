import { defaultClientConditions, defineConfig } from "vite";

// SharedArrayBuffer, so threaded WASM, needs a cross-origin isolated page.
const headers = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  resolve: {
    // packages/tilawa-core has its own dev copy of onnxruntime-web: use this app's.
    dedupe: ["onnxruntime-web"],
    // onnxruntime-web's non-bundled build: its .mjs/.wasm load from /v6/runtime/ort/<version>/ (the SDK's
    // wasmPaths) instead of being inlined into our bundle and copied into dist/assets.
    conditions: ["onnxruntime-web-use-extern-wasm", ...defaultClientConditions],
  },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  preview: { headers },
});
