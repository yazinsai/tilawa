#!/usr/bin/env node
/**
 * Builds `@tilawa/core/web`, with `@tilawa/core/report`'s recorder and upload, as one ES module with onnxruntime-web
 * inside, for a page with no bundler: the Flutter plugin's web host imports it (`packages/tilawa-flutter/assets/tilawa-web.js`).
 * ONNX Runtime's WASM files still load from `assetBase` (`https://tilawa.dev/v2/runtime/ort/<version>/` by default), as for every web app.
 */
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const options = {
  // `@tilawa/core/web` and the reporting functions the plugin's web host calls.
  stdin: {
    contents: 'export * from "./web.js"; export { createRecorder, decodeReport, encodeReport, sendReport } from "./report/index.js";',
    resolveDir: fileURLToPath(new URL("../src", import.meta.url)),
    loader: "ts",
  },
  bundle: true,
  format: "esm",
  platform: "browser",
  target: "es2022",
  minify: true,
  logLevel: "warning",
};

/** The bundle's source, built in memory (tests). */
export async function bundle() {
  const { outputFiles } = await build({ ...options, write: false });
  return outputFiles[0].text;
}

if (process.argv[1] === fileURLToPath(import.meta.url))
  await build({ ...options, outfile: fileURLToPath(new URL("../../tilawa-flutter/assets/tilawa-web.js", import.meta.url)) });
