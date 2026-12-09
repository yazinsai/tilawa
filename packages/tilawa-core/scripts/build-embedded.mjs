#!/usr/bin/env node
/** Builds `dist/embedded/tilawa-embedded.js`: the engine as one script for a native app's JS engine (ADR 0002). */
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const options = {
  entryPoints: [fileURLToPath(new URL("../src/embedded.ts", import.meta.url))],
  bundle: true,
  // A classic script defining the global `Tilawa`: no imports, no Node or DOM APIs.
  format: "iife",
  globalName: "Tilawa",
  platform: "neutral",
  // JavaScriptCore from iOS 15.4 (the engine calls `Array.prototype.at`), QuickJS.
  target: ["es2022", "safari15"],
  logLevel: "warning",
};

/** The bundle's source, built in memory (tests). */
export async function bundle() {
  const { outputFiles } = await build({ ...options, write: false });
  return outputFiles[0].text;
}

if (process.argv[1] === fileURLToPath(import.meta.url))
  await build({ ...options, outfile: fileURLToPath(new URL("../dist/embedded/tilawa-embedded.js", import.meta.url)) });
