// Builds assets/mushaf/mushaf.html: the demo's mushaf (web/frontend/src) and mushaf/bridge.ts bundled into one
// self-contained page, with its data and the Amiri Quran font inlined, for the app's WebView.
import { build } from "esbuild";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const app = join(here, "../..");
const site = join(app, "../web/frontend");
const require = createRequire(import.meta.url);

const out = await build({
  entryPoints: [join(here, "bridge.ts")],
  bundle: true,
  format: "iife",
  target: "chrome100",
  minify: true,
  write: false,
  outdir: "out",
  logLevel: "warning",
  // The demo's worker is found through import.meta.url, which an inline script hasn't got: the mushaf draws its pages
  // on the main thread instead (its own fallback).
  logOverride: { "empty-import-meta": "silent" },
});
const js = out.outputFiles.find((f) => f.path.endsWith(".js")).text;
const css = out.outputFiles.find((f) => f.path.endsWith(".css"))?.text ?? "";

const font = readFileSync(require.resolve("@fontsource/amiri-quran/files/amiri-quran-arabic-400-normal.woff2")).toString("base64");
// Inside <script> elements: nothing may close them early.
const safe = (s) => s.replace(/<\/script/gi, "<\\/script");
const parts = {
  FONT: font,
  CSS: css,
  MUSHAF: safe(readFileSync(join(site, "public/mushaf.json"), "utf8")),
  FIELD: safe(readFileSync(join(site, "public/field.json"), "utf8")),
  TEXT: safe(readFileSync(join(site, "public/quran-text.txt"), "utf8")),
  JS: safe(js),
};
let html = readFileSync(join(here, "shell.html"), "utf8");
for (const [k, v] of Object.entries(parts)) html = html.replace(`/*${k}*/`, () => v);


writeFileSync(join(here, "mushaf.html"), html);
console.log(`mushaf.html: ${(html.length / 1e6).toFixed(2)} MB`);
