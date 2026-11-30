# Tilawa web frontend (tilawa.dev)

Vanilla TypeScript + Vite 7, served by a small Hono server (`server/`).

- `/` is the demo (`index.html`, `src/`). It runs `@tilawa/core/web` with no options except a same-origin `assetBase`: one Start button, free recitation, the current ayah and word, and confirmed memorization mistakes as notes. "Practise a passage" starts a declared-passage session.
- `/help` is the mistake-recording site (`help/`).
- `/v2/*` serves the immutable SDK 2.x assets the demo uses (models, reference, onnxruntime-web runtime) from `ASSETS_V2_DIR` (default `dist/v2`). `/v1/*` serves the SDK 1.0 assets from `ASSETS_V1_DIR` (default `dist/v1`) for apps on `models: "v1"`.

`@tilawa/core` is a `file:../../packages/tilawa-core` dependency, so the demo uses the built package. Build it first.

```bash
(cd ../../packages/tilawa-core && npm ci && npm run build)
npm ci
npm run build                 # tsc + vite build: / and /help (BUILD_ONLY=help for just /help)
npm run assets:v2 -- --models-dir <exports>   # dist/v2, after the build (vite empties dist/); assets:v1 for dist/v1
npm run build:server && npm start             # http://localhost:5000
npm run dev                   # vite dev server; serves dist/v2 at /v2 (and dist/v1 at /v1) too
```

## /v2 and /v1 assets

`scripts/prepare-assets.mjs --set v2` (the default) writes `models/<id>/<version>/{model.onnx,manifest.json}` for every tier in `packages/tilawa-core/src/models-v2.json`, `reference/ref-v3.json`, `runtime/ort/<version>/` (the onnxruntime-web files `@tilawa/core/web` loads, for the version in `package-lock.json`) and `manifest.json` (path, bytes, sha256 of each). `--set v1` writes the same layout for `packages/tilawa-core/src/runtime/models-v1.json` and `reference/ref-v2.json` into `dist/v1`. Models come from `--models-dir` (`<id>/<version>/model.onnx` or `<id>-<suffix>/model.onnx`, e.g. `spliced-clean-int8/`) or `--models-url` (a mirror of the set's layout, or a template with `{id}` and `{version}`). Each is checked against the registry's sha256. Existing files are never overwritten with different bytes.

The demo bundles onnxruntime-web's non-inlined build, so its `.mjs`/`.wasm` load only from `/v2/runtime/ort/<version>/`. Keep one onnxruntime-web version (`package.json` pins it) so the bundle and that folder agree.

## Tests

```bash
npx vitest run                # deterministic: server, /help, demo helpers, asset script, old-client cleanup
TILAWA_MODELS_DIR=<exports> npx playwright test   # opt-in end to end (see playwright.config.ts)
```

The Playwright test builds everything, prepares `dist/v2`, starts the built server and recites `e2e/fixtures/multi_036_001_005.wav` (Yā-Sīn 36:1–5) into Chromium's fake microphone. Screenshots go to `test/demo-screens/`.

## Old clients

Browsers that ran the 0.x demo have a ~66 MB model in the IndexedDB database `tarteel-models`, and possibly a service worker. `src/migrate.ts` deletes that database, unregisters service workers and drops every Cache API cache except the SDK's `tilawa-models`. `public/sw.js` is the old service worker's kill switch. The 0.x `/api/reports` and `/api/diagnostics` upload routes are retired (they took anonymous uploads); their stored data stays readable by admins.
