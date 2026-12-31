# Web demo

A small page that follows free recitation with `@tilawa/core/web`: Start, the current ayah and word, and confirmed mistakes (with a beep, if you tick it). It is the SDK's end-to-end check. The full demo is at [tilawa.dev](https://tilawa.dev).

```bash
(cd ../../packages/tilawa-core && npm ci && npm run build)   # the demo uses the built package
npm ci
npm run build
npm run assets -- --models-url 'https://github.com/yazinsai/tilawa/releases/download/models-v6/{id}-{version}.onnx'
npm run preview                                              # http://localhost:4173
npx vitest run
TILAWA_MODELS_DIR=<models> npx playwright test               # recites e2e/fixtures/multi_036_001_005.wav into it
```

`scripts/prepare-assets.mjs` builds the `/v6/` folder (models, reference, onnxruntime-web files) into `dist/v6`, and checks every model against the SDK's sha256. Use it to [host the assets yourself](../../docs/self-hosting.md). Run it after `npm run build`, which empties `dist/`.
