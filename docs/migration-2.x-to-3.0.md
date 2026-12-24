# Upgrading from `@tilawa/core` 2.x to 3.0

`@tilawa/core` `3.0.0` ships **Tilawa v6 Lite**, an independently redesigned on-device acoustic stack that replaces all 1.x and 2.x models, alphabets, output heads, and confirmation gates.

## Summary of breaking changes

1. **Legacy model sets removed.**
   - `models: "v1"`, `models: "v2"`, and `models: "v3"` are removed from `createTilawa()` (and from Swift, Android, and Flutter options).
   - `MODEL_REGISTRY_V1`, `MODEL_REGISTRY_V2`, `createWordVerifier`, and `fetchWordVerifier` are removed.
   - `DEFAULTS.assetBase` changes from `https://tilawa.dev/v3/` to **`https://tilawa.dev/v6/`**.
2. **Single `lite` tier + mandatory verifier.**
   - Tilawa v6 ships one tier (`"lite"`): a 25.7 MB streaming model (`tilawa-v6-lite-int8@2`) paired with a mandatory 13.7 MB local acoustic verifier (`tilawa-v6-verifier-int8@2`), a 2.3 MB packed reference (`ref-v6-45.json`), and a calibrated logistic gate (41.7 MB total).
   - `wordVerifier: false` is removed; `tilawa.model.wordVerifier` is replaced by `tilawa.model.verifier`.
3. **New 45-token phoneme alphabet and reference (`ref-v6-45`).**
   - `assets/ref-v2.json` and `assets/ref-v3.json` are removed and replaced by **`@tilawa/core/assets/ref-v6-45.json`** (inventory `tilawa-hafs-v6-45`, 45 tokens).
   - `capabilities.referenceVersion` is now `"ref-v6-45"`.
   - `CheckerEvent.expected` and `CheckerEvent.observed` now use `tilawa-hafs-v6-45` symbols (Latin short/long vowels `a i u ā ī ū`, non-speech token `§`, heavy `ɫ ʀ`, concealed nasals `ŋ ɱ`, and qalqalah `Q T B J D`). Word indices (`{ surah, ayah, word }`) are unchanged.
   - `CheckerEvent.madd` (per-event harakat counts added in 2.5) is not populated by the v6 `3.0.0` runtime (the optional field remains in the TypeScript types for compatibility).
4. **Offline / custom `modelDir` layout.**
   - A local `modelDir` must include `manifest.json`, `model.onnx`, `verifier.onnx`, and `verifier-manifest.json` (plus optional `gate.json`).

## Updating your code

### Most apps (default hosted assets)

If you called `createTilawa()` without `models`, `tier: "full"`, or `wordVerifier`:

```ts
// Works unchanged in 3.0.0 (downloads from https://tilawa.dev/v6/ automatically)
const tilawa = await createTilawa({ onProgress });
```

### Apps that pinned `models`, `tier: "full"`, or `ref-v3.json`

```diff
- import ref from "@tilawa/core/assets/ref-v3.json" with { type: "json" };
+ import ref from "@tilawa/core/assets/ref-v6-45.json" with { type: "json" };

- const tilawa = await createTilawa({ models: "v3", tier: "full", reference: ref });
+ const tilawa = await createTilawa({ tier: "lite", reference: ref });
```

### Self-hosted mirrors

Rebuild your static asset tree with `--set v6`:

```bash
cd web/frontend
node scripts/prepare-assets.mjs --set v6 --models-dir <v6-models-dir> --out dist/v6
```

Point `assetBase` at your `/v6/` mirror.

## Accuracy expectations

Tilawa v6 Lite (`3.0.0`) is the first release on the independently redesigned v6 stack. Compared with the retired 2.5.x stack, v6 Lite currently catches fewer mistakes on real-learner declared clips (`42/70` vs `58/70` on `help-eval` at ~93% precision), while emitting fewer warnings on long continuous clean recitation (`juz-1-13`: `23` vs `35` on 2.5.1), reducing clean warnings on `qud-alignment`, and catching more mistakes on `qud-mistakes-v1` (`47/64` exact, `49/64` any class, 0 clean warnings). See [`docs/model-card.md`](model-card.md) for the full v6 evaluation table and known limits before upgrading.
