# Upgrading from 1.0 to 2.0

2.0 ships the Tilawa v2 engine and makes the v2 models the default. The session API and the event schema (`v: 1`) are unchanged, so most apps upgrade by bumping the version. What changes is which files load.

| | 1.0 | 2.0 |
|---|---|---|
| `full` model | `spliced-clean@1-int8`, 67,759,744 bytes | `tilawa-v2-full-c16-l128-int8@1`, 67,805,289 bytes |
| `lite` model | `spliced-clean-lite@1-int8`, 24,650,054 bytes | `tilawa-v2-lite-c16-l128-int8@1`, 24,684,101 bytes |
| Reference | `ref-v2.json`, 4,749,281 bytes | `ref-v3.json`, 8,517,218 bytes |
| Default `assetBase` | `https://tilawa.dev/v1/` | `https://tilawa.dev/v2/` |
| `MODEL_REGISTRY` | the 1.0 tiers | the v2 tiers (the 1.0 tiers are `MODEL_REGISTRY_V1`) |
| `REFERENCE` | `ref-v2` | `ref-v3` (`REFERENCES` maps each model inventory to its reference) |

`tier: "auto"` picks between `full` and `lite` by the same rules as before. `ref-v3` splits the Quran into the same words as `ref-v2`, so `WordRef`s (`{ surah, ayah, word }`) and saved positions stay valid.

## Apps that pass nothing

`createTilawa()` downloads the v2 model and `ref-v3.json` from `https://tilawa.dev/v2/` on first load and caches them. The SDK doesn't delete the cached 1.0 files. To free that space, delete their keys from your `storage`, or on the web clear the cache once (`await caches.delete("tilawa-models")`) before the first 2.0 load.

The `capabilities` event now reports the v2 model id and `referenceVersion: "ref-v3"`. If your app or reports compare these to fixed values, update them.

Two optional event fields are new: `position.hypotheses` (the competing places while the tracker is `ambiguous`) and `checker.occurrence` (which recitation of a repeated word a decision belongs to). Apps that ignore unknown fields need no change.

## Self-hosters

Mirror `https://tilawa.dev/v2/` and point `assetBase` at it. The layout mirrors `/v1/`: `models/<id>/<version>/`, `reference/ref-v3.json`, `runtime/ort/<version>/` and `manifest.json`. The mirror script in [self-hosting](self-hosting.md#mirror-tilawadevv2) works with `source` set to the `/v2/` URL. A `/v1/` mirror with the default options fails to load, because the v2 files aren't there.

## Offline apps

An offline `reference` must match the model:

- v2 models (the default): `import reference from "@tilawa/core/assets/ref-v3.json"`
- 1.0 models: `@tilawa/core/assets/ref-v2.json`

If you load the model yourself, `loadWebModel`, `loadNodeTier` and `loadNativeModel` now default to the v2 tiers (`MODEL_REGISTRY`). Pass `registry: withBase(MODEL_REGISTRY_V1, base)` to load a 1.0 tier. When you pass `model` (or `modelDir` on Node) without `reference`, `createTilawa` picks the reference from the model's manifest, so a 1.0 model still gets `ref-v2`.

## Staying on the 1.0 models

```ts
const tilawa = await createTilawa({ models: "v1" });
```

This loads `spliced-clean` and `ref-v2` from `https://tilawa.dev/v1/`, which stays up. A `/v1/` mirror keeps working with `models: "v1"` and your `assetBase`. Or pin `@tilawa/core@1.0.0-rc.1`.
