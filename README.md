# Tilawa

> [!IMPORTANT]
> **Tilawa v6 (`@tilawa/core` 3.0) is an independently redesigned on-device Quran recitation engine.** It follows recitation word by word, catches memorization mistakes (wrong, omitted, and added words, and skipped passages), and offers opt-in Pronunciation Mode — all running locally on your device with no server and no API key.
>
> Tilawa v6 ships a compact **Lite** model set (**41.7 MB** total): a **25.7 MB** streaming acoustic model (`tilawa-v6-lite-int8`), a **13.7 MB** local acoustic verifier (`tilawa-v6-verifier-int8`), and a **2.3 MB** packed Hafs reference (`ref-v6-45`, built on the 45-token `tilawa-hafs-v6-45` alphabet).
>
> **Evaluation (`v6-c1-lite-45`, suites not used for training or gate fitting):**
> - **Real learners (`help-eval`, 388 clips, declared mode):** **93.3%** precision (42 of 70 mistakes caught, 3 total false positives — 2 on 318 clean clips + 1 on mistake clips, 387 of 388 clips locked; free mode: 20 of 70 caught at 83.3% precision).
> - **Phone-degraded planted mistakes (`lab-exam`, 100 sessions, 427 min):** **444 of 532** mistakes caught (**83.5%**) with **7** false warnings (0.082 per 5 min) at **16.2× real-time** on 1 CPU thread (studio: **479 of 532**, **90.0%** with 6 false warnings).
> - **Continuous clean recitation (560 min, 15 reciters, 31 recordings):** **7** false warnings (0.063 per 5 min); 7.5 h `juz-1-13`: **23** false warnings (0.256 per 5 min, 0 skipped-passage).
>
> Memorization checks are on by default; turn on Pronunciation Mode with `pronunciation: true`. Hafs riwayah only; fast hadr and children's voices aren't supported yet.
>
> **Help improve Tilawa:** recite 2–5 minutes at [tilawa.dev/help](https://tilawa.dev/help/), or try it live at [tilawa.dev](https://tilawa.dev).

Offline, streaming Quran recitation engine. It follows a reciter word by word, flags memorization mistakes as they happen, and in Pronunciation Mode checks vowels, consonants, shadda, madd, and tajweed. All of it runs on-device: in the browser, Node, React Native, iOS, Android, and Flutter. Audio never leaves the device unless your app sends a report.

`@tilawa/core` is TypeScript with no runtime dependencies. You install the ONNX Runtime for your platform as a peer dependency.

> **Upgrading from 2.x?** `3.0.0` removes the legacy v1/v2/v3/v5 models and switches to the `tilawa-hafs-v6-45` alphabet (`ref-v6-45.json`). See [Upgrading from 2.x to 3.0](https://github.com/yazinsai/tilawa/blob/main/docs/migration-2.x-to-3.0.md).

## Install

```bash
npm i @tilawa/core onnxruntime-web   # browser
npm i @tilawa/core onnxruntime-node  # Node
```

`onnxruntime-web` ≥ 1.19, `onnxruntime-node` ≥ 1.20. Node ≥ 20.12.

Native apps (experimental) run the same engine, with the same sessions and events:

- **iOS and macOS:** add `https://github.com/yazinsai/tilawa` in Swift Package Manager, product `Tilawa`. See the [Swift SDK](https://github.com/yazinsai/tilawa/blob/main/packages/tilawa-swift/README.md).
- **Android:** `implementation("dev.tilawa:tilawa-android:3.1.0")`, from Maven Central. See the [Android SDK](https://github.com/yazinsai/tilawa/blob/main/packages/tilawa-android/README.md).
- **Flutter:** `flutter pub add tilawa_sdk`. See the [Flutter plugin](https://github.com/yazinsai/tilawa/blob/main/packages/tilawa-flutter/README.md).

In the browser, `onnxruntime-web`'s `.wasm` files load from `https://tilawa.dev/v6/runtime/ort/<your onnxruntime-web version>/` by default. The versions hosted there are listed in [`/v6/manifest.json`](https://tilawa.dev/v6/manifest.json) (1.30.0 at the time of writing). For any other version, pass `wasmPaths` or [self-host](https://github.com/yazinsai/tilawa/blob/main/docs/self-hosting.md).

## Browser

```ts
import { createTilawa } from "@tilawa/core/web";

// Downloads the v6 Lite stream, verifier, and Quran reference once, then serves them from the Cache API.
const tilawa = await createTilawa({ onProgress: (p) => (bar.value = p.fraction) });

const session = tilawa.startFreeRecitation();
session.subscribe((e) => {
  if (e.type === "position" && e.observed[0]) highlight(e.observed[0].word); // { surah, ayah, word }
  if (e.type === "checker" && e.state === "confirmed") mark(e.location, e.errorClass);
});

const mic = await tilawa.listen(session); // microphone → session
// …
await mic.stop();                         // stops the tracks, then ends the session
console.log(session.mistakes());
await tilawa.dispose();                   // releases the ONNX sessions
```

`listen()` needs a secure context (https or localhost). If it can't open the microphone it rejects with a `MicrophoneError` whose `reason` is `"denied"`, `"unavailable"` or `"insecure-context"`.

### A declared passage

When the app knows what the reciter is about to read, for example a page on screen, start a memorization session for it:

```ts
const session = tilawa.startMemorization(
  { surah: 18, fromAyah: 60, toAyah: 70 },
  { confirm: { after: "next-word" } }, // confirm a mistake once the next word starts (default: 2.5 s after it)
);
```

Cross-surah ranges are also supported via `{ from: { surah, ayah }, to: { surah, ayah } }`. If the reader slips into another surah or skips ahead, the position waits at the last word they read in order until they come back, and an event with `away` set tells you they left. Reading on past `toAyah` is still followed: call `end()` at the passage's end if that's where the session should stop.

## Node

```ts
import { createTilawa, readWav } from "@tilawa/core/node";

const tilawa = await createTilawa(); // models cached in ~/.cache/tilawa; ref-v6-45 ships in the package
const session = tilawa.startMemorization({ surah: 1, fromAyah: 1, toAyah: 7 });
session.subscribe((e) => {
  if (e.type === "checker" && e.state === "confirmed") console.log(e.errorClass, e.location);
});

const { samples, sampleRate } = await readWav("take.wav");
for (let i = 0; i < samples.length; i += 4800) session.pushAudio(samples.subarray(i, i + 4800), sampleRate);
await session.end();
console.log(session.mistakes());
await tilawa.dispose();
```

`pushAudio` takes audio at any sample rate. Calls run one at a time in call order, so a capture callback doesn't need to await them. Use `modelDir` to load a local v6 directory (`manifest.json`, `model.onnx`, `verifier.onnx`, `verifier-manifest.json`), or `cacheDir` to put downloads somewhere else.

## Events

The event schema is versioned (`v: 1`). Every session sends three kinds of event:

- **`capabilities`** comes first. It lists which error classes the model supports, and carries `modelVersion`, `modelRelease`, `referenceVersion` (`"ref-v6-45"`), `sdkVersion`, `modelSha256`, `tier` (`"lite"`), and `backend`.
- **`position`**: where the reciter is. `observed` lists candidates, best first, each with a `word` (`{surah, ayah, word}`, 1-based word index), a `span`, and a `confidence`. `state` is `acquiring`, `locked`, `ambiguous`, or `lost`. In memorization sessions `expected` is the passage word the reciter should be on.
- **`checker`**: a possible mistake, with an `id` that stays the same across its states. Each one goes `suspected` → `confirmed`, or `resolved` (a self-correction), or `uncertain` (the audio was too unclear to judge). It carries `errorClass`, `location`, and the `expected`/`observed` phonemes in `tilawa-hafs-v6-45`.

`timeMs` on `position` and `checker` events is the session audio clock: ms of 16 kHz audio delivered since the first sample. `session.now()` reads the same clock. `ayahsRecited(events)` gives the ayahs recited, in order.

## Sessions

- A session is one take. `end()` drains the audio and decides every open mistake. It is idempotent, and after it starts `pushAudio` rejects with `SessionEndedError`. To start again, start a new session.
- `dispose()` drops a session's subscribers and buffers. `tilawa.dispose()` disposes every session and releases both ONNX sessions.
- Policy: `confirm` (`{ after: "delay", ms }` or `{ after: "next-word" }`), `minConfidence` (default 0.6), `countSelfCorrections` (default false), and `pronunciation` (off by default).
- **Pronunciation Mode**: `pronunciation: true`, or `{ classes: [...] }` for chosen rules, also checks aligned words for makharij, harakat, shadda, madd, and tajweed (`tafkheem`, `ghunna`, `qalqalah`) using the v6 acoustic verifier and prosodic hold heads.

## Models and hosting

| Component | Model | Size | Purpose |
|---|---|---|---|
| Stream (`lite`) | `tilawa-v6-lite-int8@2` | 25.7 MB | Live streaming phoneme, VAD, prosody-hold, and signal-quality encoder |
| Verifier | `tilawa-v6-verifier-int8@2` | 13.7 MB | Mandatory local bidirectional acoustic verifier + calibrated confirmation gate |
| Reference | `ref-v6-45.json` | 2.3 MB | Losslessly packed Hafs Uthmani phoneme reference (`tilawa-hafs-v6-45`, 45 tokens) |

By default the browser entry loads from `https://tilawa.dev/v6/`: models from `models/<id>/<version>/<file>`, the reference from `reference/ref-v6-45.json`, and the `onnxruntime-web` WASM files from `runtime/ort/<version>/`. Downloads are checked against the SHA-256 digests in the bundled registry.

- **Self-hosting**: mirror that layout (via `web/frontend/scripts/prepare-assets.mjs --set v6`) and pass `assetBase`.
- **Offline**: pass `reference` (import `@tilawa/core/assets/ref-v6-45.json`) and a `model` loaded with `loadWebModel` / `loadNodeModel` (including its `verifier` and `gate`).

Load failures reject `createTilawa` with `TilawaLoadError` (`stage`: `model` or `reference`), `ModelIntegrityError`, or `ModelBudgetError`. Pass `signal` to cancel a download.

## Telemetry

`createTilawa` sends the Tilawa team anonymous usage counts: sessions started, their length in recited time, the app's id, the SDK and model versions, and load and inference errors, with a random install id. Never audio, words, or Quran positions. To turn it off:

```ts
createTilawa({ telemetry: false }); // or TILAWA_TELEMETRY=0 on Node
```

Test runners and CI never send. See [telemetry](https://github.com/yazinsai/tilawa/blob/main/docs/telemetry.md).

## Packages

| Import | What |
|---|---|
| `@tilawa/core` | Runtime-neutral engine: `createEngine`, `createV6StreamListener`, `createV6Verifier`, `evaluateV6Gate`, event types, `loadReferenceIndex`, `MODEL_REGISTRY`, `ayahsRecited`, errors |
| `@tilawa/core/web` | `createTilawa`, `prepareMicrophone`, `loadWebModel`, `startMicrophone`, `cacheStorage`, `decodeWav` |
| `@tilawa/core/node` | `createTilawa`, `loadNodeModel`, `loadNodeTier`, `fsStorage`, `readWav` |
| `@tilawa/core/react-native` | `createTilawa`, `loadNativeModel` |
| `@tilawa/core/report` | Opt-in problem reports, sent to your endpoint or to the Tilawa team |
| `@tilawa/core/assets/*.json` | `ref-v6-45.json`, `phrases-v1.json` |

## Documentation

- [Quickstart](https://github.com/yazinsai/tilawa/blob/main/docs/quickstart.md)
- [API reference](https://github.com/yazinsai/tilawa/blob/main/docs/api.md)
- [Support matrix](https://github.com/yazinsai/tilawa/blob/main/docs/support.md)
- [Self-hosting and offline use](https://github.com/yazinsai/tilawa/blob/main/docs/self-hosting.md)
- [Reporting](https://github.com/yazinsai/tilawa/blob/main/docs/reporting.md)
- [Telemetry](https://github.com/yazinsai/tilawa/blob/main/docs/telemetry.md)
- [Upgrading from 2.x to 3.0](https://github.com/yazinsai/tilawa/blob/main/docs/migration-2.x-to-3.0.md)
- [Model card](https://github.com/yazinsai/tilawa/blob/main/docs/model-card.md)
- Contributors: [recite at tilawa.dev/help](https://github.com/yazinsai/tilawa/blob/main/docs/contributing-recordings.md), [privacy](https://github.com/yazinsai/tilawa/blob/main/docs/privacy.md)

## Licence and credits

The SDK code and Tilawa v6 weights (`tilawa-v6-lite-int8@2` and `tilawa-v6-verifier-int8@2`) are released under the [MIT license](LICENSE). Include the license and retain applicable third-party notices when redistributing them. The Quran text in `ref-v6-45.json` is derived from the **Tanzil** Uthmani Quran text (CC-BY-3.0, `https://tanzil.net`). Full notices and training dataset credits: [NOTICE.md](https://github.com/yazinsai/tilawa/blob/main/NOTICE.md).

## This repository

- `packages/tilawa-core/`: the published SDK (`@tilawa/core`). `src/engine/` and `src/runtime/` are copied from `packages/core/` and `packages/sdk/` at a pinned commit by `scripts/sync-engine.mjs`.
- `packages/core/`, `packages/sdk/`: the research engine and runtime, with the lab (`tools/lab.py`, `modal/`).
- `web/`: a small web demo, the SDK's end-to-end check. The tilawa.dev site is in a separate repository.
