# Changelog

## 3.2.0

Same models as 3.0.0. Thanks to @NerdFaisal404, @abdelkareemkobo and @rakeenA.

- **The place is kept when the reader strays.** In a memorization session, `position` no longer follows a reader who slips into another surah or skips more than a word ahead. It waits at the last word they read in order, sends one event with the new `away` field, and goes on when they come back. Skipped words are still reported. `refinements: { passageHold: false }` restores the old behaviour. Free recitation is unchanged.
- **Quicker returns.** A reader who comes back is recognised within about two words instead of four to eight, and `expected` moves on with them again.
- **Audio.** Feature extraction costs about half as much.
- **Hold notes.** The `observed` text of a `missing_shadda`, `ghunna` or `madd_natural` note is the word alone, without the words around it.
- **Web microphone.** When the microphone is unplugged or its permission is withdrawn mid-take, `onError` gets a `MicrophoneError`. The session stays active, so the app can listen again or end it.
- **Checker.** Reading the last word of the Quran after a slip no longer throws at the end of the session.
- **Swift, Android and Flutter.** `position` events have `away`. Android can be built with LiteRT in place of ONNX Runtime, about 30 MB smaller on arm64, if you supply the converted models.

## 3.1.0

Engine re-vendored at `a2983b9e`. Same models as 3.0.0. Thanks to @safisaf5, @aatirs7, @jssrom, @NerdFaisal404, @sigmaSd, @judelahage and @sayahafidz1.

- **Fewer false pronunciation notes.** Holds (ghunna, shadda, madd) are judged only when the word itself was heard, a doubling that comes from joining is not expected after a stop, and words on both sides of a chunk seam are aligned together. A missing qalqalah on an ayah-final ب is now heard.
- **Skips.** A `skipped_passage` after a restart starts at the first word that was not read, and no skip is confirmed before the reciter has been placed. At equal cost, the reciter is placed inside the declared passage.
- **Swaps.** A word replaced by an earlier word of the passage is reported as `wrong_word`. In Pronunciation Mode, an opening و read as ف, or the reverse, is confirmed on less evidence.
- **Position evidence.** `position` events add `audioMs`, `speechMs`, `freeRun` and `previousWordSupport`, and a locked candidate adds `support`. All are optional.
- **Concurrent sessions.** Sessions of one Tilawa instance queue their audio inference. Web instances in the same page or worker also share the queue for their streaming encoder and verifier.
- **Audio input.** `pushAudio` rejects a sample rate that is not a finite number above 0. Resampling is faster.
- **Web.** The microphone is released when startup fails.
- **Swift and Android.** The Swift package ships a privacy manifest. Android releases the engine when `create` or `dispose` is cancelled.

## 3.0.0

Engine re-vendored at `d486d87b`. **Tilawa v6 (Lite)** — a breaking major release that removes all legacy 1.x/2.x models, alphabets, output heads, and confirmation gates in favor of the independently redesigned Tilawa v6 stack.

- **Tilawa v6 Lite model set (`/v6/`, 41.7 MB total):** Ships `tilawa-v6-lite-int8@2` (25.7 MB 4-head streaming encoder trained on 1,891 effective post-filter hours / 536 real-phone hours + ~95h as-spoken transcripts: `stream_phonemes`, `vad_probs`, `prosody_holds`, `signal_quality`), `tilawa-v6-verifier-int8@2` (13.7 MB compressed 3-head local bidirectional acoustic verifier: `verifier_phonemes`, `verifier_holds`, `verifier_quality`), a calibrated L2-regularized logistic confirmation gate with error-fit, flank-fit, and length-normalized LLR features (`v6-gate.ts`), and losslessly packed `ref-v6-45.json` (2.3 MB, 72.6% smaller, 45-token `tilawa-hafs-v6-45` phonological inventory with verbatim Tanzil Project CC-BY-3.0 attribution).
- **Mandatory verifier & fail-closed loading:** Production `createTilawa()` loads both the streaming encoder and the local acoustic verifier, enforces exact 45-token inventory alignment, rejects incomplete reference files, verifies SHA-256 on downloads (and on cached reference reads on Node/web; versioned `@2` keys prevent cache collisions on Swift/Android/React Native).
- **Breaking removals:** Removed `models: "v1" | "v2" | "v3"`, `MODEL_REGISTRY_V1`, `MODEL_REGISTRY_V2`, `assets/ref-v2.json`, `assets/ref-v3.json`, `createWordVerifier`, `fetchWordVerifier`, the `full` tier, `gating.ts`, `multihead.ts`, `duration.ts`, and `boundary-windows.ts`. Default `assetBase` is now `https://tilawa.dev/v6/`. See `docs/migration-2.x-to-3.0.md`.
- **Session, pronunciation & platform features:** Full `providers` forwarding on Node across `modelDir`, default cache, and custom `storage`; cross-surah passage ranges (`pageRange`) preserved through session reports (`toSurah`); `confirmOmission`; free-mode opening-speech replay and false-start stumble filtering; Pronunciation Mode class mapping (`consonant_*`, `madd_natural`, `vowel_length`, `missing_shadda`, etc.) with `policy.pronunciation.classes` filtering; synced Swift, Android, Flutter, and web demo builds.
- **v6 Lite evaluation (not used for training or gate fitting):** 93.3% precision / 60.0% recall on 388 real-learner clips (`help-eval` declared: 42/70 caught, 3 total false positives — 2 on 318 clean clips + 1 on mistake clips, 387/388 locked; free mode: 20/70 at 83.3% precision, 352/388 locked); 444/532 (83.5%) caught with 7 false warnings on 100 phone-degraded planted sessions (427 min) at 16.2× real-time on 1 CPU thread; 479/532 (90.0%) with 6 false warnings on studio planted sessions; `juz-1-13` 23 warnings (0 skipped-passage), continuous #2 (31 recordings, 560 min) 7 warnings (3 skipped-passage), `zaibihassan` 6 warnings (2 skipped-passage), `qud-alignment` 7 warnings (2 skipped-passage); 47/64 exact (49/64 any) on `qud-mistakes-v1` with 0 clean warnings; `field-eval-v2` 20 warnings / 2 denied / 5 of 54 hits; 159/159 (100%) locked on `qdat-bench` at 6.11% PER. See `docs/model-card.md` for all suites and limits.

## 2.5.1

Engine re-vendored at `ca958aec`.

- **Missing short vowels inside a word.** In Pronunciation Mode, the V5 verifier can flag a missing fatḥa, kasra or ḍamma between two single consonants when the surrounding vowels are short. Both acoustic checks must agree. Word endings and the existing shadda checks are unchanged.
- A `short_vowel` event can now have an `observed` form one sound shorter than `expected`. Apps that compare the two forms should handle omissions as well as substitutions.

## 2.5.0

Engine re-vendored at `44908900`.

- **Tilawa V5 word verifier.** Pronunciation Mode can check a completed word with a local 2.2 MB model. It uses the surrounding audio to check vowels, consonants and tajweed.
- **Fewer false missing-shadda warnings.** The verifier checks the held part of the consonant and accounts for pauses before cross-word assimilation.
- **Madd count details on `CheckerEvent.madd`.** Shortened `madd_natural` events now include `madd: { held, expected: { min, max }, direction, rule }` so apps can show how long the elongation was held versus the Hafs target.
- **Faster skip alerts (`omissionDue`) and wider jump window.** The checker alignment window now expands with the tracker cursor up to 6 ayahs ahead in the same surah so multi-ayah jumps are seen right away; `skipped_passage` marks skips as owed once two words past the gap are heard right (with no extra delay once the tracker is past the gap), and `omitted_word` waits up to 300 ms.
- **Verb-prefix swaps caught (`تَسْتَوِي` ↔ `يَسْتَوِي`).** With `inter1` evidence, attested single-letter imperfect-verb prefix swaps (`ي`/`ت`/`ن`/`ء`) are reported as `wrong_word`.
- **Active mid-word short-vowel scoring in Pronunciation Mode.** When the final head auto-corrects an interior short vowel back to the written text, Pronunciation Mode checks `inter1` for strong short-vowel slips.

## 2.4.0

Engine re-vendored at `56b0bbc0`. Memorization events are unchanged without Pronunciation Mode (the parity golden is identical).

- **Pronunciation Mode is quiet on correct recitation.** On 32 held-out studio reciters (`pron-ff-v1`, 4,678 words), notes on correct recitation fell from about 270-307 per 1,000 words to about 1-2 per 1,000 on both tiers. Madds are measured from their onset to the next sound, against the reciter's own natural madd, and a held vowel is no longer read as silence. Only obligatory long madds (muttasil, lazim) held too short are flagged; optional lengths (munfasil, 'arid, leen) pass. Shadda and ghunna checks follow late model spikes back to the letter, and qalqalah and ra follow the reciter's actual stops and joins. Durations are no longer dropped when a commit re-cuts its window.
- **Changed word endings are caught.** With a model that has the `inter1` head (v3), a recited case ending that swaps -ūna/-īna or -āni/-ayni (مؤمنون for مؤمنين) is reported as `wrong_word`; the final head alone smoothed it over.
- **Madd recall** on synthetic shortened madds (`madd-recall-v1`): muttasil 80-95%, lazim 75-86%, 'arid 33-47%, at about 2 false notes per 6,800 words.
- `ref-v3.json` is unchanged.

## 2.3.0

Engine re-vendored at `2f176b4a`.

- **About 9 times faster to start.** `createTilawa` builds its whole-Quran lookup tables lazily and faster: on an M4 Mac, `create` in the embedded engine went from about 3 s to 0.3 s under QuickJS and from 1.9 s to 0.2 s under JavaScriptCore without JIT, and a second session starts almost at once. It uses about half the memory. Events are unchanged (the parity golden is identical); the first mistake in a session builds the tables it needs once.
- **Telemetry, on by default.** `createTilawa` (web, Node, React Native) sends anonymous usage counts to `https://tilawa.dev/api/v1/telemetry`: session starts, session ends with their recited time and mode, and load, inference and `listen()` errors (code, trimmed message and stack, with local paths cut to their file name and URLs to scheme, host and last segment, without query strings), plus the app id, platform, SDK and model versions and a random install id. Never audio, transcripts, Quran positions or user identity. It never throws or blocks a session. Turn it off with `telemetry: false`, or `TILAWA_TELEMETRY=0` on Node; it stays off under `CI`, `VITEST` and `NODE_ENV=test` unless `telemetry.fetch` is injected. `telemetry: { app, store, endpoint, fetch }` overrides the defaults; with `telemetry: false` the platform's defaults (working directory, home folder) are never read. See docs/telemetry.md.
- **`sendReport` defaults to the Tilawa team.** Leaving out the `endpoint` key now sends to `TILAWA_REPORTS_ENDPOINT` (`https://tilawa.dev/help/api/v2/reports`), which accepts reports from any origin and from native apps. An `endpoint` that is present but `undefined` or empty still throws, and so do `headers` without an `endpoint`, so an app's audio and keys never reach tilawa.dev by mistake. Consent stays mandatory: the server only accepts its own consent version (`tilawa-help-report` / `2026-11-report-1`). See docs/reporting.md.
- **`@tilawa/core/embedded`** (experimental): the engine as one script for the JS engine inside a native SDK (JavaScriptCore on iOS and macOS, QuickJS on Android). The native host loads files and runs ONNX Runtime; events are the same as every other platform's. See `docs/adr/0002-native-sdks-embed-the-js-engine.md`.
- **Swift SDK for iOS 15.4+ and macOS 14+** (`packages/tilawa-swift`, a SwiftPM package from this repository's root): `Tilawa.create`, sessions, an `events` stream of Codable events and a microphone, running this build of `@tilawa/core/embedded` in JavaScriptCore with ONNX Runtime 1.24.3. Events match `@tilawa/core/node`'s. `npm run sync-swift` copies the bundle into it, and a test fails when the copy is stale. See `packages/tilawa-swift/README.md`.
- **Android SDK** (`dev.tilawa:tilawa-android`, `packages/tilawa-android/`, experimental): this bundle in QuickJS with onnxruntime-android, as a Kotlin library with coroutine and Flow sessions, typed schema-v1 events (unknown fields and event types pass through), microphone capture and the same telemetry (`platform: "android"`, off with `telemetry = false`). minSdk 24. On the v3 lite model its events equal `@tilawa/core/node`'s byte for byte on the JVM; on an arm64 emulator the v2 lite model's matched except for scores within 0.05 (ONNX Runtime's int8 kernels differ by CPU). Push 16 kHz audio: other rates go through the engine's JS resampler, which QuickJS runs several times slower than the rest of the session.
- **Reports from native apps.** The Swift, Android and Flutter SDKs can send the reader's "that's not a mistake" or "it missed a mistake" with a short clip, as `@tilawa/core/report` does: `session.startRecording(source:consent:)`, `recorder.report(kind:eventId:claim:)` and `Tilawa.sendReport(report)` (the Tilawa team's endpoint by default, or your own). The report is the same `report.json` and `audio.wav`, built by the same recorder, which `@tilawa/core/embedded` now exports with `encodeReport`; the host uploads it with its own HTTP client, retrying the same bytes. Recording is off until the app turns it on, and nothing is built or sent without consent `send: true`. The recorder no longer needs `TextEncoder`. See docs/reporting.md#native-apps.
- **Flutter plugin** (`tilawa_sdk`, `packages/tilawa-flutter/`, experimental): one Dart API on iOS, macOS, Android and the web, with the sessions and events of every other platform: `Tilawa.create`, `startFreeRecitation`, `startMemorization`, `session.events` (sealed event classes, unknown types as `OtherEvent` with their JSON), `pushAudio`, `listen` and `stop`, `end`, `dispose`, errors as `TilawaException`. It wraps the Swift SDK (through SwiftPM, no CocoaPods), the Android SDK and `@tilawa/core/web`, which the plugin ships as one ES module for the web only (`npm run sync-flutter`; a test fails when the copy is stale). Telemetry reports `flutter-ios`, `flutter-macos`, `flutter-android` or `flutter-web`, through the new `telemetry.platform` option and `telemetryPlatform` in the Swift and Kotlin SDKs. Until the Android SDK is on Maven Central, `./gradlew :tilawa-android:publish` puts it in a local Maven folder for Flutter apps, which can't `includeBuild` it. See `packages/tilawa-flutter/README.md`.
- **Native and Flutter SDKs follow 2.2.0.** They load the v3 models by default (`models` takes `"v3"`, `"v2"` or `"v1"`, as `createTilawa` does), and `SessionPolicy` takes Pronunciation Mode: `pronunciation: .all` or `.only([...])` in Swift, `SessionPolicy.Pronunciation.All` or `Only(...)` in Kotlin, `Pronunciation.all` or `Pronunciation.only([...])` in Dart.

## 2.2.0

The Tilawa v3 models and engine (engine re-vendored at `c5010b95`). Apps that pass nothing new get the v3 models from `https://tilawa.dev/v3/`; the event schema, session API, and both v2 (`models: "v2"`) and 1.0 (`models: "v1"`) models remain supported.

- **v3 models by default.** `createTilawa` loads the 10-head v3 models (`tilawa-v3-full-c16-l256-int8@1`, 68 MB, and `tilawa-v3-lite-c16-l256-int8@1`, 25 MB, left context 256) from `https://tilawa.dev/v3/`. On held-out Phase 5 evaluation (`p5-tilawa-v3-final`):
  - **Learner mistake detection (`help`, 388 held-out clips):** `full` 98.3% precision / 81.4% recall declared, 100.0% precision free (0 false warnings on 225 clean clips); `lite` 98.3% precision / 82.9% recall declared, 100.0% precision free (vs v2: 91.9% / 81.4% full, 93.3% / 80.0% lite).
  - **Word-start timing (QDC studio):** 68 ms median error on `full`, 70 ms on `lite` (+20 ms offset, 66% within 100 ms, 87% within 250 ms) — vs 243 ms on v2 and 97 ms on v1.
  - **Phoneme accuracy:** `gold-per-v1` phone PER cut from 19.13% to 15.44% (`full`) and 19.01% to 16.06% (`lite`); `qdat-bench` cut from 3.17% to 2.39% (`full`) and 3.55% to 2.68% (`lite`); `qud-alignment` noisy audio cut from 8.49% to 5.89% (`full`).
- **Speech-state and skip-burst fixes.** The v3 `speech_state` head gates short omissions over speech gaps (with a 160 ms minimum gap guard so smooth transitions keep their recall) and suppresses warnings during coughs/breaths/mic bumps (`non_speech`). Overlapping `skipped_passage` suspicions are deduplicated so a single slip cannot emit a burst of skip alerts.
- **Opt-in Pronunciation Mode (`policy.pronunciation`).** Pass `pronunciation: true` or a `PronunciationConfig` (including `classes` to select specific rules) in `SessionPolicy` to check aligned words for makharij, harakat, shadda, madd, and tajweed (`tafkheem`, `ghunna`, `qalqalah`) alongside memorization mistakes. Off by default.
- **`ref-v3.json` updated (6 ayahs fixed).** Six reference transcription fixes ship in `@tilawa/core/assets/ref-v3.json` and under `https://tilawa.dev/v3/reference/ref-v3.json`. The immutable v2 reference stays at `https://tilawa.dev/v2/reference/ref-v3.json`.
- **`models: "v2"` and `MODEL_REGISTRY_V2`.** Pass `models: "v2"` to keep loading the 2.0 models from `https://tilawa.dev/v2/`, or `models: "v1"` for the 1.0 models from `https://tilawa.dev/v1/`. `MODEL_REGISTRY` now lists the v3 tiers; `MODEL_REGISTRY_V2` and `MODEL_REGISTRY_V1` remain exported.

## 2.1.0

Engine re-vendored at `9ac9e4a0`: the PR #47 refinements that measured better on the v2 models, on by default.

- **About twice as fast.** The engine uses about half the CPU per second of audio, with the same results.
- **Declared passages lock sooner.** On /help recordings the first lock in a declared passage comes at 2.1 s instead of 3.0 s (median), and 99.3% of takes lock instead of 97.7%. When the reciter starts at another ayah than the declared one, the tracker moves there and `position` events can carry `withdrawn`, words shown earlier that should go dark again.
- **Fewer false jumps.** The tracker needs more of a word heard before it moves on (one to three fewer false jumps per lab variant).
- **Omissions shown earlier.** In a declared passage, a suspected omission the reciter has read past is sent again with `due: true`, about 1.1 s sooner than confirmation (23 of 23 confirmed later). Apps may show it as a word still owed and must take it down if it ends `resolved` or `uncertain`.
- **`policy.refinements`** (type `Refinements`): set any of `declaredStart`, `declaredLeadIn`, `declaredMove`, `noLostBeforeLock`, `passageWindow`, `consonantConfirm`, `rivalHold`, `restartNoEntry` or `omissionDue` to `false` to get 2.0's behaviour for that rule.

## 2.0.2

Engine re-vendored at `22ceb063`.

- **A declared passage locks from its first words.** `startMemorization` passed the passage only to the checker, so position tracking searched the whole Quran and an opening shared with other ayahs stayed `ambiguous`, listing places outside the passage. Al-Fatiha declared as 1:1–7 first locked at 1:3 (12–13 s in) on the v2 models. The passage now wins any tie it is part of, and a passage that starts at 1:1 keeps the basmala as its first ayah instead of skipping it, so al-Fatiha locks in the basmala (about 2 s in, on full, lite and v1) and no candidate outside the passage is shown. A reciter who clearly recites somewhere else is still followed. Free recitation is unchanged.
- **`fsStorage().keys()` on Windows** returns `/`-separated keys, so cached models are found there.

## 2.0.1

- **Android phones get the lite model.** `tier: "auto"` gave the full model to Android phones that expose WebGPU, a rule from when the web ran on WebGPU. Since 2.0.0 it runs on WASM, where the full model is slow and heavy on a phone, so every phone and tablet now gets `lite`. Passing `tier` still overrides this.

## 2.0.0

The Tilawa v2 engine and models (engine re-vendored at `a9065643`). Apps that pass nothing new get the v2 models; the event schema, session API and the 1.0 models are unchanged and still load.

- **v2 models by default.** `createTilawa` loads the multi-head v2 models (`tilawa-v2-full-c16-l128-int8`, 68 MB, and `tilawa-v2-lite-c16-l128-int8`, 25 MB) from `https://tilawa.dev/v2/`. `tier: "auto"` picks between them as before. On held-out data (Phase 5, `p5-tilawa-v2-final`): 84 unseen WebRTC users had 1 of 49 v1 false warnings left (0.029 / 5 min); 7.5 h of continuous recitation (juz 1–13) gave 21 raw warnings on lite (v1: 128) and 26–28 on full (v1: 88); 388 held-out learner clips gave 93.3% precision / 80.0% recall on lite and 91.9% / 81.4% on full.
- **`ref-v3` reference.** The v2 models use the `tilawa-atomic-v3` inventory and the `ref-v3` reference (`@tilawa/core/assets/ref-v3.json`, 8.5 MB). `createTilawa` picks the reference from the model's manifest, so a v1 model passed as `model` or `modelDir` still gets `ref-v2`. `REFERENCES` maps each inventory to its reference; `REFERENCE` is now `ref-v3`.
- **`models: "v1"`** loads the 1.0 models (`spliced-clean`, `ref-v2`) from `https://tilawa.dev/v1/`. `MODEL_REGISTRY` is now the v2 tiers; `MODEL_REGISTRY_V1` holds the 1.0 tiers. `loadWebModel`, `loadNodeTier` and `loadNativeModel` default to `MODEL_REGISTRY`.
- **Events (additive).** While the tracker is `ambiguous`, `position` events can carry `hypotheses`, the competing places it is holding, best first. `checker` events can carry `occurrence`, which recitation of a repeated word a decision belongs to.

### Breaking changes

- `DEFAULTS.assetBase` is `https://tilawa.dev/v2/`, and the default model is v2. Pass `models: "v1"` to keep the 1.0 models, or pin `@tilawa/core@1.0.0-rc.1`.
- `REFERENCE` describes `ref-v3`, and `MODEL_REGISTRY` lists the v2 tiers. Self-hosted mirrors need the `/v2/` files: see [self-hosting](docs/self-hosting.md).
- An offline `reference` must match the model: `ref-v3.json` for the v2 models, `ref-v2.json` for v1.

### Fixes

- **Reports build on React Native.** `@tilawa/core/report` hashed the audio with WebCrypto, which Hermes lacks, so `report()` and `contribution()` threw. It now falls back to a built-in SHA-256 and a `Math.random` report id when `globalThis.crypto` is missing, with no polyfill needed.
- **Reports send on React Native.** `sendReport` built `FormData` from `Blob`s of bytes, which React Native refuses. It now sends the same multipart body (`report` + `audio` parts) as a `Uint8Array`, which every `fetch` accepts, so `options.fetch` and the default fetch both work there.
- **React Native loads a cached model from its file.** With `pathOf`, `createTilawa` still read the whole model into JS to check its length before ORT opened it by path. A storage can now implement `size(key)` (`NativeModelStorage`); with it and `pathOf`, a cached model of the right size loads straight from its path. Storages without `size` behave as before.

- **iPhone and iPad load again.** iOS browsers (all WebKit) expose WebGPU from iOS 26, so `tier: "auto"` picked the full model and tried WebGPU first, and the tab was killed for memory while the model was being prepared. On iPhone and iPad, `tier: "auto"` now picks `lite` and the default providers are `["wasm"]`. Passing `tier` or `providers` still overrides this.
- **WASM by default on the web.** onnxruntime-web's WebGPU (JSEP) `Slice` kernel drops an element of the models' reversed mask, so WebGPU failed its warm-up on every GPU and fell back to WASM (#39). The default providers are now `["wasm"]` everywhere, which skips the failed attempt. `providers: ["webgpu", "wasm"]` still tries it.
- **`require()` resolves.** Every export has a `default` condition next to `import`, for loaders that resolve with `require` (#34).

## 1.0.0-rc.1

Preview bugfix release (engine re-vendored at research `8cb52cb4`).

- **Isti'adha acquisition fix (`tracker-istiadha-lock`).** Holding off locking through the short-madd *a'udhu billah* prefix and right after a finished phrase prevents mis-locks onto `2:67` and `16:98` in both free and declared modes (5/5 field isti'adha clips fixed).
- **Fast-speech parallel-phrase false-warning fix (`checker-parallel-phrase-collapse`).** Collapsing held madd/ghunna runs in parallel-phrase CTC scoring and guarding zero-match clarity fixes the `22:1:3` false wrong-word alert and reduces stitched-session false warnings (`1.35 → 1.25 / 5 min`, -14 FWs) and lead-out false warnings (`1.69 → 1.50 / 5 min`, -2 FWs) with no loss in recall.
- **Duplicate skip-alert deduplication (`checker-skip-span-dedupe`).** Confirmed `skipped_passage` spans are tracked so a broader later realignment over the same slip does not emit a second skip warning.
- **Plain-nasal tajweed false-warning fix (`checker-tajweed-nasal-ending`).** Pronouncing *ikhfaa* (`ں`) or *iqlab*/*ikhfaa shafawi* (`۾`) as plain `ن`/`م` is treated as the same word rather than an added consonant ending — lifting declared precision to **90.3%** (passing the ≥ 90% gate), free+lead-in precision to **87.5%**, and cutting stitched false warnings to **1.14 / 5 min** (200 → 170 vs rc.0) and short-clip false warnings by 71% (`0.76 → 0.22 / 5 min`) with no loss in recall.
- **Browser/WASM parity verified.** All 388 held-out help clips scored through `onnxruntime-web/wasm` 1.30.0 with 0/388 warning flips against `onnxruntime-node`.

## 1.0.0-rc.0

A new engine. 1.0 replaces the 0.x verse matcher with the Tilawa streaming engine. It follows the reciter word by word and flags memorization mistakes as they happen. The API, events, model and assets are all new. See [Migrating from 0.4](#migrating-from-04).

- **Word-level tracking and a mistake checker.** `position` events give the reciter's word (`{surah, ayah, word}`), and `checker` events flag `wrong_word`, `omitted_word`, `added_word` and `skipped_passage`. Each mistake goes `suspected` → `confirmed` / `resolved` / `uncertain`.
- **Zero-config setup.** `createTilawa()` from `@tilawa/core/web` or `@tilawa/core/node` loads the model and the Quran reference: from `https://tilawa.dev/v1/` by default, cached, and checked against sha256. Use `assetBase` to self-host, or pass `reference` and `model` for offline use.
- **Free recitation and declared passages.** `tilawa.startFreeRecitation()`, or `tilawa.startMemorization({ surah, fromAyah, toAyah })` when the app knows what is being read.
- **Session lifecycle.** `active` → `ending` → `ended`, and `disposed`. `end()` is idempotent, and `pushAudio` after it rejects with `SessionEndedError`. Sessions have an `id` (uuid), a `startedAt` time and a session clock (`now()`). `pushAudio` takes audio at any sample rate and serialises calls itself.
- **Model tiers.** `full` (`spliced-clean@1-int8`, 68 MB) and `lite` (`spliced-clean-lite@1-int8`, 25 MB). The default `tier: "auto"` picks `lite` on low-memory devices, and on mobile without WebGPU.
- **Errors.** `TilawaLoadError {stage, cause}`, `ModelIntegrityError`, `ModelBudgetError`, `MicrophoneError {reason}`, `SessionEndedError`.
- **Packaging.** Subpath exports with type conditions: `.`, `./web`, `./node`, `./react-native` (experimental), `./report`, `./assets/*`. ONNX Runtime is an optional peer dependency: `onnxruntime-web` ≥ 1.19, `onnxruntime-node` ≥ 1.20, `onnxruntime-react-native` ≥ 1.20. Node ≥ 20.12.
- **Licensing.** The 1.x model and assets are not derived from Quran-Lab, so the 0.x NPL-1.2 restrictions don't apply to them. Attribution notices are in `NOTICE.md`.

### Breaking changes

- `createRecognitionSession`, `createZipformerSession`, `ZipformerSession`, `createTilawaSession` (FastConformer), `QuranDB`, `TextCTCDecoder`, `RecitationTracker`, `StreamingConfig` and its presets, `DEFAULT_ZIPFORMER_IO`, `DEFAULT_STRUCTURAL` and the `WorkerOutbound` event union are removed.
- The `ort` namespace is no longer passed in. Install `onnxruntime-web` / `onnxruntime-node` and import the matching subpath.
- Events: `verse_match`, `verse_candidate`, `word_progress`, `final_sequence`, `correction`, `correction_note`, `raw_transcript` and `debug` are replaced by `capabilities`, `position` and `checker` (schema `v: 1`).
- The 0.x models (`zipformer-a0w-ep1-a0.5`, `interp-gentle`) and `zipformer_quran.json` / `quran.json` are not used. Their GitHub release URLs stay up for 0.x users.
- The engine no longer returns display text. `WordRef` indexes Uthmani words; the app renders the text.
- The model cache moves from the IndexedDB database `tarteel-models` to the Cache API cache `tilawa-models`. Apps can delete the old database.

### Migrating from 0.4

| 0.4 | 1.0 |
|---|---|
| `createRecognitionSession({ ort, model, corpus, quran })` | `const tilawa = await createTilawa()` (`@tilawa/core/web` or `/node`), then `tilawa.startFreeRecitation()` |
| `setExpected({ surah, ayah, ayahEnd })` + `setMode("correction")` | `tilawa.startMemorization({ surah, fromAyah, toAyah })` |
| `feed(samples16k)` | `session.pushAudio(samples, sampleRate)` (any rate) |
| `stop()` / `flush()` | `await session.end()` |
| `reset()` | `session.dispose()`, then start a new session |
| `onEvent` / `onOutput` / returned `WorkerOutbound[]` | `session.subscribe(fn)`; `pushAudio`/`end` also return the same events |
| `verse_match {surah, ayah, confidence}` / `verse_candidate` | `position` event: `observed[0].word`, `observed[0].confidence`, `state` |
| `word_progress {surah, ayah, word_index}` | `position.observed[0].word`, plus `expected` in memorization sessions |
| `final_sequence` | `ayahsRecited(events)` |
| `correction` / `correction_note` | `checker` event `{id, state, errorClass, location, expected, observed}`; `session.mistakes()` for the confirmed ones |
| `possible_omission` / `possible_substitution` / `possible_skipped_ayah` | `omitted_word` / `wrong_word` / `skipped_passage` |
| `possible_vowel`, `possible_repetition`, `unclear_ayah` | Not supported in 1.0 (`capabilities.unsupported`); low-clarity checks end `uncertain` |
| `correct(action)` retry/dismiss state machine | App-owned UI |
| `setSlipHead`, `setStructural`, `StreamingConfig` presets | `SessionPolicy`: `confirm`, `minConfidence`, `countSelfCorrections` |
| `raw_transcript`, `debug` | `createTilawa({ recordEvidence: true })`, then `session.evidence()` |
| Microphone plumbing | `await tilawa.listen(session)` (web); VAD is off unless `{ vad: true }` |

## 0.4.0

A better default model, and correction mode now catches skipped ayahs and look-alike-verse slips.

- **Default model: `a0w-ep1-a0.5` int8** (`zipformer_a0w_ep1_a05.int8.onnx`, release [`zipformer-a0w-ep1-a0.5`](https://github.com/yazinsai/tilawa/releases/tag/zipformer-a0w-ep1-a0.5), NPL-1.2). It is a 50/50 blend of Quran-Lab v3 with a fine-tune on multi-ayah windows. Phoneme error rate on the 600-clip q-lab benchmark is 3.59% (Quran-Lab v3: 4.45%). Tracking is 53/53 on v1 and 56/58 on held-out multi-ayah windows. Same size (66 MB), same I/O. It also exposes encoder frames, so the opt-in slip head can run. `DEFAULT_ZIPFORMER_IO` is its manifest. The previous default, `zipformer_interp_gentle_a05.int8.onnx` (release v0.3.0), still works unchanged.
- **Structural correction rules, on by default in correction mode** (`DEFAULT_STRUCTURAL`). Tracking mode never runs them, and `structural: false` turns them off.
  - **Ayah order** raises `possible_skipped_ayah` when the reciter jumps over a whole ayah. It needs no expected passage.
  - **Similar verse** raises `possible_substitution` when a word from a look-alike ayah is read, and `possible_omission` when a word is dropped. The substitutions need `setExpected`.
  - Both run once over the take at `stop()` (`timing: "stop"`), and their issues come one per `correct()` call. `timing: "pause"` runs them at pauses too; it is opt-in.
  - Issues they raise carry `source: "ayah_order" | "similar_verse"`. Similar-verse flags on or next to a skipped ayah are dropped.
  - On a held-out synthetic set (EveryAyah dev reciters, passages unseen in tuning), skipped-ayah recall without a passage goes from 91/120 to 103/120. Sister-ayah substitution recall with a passage goes from 11/100 to 54/100.
  - They add 0 flags on 220 uncut controls and on 211 clean minutes.
  - They are text rules with no learned weights. They add nothing on letter-level mispronunciations.
  - New API: `ZipformerSessionOptions.structural`, `ZipformerSession.setStructural()`, `StructuralOptions`, `DEFAULT_STRUCTURAL`, `CorrectionIssue.source`, and the rule internals (`StructuralRules`, `AYAH_ORDER_RULE`, `SIMILAR_VERSE_RULE`, …).
  - The look-alike index (`structural-index.json`, 56 KB gzipped, word indices only) is a dynamic import, so bundlers put it in its own chunk; it loads when a session with the rules on is created.
- **Slip head** (`slipHead: "strict" | "high"`, off by default) over the exposed encoder frames. Its recall gain was on memorised words, so it stays opt-in.

### Also in 0.4.0

Correction mode now tracks the words people get wrong. Tracking mode is unchanged.

- **`ZipformerSession.setExpected({ surah, ayah, ayahEnd? } | null)`** (new type `ExpectedPassage`, opt-in). Pass the passage the reciter is about to read, for example the ayahs on screen. In correction mode the tracker then locks onto the passage's first word as soon as any isti'adha or basmala is past. Later searches only lock inside the passage, and the tracker never relocates to another surah. Without a passage, short takes of repeated or near-identical ayahs (55:13, 37:80, 26:36, …) locked onto the wrong copy or never locked, and the mistaken word was never judged. The passage is kept across `reset()`, and tracking mode ignores it.
- **Skipped ayah, read directly.** With a passage, `possible_skipped_ayah` is also raised when the audio the tracker put on an interior ayah A reads as ayah A+1 (`skipMinChars` 10, `skipMaxDistance` 0.35, `skipMargin` 0.25, `skipMaxHead` 0.1). Before, the aligner bent A+1's audio onto A's text, so A+1 was never matched and the ayah-gap rule could not fire. With a passage, the ayah-gap rule also runs while `stop()` flushes the tail.
- **End-of-ayah anchoring** (`anchorAyahEnd` 2). When the cursor stops within 2 words of an ayah end, settled verdicts realign the last stretch through that end. A word dropped just before the last word is now `skipped`, instead of taking the last word's audio and leaving the last word unheard.
- **No passage:** a take that never locked is aligned to its best search hit (`stopAlignDistance` 0.35) for the final word check. A mid-ayah lock in that check starts at the ayah's first word (`backfillRatio` 1.5). Neither feeds verse tallies.
- **New `EngineConfig` knobs** (correction mode only): `backfillRatio`, `stopAlignDistance`, `outsideJumpCost` (0, off), `skipMinChars`, `skipMaxDistance`, `skipMargin`, `skipMaxHead`, `anchorAyahEnd`. New `CorrectionThresholds.substitutionDistance` (default 0.6, unchanged behaviour).
- Acted-mistake test half, shipped model, paired replay, default path (no passage, as in the main app): F1 goes from 0.267 to 0.335 and recall from 0.155 to 0.203. With `setExpected` (opt-in, for apps that know the passage), F1 is 0.436. Clean false flags are no higher than the shipped engine on any set. Numbers are in `lab/EXPERIMENTS.md`, "Tracker in correction mode".

Correction-mode recall on real slips, at the same false-flag rate on clean recitation.

- **`WordVerdict.gop` / `gopNone` / `gopTwice` / `repGain` / `pairGop`.** Goodness-of-pronunciation scores from the CTC posteriors (per-token log ratio of forcing the expected word against the unconstrained best path over its window). Correction mode only; set on interior words whose neighbours were heard. Optional, so tracking-mode verdicts are unchanged.
- **GOP rule.** A word the aligner already marks `wrong` or `skipped` is flagged when its GOP is ≤ `gopFlag` (−3), it is the local minimum, and both neighbours fit (clear, or GOP ≥ `gopAnchor`, −2). Kind is `possible_omission` when silence explains the window better than the word, else `possible_substitution`. `ok`, `unsure` and `pending` words are never flagged by GOP.
- **`CorrectionIssue.kind: "possible_repetition"`.** A word that fits once but gains ≥ `repetitionGain` (5 nats/token) from a second copy, with a clear left neighbour. A neighbour that also repeats vetoes it (a phrase restart is accepted practice). A retry that repeats the word again is not a correction.
- **Partial omissions.** A `skipped` word with some heard audio (heard ratio ≤ `omissionMaxHeard`, default 1) counts as an omission. Before, only heard ratio 0 did.
- **`CorrectionController.settle(verdicts, cursor)`.** When the tracker is dropped (`stop()`, surah completed, silent idle), the session checks the words `observe()` never saw with settled context once. Vowel flags stay observe-only. `settle: false` turns it off.
- **`CorrectionThresholds`.** New optional `omissionMaxHeard`, `gopFlag`, `gopAnchor`, `settle`, `repetitionGain`. Missing fields take the defaults, so existing thresholds objects keep working.
- Verified on real recordings only (no synthetic or acted mistakes). False flags per clean minute did not rise on any clean set. Numbers are in `lab/EXPERIMENTS.md`, "Correction rules v2 (real recordings)".
- **Defaults re-tuned on acted recitation mistakes** (private set, speaker-disjoint dev/test; numbers in `lab/EXPERIMENTS.md`, "Correction rules on acted help mistakes"). The GOP rule is **off** by default (`gopFlag: -Infinity`): on clean takes it still raised false flags that no other rule did, and it added no recall on the shipped model. Opt in with `gopFlag: -5`. Its default gating is now wrong words only (`gopOnSkipped: false`), substitutions only (`gopOmission: false`), not inside `settle()` (`settleGop: false`), and `gopAnchor: -1`. `vowelWordMargin` goes from 0.5 to 0.8. On the shipped model, test F1 went from 0.150 to 0.259, with clean false flags no higher on any set.
- **New GOP knobs:** `gopOnWrong`, `gopOnSkipped`, `gopOmission`, `gopSubstitution`, `gopNoneMargin`, `gopNoneMin`, `gopLocalMin`, `gopPersistFrames`, `settleGop`.
- **`repetitionMode: 'off' | 'note' | 'flag'`** (default `note`). A single repeated word is a soft note: the session emits `{ type: "correction_note", issue }` (new `WorkerOutbound` member) and recitation is not interrupted. `CorrectionController.takeNotes()` drains them. `flag` keeps the old interrupting behaviour.

## 0.3.1

Correction mode no longer stays silent when a whole ayah is missed.

- **`CorrectionIssue.kind: "possible_skipped_ayah" | "unclear_ayah"`.** When ayah N+2 is matched right after ayah N in the same surah and N+1 was never matched, `ZipformerSession` raises one issue for N+1 at `word: 0`. `possible_skipped_ayah` when the aligner heard almost nothing of N+1 (mean heard ratio below `AYAH_HEARD_FRACTION`, 0.5); `unclear_ayah` when audio was heard but the model could not follow it. The word-level rules (`possibleWordIssues`) are unchanged; they could not see this case because a whole bad ayah has no clear neighbours.
- **`CorrectionIssue.words`.** Number of words the issue covers from `word` (default 1). Ayah-level issues set it to the ayah length, so a retry must produce a clear prefix through the whole ayah.
- **`CorrectionController.raise(issue, cursor)`.** Raises a session-inferred issue with the same gates as a word flag (correction mode, idle, not dismissed/deferred earlier). Ayah-level issues reuse retry / dismiss / review_later and fire once per ayah per session.
- Never fires in tracking mode, during `stop()`, across a tracker re-locate (`located` / `relocated` / idle restart), or across a surah change. A transient `lost` inside one surah does not break the chain — that is the unclear-ayah case.
- Verified: still 0 flags on the 53 clean calibration clips and on the four `correction-audio` recordings; `unclear_ayah` on 104:2 for the user clip that motivated this.

## 0.3.0

Correction mode can now flag harakah (short-vowel) errors.

- **`CorrectionIssue.kind: "possible_vowel"`.** A word whose consonant skeleton matches (distance ≤ 0.15) but whose aligned short vowel differs from the expected one, with the same clear-anchor and 12-frame persistence rules as omissions and substitutions. The word-final vowel (case ending) is never used as evidence: waqf drops it and the model's Quranic prior confidently rewrites it on clean audio. A retry that repeats a confident vowel error does not count as corrected.
- **`WordVerdict.vowelErrors` / `vowelMargin`.** Count of aligned vowel substitutions in the word and `p(heard vowel) − p(expected vowel)` at the token's peak frame (min over mismatches). Both are `0` when none.
- **`CtcToken.vowels` / `HeardChar.vowels`.** For tokens ending in a short vowel, the probabilities of the same token spelled with fatha, damma, kasra at its peak frame. The vocab is consonant(+shadda)+vowel, so `ببُ` has siblings `ببَ`, `ببِ`.
- **`CorrectionThresholds`, `DEFAULT_CORRECTION_THRESHOLDS`, `CorrectionController.thresholds`.** `vowelMargin` (default `0.05`) and `vowelWordMargin` (default `0.5`). Calibrated on 309 clean clips / 106 min: professional recitations produce zero vowel mismatches; crowd-sourced TLOG clips produce 2 flags that look like genuine reciter errors.
- **`ZipformerSession.verdicts()`.** Public read of the active tracker's latest word verdicts, for debug bundles.
- **`vowelMismatches()`** exported for tests and tooling.

## 0.2.1

Browser hang fix, packaging, and README that an outside consumer can follow.

- **EP default.** `{ ort, model }` now picks `["wasm"]` under onnxruntime-web and `["cpu"]` under onnxruntime-node (`listSupportedBackends` when present, else `ort.env.wasm`). Override with `executionProviders`. On web, `ort.env.wasm.numThreads` defaults to `1` unless the caller set it — pthread init hangs in workers without COOP/COEP.
- **FastConformer validation.** `createTilawaSession` / `createRecognitionSession({ engine: "fastconformer" })` throw `Error("fastconformer engine requires assets: vocab, ctcTokens, quran ...")` listing the missing keys before touching them.
- **Packaging.** `files` is `dist/`, `README.md`, `CHANGELOG.md`, `LICENSE`, `NOTICE.md`. Source maps and `src/` are no longer packed.
- **README.** Browser quick start uses `onnxruntime-web`, documents EP / `numThreads` / `wasmPaths` (Vite copies wasm by default), GitHub release asset URLs, licence split, and a Node snippet that matches the 300 ms / `stop()` / events path.

## 0.2.0

### Zipformer is now the default engine

The streaming Zipformer phoneme engine, previously only in the web demo, is now
part of the SDK and is what you get by default.

- **`createRecognitionSession(options)`** — new top-level factory with an
  `engine: "zipformer" | "fastconformer"` selector. Defaults to `"zipformer"`
  (`DEFAULT_ENGINE`). Returns a `RecognitionSession`: `feed()`, `stop()` /
  `flush()`, `reset()`, plus the underlying engine session.
- **`createZipformerSession(options)` / `ZipformerSession`** — the default engine
  directly. 16 kHz PCM → Kaldi fbank → streaming Zipformer2-CTC over 251
  tajweed-phoneme tokens → whole-Quran phoneme n-gram search → per-surah online DP
  tracker → per-word verdicts → the same `WorkerOutbound` verse events the
  FastConformer path emits. Exposes `transcript`, `tallies`, `verses`,
  `engineState`, and `config`.
- **ONNX injection, two shapes.** `{ ort, model }` for web and node (model bytes or
  a loader); `{ session, Tensor }` for React Native, where
  `InferenceSession.create()` takes a file path. No runtime is imported by the
  package.
- **`DEFAULT_ZIPFORMER_IO`** — the shipped model's I/O manifest is bundled, so only
  custom exports need an `io` override.
- The whole engine is exported from the package root (`src/recitation/`): engine,
  fbank, CTC decoder, corpus, search, alignment, phoneme cost table, and the
  event-emission helpers.

### Unchanged

`createTilawaSession(runner, assets, options?)`, `SessionRunner`, `TilawaAssets`,
`QuranDB`, `TextCTCDecoder`, `RecitationTracker`, and the `StreamingConfig`
presets keep their names and behaviour. Existing code runs untouched.

### Verified

- Zipformer streaming, median of 3 repeats: v1 53/53, v2 43/43 — 100% recall,
  precision, and sequence accuracy on both.
- Python lab harness on v1: 100% / 100% / 100%.
- 110 TypeScript test cases across `packages/core` (60) and `web/frontend` (50).

### React Native

No DOM, `Worker`, `fetch`, `TextDecoder`, or top-level `await` in the package;
typed arrays throughout. `BigInt64Array` (for the model's `int64` cache states) is
the only runtime requirement beyond ES2020, and a missing one now fails with an
explicit error. Setup walkthrough: `examples/react-native.md`.

## 0.1.0

Initial release. FastConformer text-CTC pipeline behind `createTilawaSession()`,
with the `SessionRunner` injection seam, `QuranDB` matching, and the streaming
`RecitationTracker`.
