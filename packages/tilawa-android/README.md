# Tilawa for Android

Live, word-by-word Quran recitation tracking and memorization-mistake detection, on the device. This is `@tilawa/core`'s own engine (the same file npm ships as `@tilawa/core/embedded`) running in QuickJS inside your app, with ONNX Runtime for the model. You get the same sessions and events as on the web, Node and React Native. See [ADR 0002](../../docs/adr/0002-native-sdks-embed-the-js-engine.md).

**Experimental.** On Maven Central as `dev.tilawa:tilawa-android`.

The default build uses the hosted ONNX models. For a smaller build with your own `.tflite` files, see [LiteRT](LITERT.md).

## Install

```kotlin
// app/build.gradle.kts (with mavenCentral() in your repositories)
dependencies {
    implementation("dev.tilawa:tilawa-android:3.1.0")
}
```

To build against a checkout of this repository instead, build the engine bundle first (`cd packages/tilawa-core && npm ci && npm run build`, see [The engine bundle](#the-engine-bundle)), then `includeBuild("path/to/tilawa/packages/tilawa-android")` in `settings.gradle.kts`. That needs your app on the same Android Gradle plugin as this build (8.13). Otherwise run `./gradlew :tilawa-android:publishAllPublicationsToLocalRepository` here and add `maven("path/to/tilawa/packages/tilawa-android/build/repo")` to your app's repositories.

**minSdk 24.** onnxruntime-android sets that floor. QuickJS and the microphone code would run on 21.

## Permissions

- `INTERNET` is declared by the library. The model and the Quran reference are downloaded once, and telemetry is sent.
- `RECORD_AUDIO` is yours to declare and request, and only if you use `session.listen()`. Without it, `listen()` throws `TilawaException` with name `MicrophoneError` and detail `denied`.

```xml
<uses-permission android:name="android.permission.RECORD_AUDIO" />
```

## Quickstart

```kotlin
// Once per app session, early: it downloads the lite model (24.7 MB) and the reference (8.5 MB) the first time, then
// builds the engine's tables, which takes a few seconds on a phone. Show loading until it returns.
val tilawa = Tilawa.create(context)

val session = tilawa.startMemorization(Passage(surah = 36, fromAyah = 1, toAyah = 5))
scope.launch {
    session.events.collect { event ->
        when (event) {
            is TilawaEvent.Position -> event.observed.firstOrNull()?.word?.let(::highlight) // WordRef(surah, ayah, word)
            is TilawaEvent.Checker -> if (event.state == "confirmed" || event.due) showMistake(event) else if (event.state != "suspected") hideMistake(event.id)
            else -> {}
        }
    }
}
val microphone = session.listen()   // needs RECORD_AUDIO
// ...
microphone.stop()                   // ends the session: every open mistake is decided
session.dispose()
tilawa.dispose()                    // when the app no longer needs it
```

Start collecting `events` before audio flows. Like `@tilawa/core`'s `subscribe`, it starts with the `capabilities` event and then delivers every event from that moment. It completes when the session ends or is disposed. If an inference failure ended the session, the microphone's included, the flow throws that `TilawaException`. `session.dispose()` also stops the session's microphone.

### Your own audio

Skip `listen()` and push mono float samples:

```kotlin
val events: List<TilawaEvent> = session.pushAudio(samples, sampleRate = 16_000)
val last = session.end()
```

**Push 16 kHz.** Other rates work, but the engine then resamples in JS, and in QuickJS its windowed sinc costs several times the rest of the session: about 490 ms per audio second at 44.1 kHz against about 80 at 16 kHz on an emulator (see [Measured](#measured)), too slow for real time on a phone. Record at 16 kHz (`AudioRecord` and most Flutter recorders can) or resample natively before pushing.

Pushes run one at a time, in call order. Never call into the session from an audio callback that must not block. Copy the samples and push them from a coroutine.

## API

| Kotlin | `@tilawa/core` |
|---|---|
| `suspend Tilawa.create(context, TilawaOptions(tier, assetBase, threads, providers, recordEvidence, telemetry, onProgress, extra, telemetryPlatform))` | `createTilawa(options)` |
| `tilawa.capabilities`, `tilawa.model` | same |
| `suspend tilawa.startFreeRecitation(policy?)`, `startMemorization(Passage, policy?)` | same |
| `suspend tilawa.dispose()` | same |
| `session.events: Flow<TilawaEvent>` | `session.subscribe(fn)` |
| `suspend session.pushAudio(FloatArray, sampleRate)`, `end()`, `mistakes()` | same |
| `session.dispose()`, `session.isEnded` | `dispose()`, `state` |
| `session.listen(): Microphone`, `suspend microphone.stop()` | `tilawa.listen(session)` (web) |

`SessionPolicy(confirm, minConfidence, countSelfCorrections, evidenceMs, pronunciation, extra)` mirrors [`SessionPolicy`](../../docs/api.md#sessionpolicy). `extra` on the options and the policy passes any other field through as JSON, so options a later engine adds need no release of this library. `pronunciation = SessionPolicy.Pronunciation.All` (or `Only(listOf("madd_natural"))`) turns on Pronunciation Mode.

**Events** are schema v1, as in [the API reference](../../docs/api.md#events-schema-v1): `TilawaEvent.Capabilities`, `Position` and `Checker` type the fields an app reads, and every event keeps `json`, the event exactly as the engine wrote it, with any field this version doesn't type. An event type this version doesn't know arrives as `TilawaEvent.Other(type, json)`. A Flutter plugin can forward `event.json` over an event channel unchanged.

**Errors** are `TilawaException(name, message, detail)`, named as in [Errors](../../docs/api.md#errors): `TilawaLoadError` (detail `model` or `reference`), `SessionEndedError`, `MicrophoneError` (detail `denied` or `unavailable`), `RangeError` for an empty or reversed passage.

**Threads.** Each `Tilawa` runs its engine on one thread of its own with a 4 MB stack (QuickJS itself is limited to 1 MB of it). Every suspend function may be called from any thread. Collect `events` wherever you like: they are produced on the engine thread. `onProgress` is called on that thread too.

**Files.** The model and the reference are cached in `noBackupFilesDir/tilawa` (not in backups), checked for size on each start, and verified by SHA-256 when downloaded. Storing a new model version deletes the old one.

## Reports

Let readers tell the Tilawa team (or your own server) when the engine got it wrong: a warning that wasn't a mistake, or a mistake it missed. A report is a short clip and what the engine showed, the same `report.json` and `audio.wav` as [`@tilawa/core/report`](../../docs/reporting.md#native-apps). Recording is off until you start it, and nothing is built or sent without the reader's consent.

```kotlin
// What the reader agreed to in your consent screen. For the Tilawa team's endpoint, show the wording of
// tilawa-help-report 2026-11-report-1 (docs/privacy.md) and pass that version.
val consent = ReportConsent("tilawa-help-report", "2026-11-report-1", send = true)
val session = tilawa.startFreeRecitation()
val recorder = session.startRecording("com.example.hifz") // keeps the last 45 s in memory

// The reader taps "That's not a mistake" under a warning and agrees to send it:
val report = recorder.report(IncidentKind.FalseWarning, eventId = warning.id, claim = ReportClaim(ReportClaim.Answer.No), consent = consent)
val receipt = Tilawa.sendReport(report) // or Tilawa.sendReport(report, yourEndpoint, headers)
println(receipt.deleteToken)            // show it to the reader once: it deletes the report
recorder.dispose()                      // drops the audio; otherwise it goes 10 minutes after the session ends
```

`report` waits for 5 s of audio after the moment, or for the session to end. `sendReport` retries the same bytes on network errors, 429 and 5xx, and throws `TilawaException` named `ConsentError` without consent, or `ReportSendError` (`detail`: the HTTP status) for other 4xx replies. To send later, save `report.json` and `report.wav` and rebuild with `TilawaReport(json, wav)`.

## Telemetry

On by default, as on every `@tilawa/core` platform: anonymous counts of sessions started and ended, their recited length, and load and inference errors, with `platform: "android"` and your package name as `app`. Never audio, text, positions or user identity. The install id lives in the `dev.tilawa` SharedPreferences, and requests go out with `HttpURLConnection` off the engine thread. A session's start is sent as it starts. See [docs/telemetry.md](../../docs/telemetry.md).

```kotlin
Tilawa.create(context, TilawaOptions(telemetry = false))
```

`telemetryPlatform` names a wrapper instead of `android`: the Flutter plugin sends `flutter-android`.

## APK size

What the library adds to an app, per ABI, in MB: the stripped native libraries and the engine bundle, as stored in the APK (native libraries are stored uncompressed from minSdk 23) and compressed as a download. ONNX Runtime's full Android build is 96% of it. Ship per-ABI APKs or an App Bundle, never a universal APK.

| ABI | libtilawa.so (QuickJS + shim) | ONNX Runtime 1.32.0 | engine bundle | in the APK | download |
|---|---|---|---|---|---|
| arm64-v8a | 1.0 | 36.4 | 0.5 | **37.9** | 14.3 |
| armeabi-v7a | 0.7 | 25.9 | 0.5 | 27.0 | 13.0 |
| x86_64 | 1.1 | 45.1 | 0.5 | 46.6 | 17.1 |
| x86 | 1.2 | 43.4 | 0.5 | 45.1 | 16.8 |

The example app's minified arm64-v8a release APK is 38.4 MB. ONNX Runtime can be built with only the operators the models use (a reduced-operator build), which would cut its share several times; that is the lever if size matters.

## Measured

An arm64 emulator (Android 14, 4 GB) on an Apple M4 Mac mini, not a phone, while the Mac was also busy with other builds (load average 4–19), so the spread is wide. Ranges are over every run. Lite tier, one ONNX Runtime thread, Yā-Sīn 36:1–5 (28.6 s).

| | |
|---|---|
| `create`, first run (download from tilawa.dev, verify, build tables) | 15.5 s |
| `create`, files cached (every later launch) | 3.3–8.5 s (release build 4.4 s) |
| JS + inference per audio second, 16 kHz pushed back to back (instrumentation test) | 77–80 ms |
| the same, pushed in real time from the example app | 154–186 ms |
| the same clip pushed at 44.1 kHz (the engine resamples in JS) | 488–834 ms |

On the build machine's JVM, the same QuickJS and ONNX Runtime's desktop build spend about 63 ms of JS and 37 ms of model per audio second at 16 kHz, within the range the ADR's own QuickJS benchmark (`packages/tilawa-core/scripts/bench-embedded.mjs`) gave on the same Mac under the same load (51–216 ms/s of JS, `create` 3.6–4.6 s). Real-time pushes cost more than back-to-back ones because the CPU idles between them and starts each one cold. At 16 kHz even the slowest figure is 0.19 of a core: real time with five times headroom. `create` is the ADR's known cost (it builds the engine's whole-Quran tables): call it early and show loading.

## How it is built

### QuickJS

The library compiles Bellard's QuickJS 2026-06-04 (`src/main/cpp/quickjs/`, the files the library needs from `quickjs-2026-06-04.tar.xz`, SHA-256 `b376e839b322978313d929fd20663b11ba58b75df5a46c126dd19ea2fa70ad2a`, unmodified) and a 200-line JNI shim (`src/main/cpp/tilawa_jni.c`) with the NDK's CMake.

Why not a binding from Maven: the host contract needs five calls (create, evaluate, call with a buffer, a host callback, free) and zero-copy tensors, nothing more. The maintained bindings marshal general values instead and each pins its own engine: quickjs-wrapper 3.2.0 (2025) an older QuickJS, quickjs-kt (`1.0.0-alpha13`, 2024) quickjs-ng. The ADR measured this exact QuickJS release about 20% faster than quickjs-ng on this engine. Building it ourselves adds no dependency and keeps the binary to the engine and the shim.

To update QuickJS, replace the files in `src/main/cpp/quickjs/` from a new release tarball and run the tests.

### The engine bundle

The AAR ships `packages/tilawa-core/dist/embedded/tilawa-embedded.js` as the asset `tilawa/tilawa-embedded.js`. A Gradle task per variant (`debugEngineBundle`, `releaseEngineBundle`) copies it from the built `@tilawa/core` in this repo into the variant's generated assets. The build fails with instructions when it is missing. The library's version is `@tilawa/core`'s (`packages/tilawa-core/package.json`), so the engine an Android release carries is the one npm shipped at that version. A lab fold reaches Android through the normal pin bump in `@tilawa/core` and a rebuild here, with no Kotlin change. The JVM tests run the copied asset, and one of them checks it is byte-identical to the built bundle.

## Tests

```bash
cd packages/tilawa-core && npm ci && npm run build     # the engine bundle
cd ../tilawa-android
./gradlew test                                          # JVM, no network: QuickJS and ONNX Runtime on the build machine
./gradlew connectedDebugAndroidTest                     # a device or emulator: the real v3 lite model
```

- **`./gradlew test`** builds libtilawa for the build machine as well (task `hostJni`, the same CMake project) and runs the engine with ONNX Runtime's desktop build. On the tiny fixture models in `packages/tilawa-core/test/fixtures` (one of them with extra output heads) it recites the Yā-Sīn test clip and expects exactly the events `@tilawa/core/node` produces (`src/sharedTest/fixtures/expected/`). With the v3 lite model in `~/.cache/tilawa` it runs the three lite scenarios below and gets Node's events byte for byte; without it that test is skipped. The model and the reference are served from a folder as `file://` URLs, so download, verification and the cache run too. Telemetry is checked against a server on localhost: on by default with `platform: "android"` and the app id, nothing sent with `telemetry = false`. Nothing reaches the network.
- **`connectedDebugAndroidTest`** packs the v3 lite model from `~/.cache/tilawa` (where `@tilawa/core/node` caches it, or `-Ptilawa.modelsDir=...`) into the test APK. On the device it expects `@tilawa/core/node`'s events for the near-silent fixture clip, for Yā-Sīn 36:1–5 in free recitation, and for a memorization of 36:1–5 with ayah 3 cut out (a `skipped_passage`, suspected then confirmed). Every field must match, except the scores (`confidence`, `cost`, `per`), which may differ by 0.05: ONNX Runtime's int8 kernels on arm64 return log-probabilities up to 0.23 apart from the macOS build Node uses, on identical inputs. On the emulator the first two scenarios are byte-identical and the third differs only in its scores. It also logs the timings under [Measured](#measured) (`adb logcat -s TilawaBench`). It is skipped when the model isn't there.
- `node scripts/expected-events.mjs` regenerates the expected events from `@tilawa/core/node`.

## Example app

`example/` downloads the lite model, listens to the microphone and shows the tracked place, the words heard and the mistakes. Debug builds add two buttons that play the Yā-Sīn test clip in real time at 16 kHz, as the microphone delivers it (one with ayah 3 cut out), and show the engine's cost per audio second.

```bash
./gradlew :example:installDebug
./gradlew :example:assembleRelease   # arm64-v8a only, minified, signed with the debug key
```
