# Tilawa for Flutter

Live, word-by-word Quran recitation tracking and memorization-mistake detection, fully on the device, on iOS, Android, macOS and the web. It runs the same engine as `@tilawa/core` and sends the same sessions and events. **Experimental.**

The plugin adds no engine of its own. It wraps the [Swift SDK](../tilawa-swift/README.md) on iOS and macOS, the [Android SDK](../tilawa-android/README.md) and `@tilawa/core/web` in the browser.

| Platform | Minimum | Engine |
|---|---|---|
| iOS | 15.4 | Swift SDK, through Swift Package Manager |
| macOS | 14 | Swift SDK, through Swift Package Manager |
| Android | API 24 | Android SDK (`dev.tilawa:tilawa-android`) |
| Web | a browser with WebAssembly | `@tilawa/core/web` |

Flutter 3.41 or later.

## Install

```yaml
dependencies:
  tilawa_sdk:
    git:
      url: https://github.com/yazinsai/tilawa
      path: packages/tilawa-flutter
```

It isn't on pub.dev yet.

### iOS and macOS

The plugin is a Swift package, with no CocoaPods podspec: Flutter builds plugins with Swift Package Manager by default (3.50 does). ONNX Runtime comes with it as a prebuilt binary (52 MB, downloaded once).

- Set the deployment target to iOS 15.4 and macOS 14 (`IPHONEOS_DEPLOYMENT_TARGET` and `MACOSX_DEPLOYMENT_TARGET` in the Runner target).
- To use `listen`, add `NSMicrophoneUsageDescription` to `Info.plist`:

  ```xml
  <key>NSMicrophoneUsageDescription</key>
  <string>Tilawa listens to your recitation to follow along and flag mistakes. Audio stays on this device.</string>
  ```

- On macOS, add `com.apple.security.network.client` (the first download, telemetry) and `com.apple.security.device.audio-input` (`listen`) to both entitlements files.

### Android

- To use `listen`, declare the microphone permission in `android/app/src/main/AndroidManifest.xml`. The plugin asks for it the first time you call `listen`.

  ```xml
  <uses-permission android:name="android.permission.RECORD_AUDIO" />
  ```

- `dev.tilawa:tilawa-android` isn't on Maven Central yet. Until it is, publish it from a checkout of this repository into a Maven folder there. (`includeBuild` doesn't work: Flutter needs a newer Android Gradle plugin than the SDK's build uses.)

  ```bash
  cd path/to/tilawa/packages/tilawa-core && npm ci && npm run build   # the engine bundle the AAR carries
  cd ../tilawa-android && ./gradlew :tilawa-android:publish           # writes build/repo
  ```

  Then add that folder to the repositories in `android/build.gradle.kts`:

  ```kotlin
  allprojects {
      repositories {
          google()
          mavenCentral()
          maven("path/to/tilawa/packages/tilawa-android/build/repo")
      }
  }
  ```

  Once the SDK is on Maven Central, the plugin's dependency resolves from there and the extra repository goes.

Ship per-ABI APKs or an App Bundle: ONNX Runtime adds about 38 MB per ABI, and `--target-platform` alone keeps every ABI's copy. `flutter build apk --split-per-abi` (the example's arm64 APK is 54 MB) or `flutter build appbundle`.

### Web

Nothing to add. The plugin ships `@tilawa/core/web` as one ES module (`assets/tilawa-web.js`, 1.1 MB, bundled into web builds only) and imports it when you call `Tilawa.create`. The model, the Quran reference and ONNX Runtime's WebAssembly files download from `https://tilawa.dev/v3/` (or your `assetBase`), as on any Tilawa web app.

- The microphone needs `https` or `localhost`. Call `listen` from a tap.
- With a Content Security Policy, allow `connect-src https://tilawa.dev` and `script-src 'wasm-unsafe-eval'`.

## Quickstart

```dart
import 'package:tilawa_sdk/tilawa_sdk.dart';

// Once per app session, early: it downloads the model (25 MB lite) and the reference (8.5 MB) the first time,
// then builds the engine's tables, which takes a few seconds on a phone. Show loading until it completes.
final tilawa = await Tilawa.create(TilawaOptions(onProgress: (p) => print('${p.stage} ${p.fraction}')));

final session = await tilawa.startMemorization(const Passage(surah: 36, fromAyah: 1, toAyah: 5));
session.events.listen((event) {
  switch (event) {
    case PositionEvent p:
      if (p.observed.firstOrNull?.word case final word?) highlight(word); // (surah, ayah, word), 1-based
    case CheckerEvent m when m.state == 'confirmed' || m.due:
      showMistake(m.id, m.errorClass, m.location);
    case CheckerEvent m when m.state != 'suspected':
      hideMistake(m.id); // resolved or uncertain
    default:
  }
});

final microphone = await session.listen(); // asks for the microphone the first time; once per session
// …
await microphone.stop();                   // stops the microphone, then ends the session
print(await session.mistakes());
await session.dispose();
await tilawa.dispose();
```

`startFreeRecitation()` starts a session that finds the place anywhere in the Quran. Both take an optional `SessionPolicy(confirm: Confirm.nextWord, minConfidence: 0.6, countSelfCorrections: false)`. `pronunciation: Pronunciation.all` (or `Pronunciation.only(['madd_natural'])`) turns on Pronunciation Mode.

The engine returns positions, not text. Show the words from your own Quran text: `word` indexes an ayah's Uthmani words as the reference lists them.

### Your own audio

If your app records audio itself, skip `listen` and push mono float samples:

```dart
await session.pushAudio(samples, sampleRate: 16000); // Float32List
final drained = await session.end();
```

Push 16 kHz. Other rates work, but the engine then resamples in JavaScript, several times the cost of the rest of the session on a phone. Pushes run in call order; their events arrive on `events`.

## Events

`session.events` sends the `capabilities` event first, then every event from the moment you listen, and is done when the session ends. Listen before you push audio. If an inference failure ended the session, the stream emits that `TilawaException` first.

Events are schema v1, the same on every Tilawa platform ([reference](../../docs/api.md#events-schema-v1)): `CapabilitiesEvent`, `PositionEvent` and `CheckerEvent` type the fields an app reads, and an event type this version doesn't know arrives as `OtherEvent(type, json)`. Every event keeps `json`, the event exactly as the engine sent it, so a later engine's fields and events need no plugin release. States and error classes are strings, an open set.

Show a mistake once it is `confirmed`, or `suspected` with `due` (an omission still owed). Take it down if the same `id` later ends `resolved` or `uncertain`.

## Errors

Every error is a `TilawaException` with a `name`, a `message` and, for some, a `detail`, named as in the [API reference](../../docs/api.md#errors): `TilawaLoadError` (detail: `model` or `reference`), `SessionEndedError`, `MicrophoneError` (detail: `denied`, `unavailable`, or `busy` when the session is already listening), `RangeError` for an empty or reversed passage, and the hosts' `ModelIntegrityError`, `DownloadError` and `OrtError`.

## Options

| `TilawaOptions` | Default | Meaning |
|---|---|---|
| `tier` | `TilawaTier.auto` | `lite`, `full`, or `auto`: lite on phones, full on a Mac, the browser's best guess on the web. |
| `models` | `v3` | `v2` loads the 2.0 models, `v1` the 1.0 models. |
| `assetBase` | `https://tilawa.dev/v3/` | A mirror for the models, the reference and (on the web) ONNX Runtime. |
| `threads` | `1` | ONNX Runtime threads. |
| `telemetry` | `true` | See [Telemetry](#telemetry). |
| `onProgress` | none | Download progress of the model and the reference. |

## Reports

Let readers tell the Tilawa team (or your own server) when the engine got it wrong: a warning that wasn't a mistake, or a mistake it missed. A report is a short clip and what the engine showed, the same `report.json` and `audio.wav` as [`@tilawa/core/report`](../../docs/reporting.md#native-apps), on every platform. Recording is off until you start it, and nothing is built or sent without the reader's consent.

```dart
// What the reader agreed to in your consent screen. For the Tilawa team's endpoint, show the wording of
// tilawa-help-report 2026-11-report-1 (docs/privacy.md) and pass that version.
const consent = ReportConsent(policy: 'tilawa-help-report', version: '2026-11-report-1', send: true);
final session = await tilawa.startFreeRecitation();
final recorder = await session.startRecording(source: 'com.example.hifz'); // keeps the last 45 s in memory

// The reader taps "That's not a mistake" under a warning and agrees to send it:
final report = await recorder.report(IncidentKind.falseWarning, eventId: warning.id, claim: const ReportClaim(answer: ClaimAnswer.no), consent: consent);
final receipt = await Tilawa.sendReport(report); // or endpoint: yourEndpoint, headers: {...}
print(receipt.deleteToken);                       // show it to the reader once: it deletes the report
await recorder.dispose();                         // drops the audio; otherwise it goes with session.dispose(), or 10 minutes after the session ends
```

`report` waits for 5 s of audio after the moment, or for the session to end. `sendReport` retries the same bytes on network errors, 429 and 5xx, and throws `TilawaException` named `ConsentError` without consent, or `ReportSendError` (detail: the HTTP status) for other 4xx replies. `headers` need an `endpoint`. To send later, save `report.json` and `report.wav` and rebuild with `TilawaReport(json, wav)`.

## Telemetry

On by default, as on every Tilawa platform: anonymous counts of sessions started and ended, their recited length, and load and inference errors. Never audio, text, Quran positions or anything about the user. Each report names the platform as `flutter-ios`, `flutter-macos`, `flutter-android` or `flutter-web`, and the app as your bundle id, package name or web hostname. Details are in [docs/telemetry.md](../../docs/telemetry.md).

To turn it off:

```dart
final tilawa = await Tilawa.create(const TilawaOptions(telemetry: false));
```

## How it works

`lib/tilawa_sdk.dart` talks to one host per platform over two channels: method calls on `dev.tilawa/methods`, and on `dev.tilawa/events` the engine's own event JSON, tagged with its session. The hosts are `darwin/` (Swift, over the Swift SDK), `android/` (Kotlin, over the Android SDK) and `lib/src/web.dart` (over `@tilawa/core/web`, with `dart:js_interop`). Each SDK runs the engine off the UI thread. Events are decoded once, in Dart, the same way on every platform.

## Develop

```bash
flutter test                      # Dart API against a mocked host, no network
(cd ../tilawa-android && ./gradlew :tilawa-android:publish)   # Android only: the SDK the example builds against
cd example
flutter test integration_test -d <device>   # the real lite model on Yā-Sīn 36:1–5 (downloads it the first time)
flutter run -d <device>
```

The example downloads the lite model, listens to the microphone, and has two debug inputs that play the bundled Yā-Sīn clip (16 kHz) in real time: whole, and with ayah 3 cut out, which the checker flags as a skipped passage. It shows the tracked place, the warnings and the words heard.

`assets/tilawa-web.js` is a build of `packages/tilawa-core`'s web entry with ONNX Runtime inside. After changing the engine or bumping its pin, run `npm run sync-flutter` in `packages/tilawa-core`; its vitest suite fails while the copy is stale.

In this repository the plugin builds against the Swift SDK in the same checkout (`darwin/tilawa_sdk/Package.swift` looks for it); from a release it would use `https://github.com/yazinsai/tilawa` from 2.3.0 (tag `v2.3.0`).

The package is `tilawa_sdk`, not `tilawa`: Flutter names a plugin's Swift module after the package, and Xcode compares module names without case, so a module `tilawa` can't import the Swift SDK's `Tilawa`.
