# Tilawa for iOS and macOS

Live, word-by-word Quran recitation tracking and memorization-mistake detection in Swift, fully on-device. It runs the same engine as `@tilawa/core` and sends the same sessions and events. **Experimental**: tested on the iOS Simulator and macOS, not yet on an iPhone.

iOS 15.4+ and macOS 14+. One dependency: ONNX Runtime 1.24.3, which SwiftPM fetches as a prebuilt binary (52 MB, once).

## Install

In Xcode, choose **File > Add Package Dependencies** and enter `https://github.com/yazinsai/tilawa`. Or, in `Package.swift`:

```swift
.package(url: "https://github.com/yazinsai/tilawa", from: "2.3.0"),
// and in your target:
.product(name: "Tilawa", package: "tilawa"),
```

## Permissions

To use `listen`, add `NSMicrophoneUsageDescription` to your app's `Info.plist`:

```xml
<key>NSMicrophoneUsageDescription</key>
<string>Tilawa listens to your recitation to follow along and flag mistakes. Audio stays on this device.</string>
```

A sandboxed macOS app also needs the `com.apple.security.device.audio-input` entitlement, and `com.apple.security.network.client` for the first download.

## Quickstart

```swift
import Tilawa

// Once per app session, early: it downloads the model (25 MB lite) and the reference (8.5 MB) the first time,
// then builds the engine's tables, which takes a few seconds on a phone. Show loading until it returns.
let tilawa = try await Tilawa.create(TilawaOptions(onProgress: { p in print(p.stage, p.fraction) }))

let session = try await tilawa.startFreeRecitation()
Task {
	for try await event in session.events {
		switch event {
		case .position(let p):
			if let word = p.observed.first?.word { highlight(word) } // WordRef: surah, ayah, word (1-based)
		case .checker(let m) where m.state == .confirmed:
			mark(m.location, m.errorClass)
		default:
			break
		}
	}
}

let mic = try await tilawa.listen(session) // asks for microphone access the first time
// …
_ = try await mic.stop()                  // stops the microphone, then ends the session
print(try await session.mistakes())
await tilawa.dispose()
```

`startMemorization(Passage(surah: 18, fromAyah: 60, toAyah: 70), policy: SessionPolicy(confirm: .nextWord))` starts a session for a declared passage. `SessionPolicy(pronunciation: .all)` (or `.only(["madd_natural"])`) turns on Pronunciation Mode. `SessionPolicy(refinements: ["passageHold": false])` follows a reader who leaves the declared passage's order, instead of waiting at their place. The engine returns positions, not text. Show words from your own Quran text. The reference the SDK downloads, `<cacheDirectory>/reference/ref-v6-45.json`, stores each ayah's Uthmani words in a compact dictionary (`dict` + `packedAyahs`), as the example app reads.

`tier: .auto` (the default) loads Tilawa v6 `lite` (41.7 MB total: 25.7 MB streaming model + 13.7 MB verifier + 2.3 MB packed reference) on iOS and macOS.

## Your own audio

`listen` covers the microphone. If your app records audio itself, push it to the session:

- `session.pushAudio(buffer)` takes an `AVAudioPCMBuffer` in any format. It mixes the buffer to mono and resamples it to 16 kHz natively. Call it from one thread, such as your tap's callback.
- `session.pushAudio(samples, sampleRate:)` takes mono `[Float]`. Push 16 kHz. The engine resamples any other rate in JavaScript, which costs about ten times the rest of the session (measured on an M4, in a JSContext without a JIT: 439 ms of JavaScript per audio second at 44.1 kHz, against 42 ms at 16 kHz).

Both return at once and can be called from any thread. Pushes run in call order, and their events arrive on `session.events`. `try await session.end()` drains the model and decides every open mistake.

## Events

`session.events` is an `AsyncThrowingStream<TilawaEvent, Error>`. It sends the `capabilities` event first and then every event, and it finishes when the session ends or is disposed. Each access makes a new stream. If an inference failure ends the session, the stream throws that error.

The events are schema v1, the same as on every Tilawa platform. See the [event reference](../../docs/api.md#events-schema-v1). Decoding never drops an event:

- Unknown fields are ignored by the typed structs.
- Unknown states and error classes keep their raw value (`TrackerState`, `CheckerState` and `ErrorClass` are open sets).
- An event type this SDK doesn't know arrives as `.other(type:json:)`.
- Every event's `json` is the event exactly as the engine sent it, unknown fields included. A Flutter plugin can forward it as is.

Show a `checker` mistake once it is `confirmed`, or `suspected` with `due == true` (an omission still owed). Take it down if the same `id` later ends `resolved` or `uncertain`.

## Errors

Every error is a `TilawaError` with a `name` and a `message`, named as in the [API reference](../../docs/api.md#errors):

| `name` | When |
|---|---|
| `TilawaLoadError` | `create` couldn't load the model or the reference. `stage` is `model` or `reference`. |
| `ModelIntegrityError` | A downloaded file's size or sha256 didn't match the registry. Nothing is cached. |
| `DownloadError` | A download failed (offline, HTTP error). It reaches you inside `TilawaLoadError`. |
| `MicrophoneError` | `listen` couldn't open the microphone. `reason` is `denied` or `unavailable`. |
| `RangeError` | `startMemorization` got an empty or reversed passage. |
| `OrtError` | ONNX Runtime failed. |

## Reports

Let readers tell the Tilawa team (or your own server) when the engine got it wrong: a warning that wasn't a mistake, or a mistake it missed. A report is a short clip and what the engine showed, the same `report.json` and `audio.wav` as [`@tilawa/core/report`](../../docs/reporting.md#native-apps). Recording is off until you start it, and nothing is built or sent without the reader's consent.

```swift
// What the reader agreed to in your consent screen. For the Tilawa team's endpoint, show the wording of
// tilawa-help-report 2026-11-report-1 (docs/privacy.md) and pass that version.
let consent = ReportConsent(policy: "tilawa-help-report", version: "2026-11-report-1", send: true)
let session = try await tilawa.startFreeRecitation()
let recorder = try await session.startRecording(source: "com.example.hifz") // keeps the last 45 s in memory

// The reader taps "That's not a mistake" under a warning and agrees to send it:
let report = try await recorder.report(.falseWarning, eventId: warning.id, claim: ReportClaim(answer: .no), consent: consent)
let receipt = try await Tilawa.sendReport(report) // or sendReport(report, to: yourEndpoint, headers: [...])
print(receipt.deleteToken ?? "")                  // show it to the reader once: it deletes the report
recorder.dispose()                                // drops the audio; otherwise it goes 10 minutes after the session ends
```

`report(_:eventId:atMs:claim:consent:)` waits for 5 s of audio after the moment, or for the session to end. `sendReport` retries the same bytes on network errors, 429 and 5xx, and throws `TilawaError` named `ConsentError` without consent, or `ReportSendError` (`reason`: the HTTP status) for other 4xx replies. To send later, save `report.json` and `report.wav` and rebuild with `TilawaReport(json:wav:)`.

## Telemetry

The SDK sends a few anonymous usage counts to the Tilawa team: sessions started and ended with their length, and errors. It never sends audio, text, Quran positions or anything about the user. It sends your bundle id as the app and keeps a random install id in `UserDefaults`. Details are in [docs/telemetry.md](../../docs/telemetry.md).

To turn it off:

```swift
let tilawa = try await Tilawa.create(TilawaOptions(telemetry: false))
```

A session's start is sent as it starts, so a session cut off mid-way still counts.

The package carries a privacy manifest (`PrivacyInfo.xcprivacy`), which Xcode adds to your app's privacy report. It declares the use of `UserDefaults` (reason `CA92.1`) and what telemetry collects by default. None of it is linked to the user's identity or used for tracking.

| Data type | What it is | Purpose |
|---|---|---|
| Device ID | the random install id | Analytics |
| Product Interaction | sessions started and ended, their mode and length | Analytics |
| Other Diagnostic Data | errors | App Functionality |

The manifest can't follow your options. With `telemetry: false` the SDK collects none of this, and your answers in App Store Connect can say so. The manifest doesn't cover `sendReport` either: if your app offers it, declare the audio and what the reader writes in your own manifest.

## Options

| `TilawaOptions` | Default | Meaning |
|---|---|---|
| `tier` | `.auto` | `.lite` or `.auto` (both resolve to Tilawa v6 `lite` in 3.0+). |
| `assetBase` | `https://tilawa.dev/v6/` | A mirror for the models and the reference. |
| `threads` | `1` | ONNX Runtime intra-op threads. |
| `recordEvidence` | `false` | Keep each session's phoneme evidence for `session.evidenceJSON()`. |
| `telemetry` | `true` | See [Telemetry](#telemetry). |
| `telemetryPlatform` | `ios` / `macos` | The platform telemetry reports. A wrapper names itself: the Flutter plugin sends `flutter-ios` and `flutter-macos`. |
| `cacheDirectory` | `Caches/tilawa` | Where the model and the reference are kept. iOS can clear it under storage pressure, and the SDK then downloads them again. |
| `modelDirectory` | none | A local v6 model directory containing `manifest.json`, `model.onnx`, `verifier.onnx`, and `verifier-manifest.json` (plus optional `gate.json`), read in place. |
| `onProgress` | none | Download progress for the model and the reference, called on a background thread. |

## How it works

The package embeds `@tilawa/core/embedded`, the whole engine as one JavaScript file, and runs it in a `JSContext` on one dedicated thread, shared by every `Tilawa` in the app. The Swift side downloads, caches and verifies files, runs the model with ONNX Runtime's C API, and records audio. [ADR 0002](../../docs/adr/0002-native-sdks-embed-the-js-engine.md) has the design and the host contract. A session costs about a tenth to a fifth of one phone core, off the main thread.

On a real iPhone, `JSContext` runs without a JIT. Expect about 45 ms of JavaScript per audio second on an M4-class core, and two to three times that on a phone. The iOS Simulator runs JavaScriptCore with a JIT, so its numbers are lower than a phone's.

## Develop

This package's `Package.swift` is at the repository root, because SwiftPM resolves a package from a git URL only when its manifest is at the root. The sources are here, in `packages/tilawa-swift`.

The engine is `Sources/Tilawa/Resources/tilawa-embedded.js`, a copy of `packages/tilawa-core/dist/embedded/tilawa-embedded.js`. After changing the engine or bumping its pin, run this in `packages/tilawa-core`:

```bash
npm run sync-swift
```

`packages/tilawa-core`'s vitest suite fails while the copy differs from a fresh build (`test/swift-bundle.test.ts`).

ONNX Runtime comes from Microsoft's unmodified `pod-archive-onnxruntime-c-1.24.3.zip`, pinned in `Package.swift` by its sha256. Microsoft's own host for it, `download.onnxruntime.ai`, and its Swift package went offline in November 2026. The URL is a re-host, and SwiftPM refuses a file whose checksum differs.

Run the tests from the repository root. None of them download anything.

```bash
swift test                                                                     # macOS
xcodebuild test -scheme Tilawa -destination 'platform=iOS Simulator,name=iPhone 17'
```

`LiteModelTests` runs the real v3 lite model on Yā-Sīn 36:1–5 and checks that the events equal `@tilawa/core/node`'s. It reads the model from `~/.cache/tilawa`, where any `@tilawa/core/node` lite session puts it, and is skipped without it. To regenerate the expected events, build `packages/tilawa-core` and run `node packages/tilawa-swift/scripts/expected-events.mjs`.

The example app is in `Example/`. Open `TilawaExample.xcodeproj`, or regenerate it with `xcodegen` from `project.yml`. Its **Play sample** button recites the Yā-Sīn clip into a session in real time, for the simulator, whose microphone is unreliable.
