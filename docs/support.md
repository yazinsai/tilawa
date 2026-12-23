# Support matrix

What `@tilawa/core` 2.0 runs on, and what it needs.

Measured results below are from desktop CPU only. Phone and browser performance has not been measured yet.

## Platforms

| Platform | Import | Status | Runtime |
|---|---|---|---|
| Browsers | `@tilawa/core/web` | Supported | `onnxruntime-web` ≥ 1.19 (peer). See the [version note](#onnx-runtime-versions). |
| Node.js ≥ 20.12 | `@tilawa/core/node` | Supported | `onnxruntime-node` ≥ 1.20 (peer), CPU |
| React Native | `@tilawa/core/react-native` | **Experimental, not yet validated on devices** | `onnxruntime-react-native` ≥ 1.20 (peer) |

The package is ESM only. Its JavaScript uses JSON import attributes (`import … with { type: "json" }`), so your bundler must support them. The tilawa.dev demo builds with Vite 7.

## Browsers

### Requirements

| Needs | Why | Without it |
|---|---|---|
| A secure context (https or localhost) | The microphone | `listen()` rejects with `MicrophoneError("insecure-context")` |
| `getUserMedia` and `AudioWorklet` | Microphone capture in `listen()` | `MicrophoneError("unavailable")`. You can still push audio yourself. |
| WebAssembly with SIMD | The WASM backend (onnxruntime-web's `ort-wasm-simd-threaded` build) | No backend can load: `TilawaLoadError` (`stage: "model"`) |
| `BigInt64Array` | The model's int64 state | No backend can load |
| Cache API (`caches`) | Keeping the model between visits | Falls back to memory: the model downloads on every page load |
| WebCrypto (`crypto.subtle`) | sha256 check of downloads | Downloads are checked by length only (for example on plain-http LAN pages) |
| WebGPU (`navigator.gpu`) | Not used by default (see below) | Uses WASM |

### Tested browsers

| Browser | OS | Result |
|---|---|---|
| Chrome | Android | Not yet tested on a device |
| Safari | iOS | Not yet tested on a device |
| Chrome | macOS / Windows | Works (macOS, headless Chrome 2026-11-11: demo and /help follow a recitation, WASM backend, cross-origin isolated) |
| Safari | macOS | Not yet tested |
| Firefox | desktop | Not yet tested |
| Edge | Windows | Not yet tested |

iOS Safari only starts audio created during a user gesture. Use `prepareMicrophone()` in the tap handler ([quickstart](quickstart.md#ios-safari-open-the-microphone-inside-the-tap)).

### WebGPU and WASM

`createTilawa` uses WASM by default. onnxruntime-web's WebGPU backend (1.30) mis-runs one `Slice` node in both models, so it fails its warm-up on every GPU. Pass `providers: ["webgpu", "wasm"]` to try it anyway. A backend that fails to load, or fails a warm-up run on silence, falls through to the next. `tilawa.model.backend` says which one runs (for example `onnxruntime-web/wasm`), and `tilawa.model.fallbacks` says why earlier ones were skipped.

### Threads and cross-origin isolation

The default is one WASM thread. That works on any page, with no special headers.

More threads (`threads: 2` or more) need `SharedArrayBuffer`, so the page must be cross-origin isolated:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Without isolation, the SDK uses one thread whatever you pass. With isolation, every cross-origin file the page loads must allow it. `https://tilawa.dev/v3/` (and `/v1/`) sends `Cross-Origin-Resource-Policy: cross-origin` and `Access-Control-Allow-Origin: *`, so the default asset host works on an isolated page. A mirror must do the same ([self-hosting](self-hosting.md#headers)).

Whether more threads help on a given device has not been measured yet.

### ONNX Runtime versions

By default, onnxruntime-web loads its `.wasm`/`.mjs` files from `<assetBase>runtime/ort/<version>/`, where `<version>` is the onnxruntime-web version your app bundles. The runtime folders `https://tilawa.dev/v3/` serves are listed in [`/v3/manifest.json`](https://tilawa.dev/v3/manifest.json) as `runtime/ort/<version>/…` (1.30.0 at the time of writing; the SDK's own tests use 1.30.0).

If you install a different onnxruntime-web version, either serve its files yourself and pass `wasmPaths`, or self-host the whole `/v3/` tree with your version ([self-hosting](self-hosting.md)). Otherwise loading fails with `TilawaLoadError` (`stage: "model"`).

## Node.js

- Node 20.12 or newer (`engines` in `package.json`).
- `onnxruntime-node` 1.20 or newer, on any platform it ships binaries for. Inference runs on the CPU (`threads` sets intra-op threads, default 1).
- The reference ships in the package; only the model is downloaded, into `~/.cache/tilawa` (or `cacheDir`, or `$TILAWA_CACHE_DIR`).
- Push PCM with `session.pushAudio(samples, sampleRate)`. `readWav` reads PCM WAV files.
- Microphone: `listen()` is web only. [`startMicrophone(session)`](api.md#microphone-on-node) records through an FFmpeg you install yourself, on macOS (AVFoundation), Linux (PulseAudio) and Windows (DirectShow, with a device name), or through another recorder. Without one it rejects with `MicrophoneError("unavailable")`.
- `tier: "auto"` always picks `full` on Node.

## React Native

**Experimental, not yet validated on devices.** It is shipped so you can try it. The API may change in a 1.x minor release, and nothing about performance or correctness on phones is claimed yet.

- Needs `onnxruntime-react-native` ≥ 1.20 and `BigInt64Array`.
- No microphone helper. Record with your own module, then call `session.pushAudio(samples, sampleRate)` at the rate you record.
- Pass a persistent `storage` (and `pathOf`, so ONNX Runtime can load from a file path). The default is in memory, so the model downloads on every launch. Give the storage a `size(key)` method too, and a cached model loads from its file without being read into JS.
- Without WebCrypto, downloads are checked by length only. `@tilawa/core/report` needs no WebCrypto or polyfill.
- `tier: "auto"` always picks `lite`.

Runs on the iOS simulator and the Android emulator with Expo SDK 58, React Native 0.88.1 (new architecture, Hermes) and `onnxruntime-react-native` 1.24.3, once the build fixes below are in.

Community module: [react-native-tilawa](https://github.com/ikismail/react-native-tilawa) (Expo) adds a microphone stream, persistent model storage, React hooks and a config plugin with the build fixes below. It is maintained separately and not tested by Tilawa.

### Building onnxruntime-react-native 1.24.3

`onnxruntime-react-native` 1.24.3 needs four fixes to build and load on current React Native. They are upstream problems, not `@tilawa/core`'s. Drop each one once upstream fixes it. The Tilawa reference app applies all four from one Expo config plugin (`plugins/with-ort.js`), without patching `node_modules`. The snippets below are taken from it.

**1. iOS: the `onnxruntime-c` pod archive returns 404.** The pod downloads `https://download.onnxruntime.ai/pod-archive-onnxruntime-c-<version>.zip`, and on 2026-11-30 that host served a 404 for every version (and a mismatched TLS certificate). Point the pod at a podspec whose `source` is Tilawa's copy of the unmodified 1.24.3 archive, pinned by hash. Copy the upstream `onnxruntime-c` 1.24.3 podspec as JSON and replace its `source`:

```json
"source": {
  "http": "https://github.com/yazinsai/tilawa/releases/download/deps-onnxruntime-c-1.24.3/pod-archive-onnxruntime-c-1.24.3.zip",
  "sha256": "b7eedc45932bac758ffd057cac0feb3f682269e47750b159e4c865145cbf0a8e"
}
```

Then, in the Podfile's app target: `pod 'onnxruntime-c', :podspec => '../plugins/onnxruntime-c.podspec.json'`. Two independent mirrors serve byte-identical files with that hash, and CocoaPods checks it.

**2. iOS: `OnnxruntimeModule.mm` doesn't compile on React Native 0.88.** It casts the bridge to `RCTCxxBridge`, which 0.88 no longer declares (`unknown type name 'RCTCxxBridge'`). The bridgeless `RCTBridgeProxy` it receives at runtime still answers `runtime`, so declaring the class is enough. Save this as `ort-rn-compat.h`:

```objc
#ifdef __OBJC__
#import <React/RCTBridge.h>
@interface RCTCxxBridge : RCTBridge
@property (nonatomic, readonly) void *runtime;
@end
#endif
```

and force-include it into that one pod, in the Podfile's `post_install`:

```ruby
installer.pods_project.targets.select { |t| t.name == 'onnxruntime-react-native' }.each do |t|
  t.build_configurations.each do |c|
    c.build_settings['OTHER_CFLAGS'] = "$(inherited) -include #{File.expand_path('../plugins/ort-rn-compat.h', __dir__)}"
  end
end
```

**3. Android: the build fails on Gradle 9, and ORT floats.** Its `build.gradle` uses `VersionNumber`, which Gradle 9 removed from the default imports (`Could not get unknown property 'VersionNumber'`). It also resolves `onnxruntime-android:latest.integration`, so Android can ship a different ORT from iOS. In the root `build.gradle`, before `allprojects`:

```groovy
subprojects { p ->
  if (p.name == 'onnxruntime-react-native') {
    p.ext.VersionNumber = org.gradle.util.internal.VersionNumber
    p.configurations.configureEach { resolutionStrategy.force 'com.microsoft.onnxruntime:onnxruntime-android:1.24.3' }
  }
}
```

**4. Android with Expo: the module is never registered.** Importing it throws `Cannot read property 'install' of null`. The package ships a legacy `unimodule.json`, so Expo autolinking treats it as an Expo module and leaves it out of React Native autolinking. Add the package yourself in `MainApplication.kt`, inside `PackageList(this).packages.apply {`:

```kotlin
add(ai.onnxruntime.reactnative.OnnxruntimePackage())
```

iOS registers through `RCT_EXPORT_MODULE` and needs nothing here. Bare React Native apps without Expo autolinking aren't affected.

## Models, sizes and memory

| | Size | Notes |
|---|---|---|
| `full` model, `tilawa-v3-full-c16-l256-int8@1` | 68,114,094 bytes (68.1 MB) | Default |
| `lite` model, `tilawa-v3-lite-c16-l256-int8@1` | 24,869,045 bytes (24.9 MB) | Picked by `tier: "auto"` when `navigator.deviceMemory` is under 4, on iPhone and iPad, on other mobile browsers, and on React Native |
| Reference, `ref-v3.json` | 8,517,268 bytes (8.5 MB) | Downloaded on web and React Native; bundled on Node |
| 1.0 models (`models: "v1"`) | `spliced-clean@1-int8` 67,759,744 bytes, `spliced-clean-lite@1-int8` 24,650,054 bytes, `ref-v2.json` 4,749,281 bytes | Same tier rules |
| Storage budget | 200 MiB | All model tiers cached on one device together (`MODEL_BUDGET_BYTES`). Over it, loading fails with `ModelBudgetError` before downloading. |
| Report recorder, clip mode | about 1.4 MB | Only with `createRecorder`: (10 s before + 5 s after + 30 s slack) of 16 kHz PCM16 |
| Report recorder, take mode | up to 9.6 MB | Only with `createRecorder({ retain: { take: true } })`: 5 minutes of 16 kHz PCM16 |

Both tiers check the same four error classes. See the [model card](model-card.md).

Runtime memory and speed, per tier and backend, measured with the 1.0 models (not yet re-measured for v2):

| Device | Tier | Backend | Peak memory | Real-time factor | Mistake latency |
|---|---|---|---|---|---|
| Desktop (Apple M4), Node | full | onnxruntime-node CPU | not measured | 0.055 per session (listener 0.026) | first warning p95 1,079 ms; word highlight p95 468 ms |
| Desktop (Apple M4), Node | lite | onnxruntime-node CPU | not measured | 0.037 per session (listener 0.018) | not measured |
| Phones, browsers | full / lite | WebGPU / WASM | not measured | not measured | not measured |

## Device floor

Not yet measured. The target floor is a 2020 mid-range Android phone (Snapdragon 7xx, 4 GB) and iPhone XR/11; until it is checked, treat phone performance as unknown.

## What 2.0 checks

| | Supported |
|---|---|
| Following the reciter, word by word, anywhere in the Quran | Yes |
| Wrong, omitted and added words | Yes |
| Skipped passages | Yes |
| Pronunciation and tajweed (vowels, letters, shadda, madd, tafkheem, ghunna, qalqalah) | **Opt-in, v3 models (2.2+).** Off by default; turn it on with `policy.pronunciation`. A natural madd cut short and a short vowel stretched are not judged. |
| Qira'at other than Hafs | No |
| Children's voices | Not evaluated |

## Getting help

File issues at [github.com/yazinsai/tilawa/issues](https://github.com/yazinsai/tilawa/issues). Include `tilawa.model` (id, version, tier, backend, fallbacks), `SDK_VERSION`, the browser or Node version, and whether the page is cross-origin isolated.
