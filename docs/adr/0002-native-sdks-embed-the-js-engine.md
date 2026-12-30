# 0002: Native SDKs embed the JS engine

**Status:** proposed, 2026-12-08

## Context

`@tilawa/core` ships for web, Node and React Native. Native SDKs for iOS and macOS (Swift), Android (Kotlin) and Flutter come next. The listener, tracker and checker are about 10,000 lines of TypeScript that change every few weeks through lab experiments. Three ports would drift from the engine the lab measures, and every fold would need three more.

## Decision

1. **One engine everywhere.** `@tilawa/core/embedded` is the whole engine as one classic script, `dist/embedded/tilawa-embedded.js` (446 KB, built from `packages/tilawa-core/src/embedded.ts` by `npm run build`). It has no imports and touches no Node, DOM or ONNX Runtime API. Evaluating it defines one global, `Tilawa`. It is the same code, from the same pin, as every other `@tilawa/core` entry, and it yields the same events: on the 28.6 s Yā-Sīn clip the bundle's events equal `@tilawa/core/node`'s byte for byte.
2. **iOS and macOS run it in JavaScriptCore** (`JSContext`, part of the OS, so it adds nothing to the app). iOS gives third-party apps no JIT, so plan for the interpreter.
3. **Android runs it in QuickJS**, compiled into the SDK with a small JNI shim. See [Android engine](#android-engine-quickjs).
4. **The host runs the model.** The native SDK implements four functions (`loadModel`, `run`, `release`, `loadText`) with ONNX Runtime's own Swift/Objective-C or Kotlin API. Every tensor, including the recurrent states, crosses as an `ArrayBuffer` on every step. Measured, the copies cost under 1 ms per audio second, so there are no tensor handles to manage.
5. **fbank stays in JS.** It is about half the JS time in the interpreters, but the whole session is about a tenth of a phone core, so moving it would save about 5% of a core for three implementations of it. See [Where fbank runs](#where-fbank-runs).
6. **The host records audio** and pushes 16 kHz mono `Float32Array` PCM (any rate works; 16 kHz skips a resample).
7. **The JS API is the public API.** `Tilawa.create(options, host)` resolves to the same `Tilawa` object `createTilawa` returns, with the same sessions and the same events. Arguments and results are JSON-shaped objects. The host converts them at the boundary with its engine's JSON functions and decodes them into native types that mirror [the API reference](../api.md) field for field.
8. **Flutter adds no third host.** The Flutter plugin wraps the iOS and Android SDKs (method channel for calls, event channel for the event JSON) and gets the engine through them.

## Measurements

What one second of recitation costs in JS, on the real v2 engine. `scripts/bench-embedded.mjs` records a real recitation (Yā-Sīn 36:1–5, one reciter, 28.6 s) through the bundle on Node with onnxruntime-node as its host, keeping every model output. It then replays those outputs into the same bundle in each engine, so only JS is timed: fbank, the listener's decode, the tracker, the checker, and the host copying every output into a fresh buffer. Every replay must reproduce the recorded events exactly, and does. The audio goes in 100 ms pushes, as a microphone delivers it. `jscontext` is `scripts/bench-embedded-jscontext.swift`, a 24-line Swift program that runs the same file in a `JSContext`, the API an iOS app embeds.

Apple M4, one thread, lite tier, timed after `create` (which includes a one-time warm-up, see [Startup and memory](#startup-and-memory)). Median and range of 5 runs per engine, interleaved. ms of JS per second of audio.

| engine | mode | all JS | fbank | all JS minus fbank | tracker + checker | host copies |
|---|---|---|---|---|---|---|
| Node 26 (V8, JIT) | memorization | 5.8 (5.7–6.2) | 0.6 | 5.2 | 4.3 | 0.2 |
| Node 26 (V8, JIT) | free | 5.7 (5.5–13.5) | 0.6 | 5.1 | 4.0 | 0.2 |
| JavaScriptCore, JIT (macOS `jsc`) | memorization | 6.0 (5.6–10.1) | 0.5 | 5.5 | 4.9 | 0.5 |
| JavaScriptCore, JIT (macOS `jsc`) | free | 6.3 (5.3–11.3) | 0.5 | 5.8 | 4.7 | 0.6 |
| **JavaScriptCore, no JIT** (`jsc --useJIT=false`, as on iOS) | memorization | **45.0** (43.3–46.3) | 23.7 | 20.6 | 18.7 | 0.4 |
| **JavaScriptCore, no JIT** (`jsc --useJIT=false`, as on iOS) | free | **42.6** (42.4–43.9) | 23.6 | 19.1 | 16.5 | 0.4 |
| **JSContext** (Swift host, `jscontext`) | memorization | **45.5** (45.0–46.1) | 23.3 | 22.1 | 18.6 | 0.4 |
| **JSContext** (Swift host, `jscontext`) | free | **45.2** (44.4–45.9) | 23.5 | 21.1 | 18.3 | 0.5 |
| **QuickJS 2026-06-04** (Android) | memorization | **42.2** (40.1–81.8) | 22.0 | 20.2 | 19.2 | 0.2 |
| **QuickJS 2026-06-04** (Android) | free | **39.4** (38.7–40.7) | 21.5 | 17.8 | 16.3 | 0.1 |
| QuickJS-ng 0.18.0 | memorization | 52.0 (51.8–53.1) | 26.2 | 25.7 | 23.9 | 0.2 |
| QuickJS-ng 0.18.0 | free | 51.6 (51.2–52.7) | 26.3 | 25.2 | 23.6 | 0.2 |

"All JS" includes starting the session (70–120 ms in the interpreters, 2–4 ms per second of this clip). The fbank and tracker-plus-checker columns are medians of separate passes, so they don't sum exactly. For scale, the model itself (onnxruntime-node, one thread, same machine) takes 18 ms per audio second on lite and 29 on full.

The JSContext ran at the interpreter's speed with the JIT left on. A command-line Swift program on this Mac apparently gets no JIT (cause not checked), and an iOS app never does, so the JSContext row is the one to plan iOS by.

### Longer sessions and the full model

On a 114 s session (the clip four times over) the interpreters cost 43–50 ms of JS per audio second, with no upward trend. A timeline in 10 s windows swings between 33 and 59 ms/s with what is being recited and ends no higher than it starts. The full tier costs the same JS as lite (JavaScriptCore without a JIT 43.5–43.9, JSContext 44.6–45.1, QuickJS 39.8–40.7 ms/s, 3 runs): the tiers differ in the model, not in what JS does with its outputs. Pushing 20 ms at a time instead of 100 ms changed nothing measurable (checked before the warm-up moved into `create`).

### Budget

A phone core runs this code about 2–3× slower than the M4. The interpreters then need about 80–140 ms of JS per audio second. With the model (about 35–55 ms per second on lite on such a phone) a session uses 0.12–0.2 of one core: real time with 5–8× headroom, on a thread of its own. A low-end Android phone (5× slower than the M4) would sit near 0.3 of a core with QuickJS.

### What limits it

In the interpreters, fbank is about half the JS (21.5–23.7 ms per audio second), the tracker and checker about 40% (16–19 ms), the listener's own decode (top-k, heads, CTC runs) about 3 ms, and the host copies under 0.6 ms. A sampling profile of eight back-to-back free sessions in JavaScriptCore without a JIT (`jsc --useJIT=false --sample`) puts the FFT first, at 33% of samples, and fbank's frame loop third (9%). Second is the interpreter's slow path for array writes (11%), spread over many callers. The checker's alignment DP (`alignSubstring`, 4%) and its string normalisation (`collapseHeld`, a diacritics regex, `Set.has` on strings, 1–2% each) follow. After the FFT, no single function would pay for moving it out of JS. With a JIT (V8, or JavaScriptCore on macOS) the whole session costs about 6 ms per audio second.

### Startup and memory

Evaluating the bundle takes about 5 ms. `create` on the M4 takes 1.8 s in JavaScriptCore without a JIT, 2.2 s in the JSContext and 2.8 s in QuickJS (1.0 s on V8, 0.7 s on JavaScriptCore's JIT). About 0.2–0.3 s of that is parsing and indexing the 8.5 MB reference. The rest is the engine building its whole-Quran tables (the checker's lexical words, parallel paths, madd sites, formula slots and slot spans, the tracker's slot spans, the ayah openings) the first time any session starts. `create` reads `tilawa.capabilities`, which starts a throwaway engine session, so that this lands while the app shows loading. Left to the first real session, it would hold up the first seconds of recitation by the same 1.5–2.5 s (on the M4).

On a phone at 2–3× that is 4–7 s in JavaScriptCore and 6–8.5 s in QuickJS, once per app session. It is the largest cost this work found, and it isn't specific to native: the web and React Native builds pay the same build in their first session. The follow-up is an engine change, through the lab like any other: build those tables when the reference asset is built and ship them in it, or build them per passage as sessions need them.

After `create` the JS heap holds 93 MB (V8), 100 MB (QuickJS: 100 MB used, 173 MB allocated) or 117 MB (JavaScriptCore). That is the reference index plus those tables, which are 34–43 MB of it (the heap grew by that much when `create` began building them). Every `@tilawa/core` platform holds the same.

## Android engine: QuickJS

The candidates were QuickJS compiled into the SDK and V8 through `androidx.javascriptengine` (`JavaScriptSandbox`, the WebView's V8 in a separate process).

| | QuickJS (bundled) | JavaScriptSandbox (WebView V8) |
|---|---|---|
| Session cost (M4, lite) | 39–42 ms of JS per audio second | V8 class: about 6 ms (Node), before the bridge |
| `create` (M4, lite) | 2.8 s | V8 class: about 1.0 s (Node) |
| Bridge | synchronous, in process: JS calls the host's functions directly | asynchronous only: `evaluateJavaScriptAsync` returns a string future; JS cannot call the app |
| Bulk data | zero-copy `ArrayBuffer` both ways | in: one-time named byte arrays (`provideNamedData`); out: strings |
| Per inference step (3 a second) | one host call | a round trip out of the sandbox process and back carrying ~2.7 MB of tensors (1.35 MB of states each way, on lite) |
| Availability | every device, any `minSdk` | API 26+, and only where the installed WebView supports it (`JavaScriptSandbox.isSupported()`) |
| Binary size | about 0.8 MB per ABI | none (uses WebView) |
| Host contract | the same as JavaScriptCore's | a different, re-entrant message protocol for Android alone |

QuickJS fits the budget (above), keeps one host contract for both platforms, and works on every device. V8 would save about 35 ms per audio second on the M4 (about a tenth of a phone core) and about 2 s of `create`, but every saving lands behind an asynchronous, out-of-process bridge that moves about 8.7 MB of tensors a second (the states, both ways), and it cannot run where the WebView lacks it. The `create` gap is the one real cost of this choice. It shrinks with the engine follow-up under [Startup and memory](#startup-and-memory), and it is the number that would reopen this decision. QuickJS (Bellard's, 2026-06-04 release) measured about 20% faster than QuickJS-ng 0.18.0 on this engine. Both builds came from Homebrew, so part of that gap may be compiler flags. Their C APIs differ only in details this contract doesn't touch, so the Android team can switch if QuickJS-ng builds more easily with the NDK. Hermes was not measured: it would give one C++ JSI host for both platforms, but it adds an engine to iOS, where JavaScriptCore is free.

## Where fbank runs

In JS, for now. fbank is 21.5–23.7 ms of the 39–46 ms of JS per audio second in the interpreters: about half, the largest single part. In absolute terms it is 45–70 ms per audio second on a phone, about 5% of one core.

Moving it native (Accelerate's FFT on iOS, a C or Kotlin FFT on Android) would take that to about 1 ms. It would also cost:

- two native implementations that must match the features the models were trained on (Kaldi-style: per-frame DC removal, pre-emphasis, the Povey window, the mel bank, the log floor) to float tolerance, with a parity test on each platform, and that move in lockstep with every fbank change the lab makes;
- an engine change so the listener accepts features instead of audio, promoted like any engine change.

That buys 5% of a phone core on a session that already runs at 0.12–0.2 of one, and breaks the one-engine rule for the part of the listener that is easiest to get subtly wrong.

The cheaper lever is in JS, for every platform at once: the FFT transforms 512 real samples as a complex FFT whose imaginary half is zero. A real-input FFT (a 256-point complex FFT and a split step) does about half the work. The FFT alone is a third of a steady session's samples in the JavaScriptCore profile above, so this would save about a sixth of the JS, roughly 7 ms per audio second on the M4 (an estimate, not measured). That is an engine change in `packages/sdk`, measured and promoted like any other.

What would reopen this: a target device where a session's JS exceeds a quarter of a core after that change. The seam then is a host function that turns PCM into features, called where the listener calls `Fbank.push`.

Update, 2026-12-27: a contributor's C fbank did this in about 150 lines, bit-identical on the clip we tested and about 35 times faster in QuickJS. See [Runtime optimizations](../runtime-optimizations.md).

## Host contract

Everything a Swift or Kotlin host implements. The executable reference is `packages/tilawa-core/test/embedded.test.ts`, whose `ortHost` is a complete host over onnxruntime-node, and the bench's recording host in `scripts/bench-embedded.mjs`.

### Loading the engine

Ship `@tilawa/core/embedded` (`dist/embedded/tilawa-embedded.js` from the `@tilawa/core` version the native SDK pins) as a resource. Create one JS context and evaluate the file once, as a classic script (not a module). It defines the global `Tilawa`:

```ts
Tilawa.version: string                                            // the @tilawa/core version, e.g. "2.1.0"
Tilawa.create(options: EmbeddedOptions, host: Host): Promise<Tilawa>
```

It also installs `queueMicrotask` when the context has none (Bellard's QuickJS and the `jsc` shell have none). It needs one thing from the host, `crypto.randomUUID` (below), and nothing else from the context: no `console`, `fetch`, timers or `TextDecoder`, except for report recorders (below).

### Random ids

Session ids, telemetry's install id and report ids are uuid v4 strings. Without `crypto` (JavaScriptCore and QuickJS have none) the engine falls back to `Math.random`, which is predictable: QuickJS seeds it from the clock, so ids collide. Before the first call into the engine, the host installs `globalThis.crypto = { randomUUID }`, a function returning a lowercase uuid v4 from the platform's CSPRNG: `UUID().uuidString.lowercased()` in Swift, `java.util.UUID.randomUUID().toString()` (SecureRandom) in Kotlin. The engine reads nothing else from `crypto` (`getRandomValues` and `subtle` are optional: report hashing falls back to plain JS without `subtle`).

### Threading and the job queue

- Make one engine thread and make every call into JS, and every host function's work, on it. QuickJS contexts aren't thread-safe. A `JSContext` used from one thread avoids lock contention.
- Give that thread at least 1 MB of stack (QuickJS's default limit). On iOS, a `Thread` with `stackSize` set, not a GCD queue (512 KB).
- Never call JS from the audio callback. Copy the samples and post them to the engine thread.
- Promises: JavaScriptCore runs pending jobs when each outermost call into JS returns. QuickJS doesn't: after every call into JS, loop `JS_ExecutePendingJob` until it returns 0.
- With synchronous host functions (recommended: ONNX Runtime's `run` is synchronous), one `pushAudio` call has done all its work, events included, by the time that call and its jobs finish.
- Events arrive on the engine thread. The native SDK re-dispatches them to the app's thread or stream.

### `Tilawa.create(options, host)`

`options` is `createTilawa`'s options as plain data:

| field | type | default | meaning |
|---|---|---|---|
| `tier` | `"auto" \| "lite" \| "full"` | `"auto"` | `"auto"` is lite (phones). A Mac host passes `"full"`. |
| `models` | `"v2" \| "v1"` | `"v2"` | Which model set. |
| `assetBase` | string | `"https://tilawa.dev/v2/"` | Mirror for models and the reference. |
| `threads`, `providers` | number, string[] | | Passed to `loadModel` for the ORT session options. |
| `recordEvidence` | boolean | false | Keep evidence for `session.evidence()` (bug reports). |
| `reference`, `phrases` | object | fetched / bundled | As in `createTilawa`. |
| `manifest` | object | | A model outside the registry (a lab or pre-release model): its `manifest.json`. The host is asked for `<id>/<file>`. |
| `telemetry` | object | | Telemetry options, passed through to `createTilawa`. Set `app` to the bundle id or package name. See [Telemetry](#telemetry). |

Any other field passes through to `createTilawa` unchanged, so options a later engine adds need no native change. Function-valued options (`onProgress`, `signal`, `storage`, `model`) don't apply: the host downloads files, so it reports progress itself.

`create` asks the host for the model and the reference in parallel, builds the engine's whole-Quran tables (the one-time wait under [Startup and memory](#startup-and-memory)), then resolves to a `Tilawa`. Call it once per app session, on the engine thread, early (at launch or when the recitation screen opens), and show loading until it resolves. It rejects with a `TilawaLoadError` (`name: "TilawaLoadError"`, `stage: "model" | "reference"`, `cause`: the host's error) when a host function fails.

### The host object

A JS object with these members. Each function may return its result directly or a promise of it. Return directly when the work is synchronous.

```ts
interface Host {
  loadModel(file: HostModelFile): ModelHandle | Promise<ModelHandle>;
  run(model: ModelHandle, feeds: HostTensor[]): HostTensor[] | Promise<HostTensor[]>;
  release(model: ModelHandle): void | Promise<void>;
  loadText(file: HostFile): string | Promise<string>;
  backend?: string;   // shown as capabilities.backend and tilawa.model.backend; default "onnxruntime-native"
  store?: object;     // telemetry's key-value store
  fetch?(request: { url: string; method: string; headers: Record<string, string>; body: string | null }):
    { status: number; body?: string } | Promise<{ status: number; body?: string }>;
}

interface HostFile { url: string; key: string; bytes: number; sha256: string }
interface HostModelFile extends HostFile { threads?: number; providers?: string[] }
interface HostTensor { name: string; type: string; dims: number[]; data: ArrayBuffer }
type ModelHandle = unknown;   // whatever the host returns from loadModel: a number, a string, an object
```

- **`loadModel(file)`**: make sure `file.key` is cached and verified (below), create an ONNX Runtime session on it (`graphOptimizationLevel` all; CPU and one intra-op thread unless `file.threads` or `file.providers` say otherwise), and return a handle. It can be called more than once (another tier, a later engine's second model): return a distinct handle each time.
- **`run(model, feeds)`**: one inference. Build an input tensor from each feed (`type` is ONNX's element type name: `"float32"` or `"int64"` today), run, and return every output the session produced, in any order, each with its ONNX element type name, its shape and its elements' bytes. Don't filter outputs: the engine reads the ones it knows, and a later model's extra heads reach the engine with no host change. Feeds include the recurrent states the previous `run` returned. Treat them like any other input.
- **`release(model)`**: close the session. Called by `tilawa.dispose()`.
- **`loadText(file)`**: make sure `file.key` is cached and verified, and return its contents as a UTF-8 string. Today that is the reference (`reference/ref-v3.json`, 8.5 MB).

### Files: cache and verification

The engine names every file by registry data. The host owns the bytes.

- Cache each file under its `key`: `tilawa-v2-lite-c16-l128-int8@1/model.onnx` for a model, `reference/ref-v3.json` for the reference.
- When the key is missing, or its size differs from `bytes`, download `url`, then check the length is `bytes` and the SHA-256 is `sha256` before storing it. On a mismatch, delete it and throw.
- When a model `id@version` is stored, delete other versions of the same `id` (keys starting `id@`).
- Report download progress natively. Nothing in JS waits on it.

### Tensors

`data` is an `ArrayBuffer` holding the elements in little-endian order: 4 bytes each for `float32`, 8 for `int64`. Lengths match `dims`.

- Reading a feed: JavaScriptCore `JSObjectGetArrayBufferBytesPtr` and `JSObjectGetArrayBufferByteLength`. QuickJS `JS_GetArrayBuffer`. Wrap the pointer in an ORT tensor, copying or not.
- Returning an output: JavaScriptCore `JSObjectMakeArrayBufferWithBytesNoCopy` (free in the deallocator) or a copy. QuickJS `JS_NewArrayBuffer` with a free function, or `JS_NewArrayBufferCopy`.

On lite each step returns about 1.35 MB of state and a few KB of log-probabilities and heads, about three steps a second. Copying all of it measured 0.1–0.6 ms per audio second.

### Tilawa and sessions

`create` resolves to `@tilawa/core`'s `Tilawa`. Every method and field behaves as in [the API reference](../api.md#tilawa).

```ts
tilawa.startFreeRecitation(policy?: SessionPolicy): Session
tilawa.startMemorization(passage: { surah, fromAyah, toAyah }, policy?: SessionPolicy): Session
tilawa.capabilities   // the capabilities event object
tilawa.model          // { id, version, sha256, tier, backend, fallbacks }
tilawa.dispose(): Promise<void>   // ends every session, then release()s the model
// tilawa.listen() rejects: the host records audio.

session.id, .mode, .passage, .policy, .capabilities, .state, .startedAt   // fields
session.subscribe(fn: (event) => void): () => void     // fn gets capabilities at once, then every event
session.pushAudio(samples: Float32Array, sampleRate: number): Promise<EngineEvent[]>
session.end(): Promise<EngineEvent[]>                  // drains and decides every open mistake; idempotent
session.dispose(): void
session.onEnded(fn: () => void): () => void
session.onAudio(fn: (pcm16k: Float32Array, startMs: number) => void): () => void
session.now(): number                                  // ms of audio received
session.mistakes(): CheckerEvent[]
session.evidence(): PhonemeEvidence[]                  // with recordEvidence
session.idle(): Promise<void>
```

`SessionPolicy` is plain data: `{ countSelfCorrections?, confirm?: { after: "delay", ms } | { after: "next-word" }, minConfidence?, evidenceMs?, refinements? }`. Unknown fields pass through.

- `pushAudio` takes a `Float32Array` made in the JS context. JavaScriptCore: `JSObjectMakeTypedArrayWithBytesNoCopy(kJSTypedArrayTypeFloat32Array, …)`. QuickJS: `JS_NewArrayBuffer`, then call the context's `Float32Array` constructor on it. Calls run one at a time in call order. The host doesn't need to wait for one before sending the next.
- Subscribe once per session with a host function and convert each event with JavaScriptCore's `JSValueCreateJSONString` or QuickJS's `JS_JSONStringify`. Build options and policies the same way in reverse (`JSValueMakeFromJSONString`, `JS_ParseJSON`).

### Events (JSON)

Schema `v: 1`, the same as every `@tilawa/core` platform ([reference](../api.md#events-schema-v1)). Decode leniently: later versions add fields. Real events from the lite model on Yā-Sīn 36:1–5 with ayah 3 cut out:

```json
{"type":"capabilities","v":1,"modelVersion":"tilawa-v2-lite-c16-l128-int8","referenceVersion":"ref-v3","supported":["wrong_word","omitted_word","added_word","skipped_passage"],"unsupported":["short_vowel","consonant_h_ha","consonant_ain_hamza","consonant_sad_sin","consonant_dad_dal","consonant_ta_ta","consonant_qaf_kaf","consonant_dhal_zay","consonant_tha_sin","missing_shadda","madd_natural"],"sdkVersion":"2.1.0","modelRelease":"1","modelSha256":"46a9eb19dd20174dd7236364202f98d6f35027c6aba9e1c550d4ad69f34557af","tier":"lite","backend":"onnxruntime-node"}
{"type":"position","v":1,"timeMs":1320,"referenceVersion":"ref-v3","expected":{"surah":36,"ayah":1,"word":1},"observed":[{"word":{"surah":36,"ayah":1,"word":1},"span":{"start":{"surah":36,"ayah":1,"word":1},"end":{"surah":36,"ayah":1,"word":1}},"confidence":1,"cost":0,"per":0}],"state":"locked"}
{"type":"checker","v":1,"id":"36:3:1#1","timeMs":10640,"state":"suspected","errorClass":"skipped_passage","location":{"surah":36,"ayah":3,"word":1},"expected":"ءiنaكaلaمiنaلمuرسaلIن","confidence":0.8113857142857144,"occurrence":1}
{"type":"checker","v":1,"id":"36:3:1#1","timeMs":17520,"state":"confirmed","errorClass":"skipped_passage","location":{"surah":36,"ayah":3,"word":1},"expected":"ءiنaكaلaمiنaلمuرسaلIن","confidence":0.8113857142857144,"occurrence":1}
```

- `position`: where the reciter is. `state` is `acquiring`, `locked`, `ambiguous` or `lost`. `expected` is the next word in the passage, `observed` the ranked candidates. Optional: `hold`, `relocated`, `spanHold`, `withdrawn`, `hypotheses`.
- `checker`: one mistake, keyed by `id`. `suspected` is the checker's working state, not for display. Show a mistake once it is `confirmed` (or `suspected` with `due: true`, an omission still owed), and take it down if the same `id` later ends `resolved` or `uncertain`.

### Errors

- A host function that throws or rejects makes the call that needed it reject. `create` rejects with `TilawaLoadError`. A failed `run` rejects that `pushAudio` with the host's own error, and the session ends (`state` becomes `"ended"`). Later pushes reject with `SessionEndedError`.
- Errors carry `name` and `message`. Map them to native errors by `name`.
- A host function must not call back into the session it serves.

### Reports

`Tilawa.createRecorder(session, options)` and `Tilawa.encodeReport(report)` are `@tilawa/core/report`'s, for reports from native apps ([reporting](../reporting.md#native-apps)). Options and report inputs are JSON. `encodeReport` returns `{ json, wav }`, `wav` a `Uint8Array` the host copies out (JavaScriptCore's `JSObjectGetTypedArrayBytesPtr` points at the start of the buffer, so add `JSObjectGetTypedArrayByteOffset`). A recorder needs `setTimeout(fn, ms)` and `clearTimeout(id)` for its expiry after the session ends: the host installs them as globals, calling `fn` on the engine thread. The host uploads the files itself, as a multipart POST: binary bodies stay out of the JS bridge.

### Telemetry

`options.telemetry` passes through to `createTilawa` unchanged, with the host's functions merged in: `host.store` (a key-value store backed by `UserDefaults` or `SharedPreferences`, passed through as is) and `host.fetch`, adapted to the `fetch(url, init)` shape telemetry uses. `host.fetch` sends the request and returns its status and body. A `telemetry` that isn't an object (such as `false`) passes through as is, without the host's functions. `createTilawa` doesn't read `telemetry` yet: the field is carried now so the native SDKs need no change when it does.

## Consequences

- The engine reaches native apps as one file, from the same pin as npm. A lab fold reaches iOS and Android when the native SDK bumps its `@tilawa/core` version, with no native code change.
- A later model works without native changes as long as it keeps to this contract: any extra outputs, inputs, session options and event fields pass through. A new tensor element type needs one line in `src/embedded.ts`.
- A session costs about a tenth to a fifth of one phone core, model included, on both platforms, off the UI thread.
- `create` is slow: several seconds on a phone, once per app session (see [Startup and memory](#startup-and-memory)). The native SDKs must start it early and show loading. The engine follow-up there is the fix, and it speeds up the web and React Native builds' first session too.
- Nothing here has run on a phone yet. The first device build should rerun these numbers on a mid-range and a low-end Android phone and a recent iPhone before launch.
- The seam-insertion teacher Node can attach from a v1 model directory has no embedded equivalent. v2 doesn't ship one.

## Rerunning the numbers

```bash
cd packages/tilawa-core
npm run build
brew install quickjs            # and quickjs-ng for the comparison row
node scripts/bench-embedded.mjs --runs 5        # --tier full, --repeat 4, --chunk-ms 20, --engines jscontext,qjs
```

It needs the tier's model at `~/.cache/tilawa/<id>@<version>/model.onnx` (any `@tilawa/core/node` session with that `tier` downloads it there), ffmpeg, and for `jscontext` the Xcode command-line tools (`swiftc`).
