# API reference

`@tilawa/core` 2.0.0 (npm tag `next`). Upgrading from 1.0: see [Upgrading from 1.0 to 2.0](migration-1.0-to-2.0.md).

Start with the [quickstart](quickstart.md). This page lists every public export, by import path.

| Import | What it holds | Needs |
|---|---|---|
| [`@tilawa/core`](#tilawacore) | The runtime-neutral engine, event types, errors, model registry | nothing |
| [`@tilawa/core/web`](#tilawacoreweb) | `createTilawa` for browsers, microphone capture | `onnxruntime-web` ≥ 1.19 |
| [`@tilawa/core/node`](#tilawacorenode) | `createTilawa` for Node, WAV input | `onnxruntime-node` ≥ 1.20, Node ≥ 20.12 |
| [`@tilawa/core/react-native`](#tilawacorereact-native) | `createTilawa` for React Native. **Experimental, not yet validated on devices** | `onnxruntime-react-native` ≥ 1.20 |
| [`@tilawa/core/embedded`](#tilawacoreembedded) | The engine as one script for a native app's JS engine (JavaScriptCore, QuickJS). **Experimental** | a host that runs ONNX Runtime |
| [`@tilawa/core/report`](#tilawacorereport) | Opt-in problem reports | nothing |
| [`@tilawa/core/assets/*`](#tilawacoreassets) | `ref-v3.json`, `ref-v2.json`, `phrases-v1.json` | nothing |

The package is ESM only. Every subpath ships its own type declarations.

Contents: [createTilawa](#createtilawa) · [Tilawa](#tilawa) · [Sessions](#sessions) · [Events](#events-schema-v1) · [Errors](#errors) · [Version policy](#version-policy)

---

## `createTilawa`

```ts
function createTilawa(options?: TilawaOptions): Promise<Tilawa>
```

Exported by `/web`, `/node` and `/react-native`. It loads the model and the Quran reference, warms the model up, and resolves with a ready [`Tilawa`](#tilawa). The model and the reference load in parallel.

### `TilawaOptions` (all platforms)

| Option | Type | Default | Meaning |
|---|---|---|---|
| `tier` | `"full" \| "lite" \| "auto"` | `"auto"` | Which model. See [tiers](#model-tiers). |
| `models` | `"v2" \| "v1"` | `"v2"` | Which model set. `"v1"` loads the 1.0 models (`spliced-clean`, with `ref-v2`), and `assetBase` then defaults to `https://tilawa.dev/v1/`. |
| `assetBase` | `string` | `"https://tilawa.dev/v2/"` (`/v1/` with `models: "v1"`) | Where models, the reference and (web) the ONNX Runtime files are fetched from. Point it at a mirror to [self-host](self-hosting.md). A trailing `/` is added if missing. |
| `reference` | `ReferenceAsset \| ReferenceAssetV3` | fetched (web, RN) or bundled (Node) | The reference, for offline use. It must match the model: import `@tilawa/core/assets/ref-v3.json` for the v2 models, `ref-v2.json` for the 1.0 models. Without it, `createTilawa` picks the reference from the model's manifest (`REFERENCES`). |
| `phrases` | `PhraseAsset` | the bundled `phrases-v1` | Non-Quran phrases said around a recitation (isti'adha, takbir, amin…). |
| `model` | `LoadedModel` | loaded from the registry | A model you loaded yourself (`loadWebModel`, `loadNodeModel`, `loadNativeModel`). You keep ownership: `tilawa.dispose()` won't release it. |
| `storage` | `ModelStorage` | Cache API (web), `fsStorage(cacheDir)` (Node), in memory (RN) | Where downloaded model bytes (and, on web and RN, the reference) are kept. |
| `providers` | `string[]` | web `["wasm"]`; RN `["cpu"]` | ONNX execution providers, tried in order on web. Ignored on Node (CPU). |
| `threads` | `number` | `1` | ONNX intra-op threads. On web, more than 1 only takes effect when the page is cross-origin isolated. |
| `wasmPaths` | `string` | `<assetBase>runtime/ort/<onnxruntime-web version>/` | Web only. Where onnxruntime-web's `.wasm`/`.mjs` files are served. Ignored when you pass `model`; give it to `loadWebModel` instead. |
| `onProgress` | `(p: LoadProgress) => void` | none | Load progress, see below. |
| `signal` | `AbortSignal` | none | Cancels loading. `createTilawa` then rejects with an `AbortError`. |
| `recordEvidence` | `boolean` | `false` | Keep each session's phoneme evidence for `session.evidence()`. Use it for bug reports and benchmarks. It also keeps the session's 16 kHz audio in memory, and at `end()` re-decodes gaps, so `evidence()` after `end()` can differ from what streamed. |

`LoadProgress` is `{ stage: "model" | "reference" | "warmup", loaded: number, total: number, fraction: number, fromCache: boolean }`. `fraction` is 0..1 within the stage. Byte counts are bytes for `model` and `reference`; `warmup` goes 0 → 1.

### Platform options

| Option | Platform | Meaning |
|---|---|---|
| `providers?: WebProvider[]` | web | `"webgpu"` and/or `"wasm"`. A provider that fails to load or run its first window falls through to the next. |
| `cacheDir?: string` | Node | Model cache directory. Default `$TILAWA_CACHE_DIR`, else `~/.cache/tilawa`. |
| `modelDir?: string` | Node | Load `manifest.json` and its `.onnx` file from this directory instead of the registry. Mirrors `/v2/models/<id>/<version>/` (or `/v1/`). The reference follows the model's inventory. |
| `pathOf?: (key: string) => string` | RN | The file path where your `storage` keeps a key. onnxruntime-react-native loads a file path faster than bytes across the bridge. Give `storage` a `size(key)` method too (`NativeModelStorage`), and a cached model is never read into JS. |

The option types are exported as `WebTilawaOptions`, `NodeTilawaOptions` and `NativeTilawaOptions`.

### Model tiers

| Tier | Model | Download | `tier: "auto"` picks it |
|---|---|---|---|
| `full` | `tilawa-v2-full-c16-l128-int8@1` | 67,805,289 bytes (67.8 MB) | Otherwise. Always on Node. |
| `lite` | `tilawa-v2-lite-c16-l128-int8@1` | 24,684,101 bytes (24.7 MB) | Web: `navigator.deviceMemory` under 4, iPhone and iPad, or another mobile browser. React Native: always. |

With `models: "v1"`, the tiers are the 1.0 models `spliced-clean@1-int8` (67,759,744 bytes) and `spliced-clean-lite@1-int8` (24,650,054 bytes), picked by the same rules. All four models check the same four error classes. See the [model card](model-card.md).

---

## `Tilawa`

```ts
interface Tilawa {
  startFreeRecitation(policy?: SessionPolicy): TilawaSession;
  startMemorization(passage: MemorizationPassage, policy?: SessionPolicy): TilawaSession;
  listen(session: TilawaSession, options?: MicrophoneOptions): Promise<Microphone>;
  readonly capabilities: CapabilityEvent;
  readonly model: TilawaModelInfo;
  dispose(): Promise<void>;
}
```

- **`startFreeRecitation(policy?)`**: a session for recitation from anywhere in the Quran. The tracker finds the place.
- **`startMemorization({ surah, fromAyah, toAyah }, policy?)`**: a session for a declared passage. The tracker stays in it while the reader is inside it, `position.expected` is the word the reader should be on, and mistakes are judged against the passage. A reader who reads on past `toAyah` is still followed, and the next ayah or two are checked as part of the recitation: call `end()` at the passage's end, or ignore events whose `location` is past it. Throws a `RangeError` for an empty or reversed passage.
- **`listen(session, options?)`**: web only. Opens the microphone and streams it into the session. On Node and React Native it rejects with `MicrophoneError("unavailable")`: push audio yourself.
- **`capabilities`**: the `capabilities` event every session sends first.
- **`model`**: `TilawaModelInfo` `{ id, version, sha256, tier, backend, fallbacks }`. `version`, `sha256` and `tier` are null for a passed-in model that isn't in the registry. `backend` is, for example, `onnxruntime-web/webgpu`. `fallbacks` says why each earlier web provider was skipped.
- **`dispose()`**: disposes every open session and releases the ONNX model (unless you passed `model`). Idempotent. Starting a session afterwards throws.

### `SessionPolicy`

| Field | Default | Meaning |
|---|---|---|
| `confirm` | `{ after: "delay", ms: 2500 }` | When a suspected `wrong_word` or `added_word` is confirmed: a fixed delay after it, or `{ after: "next-word" }`, once the next word has begun. Missed words and skipped passages follow their own rule: see below. |
| `minConfidence` | `0.6` | Below this mean decoder confidence over a mistake's phonemes, it ends `uncertain` instead of `confirmed`. |
| `countSelfCorrections` | `false` | Whether `resolved` mistakes (self-corrections, recovered skips) count in `session.mistakes()`. |
| `evidenceMs` | one model frame (40 ms) | The tracker and checker read evidence in cells of this much audio on a fixed grid, so events don't depend on how you chunk audio. Leave it alone unless you know why. |
| `pronunciation` | `false` | Pronunciation Mode (v3 models). `true` adds pronunciation and tajweed checks for aligned words. A `PronunciationConfig` accepts custom thresholds and a `classes` filter for pronunciation classes. See [Error classes](#checker). Added in 2.2. |

`session.policy` is the resolved policy, with every default filled in (`ResolvedSessionPolicy`).

**Missed words and skipped passages are confirmed later than other mistakes.** An `omitted_word` or `skipped_passage` is `suspected` about as fast as any mistake, but it is `confirmed` only once the reader is two ayahs past it, or when the session ends. Until then a reader who goes back and says what they left out ends it `resolved`. In a long ayah that wait can be tens of seconds. In a declared passage, the `suspected` event is sent again with `due: true` once the reader has read on past the gap: show it as a word still owed, and take it down if the same `id` later ends `resolved` or `uncertain`.

### `MicrophoneOptions` and `Microphone` (web)

| Option | Meaning |
|---|---|
| `vad?: boolean \| VadOptions` | Gate the audio with an energy voice-activity detector. **Default off.** With it on, silence is dropped before the model, so the session clock runs behind the wall clock. `VadOptions`: `marginDb` (default 12 dB above the learnt noise floor), `hangMs`, `preRollMs`. Keep the hangover longer than the confirm delay. |
| `onLevel?: (db) => void` | Raw input level in dBFS, about every 20 ms, for a meter. |
| `onEvents?: (events) => void` | The events each push produced. `subscribe` is usually simpler. |
| `onError?: (e) => void` | A push failed (an inference error). Default: logged to the console, except `SessionEndedError`. |
| `prepared?: PreparedMicrophone` | From `prepareMicrophone()`, see below. `listen()` takes ownership. |

The microphone is opened mono, with echo cancellation, noise suppression and auto gain control **off**. It runs at the device's rate and is resampled to 16 kHz.

`Microphone` is `{ sampleRate, speaking, stop() }`. `sampleRate` is the device rate. `speaking` is true while the VAD hears speech (always true without the VAD). `stop()` stops the tracks, closes the audio context, waits for queued audio, then calls `session.end()` and resolves with its events. It is idempotent.

`listen()` rejects with `MicrophoneError` (`denied`, `unavailable`, `insecure-context`), or with `SessionEndedError` if the session isn't `active`.

---

## Sessions

`TilawaSession` (alias `Session`) is one take.

```ts
interface TilawaSession {
  readonly id: string;                      // uuid v4
  readonly mode: "memorization" | "free";
  readonly passage: DeclaredPassage | null; // {surah, fromAyah, toAyah, from: WordRef, to: WordRef}
  readonly policy: Readonly<ResolvedSessionPolicy>;
  readonly capabilities: CapabilityEvent;
  readonly state: SessionState;             // "active" | "ending" | "ended" | "disposed"
  readonly startedAt: string | null;        // ISO wall-clock time of the first sample
  readonly vad: boolean;                    // true while listen() gates this session with the VAD
  now(): number;                            // session clock, ms
  subscribe(listener: (event: EngineEvent) => void): () => void;
  onAudio(fn: AudioTap): () => void;
  pushAudio(samples: Float32Array, sampleRate: number): Promise<EngineEvent[]>;
  end(): Promise<EngineEvent[]>;
  dispose(): void;
  idle(): Promise<void>;
  onEnded(fn: () => void): () => void;
  pushEvidence(evidence: PhonemeEvidence): EngineEvent[];
  endEvidence(): EngineEvent[];
  mistakes(): CheckerEvent[];
  evidence(): PhonemeEvidence[];
}
```

### Lifecycle

```
active ──end()──▶ ending ──(drained)──▶ ended
   └──────────────── dispose() from any state ───────────▶ disposed
```

- **`pushAudio(samples, sampleRate)`**: mono float samples at any rate. Calls run one at a time in call order; you don't need to await them. Sessions of one `Tilawa` share its model, and their calls are not queued against each other: when you feed several sessions at once, run their `pushAudio` and `end` calls one at a time. Resolves with the events this audio produced (subscribers get the same events; the return value is a convenience for tests). Rejects with `SessionEndedError` once `end()` has started or after `dispose()`.
- **`end()`**: drains the audio still in the model and decides every open mistake, then the state becomes `ended`. Idempotent: every call returns the same promise. Rejects with `SessionEndedError` after `dispose()`.
- **`dispose()`**: drops subscribers, audio taps and buffers, and rejects queued pushes with `SessionEndedError`. It doesn't release the model. `mistakes()` and `evidence()` return `[]` afterwards.
- **Inference failure**: the failing `pushAudio` rejects with the runtime's error, and the session moves to `ended`. Later queued pushes reject with `SessionEndedError`.
- **`idle()`**: resolves once every queued `pushAudio`/`end` has run, so all events for the audio received so far are out.
- **`onEnded(fn)`**: calls `fn` once when the session ends or is disposed, or at once if that already happened. Returns an unsubscribe function.
- **`subscribe(fn)`**: calls `fn` with the `capabilities` event at once, then with every event. Returns an unsubscribe function. A subscriber that throws doesn't stop the others; its error is rethrown asynchronously. Subscribing to a disposed session does nothing.
- **`onAudio(fn)`**: taps the 16 kHz samples the model receives, with the session-clock time of the first one: `(pcm16k: Float32Array, startMs: number) => void`. It never changes them. The reporting recorder uses it. Don't mutate the array.
- **`mistakes()`**: the `confirmed` checker events, plus `resolved` ones when `countSelfCorrections` is on.
- **`evidence()`**: the phoneme evidence so far, when `createTilawa({ recordEvidence: true })`; otherwise `[]`.
- **`pushEvidence(evidence)` / `endEvidence()`**: feed evidence from another listener, bypassing the model (tests, replays). Don't mix with `pushAudio`. Synchronous; throw `SessionEndedError` when the session isn't active.

### The session clock

`timeMs` on `position` and `checker` events, `session.now()`, and the report recorder all use one clock: **milliseconds of 16 kHz audio delivered to the session since its first sample**. It is not the wall clock.

- It advances only as audio is pushed. A paused stream pauses the clock.
- With the VAD on, dropped silence doesn't count, so the clock runs behind the wall clock.
- Inference can lag behind capture. An event's `timeMs` is where it happened in the audio, not when it was emitted.
- `session.startedAt` is the wall-clock time of the first sample, for display.

---

## Events (schema v1)

```ts
type EngineEvent = CapabilityEvent | PositionEvent | CheckerEvent;
```

Every event has `type` and `v: 1` (`EVENT_SCHEMA_VERSION`). Events are plain JSON-serialisable objects.

### `capabilities`

Sent first to every subscriber.

| Field | Type | Meaning |
|---|---|---|
| `modelVersion` | `string` | The model's id, for example `tilawa-v2-full-c16-l128-int8` (name kept from schema v1). |
| `modelRelease` | `string?` | The model's registry version, for example `1`. Absent for an injected model outside the registry. |
| `referenceVersion` | `string` | The reference, for example `ref-v3`. |
| `supported` | `ErrorClass[]` | Error classes this model checks. In 1.0 and 2.0: `wrong_word`, `omitted_word`, `added_word`, `skipped_passage`. |
| `unsupported` | `ErrorClass[]` | Every other class. Never emitted, except the pronunciation classes when `policy.pronunciation` is on. |
| `sdkVersion?` | `string` | The SDK version, `SDK_VERSION`. Added in 1.0. |
| `modelSha256?` | `string` | The model's sha256. Added in 1.0. |
| `tier?` | `string` | `full` or `lite`. Added in 1.0. |
| `backend?` | `string` | The ONNX backend, for example `onnxruntime-web/wasm`. Added in 1.0. |

### `position`

Where the reader is.

| Field | Type | Meaning |
|---|---|---|
| `timeMs` | `number` | Session clock. |
| `referenceVersion` | `string` | |
| `state` | `TrackerState` | `acquiring` (no place yet), `locked` (following), `ambiguous` (several places fit, for example repeated ayahs), `lost` (the place no longer fits). |
| `observed` | `PositionCandidate[]` | Candidate places, best first, each a distinct location. Can be empty. |
| `expected` | `WordRef \| null` | Memorization sessions: the passage word the reader should be on. Null in free recitation. |
| `hold?` | `"start"` | Set on the locked event that starts a misfit hold: the heard words stopped fitting and the tracker is waiting before it moves. |
| `relocated?` | `{ from: WordRef; to: WordRef }` | A passage that appears in near-identical copies resolved to one copy. `from` equal to `to` means the current copy was confirmed. |
| `spanHold?` | `true` | The first lock is inside such a passage and is still waiting for a word that tells the copies apart. |
| `hypotheses?` | `PositionCandidate[]` | While `ambiguous`: the competing places the tracker is holding, best first. Added in 2.0. |
| `trace?` | `TrackerTrace` | Tracker internals. Not set by `createTilawa` sessions. |

`PositionCandidate`:

| Field | Meaning |
|---|---|
| `word: WordRef` | The tracker's current word for this candidate, at `span.end`. |
| `span: WordSpan` | The matched range from `start` to `end`. It can cross ayahs. |
| `confidence: number` | 0..1. |
| `cost: number` | Weighted alignment cost per phoneme, for ranking. 0 is an exact match. |
| `per: number` | Phoneme error rate against the span. |
| `prefix?: "basmala"` | A leading basmala was recited before the span. |

`WordRef` is `{ surah, ayah, word }`. All three are 1-based. `word` indexes the words of the ayah as the reference lists them (Uthmani text). The engine returns no display text.

In a declared passage, the default `refinements.declaredStart` rule can lock on the first word when the opening is clear enough. With `refinements: { declaredStart: false }`, the tracker starts with a wider search that usually needs a match spanning at least two words. The first lock can then put the cursor at `1:1:3` while `span.start` is `1:1:1`.

Use `word` to place the cursor and `span` to show the matched range. A position update can cover several words at once. Use [`checker` events](#checker) for decisions about mistakes.

`ayahsRecited(events)` turns a list of events into the ayahs recited, in order: the best word of every `locked` position, with consecutive repeats of one ayah collapsed. For the time of each word, see [Word times and subtitles](#word-times-and-subtitles).

### `checker`

A possible mistake.

| Field | Type | Meaning |
|---|---|---|
| `id` | `string` | Stable across the mistake's states. |
| `timeMs` | `number` | Session clock. |
| `state` | `CheckerState` | `suspected`, then one of `confirmed`, `resolved` (the reader corrected themselves, or a skip was recovered) or `uncertain` (too unclear to judge). |
| `errorClass` | `ErrorClass` | One of the `supported` classes. |
| `location` | `WordRef` | The word the mistake is at. For `skipped_passage`, the first skipped word. |
| `expected?` | `string` | The phonemes expected there. |
| `observed?` | `string` | The phonemes heard. |
| `confidence` | `number` | Mean decoder confidence over the mistake's phonemes. |
| `occurrence?` | `number` | For a word recited more than once, which recitation this decision belongs to, from 1. Added in 2.0. |

Error classes (`ErrorClass` = `MemorizationErrorClass | PronunciationErrorClass`):

- **Supported in 1.0 and 2.0** (`MEMORIZATION_CLASSES`): `wrong_word`, `omitted_word`, `added_word`, `skipped_passage`.
- **Pronunciation Mode only** (`PronunciationErrorClass`, added in 2.2): `short_vowel` and the `consonant_*` pairs (a harakah or a letter heard as a neighbour), `consonant_other` (a swap outside those pairs: a word-initial و or ف read as the other, or a consonant whose replacement makes another word of the Quran), `missing_shadda`, `madd_natural` (an obligatory long madd, muttasil or lazim, held no longer than the reader's natural madd), and the tajweed classes `tafkheem`, `ghunna` and `qalqalah`. Sent only when the session's `policy.pronunciation` is on, with the v3 models. A natural madd cut short and a short vowel stretched are not judged. `capabilities` still lists these classes under `unsupported`, because it reports what the model checks by default.

`ALL_CLASSES` lists every class.

The **V5 word verifier** evaluates pronunciation on completed, aligned words. The memorization checker handles changes in the word sequence and can emit `wrong_word`, `omitted_word`, `added_word`, or `skipped_passage`. Consume those classes from the session's `checker` events in both free recitation and declared memorization, including with `pronunciation: true`. The pronunciation `classes` filter applies only to pronunciation events.

---

## Word times and subtitles

`wordTimes(events, reference)` turns all of a session's events into the time each word was heard. `wordTimesToSrt`, `wordTimesToVtt` and `wordTimesToCsv` write the result as text. They are pure functions, exported from `@tilawa/core`. The words shown come from you.

```ts
import { wordTimes, wordTimesToVtt } from "@tilawa/core";
import reference from "@tilawa/core/assets/ref-v3.json" with { type: "json" };

const events = [];
session.subscribe((e) => events.push(e));
// ... push the audio
await session.end();

const times = wordTimes(events, reference);
const vtt = wordTimesToVtt(times, { text: ({ surah, ayah, word }) => myWords[`${surah}:${ayah}`][word - 1], endMs: session.now() });
```

`reference` only supplies the number of words in each ayah: any `{ ayahs: { s, a, w }[] }` with one entry in `w` per word works.

**The engine doesn't measure where a word ends.** A `position` event is sent as a word begins, so `heardMs` is a start. `untilMs` says how long to keep the word on screen, and includes any pause. Don't use it to cut audio or to measure how long a word was held.

`WordTime`:

| Field | Type | Meaning |
|---|---|---|
| `word` | `WordRef` | |
| `occurrence` | `number` | Which recitation of this word in the take, from 1. `unsure` entries aren't counted. |
| `heardMs` | `number` | Session clock: when the engine first placed the reader on this word. |
| `untilMs` | `number \| null` | When the next word was heard, the place was lost, or the session made its last report. Null while nothing has followed. |
| `grouped?` | `true` | No event named this word on its own. `heardMs` is the time of the later word reported in its place, so it's only an upper bound. |
| `unsure?` | `true` | The reader turned out to be elsewhere right after this word. It may be a wrong guess, or the last word before a restart. |

Entries are in the order recited:

- **Restarts and moves back**: the words are listed again, with the next `occurrence`.
- **Pauses**: the word before the pause stays current until the next word. If the place is lost, it ends there.
- **Skipped words**: a word the checker reports as `omitted_word` isn't listed, nor are the words of a `skipped_passage` that no event named. An `uncertain` omission stays, as `grouped`.
- **Opening basmala**: in free recitation, a basmala the engine reports as `prefix` isn't listed, even when it is 1:1.
- **Wrong places**: when the engine follows the wrong passage for several words, they are listed as heard.

The writers:

- `wordTimesToSrt(times, { text, endMs? })`: one subtitle for each unbroken reading of an ayah. A restart, a move or a lost place starts another. Subtitles never overlap: ayahs first heard at the same time share one.
- `wordTimesToVtt(times, { text, endMs? })`: the same cues, with a timestamp before each later word for word-by-word highlighting.
- `wordTimesToCsv(times, { text? })`: one row for each entry: `surah,ayah,word,occurrence,heard_ms,until_ms,grouped,unsure`, then `text` if you pass it.

SRT and WebVTT leave out `unsure` words. `endMs` ends the last cue when its `untilMs` is null; without it, they throw a `RangeError`. Times are on the [session clock](#the-session-clock): with the VAD on, they don't match the original recording.

---

## Errors

All exported from `@tilawa/core`.

| Class | Fields | Thrown by |
|---|---|---|
| `TilawaLoadError` | `stage: "model" \| "reference" \| "warmup"`, `cause` | `createTilawa` |
| `ModelIntegrityError` | | `createTilawa`, `fetchModel`, loaders: truncated, oversized or sha256 mismatch |
| `ModelBudgetError` | | `createTilawa`, `fetchModel`: over the 200 MiB budget (`MODEL_BUDGET_BYTES`) |
| `MicrophoneError` | `reason: "denied" \| "unavailable" \| "insecure-context"` | `listen`, `prepareMicrophone`, `startMicrophone` |
| `SessionEndedError` | | `pushAudio`, `end`, `pushEvidence`, `endEvidence`, `listen` on an ended or disposed session |

`createTilawa` also rejects with an `AbortError` (a `DOMException`, or `signal.reason` if that is an Error) when you abort `signal`. `LoadStage` and `MicrophoneErrorReason` are exported as types.

---

## `@tilawa/core`

Runtime-neutral: no Node built-ins, no ONNX Runtime import. Use it for types, or to build an engine around your own runtime.

**Engine**

- `createEngine(options: EngineOptions): Engine`: sessions from a loaded reference and model, without `createTilawa`'s loading. `EngineOptions` is `{ reference: ReferenceIndex, model: LoadedModel, phrases?, listener?: ListenerOptions, recordEvidence?, info?: { tier?, backend?, modelSha256? } }`. `Engine` has `capabilities`, `startFreeRecitation` and `startMemorization`.
- Types: `Engine`, `EngineOptions`, `Session`, `TilawaSession`, `SessionState`, `SessionPolicy`, `ResolvedSessionPolicy`, `MemorizationPassage`, `DeclaredPassage`, `AudioTap`, `CapabilityEvent`, `EngineEvent`, `ListenerOptions`, `VadOptions`, and the `createTilawa` types `Tilawa`, `TilawaOptions`, `TilawaModelInfo`, `LoadProgress`, `Microphone`, `MicrophoneOptions`.

**Events**: `EVENT_SCHEMA_VERSION`, `ALL_CLASSES`, `MEMORIZATION_CLASSES`, `ayahsRecited`, `wordTimes`, `wordTimesToSrt`, `wordTimesToVtt`, `wordTimesToCsv`; types `WordTime`, `WordTimesReference`, `SubtitleOptions`, `CheckerEvent`, `CheckerState`, `ErrorClass`, `MemorizationErrorClass`, `PronunciationErrorClass`, `PositionEvent`, `PositionCandidate`, `TrackerState`, `WordRef`, `WordSpan`.

**Evidence** (types): `PhonemeEvidence` `{ inventory, frameMs, phonemes: DecodedPhoneme[], posteriors?: TopKPosteriors, decodedTo? }`, `DecodedPhoneme`, `TopKPosteriors`.

**Reference**: `loadReferenceIndex(asset: ReferenceAsset | ReferenceAssetV3): ReferenceIndex`; types `ReferenceAsset` (`ref-v2`), `ReferenceAssetV3` (`ref-v3`), `ReferenceIndex`, `PhraseAsset`, `AyahRef` (`{ surah, ayah }`).

**Models**

- `MODEL_REGISTRY: ModelRegistry`: the v2 tiers (the default), with relative `base` paths, sizes, sha256 and manifests.
- `MODEL_REGISTRY_V1: ModelRegistry`: the 1.0 tiers (`spliced-clean`), served from `https://tilawa.dev/v1/`. Type `ModelSet` is `"v1" | "v2"`.
- `withBase(registry, base)`: the registry with every relative `base` resolved against `base`.
- `fetchModel(options: FetchModelOptions): Promise<FetchedModel>`: downloads (or reads from `storage`) one tier's bytes. Checks length and sha256 on download; a cache hit is only length-checked. Deletes older versions of the same model id from `storage` once the new one is stored. Throws `ModelBudgetError` before downloading when the tier plus other cached tiers exceed `budgetBytes` (default `MODEL_BUDGET_BYTES`, 200 MiB), unless `allowOverBudget`.
- `memoryStorage(): ModelStorage`: an in-memory store.
- `ortBackend(ort, model, name, sessionOptions?)`: wraps any ONNX Runtime module as an `InferenceBackend`.
- `MODEL_BUDGET_BYTES`.
- Types: `ModelRegistry`, `ModelTier`, `TierName` (`"full" | "lite"`), `ModelStorage` (`get`, `put`, `delete`, `keys`, all async), `FetchModelOptions`, `FetchedModel`, `LoadedModel`, `ModelManifest`, `InferenceBackend`, `Tensor`, `StateSpec`, `OrtModule`.

**Constants**: `DEFAULTS` (the defaults in the tables above, frozen), `REFERENCE` (the default models' reference: `{ version: "ref-v3", path, bytes, sha256 }`), `REFERENCES` (each model inventory's reference: `tilawa-atomic-v3` → `ref-v3`, `muaalem-v3_2-phonemes` → `ref-v2`), `SDK_VERSION`. Type `ReferenceFile` is the shape of a `REFERENCE` entry.

**Errors**: see [Errors](#errors).

## `@tilawa/core/web`

- `createTilawa(options?: WebTilawaOptions)`.
- `prepareMicrophone(): PreparedMicrophone`: call synchronously inside a tap handler. It creates and resumes an `AudioContext` and requests the microphone while the user gesture is fresh, which iOS Safari needs. Pass the result to `listen(session, { prepared })`. `PreparedMicrophone` is `{ context, stream, release() }`; call `release()` if you never call `listen()`. Throws `MicrophoneError` synchronously when there is no microphone API.
- `startMicrophone(session, options?)`: what `tilawa.listen` calls.
- `loadWebModel(options?: WebModelOptions)`: loads a tier with onnxruntime-web and warms it up. Options: `tier` (default `"full"`), `registry` (default `MODEL_REGISTRY`, the v2 tiers, whose relative paths resolve against the page; use `withBase`, or `MODEL_REGISTRY_V1` for a 1.0 tier), `storage` (default `cacheStorage()`), `providers`, `threads`, `wasmPaths`, `allowOverBudget`, `onProgress(loaded, total)`. Resolves with the `LoadedModel` plus `fromCache` and `fallbacks`.
- `cacheStorage(name = "tilawa-models"): ModelStorage`: the Cache API store `createTilawa` uses.
- `decodeWav(bytes: Uint8Array): { sampleRate, samples }`: PCM WAV (8/16/24/32-bit integer or 32-bit float) to mono floats.
- Types: `WebTilawaOptions`, `WebModelOptions`, `WebProvider`, `PreparedMicrophone`, and the shared `Tilawa`, `TilawaOptions`, `TilawaModelInfo`, `LoadProgress`, `Microphone`, `MicrophoneOptions`.

## `@tilawa/core/node`

- `createTilawa(options?: NodeTilawaOptions)`. The reference (`ref-v3.json`, or `ref-v2.json` for a 1.0 model) is read from the package; only the model is downloaded.
- `readWav(path): Promise<{ sampleRate, samples }>` and `decodeWav(bytes)`.
- `loadNodeModel(dir, { threads? }): Promise<LoadedModel>`: loads `manifest.json` and its ONNX file from a directory.
- `loadNodeTier({ tier, cacheDir, registry?, threads?, ... })`: downloads a registry tier into `cacheDir` on first use, then loads it. `registry` defaults to `MODEL_REGISTRY` (v2).
- `fsStorage(dir): ModelStorage`: files under `dir`, one per versioned key (`<id>@<version>/model.onnx`).
- Types: `NodeTilawaOptions`, and the shared `Tilawa`, `TilawaOptions`, `TilawaModelInfo`, `LoadProgress`, `Microphone`, `MicrophoneOptions`.

## `@tilawa/core/react-native`

**Experimental: not yet validated on devices.** The API may change in a 2.x minor release.

- `createTilawa(options?: NativeTilawaOptions)`. There is no microphone helper: record with your own module and call `session.pushAudio(samples, sampleRate)`. The default storage is in memory, so pass a persistent `storage` (and `pathOf`) or the model downloads on every launch. Without WebCrypto, downloads are length-checked only.
- `NativeModelStorage`: a `ModelStorage` with an optional `size(key): Promise<number | null>`. With `size` and `pathOf`, a cached model whose size matches loads from its file path, without its bytes crossing into JS.
- Building `onnxruntime-react-native` 1.24.3 on React Native 0.88, Gradle 9 or Expo needs four fixes: see [Support → Building onnxruntime-react-native](support.md#building-onnxruntime-react-native-1243).
- `loadNativeModel(options: NativeModelOptions)`: `{ storage, tier?, registry?, pathOf?, providers?, threads?, allowOverBudget?, onProgress? }`. `registry` defaults to `MODEL_REGISTRY` (v2). `providers` defaults to `["cpu"]`; for example `["coreml", "cpu"]` on iOS or `["nnapi", "cpu"]` on Android.
- Types: `NativeTilawaOptions`, `NativeModelOptions`, `NativeModelStorage`, and the shared `Tilawa`, `TilawaOptions`, `TilawaModelInfo`, `LoadProgress`.

## `@tilawa/core/embedded`

**Experimental: not yet validated on devices.**

`dist/embedded/tilawa-embedded.js`, the whole engine as one classic script with no imports, for the JS engine inside a Swift or Kotlin SDK. Evaluating it defines one global, `Tilawa`, with `version` and `create(options, host)`. `create` resolves to the same `Tilawa` as `createTilawa`; the host loads files and runs the model. It is a script, not a module: ship the file and evaluate it, don't `import` it. The host contract, threading rules and measured cost are in [ADR 0002](adr/0002-native-sdks-embed-the-js-engine.md).

## `@tilawa/core/report`

Opt-in report capture. Nothing is kept without a recorder, and nothing is sent without `sendReport`. The full guide is [reporting.md](reporting.md).

- `createRecorder(session, options): Recorder`.
- `Recorder`: `state`, `error`, `mark(input)`, `report(input)`, `contribution(input?)`, `incidents()`, `stats()`, `dispose()`.
- `encodeReport(report): { json, wav }`, `decodeReport(json, wav)`, `reportAudio(report)`, `validateReport(json, wav)`, `encodeWav(pcm: Int16Array)`.
- `sendReport(report, options): Promise<ReportReceipt>`.
- Errors: `ConsentError`, `RecorderError` (`reason`: `disposed`, `expired`, `failed`, `empty`, `limit`, `misuse`), `ReportValidationError` (`errors: string[]`), `ReportSendError` (`status`, `body`).
- Constants: `REPORT_SCHEMA` (`"tilawa.report/1"`), `REPORT_LIMITS`.
- Types: `TilawaReport`, `Incident`, `IncidentKind`, `IncidentClaim`, `ClaimAnswer`, `ReportAudio`, `ReportConsent`, `ReportEngine`, `ReportPassage`, `RecorderOptions`, `RetainOptions`, `MarkInput`, `ReportInput`, `ContributionInput`, `RecorderState`, `RecorderStats`, `RecordableSession`, `SessionState`, `EncodedReport`, `ReportValidation`, `ReportReceipt`, `SendReportOptions`.

## `@tilawa/core/assets/*`

Plain JSON files, for bundling and self-hosting.

| File | Size | sha256 |
|---|---|---|
| `@tilawa/core/assets/ref-v3.json` | 8,517,218 bytes | `e99a307aec4fd5d5d5bf8f3ad0d9dcb7f6f92c92f3e98c56a0ece874482d1c37` |
| `@tilawa/core/assets/ref-v2.json` | 4,749,281 bytes | `f236384ea91e81ad554ba2777bc4073c3ff41e34120343a8a474571c577b7727` |
| `@tilawa/core/assets/phrases-v1.json` | 1,452 bytes | `0277d8dd78d6042795c1332b5a322d08eb71e262a79ce8887b6d66b08c53f688` |

`ref-v3.json` is the Quran reference for the v2 models (inventory `tilawa-atomic-v3`), and `ref-v2.json` for the 1.0 models. Both are Hafs, Uthmani text from Tanzil, phonemized with quran-transcript 0.6.4, with the same word segmentation. `phrases-v1.json` is bundled into the SDK already.

---

## Version policy

Each part is versioned on its own:

| Thing | Versioned by | Rule |
|---|---|---|
| SDK | npm semver | 2.x keeps this API. Changes are additive only. |
| Model | `<id>@<version>` plus sha256 in the bundled registry | The default model changes only in a new SDK minor or major version, with a changelog line. Old model URLs stay up. |
| Reference | `ref-vN` | A new reference is a new file name. A model's phoneme inventory must match its reference. |
| Events | the `v` field (`EVENT_SCHEMA_VERSION`) | `1` in 1.x and 2.x. New optional fields may be added. |
| Report | `schema: "tilawa.report/1"` | Readers reject an unknown major. New optional fields may be added (`tilawa.report/1.<minor>` is accepted). |
| Asset URLs | the `/v2/` path prefix (`/v1/` for the 1.0 models) | Files are immutable and never overwritten: `Cache-Control: public, max-age=31536000, immutable`. |

What counts as additive: new exports, new optional options, new optional event or report fields, new values in `unsupported`. Handle unknown fields and unknown future error classes gracefully.

Exceptions: `@tilawa/core/react-native` and `@tilawa/core/embedded` are experimental until they are validated on devices.
