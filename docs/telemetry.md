# Telemetry

From 3.0, `createTilawa` sends a few anonymous usage counts to the Tilawa team: how many recitation sessions start, how long they last, and which errors happen. It shows us which apps use the SDK and what breaks in the field. Audio, text and Quran positions are never sent, and it is off with one option.

## What is sent

One small JSON body per batch, `POST https://tilawa.dev/api/v1/telemetry`:

```json
{
  "installId": "6f1c2a9e-4b7d-4e0a-9c3f-2d8e5b1a7c40",
  "app": "hifz.example.com",
  "platform": "web",
  "sdkVersion": "2.1.0",
  "model": { "id": "tilawa-v2-lite-c16-l128-int8", "version": "1" },
  "events": [
    { "type": "session_start", "mode": "memorization" },
    { "type": "session_end", "mode": "memorization", "durationMs": 184000 },
    { "type": "error", "code": "TilawaLoadError:model", "message": "Could not load the model: 404 fetching …/model.onnx", "stack": "at fetchModel (…/models.js:88:13)" }
  ]
}
```

| Field | What it is |
|---|---|
| `installId` | A random id made on first use and kept in `store`. It isn't derived from the device, the user or the app's own ids. Clearing the store makes a new one. |
| `app` | Your app: the page's hostname on the web, the `name` in the nearest `package.json` on Node, the bundle id or package name on React Native with Expo (otherwise `react-native`), or what you pass. |
| `platform`, `sdkVersion`, `model` | `web` / `node` / `react-native` (`ios`, `macos` and `android` from the native SDKs, `flutter-ios`, `flutter-macos`, `flutter-android` and `flutter-web` from the Flutter plugin), this package's version, and the model id and registry version. |
| `session_start` | A session was started (`startFreeRecitation` or `startMemorization`), with its mode. |
| `session_end` | A session ended or was disposed. `durationMs` is the session clock: milliseconds of audio the engine heard. |
| `error` | A model or reference that failed to load, an inference failure during a session, or a failed `listen()`. `code` is the error's name plus its stage or reason, `message` is trimmed to 500 characters and `stack` to 10 frames. A local path keeps only its file name (`/Users/<name>/app/x.js` becomes `…/x.js`, a path two folders deep or less becomes `…`, and quoted paths with spaces are handled), and a URL keeps its scheme, host and last segment, without query string, fragment or credentials. |

Never sent: audio, transcripts, recognised words or Quran positions, mistakes, the passage, the user's identity, or anything your app adds. The server doesn't store IP addresses; it counts requests per address for an hour, in memory, to limit abuse, and deletes events after 90 days.

## When it is sent

Events are sent right away, batched per tick, so a session cut off mid-way still counts its start. On the web, a page that is hidden sends what is queued with a `keepalive` request. A failed send is dropped, not retried. Sending never throws, never blocks a session and never delays `createTilawa`.

Requests use `Content-Type: text/plain`, so browsers send them without a CORS preflight. A page with a strict Content Security Policy needs `connect-src https://tilawa.dev` (it already needs it for the default model downloads).

## Turning it off

```ts
createTilawa({ telemetry: false }); // web, Node and React Native alike
```

On Node, `TILAWA_TELEMETRY=0` (or `false`, `off`, `no`) turns it off for the whole process, whatever the code passes.

Test runners and CI never send to the network: when `CI`, `VITEST` or `NODE_ENV=test` is set, telemetry is off unless you inject `telemetry.fetch` yourself.

## Options

```ts
createTilawa({
  telemetry: {
    app: "com.example.hifz", // your app id; defaults per platform (above)
    store: { get: (k) => storage.getItem(k), set: (k, v) => storage.setItem(k, v) }, // keeps installId; sync or async
    endpoint: "https://telemetry.example.com/tilawa", // default https://tilawa.dev/api/v1/telemetry
    fetch, // default globalThis.fetch
    platform: "flutter-web", // for wrappers that run on this platform; default per platform (above)
  },
});
```

| Platform | `app` default | `store` default |
|---|---|---|
| Web | `location.hostname` | `localStorage` (when the page may use it) |
| Node | `name` from the nearest `package.json` above the working directory, else `node` | a file in the model cache directory (`cacheDir`, `$TILAWA_CACHE_DIR` or `~/.cache/tilawa`) |
| React Native | the Expo app id when Expo is present, else `react-native` | none: pass one (for example AsyncStorage) or the id lasts until the app restarts |

On React Native, pass `app` with your bundle id or package name and a `store`, so each install counts once.

## What we see

An admin page on tilawa.dev lists, per app, for the last 7 or 30 days: sessions started, distinct installs, sessions per install, total and median recitation minutes, and errors, plus recent errors grouped by code and message. It also shows each app's platforms, SDK versions, models and session modes, and charts its activity per day. Node, `localhost` and local-network runs are listed apart as tests and scripts, so development doesn't count as usage.
