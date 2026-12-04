# Tilawa mobile

An Android app built on `@tilawa/core`: recite anywhere in the Quran and an open mushaf finds your place, follows you word by word and turns its own pages, marking words worth a second look. It is the tilawa.dev demo as a phone app, plus plain reading (flat full-screen pages, swiped like a printed copy, opened from the surah and juz contents), light and dark themes, onboarding, about and credits.

Status: **experimental**. Android only. `@tilawa/core`'s React Native entry is itself marked experimental.

**Try it:** download the preview APK from [Releases](https://github.com/zameel7/tilawa/releases/tag/mobile-v0.1.0) (`tilawa-preview.apk`, about 270 MB), open it on an Android phone and allow installing from that source.

## How it is built

- **Recognition**: `@tilawa/core/react-native` with `onnxruntime-react-native`, Lite model (about 33 MB, downloaded once into the app's documents). Microphone audio comes from `react-native-audio-api` at 16 kHz and is pushed into a free-recitation session. Nothing leaves the phone.
- **The mushaf**: the demo's own renderer, shared rather than copied.
  - `web/frontend/src/mushaf/gl.ts` (the WebGL2 book: bending sheets, page blocks, soft shadows) runs unchanged on `expo-gl`, through a small subclass (`src/mushaf/gl-native.ts`) that uploads pages as pixels.
  - `web/frontend/src/mushaf/page.ts` (fifteen-line Madani pages, kashida justification, frame, cartouches, lights) runs unchanged on a Skia-backed `OffscreenCanvas` (`src/mushaf/canvas.ts`). Skia's paragraph layout shapes the Arabic.
  - `src/mushaf/book.ts` is the demo's controller (`web/frontend/src/mushaf.ts`) with its browser parts swapped for the app's: touches, layout, bundled data. Keep the two in step.
- **Memory**: Skia objects hold native memory the JS engine can't see, so `canvas.ts` frees what each draw makes and `book.ts` frees a page's canvases when it lets the page go. Without a worker, pages are set on the JS thread (about 35 ms small, 60 ms sharp on a Pixel 10), so the book sets the pages a turn will uncover while it is still.
- **Plain reading**: `src/app/read.tsx` with `src/mushaf/flat.ts`: the same pages from page.ts, flat, as images.
- **Data**: `web/frontend/public/mushaf.json`, `field.json` and `quran-text.txt`, resolved through Metro (`@tilawa-data/...`).

`onnxruntime-react-native` 1.24.3 needs the Android fixes from `docs/support.md`; `plugins/with-ort.js` applies them at prebuild.

## Run

```bash
cd mobile
npm ci
npx eas-cli build -p android -e development   # a dev client APK (or: npx expo run:android with a local Android SDK)
npx expo start --dev-client
```

Checks without a device:

```bash
npm run typecheck
npm run page-test -- 3 50 582     # sets and inks pages with page.ts through the Skia canvas (CanvasKit in Node): tools/page-test/out/*.png
npm run oracle                    # the same pages in the browser, for comparison: tools/oracle/mushaf.html
```

## Credits

See the app's Credits screen and the repository's `NOTICE.md`. Quran text: Tanzil (tanzil.net), reproduced verbatim. Model weights: CC BY 4.0. Code: MIT.
