# Tilawa Android — LiteRT Runtime

Replaces `onnxruntime-android` (`36.4 MB` arm64 / `25.9 MB` armv7) with **`com.google.ai.edge.litert:litert:2.5.0`** (`6.4 MB` arm64 / `4.1 MB` armv7) on Android (`-30 MB` / `-82%` native runtime footprint on `arm64-v8a`).

## What Changed

1. **`LiteRtRuntime.kt` + `Engine.kt`:**
   - Runs `stream_int8.tflite` on XNNPACK with ping-pong native `ByteBuffer` state pinning (zero QuickJS JNI copies for the 80 streaming states).
   - Runs 4-bucket `verifier_multi_int8.tflite` (`verify_100`, `verify_200`, `verify_400`, `verify_600` up to 6.0 s, matching `MAX_VERIFIER_FRAMES_10MS = 600`).
2. **`tilawa/build.gradle.kts`:**
   - Swaps `com.microsoft.onnxruntime:onnxruntime-android` for `com.google.ai.edge.litert:litert:2.5.0`.

## Model Files & Conversion Scripts

Published under MIT at `https://huggingface.co/Abdelkareem/tilawa-v6-litert`:
- `stream_int8.tflite` (`25.25 MB`) + `stream_manifest.json`
- `verifier_multi_int8.tflite` (`15.87 MB`, 4 buckets: `100 / 200 / 400 / 600`) + `verifier_manifest.json`
- Conversion & quantization scripts under `scripts/` (`build_tf_stream_v2.py`, `build_verifier_multi4.py`)

## Verified Parity & Speed (`OPD2415`, `arm64-v8a`)

- **598 / 598** exact warning parity verified by Tilawa team against shipped ONNX INT8, plus **20 / 20** on-device clip parity.
- **4.8–5.3 ms** per 320 ms streaming chunk (`~60× RT` on 1 thread).
