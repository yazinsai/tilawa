# LiteRT for Android (opt-in)

The default AAR uses ONNX Runtime and the existing Tilawa registry. Use LiteRT only if you supply both converted models. The LiteRT build replaces the ONNX Android dependency rather than shipping both runtimes, saving about 30 MB of native libraries on arm64. It does not change the public registry or send requests to a third-party model host.

## Build

Build `@tilawa/core` as in the [Android README](README.md), then run from `packages/tilawa-android`:

```sh
./gradlew -Ptilawa.litert=true :tilawa-android:publishAllPublicationsToLocalRepository
```

Use `dev.tilawa:tilawa-android:<core-version>-litert` from `build/repo` instead of the standard dependency. Omit `-Ptilawa.litert=true` for the normal build. The default LiteRT provider is XNNPACK; `providers = listOf("cpu")` turns it off.

## Supply the stream and verifier together

The [v6 conversions](https://huggingface.co/Abdelkareem/tilawa-v6-litert) include `stream_manifest.json`, `verifier_manifest.json`, both `.tflite` files and conversion scripts. Bundle the two manifests in your app's assets. Serve the following under your `assetBase`, using each manifest's exact `id` and `file`:

- `<stream id>/<stream file>` — the v6 stream with 80 state inputs
- `<verifier id>/<verifier file>` — the matching verifier with 100, 200, 400 and 600 frame signatures
- `reference/ref-v6-45.json` — the v6 reference from `packages/tilawa-core/assets`

```kotlin
fun manifest(name: String) = context.assets.open(name).bufferedReader().use { org.json.JSONObject(it.readText()) }
val options = TilawaOptions(
    assetBase = registryUrl,
    extra = mapOf(
        "manifest" to manifest("stream_manifest.json"),
        "verifierManifest" to manifest("verifier_manifest.json"),
    ),
)
val tilawa = Tilawa.create(context, options)
```

LiteRT rejects missing or ONNX manifests before downloading anything. Keep `bytes` and `sha256` matched to the served files; use new model IDs when replacing cached models.

## Tests

Both builds run the existing QuickJS/JVM parity tests with desktop ONNX Runtime. `-Ptilawa.litert=true` also exercises independent state banks and manifest errors on the JVM. These tests do not run the Android LiteRT interpreter.

```sh
./gradlew :tilawa-android:testDebugUnitTest
./gradlew -Ptilawa.litert=true :tilawa-android:testDebugUnitTest
```

To compare solo and interleaved recitation with the real LiteRT interpreter, put both manifests at the root of a local directory and the `.tflite` files under their `<id>/<file>` paths. The device test supplies the reference and clips.

```sh
./gradlew -Ptilawa.litert=true -Ptilawa.modelsDir=/path/to/registry :tilawa-android:connectedDebugAndroidTest
```
