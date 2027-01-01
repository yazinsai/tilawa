package dev.tilawa

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The real v6 lite model (the default) through the AAR's own path (assets, QuickJS, onnxruntime-android) on a device: @tilawa/core/node's
 * events (scripts/expected-events.mjs), with the scores within 0.05 (see [sameEvents]). The model and the reference are
 * served from a registry on the device as file:// URLs, so the host downloads, verifies and caches them like any registry file.
 */
@RunWith(AndroidJUnit4::class)
class TilawaDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val assets = context.assets

    private fun clip(name: String) = Clip.wav(assets.open("clips/$name").use { it.readBytes() })

    private fun liteRtOptions(): TilawaOptions {
        assumeTrue("supply the LiteRT registry in tilawa.modelsDir", "stream_manifest.json" in assets.list("registry").orEmpty())
        val registry = File(context.cacheDir, "litert-registry")
        fun copy(path: String) {
            val to = File(registry, path).apply { parentFile!!.mkdirs() }
            assets.open("registry/$path").use { input -> to.outputStream().use { input.copyTo(it) } }
        }
        fun manifest(name: String): JSONObject {
            val m = JSONObject(assets.open("registry/$name").bufferedReader().use { it.readText() })
            copy("${m.getString("id")}/${m.getString("file")}")
            return m
        }
        copy("reference/ref-v6-45.json")
        val extra = mapOf("manifest" to manifest("stream_manifest.json"), "verifierManifest" to manifest("verifier_manifest.json"))
        return TilawaOptions(assetBase = registry.toURI().toString(), telemetry = false, extra = extra)
    }

    @Test
    fun liteRtListenersMatchTheirSoloRuns() = runBlocking<Unit> {
        assumeTrue(androidRuntime.name == "litert-android")
        val tilawa = Tilawa.create(context, liteRtOptions())
        try {
            checkInterleaved(tilawa, clip("multi_036_001_005.wav").at16k())
        } finally {
            tilawa.dispose()
        }
    }

    @Test
    fun liteModelYieldsNodeEvents() = runBlocking<Unit> {
        assumeTrue(androidRuntime.name == "onnxruntime-android")
        val model = "registry/models/tilawa-v6-lite-int8/2/model.onnx"
        val verifier = "registry/models/tilawa-v6-verifier-int8/2/verifier.onnx"
        assumeTrue("build with the v6 lite model in tilawa.modelsDir", assets.list(model.substringBeforeLast('/'))?.isNotEmpty() == true)
        for (path in listOf(model, verifier, "registry/reference/ref-v6-45.json")) {
            val to = File(context.cacheDir, path).apply { parentFile!!.mkdirs() }
            assets.open(path).use { input -> to.outputStream().use { input.copyTo(it) } }
        }
        File(context.noBackupFilesDir, "tilawa").deleteRecursively()
        val options = TilawaOptions(assetBase = File(context.cacheDir, "registry").toURI().toString(), telemetry = false)

        var t0 = System.nanoTime()
        Tilawa.create(context, options).dispose() // downloads (copies) and verifies both files
        val firstMs = (System.nanoTime() - t0) / 1_000_000
        t0 = System.nanoTime()
        val tilawa = Tilawa.create(context, options) // from the cache, as every later app launch
        val createMs = (System.nanoTime() - t0) / 1_000_000

        val yasin = clip("multi_036_001_005.wav")
        val runs = reciteLite(tilawa, clip("tlog-clean-00010-630.wav"), yasin)
        // The cost as the microphone path pays it: 16 kHz in, so the engine's JS resampler doesn't run.
        val mic = recite(tilawa.startFreeRecitation(), yasin.at16k()).second
        tilawa.dispose()
        for ((name, run) in runs) {
            val want = expected(assets.open("expected/$name.jsonl").use { it.readBytes().decodeToString() })
            Log.i("TilawaBench", "$name: ${if (want == run.first) "byte-identical" else "differs"}")
            assertTrue("$name\nexpected ${want.joinToString("\n")}\nbut was ${run.first.joinToString("\n")}", sameEvents(want, run.first, 0.05))
        }
        val perSecond = { ms: Long -> "%.1f".format(ms / yasin.seconds) }
        Log.i("TilawaBench", "first create (copy + verify + build) $firstMs ms; create from cache $createMs ms; Ya-Sin " +
            "${"%.1f".format(yasin.seconds)} s: ${perSecond(mic)} ms of JS+inference per audio second at 16 kHz, " +
            "${perSecond(runs[1].second.second)} pushed at ${yasin.sampleRate} Hz")
    }

    private fun tinyOptions(): TilawaOptions {
        val registry = File(context.cacheDir, "tiny-registry")
        for ((from, to) in listOf(
            "tiny-v6/model.onnx" to "tiny-v6-random/model.onnx",
            "tiny-v6/verifier.onnx" to "tiny-v6-verifier-random/verifier.onnx",
            "registry/reference/ref-v6-45.json" to "reference/ref-v6-45.json",
        )) {
            val file = File(registry, to).apply { parentFile!!.mkdirs() }
            assets.open(from).use { input -> file.outputStream().use { input.copyTo(it) } }
        }
        val manifest = JSONObject(assets.open("tiny-v6/manifest.json").use { it.readBytes().decodeToString() })
        val verifierManifest = JSONObject(assets.open("tiny-v6/verifier-manifest.json").use { it.readBytes().decodeToString() })
        return TilawaOptions(assetBase = registry.toURI().toString(), telemetry = false, extra = mapOf("manifest" to manifest, "verifierManifest" to verifierManifest))
    }

    /** Disposing a session the microphone records into ends its events and stops the capture. */
    @Test
    fun disposeDuringListenEndsEventsAndStopsTheMicrophone() = runBlocking<Unit> {
        val options = if (androidRuntime.name == "litert-android") liteRtOptions() else tinyOptions()
        InstrumentationRegistry.getInstrumentation().uiAutomation.grantRuntimePermission(context.packageName, android.Manifest.permission.RECORD_AUDIO)
        val tilawa = Tilawa.create(context, options)
        val session = tilawa.startFreeRecitation()
        val events = async(start = CoroutineStart.UNDISPATCHED) { session.events.toList() }
        val mic = session.listen()
        delay(500) // a few reads reach the engine
        assertTrue(mic.isRecording)
        session.dispose()
        withTimeout(5_000) { events.await() }
        assertTrue(session.isEnded)
        withTimeout(2_000) { while (mic.isRecording) delay(20) } // within one 100 ms read
        tilawa.dispose()
    }
}
