package dev.tilawa

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The real v2 lite model through the AAR's own path (assets, QuickJS, onnxruntime-android) on a device: @tilawa/core/node's
 * events (scripts/expected-events.mjs), with the scores within 0.05 (see [sameEvents]). The model and the reference are
 * served from a registry on the device as file:// URLs, so the host downloads, verifies and caches them like any registry file.
 */
@RunWith(AndroidJUnit4::class)
class TilawaDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val assets = context.assets

    private fun clip(name: String) = Clip.wav(assets.open("clips/$name").use { it.readBytes() })

    @Test
    fun liteModelYieldsNodeEvents() = runBlocking<Unit> {
        val model = "registry/models/tilawa-v2-lite-c16-l128-int8/1/model.onnx"
        assumeTrue("build with the lite model in tilawa.modelsDir", assets.list(model.substringBeforeLast('/'))?.isNotEmpty() == true)
        for (path in listOf(model, "registry/reference/ref-v3.json")) {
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
}
