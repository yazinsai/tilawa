package dev.tilawa

import java.io.File
import java.net.ServerSocket
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/**
 * The engine in QuickJS and ONNX Runtime on the JVM, on the tiny fixture models: no network. Each test serves the model and
 * the reference from a registry on disk (file:// URLs), so the host's download, verification and cache run too.
 */
class TilawaTest {
    @get:Rule val tmp = TemporaryFolder()
    private val core = File(System.getProperty("tilawa.core")!!)
    private val bundle = File(System.getProperty("tilawa.assets")!!, "tilawa/tilawa-embedded.js")
    private val yasin = Clip.wav(File(System.getProperty("tilawa.yasin")!!).readBytes())

    private fun create(model: String, cache: File = tmp.newFolder(), options: TilawaOptions = TilawaOptions(telemetry = false)) = runBlocking {
        val manifest = JSONObject(File(core, "test/fixtures/$model/manifest.json").readText())
        val registry = File(tmp.root, "registry-$model")
        if (!registry.exists()) {
            File(core, "test/fixtures/$model/model.onnx").copyTo(File(registry, "${manifest.getString("id")}/model.onnx"))
            File(core, "assets").copyRecursively(File(registry, "reference"))
        }
        Tilawa.create(bundle.readBytes(), cache, "dev.tilawa.test", null, options.copy(assetBase = registry.toURI().toString(), extra = options.extra + ("manifest" to manifest)))
    }

    private fun expectedEvents(name: String) = expected(javaClass.getResource("/expected/$name.jsonl")!!.readText())

    private fun parity(model: String, expected: String) = runBlocking {
        val tilawa = create(model)
        val (events) = recite(tilawa.startFreeRecitation(), yasin)
        assertEquals(expectedEvents(expected), events)
        tilawa.dispose()
    }

    @Test fun `the AAR ships the built @tilawa core embedded bundle`() =
        assertArrayEquals(File(core, "dist/embedded/tilawa-embedded.js").readBytes(), bundle.readBytes())

    @Test fun `a v1 tiny model session yields @tilawa core node's events`() = parity("tiny", "tiny-yasin-free")

    // A schema-2 model with extra heads (gem, boundary, conf): outputs the host doesn't know reach the engine.
    @Test fun `a multi-head tiny model session yields @tilawa core node's events`() = parity("tiny-v2", "tiny-v2-yasin-free")

    // ONNX Runtime's desktop build runs the same kernels as Node's on this machine, so even the scores match exactly.
    @Test fun `the v2 lite model yields @tilawa core node's events byte for byte`() = runBlocking {
        val model = File(System.getProperty("tilawa.modelsDir")!!, "tilawa-v2-lite-c16-l128-int8@1/model.onnx")
        assumeTrue("needs the lite model in tilawa.modelsDir", model.isFile)
        val registry = tmp.newFolder("registry-lite")
        model.copyTo(File(registry, "models/tilawa-v2-lite-c16-l128-int8/1/model.onnx"))
        File(core, "assets/ref-v3.json").copyTo(File(registry, "reference/ref-v3.json"))
        val tilawa = Tilawa.create(bundle.readBytes(), tmp.newFolder(), "dev.tilawa.test", null, TilawaOptions(assetBase = registry.toURI().toString(), telemetry = false))
        val silence = Clip.wav(File(core, "test/fixtures/tlog-clean-00010-630.wav").readBytes())
        for ((name, run) in reciteLite(tilawa, silence, yasin)) assertEquals(name, expectedEvents(name), run.first)
        tilawa.dispose()
    }

    @Test fun `create downloads, verifies and caches, then loads from the cache`() = runBlocking {
        val cache = tmp.newFolder()
        val progress = mutableListOf<DownloadProgress>()
        create("tiny", cache, TilawaOptions(telemetry = false, onProgress = { progress += it })).apply {
            assertEquals(ModelInfo("tiny-random", null, "e28354258202150bd4447470e3a8d9ff5a7a70dadf3113941794ed52bad4c628", null, "onnxruntime-android"), model)
            assertEquals("onnxruntime-android", capabilities.backend)
            dispose()
        }
        assertEquals(1193553L, File(cache, "tiny-random/model.onnx").length())
        assertEquals(1193553L, progress.last { it.key == "tiny-random/model.onnx" }.loaded)
        // A file of the wrong size is fetched again; one that fails verification is rejected.
        File(cache, "tiny-random/model.onnx").writeText("corrupt")
        File(tmp.root, "registry-tiny/tiny-random/model.onnx").appendText("x")
        val e = assertThrows(TilawaException::class.java) { create("tiny", cache) }
        assertEquals("TilawaLoadError" to "model", e.name to e.detail)
        assertTrue(e.message!!, e.message!!.contains("failed verification"))
    }

    @Test fun `errors cross as TilawaException`() = runBlocking {
        val tilawa = create("tiny")
        val bad = assertThrows(TilawaException::class.java) { runBlocking { tilawa.startMemorization(Passage(36, 5, 1)) } }
        assertEquals("RangeError", bad.name)
        val session = tilawa.startFreeRecitation()
        session.end()
        val ended = assertThrows(TilawaException::class.java) { runBlocking { session.pushAudio(FloatArray(1600)) } }
        assertEquals("SessionEndedError", ended.name)
        tilawa.dispose()
    }

    // To a server on this machine, through the host's HttpURLConnection. The session's start rides along with its end:
    // QuickJS has no setTimeout, so the start can't schedule a send of its own.
    @Test fun `telemetry is on by default, names android and the app, and false turns it off`() = runBlocking {
        val posts = LinkedBlockingQueue<Pair<String, String>>()
        val server = ServerSocket(0)
        thread(isDaemon = true) {
            while (true) server.runCatching { accept() }.getOrNull()?.use { c ->
                val input = c.getInputStream().bufferedReader()
                val head = generateSequence { input.readLine() }.takeWhile { it.isNotEmpty() }.toList()
                val length = head.first { it.startsWith("content-length:", ignoreCase = true) }.substringAfter(':').trim().toInt()
                posts += head[0].split(' ')[1] to CharArray(length).also { input.read(it) }.concatToString()
                c.getOutputStream().write("HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n".toByteArray())
            } ?: break
        }
        try {
            for ((on, platform) in listOf(true to null, false to null, true to "flutter-android")) {
                val endpoint = mapOf("telemetry" to mapOf("endpoint" to "http://127.0.0.1:${server.localPort}/$on-$platform"))
                val tilawa = create("tiny", options = TilawaOptions(telemetry = on, extra = endpoint, telemetryPlatform = platform))
                tilawa.startFreeRecitation().apply { pushAudio(FloatArray(16_000)); end(); dispose() }
                tilawa.dispose()
                // The start goes as it happens and the end after it: separate posts.
                val bodies = generateSequence { posts.poll(if (on) 10 else 2, TimeUnit.SECONDS) }
                    .filter { it.first == "/$on-$platform" }.map { JSONObject(it.second) }
                if (!on) assertEquals(null, bodies.firstOrNull())
                else {
                    val got = bodies.take(2).toList()
                    for (b in got) assertEquals((platform ?: "android") to "dev.tilawa.test", b.getString("platform") to b.getString("app"))
                    assertEquals(listOf("session_start", "session_end"), got.flatMap { b -> b.getJSONArray("events").let { e -> (0 until e.length()).map { e.getJSONObject(it).getString("type") } } })
                }
            }
        } finally {
            server.close()
        }
    }

    @Test fun `events decode leniently`() {
        val e = TilawaEvent.parse("""{"type":"checker","v":1,"id":"a","timeMs":40,"state":"suspected","errorClass":"wrong_word","location":{"surah":1,"ayah":2,"word":3},"confidence":0.5,"due":true,"heads":{"x":1}}""")
        assertEquals(TilawaEvent.Checker("a", 40, "suspected", "wrong_word", WordRef(1, 2, 3), null, null, 0.5, null, true, e.json), e)
        assertEquals("pronunciation", TilawaEvent.parse("""{"type":"pronunciation","v":1}""").type)
        val noOccurrence = TilawaEvent.parse("""{"type":"checker","id":"a","timeMs":40,"state":"confirmed","errorClass":"x","location":{"surah":1,"ayah":2,"word":3},"confidence":0.5,"occurrence":null}""")
        assertEquals(null, (noOccurrence as TilawaEvent.Checker).occurrence)
        // A known type whose shape changed, and JSON without a type, arrive as Other instead of throwing.
        for ((json, type) in listOf("""{"type":"position","v":2}""" to "position", """{"type":"checker","location":"36:1:1"}""" to "checker", """{"v":1}""" to "", "[]" to "")) {
            assertEquals(TilawaEvent.Other(type, json), TilawaEvent.parse(json))
        }
    }
}
