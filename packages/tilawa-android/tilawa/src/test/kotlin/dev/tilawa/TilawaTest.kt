package dev.tilawa

import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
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

    private fun create(
        model: String,
        cache: File = tmp.newFolder(),
        options: TilawaOptions = TilawaOptions(telemetry = false),
        manifestText: (String) -> String = { it },
        prelude: String = "",
    ) = runBlocking { load(model, cache, options, manifestText, prelude) }

    private suspend fun load(
        model: String,
        cache: File = tmp.newFolder(),
        options: TilawaOptions = TilawaOptions(telemetry = false),
        manifestText: (String) -> String = { it },
        prelude: String = "",
    ): Tilawa {
        val manifest = JSONObject(manifestText(File(core, "test/fixtures/$model/manifest.json").readText()))
        val verifierManifest = JSONObject(File(core, "test/fixtures/$model/verifier-manifest.json").readText())
        val registry = File(tmp.root, "registry-$model")
        if (!registry.exists()) {
            File(core, "test/fixtures/$model/model.onnx").copyTo(File(registry, "${manifest.getString("id")}/model.onnx"))
            File(core, "test/fixtures/$model/verifier.onnx").copyTo(File(registry, "${verifierManifest.getString("id")}/verifier.onnx"))
            File(core, "assets").copyRecursively(File(registry, "reference"))
        }
        return Tilawa.create(
            prelude.toByteArray() + bundle.readBytes(),
            cache,
            "dev.tilawa.test",
            null,
            options.copy(
                assetBase = registry.toURI().toString(),
                extra = options.extra + ("manifest" to manifest) + ("verifierManifest" to verifierManifest),
            ),
            runtime = OnnxRuntime,
        )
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

    @Test fun `native streaming fbank matches the SDK JavaScript frame for frame`() {
        val script = File(System.getProperty("tilawa.fbankTest")!!).readBytes()
        val speech = yasin.at16k().samples
        for (pcm in listOf(FloatArray(16_000), speech.copyOfRange(32_000, 48_000))) {
            val js = QuickJs { op, _, _ -> error("Unexpected host call: $op") }
            try {
                js.eval(script, "fbank-test.js")
                js.call("checkFbank", "", pcm)
            } finally {
                js.close()
            }
        }
    }

    @Test fun `pronunciation mode goes to the engine as its policy JSON`() {
        assertEquals("true", SessionPolicy(pronunciation = SessionPolicy.Pronunciation.All).toJson().get("pronunciation").toString())
        assertEquals("""{"classes":["madd_natural"]}""", SessionPolicy(pronunciation = SessionPolicy.Pronunciation.Only(listOf("madd_natural"))).toJson().get("pronunciation").toString())
    }

    @Test fun `a tiny v6 model session yields @tilawa core node's events`() = parity("tiny-v6", "tiny-v6-yasin-free")

    // ONNX Runtime's desktop build runs the same kernels as Node's on this machine, so even the scores match exactly.
    @Test fun `the v6 lite model yields @tilawa core node's events byte for byte`() = runBlocking {
        val modelsRoot = File(System.getProperty("tilawa.modelsDir")!!)
        val model = File(modelsRoot, "tilawa-v6-lite-int8@2/model.onnx")
        val verifier = File(modelsRoot, "tilawa-v6-verifier-int8@2/verifier.onnx")
        assumeTrue("needs the v6 lite model and verifier in tilawa.modelsDir", model.isFile && verifier.isFile)
        val registry = tmp.newFolder("registry-lite")
        model.copyTo(File(registry, "models/tilawa-v6-lite-int8/2/model.onnx"))
        verifier.copyTo(File(registry, "models/tilawa-v6-verifier-int8/2/verifier.onnx"))
        File(core, "assets/ref-v6-45.json").copyTo(File(registry, "reference/ref-v6-45.json"))
        val tilawa = Tilawa.create(bundle.readBytes(), tmp.newFolder(), "dev.tilawa.test", null,
            TilawaOptions(assetBase = registry.toURI().toString(), telemetry = false), runtime = OnnxRuntime)
        val silence = Clip.wav(File(core, "test/fixtures/tlog-clean-00010-630.wav").readBytes())
        for ((name, run) in reciteLite(tilawa, silence, yasin)) assertEquals(name, expectedEvents(name), run.first)
        checkInterleaved(tilawa, yasin.at16k())
        tilawa.dispose()
    }

    @Test fun `create downloads, verifies and caches, then loads from the cache`() = runBlocking {
        val cache = tmp.newFolder()
        val progress = mutableListOf<DownloadProgress>()
        create("tiny-v6", cache, TilawaOptions(telemetry = false, onProgress = { progress += it })).apply {
            assertEquals(ModelInfo("tiny-v6-random", null, "6b7ce8d47fcd7bc23b8d38197ce859a823a5bf01e7ef93b4bda112280076a36b", null, "onnxruntime-android"), model)
            assertEquals("onnxruntime-android", capabilities.backend)
            dispose()
        }
        assertEquals(18436L, File(cache, "tiny-v6-random/model.onnx").length())
        assertEquals(18436L, progress.last { it.key == "tiny-v6-random/model.onnx" }.loaded)
        // A file of the wrong size is fetched again; one that fails verification is rejected.
        File(cache, "tiny-v6-random/model.onnx").writeText("corrupt")
        File(tmp.root, "registry-tiny-v6/tiny-v6-random/model.onnx").appendText("x")
        val e = assertThrows(TilawaException::class.java) { create("tiny-v6", cache) }
        assertEquals("TilawaLoadError" to "model", e.name to e.detail)
        assertTrue(e.message!!, e.message!!.contains("failed verification"))
    }

    @Test fun `errors cross as TilawaException`() = runBlocking {
        val tilawa = create("tiny-v6")
        val bad = assertThrows(TilawaException::class.java) { runBlocking { tilawa.startMemorization(Passage(36, 5, 1)) } }
        assertEquals("RangeError", bad.name)
        val session = tilawa.startFreeRecitation()
        session.end()
        val ended = assertThrows(TilawaException::class.java) { runBlocking { session.pushAudio(FloatArray(1600)) } }
        assertEquals("SessionEndedError", ended.name)
        tilawa.dispose()
    }

    @Test fun `dispose during pushes ends the session's events`() = runBlocking {
        val tilawa = create("tiny-v6")
        val session = tilawa.startFreeRecitation()
        val events = async(start = CoroutineStart.UNDISPATCHED) { session.events.toList() }
        repeat(10) { session.send(FloatArray(1600), 16_000) } // the microphone's path
        session.dispose()
        assertEquals("capabilities", withTimeout(10_000) { events.await() }.first().type)
        assertTrue(session.isEnded)
        // A collector after the end gets capabilities, then completes.
        assertEquals(listOf("capabilities"), session.events.toList().map { it.type })
        tilawa.dispose()
    }

    // While a coroutine runs on it, the thread is named "tilawa-engine @coroutine#n" (kotlinx.coroutines' debug names).
    private fun engineThreads() = Thread.getAllStackTraces().keys.filter { it.name.startsWith("tilawa-engine") }.toSet()

    /** Fails unless every engine thread started since [before] ends: a live one still holds its QuickJS runtime and model. */
    private fun assertReleased(before: Set<Thread>) {
        val left = engineThreads() - before
        left.forEach { it.join(60_000) }
        val running = left.filter { it.isAlive }.map { "$it\n  " + it.stackTrace.joinToString("\n  ") }
        assertEquals("engine still running", emptyList<String>(), running)
    }

    // An activity or a view model that goes away cancels its scope, so a create that is still loading.
    @Test fun `cancelling create releases the engine`() = runBlocking {
        val before = engineThreads()
        val loading = CompletableDeferred<Unit>()
        val resume = CountDownLatch(1)
        val creating = launch(Dispatchers.Default) {
            load("tiny-v6", options = TilawaOptions(telemetry = false, onProgress = { loading.complete(Unit); resume.await(10, TimeUnit.SECONDS) }))
        }
        withTimeout(10_000) { loading.await() }
        creating.cancel()
        resume.countDown()
        creating.join()
        assertTrue(creating.isCancelled)
        assertReleased(before)
    }

    @Test fun `dispose from a cancelled scope releases the engine`() = runBlocking {
        val before = engineThreads()
        val tilawa = create("tiny-v6")
        val session = tilawa.startFreeRecitation()
        launch(start = CoroutineStart.UNDISPATCHED) {
            coroutineContext.cancel()
            tilawa.dispose()
        }.join()
        assertTrue(session.isEnded)
        assertReleased(before)
    }

    @Test fun `disposing the Tilawa ends its sessions' events`() = runBlocking {
        val tilawa = create("tiny-v6")
        val session = tilawa.startFreeRecitation()
        val events = async(start = CoroutineStart.UNDISPATCHED) { session.events.toList() }
        session.send(FloatArray(1600), 16_000)
        tilawa.dispose()
        withTimeout(10_000) { events.await() }
        assertTrue(session.isEnded)
    }

    // The microphone stops within one read of the end, so its last pushes can land on an ended session.
    @Test fun `pushes after the end leave nothing behind in the engine`() = runBlocking {
        val tilawa = create("tiny-v6")
        val session = tilawa.startFreeRecitation()
        session.pushAudio(FloatArray(1600))
        session.end()
        repeat(3) { session.send(FloatArray(1600), 16_000) }
        assertEquals("""{"sessions":1,"lastPush":0,"failures":0,"recorders":0}""", tilawa.engine.call("retained").single())
        session.dispose()
        assertEquals("""{"sessions":0,"lastPush":0,"failures":0,"recorders":0}""", tilawa.engine.call("retained").single())
        tilawa.dispose()
    }

    // The manifest names a state input the model doesn't have, so the first inference fails, here on a push nobody awaits.
    @Test fun `an inference failure on the microphone's push path ends events with its error`() = runBlocking {
        val tilawa = create("tiny-v6", manifestText = { it.replace("\"state_in_0\"", "\"no_such_state\"") })
        val session = tilawa.startFreeRecitation()
        val events = async(start = CoroutineStart.UNDISPATCHED) { runCatching { session.events.toList() } }
        session.send(FloatArray(16_000), 16_000)
        val failure = withTimeout(10_000) { events.await() }.exceptionOrNull()
        assertTrue("$failure", failure is TilawaException && failure.message!!.contains("no_such_state"))
        assertTrue(session.isEnded)
        // A collector after the end gets the same error.
        val late = runCatching { session.events.toList() }.exceptionOrNull()
        assertEquals((failure as TilawaException).name, (late as TilawaException).name)
        tilawa.dispose()
    }

    // QuickJS has no crypto, so without the host's randomUUID the engine falls back to Math.random: pinned here to 0.
    @Test fun `session and report ids come from the host's CSPRNG`() = runBlocking {
        val tilawa = create("tiny-v6", prelude = "Math.random = () => 0;\n")
        val ids = List(3) { tilawa.startFreeRecitation().id }
        val v4 = Regex("^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
        assertTrue("$ids", ids.all(v4::matches))
        assertEquals(3, ids.toSet().size)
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
                val tilawa = create("tiny-v6", options = TilawaOptions(telemetry = on, extra = endpoint, telemetryPlatform = platform))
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

    private val consent = ReportConsent("test-report", "1", send = true)

    /** A free session over the quiet clip, recorded, with one false-warning report at 1 s. */
    private suspend fun recordedReport(consent: ReportConsent?): TilawaReport {
        val tilawa = create("tiny-v6")
        val session = tilawa.startFreeRecitation()
        val recorder = session.startRecording("dev.tilawa.test", consent)
        val clip = Clip.wav(File(core, "test/fixtures/tlog-clean-00010-630.wav").readBytes())
        val chunk = clip.sampleRate / 10
        for (a in clip.samples.indices step chunk) session.pushAudio(clip.samples.copyOfRange(a, minOf(a + chunk, clip.samples.size)), clip.sampleRate)
        session.end()
        try {
            return recorder.report(IncidentKind.FalseWarning, atMs = 1000.0, claim = ReportClaim(ReportClaim.Answer.No, note = "تجربة"))
        } finally {
            recorder.dispose()
            tilawa.dispose()
        }
    }

    @Test fun `a report uploads as multipart and retries the same bytes`() = runBlocking {
        val report = recordedReport(consent)
        val r = JSONObject(report.json)
        assertEquals("tilawa.report/1" to "dev.tilawa.test", r.getString("schema") to r.getString("source"))
        assertEquals("false_warning", r.getJSONArray("incidents").getJSONObject(0).getString("kind"))
        assertEquals("onnxruntime-android", r.getJSONObject("engine").getString("backend"))
        val audio = r.getJSONObject("audio")
        assertEquals("RIFF", String(report.wav, 0, 4))
        assertEquals(44 + audio.getInt("durationMs") * 32, report.wav.size)
        assertTrue(report.wav.size > 44 + 5000 * 32)
        assertEquals(audio.getString("sha256"), MessageDigest.getInstance("SHA-256").digest(report.wav).joinToString("") { "%02x".format(it) })

        TestServer(503 to "{}", 201 to """{"receivedAt":"2026-12-08T00:00:00Z","deleteToken":"t1"}""", 200 to "{}").use { server ->
            assertEquals(ReportReceipt(report.reportId, "2026-12-08T00:00:00Z", "t1", false, 201), Tilawa.sendReport(report, server.url, retries = 2, backoffMs = 10))
            assertEquals(true to 200, Tilawa.sendReport(report, server.url, backoffMs = 10).let { it.duplicate to it.status })
            val requests = server.requests
            assertEquals(3, requests.size)
            // The retry after the 503 carried exactly the same bytes.
            assertArrayEquals(requests[0].second, requests[1].second)
            val boundary = requests[0].first.substringAfter("multipart/form-data; boundary=")
            fun part(name: String, file: String, type: String, bytes: ByteArray) =
                "--$boundary\r\nContent-Disposition: form-data; name=\"$name\"; filename=\"$file\"\r\nContent-Type: $type\r\n\r\n".toByteArray() + bytes + "\r\n".toByteArray()
            val expected = part("report", "report.json", "application/json", report.json.toByteArray()) + part("audio", "audio.wav", "audio/wav", report.wav) + "--$boundary--\r\n".toByteArray()
            assertArrayEquals(expected, requests[0].second)
        }
    }

    @Test fun `nothing is built or sent without consent`() = runBlocking {
        TestServer(409 to """{"error":"conflict"}""").use { server ->
            assertEquals("ConsentError", assertThrows(TilawaException::class.java) { runBlocking { recordedReport(null) } }.name)
            val report = recordedReport(consent)
            val refused = TilawaReport(report.json.replace("\"send\":true", "\"send\":false"), report.wav)
            assertEquals("ConsentError", assertThrows(TilawaException::class.java) { runBlocking { Tilawa.sendReport(refused, server.url) } }.name)
            assertEquals(0, server.requests.size)
            // A 4xx other than 429 is final: no retry.
            val e = assertThrows(TilawaException::class.java) { runBlocking { Tilawa.sendReport(report, server.url, backoffMs = 10) } }
            assertEquals("ReportSendError" to "409", e.name to e.detail)
            assertEquals(1, server.requests.size)
        }
    }

    /** Sends one report to a Tilawa server you run, never tilawa.dev: `-Ptilawa.e2eReports=http://127.0.0.1:5000/help/api/v2/reports`. */
    @Test fun `sends to a local Tilawa server`() = runBlocking {
        val endpoint = System.getProperty("tilawa.e2eReports")
        assumeTrue("set -Ptilawa.e2eReports to a local server's report endpoint", !endpoint.isNullOrEmpty())
        assertTrue(!java.net.URL(endpoint).host.endsWith("tilawa.dev"))
        val receipt = Tilawa.sendReport(recordedReport(ReportConsent("tilawa-help-report", "2026-11-report-1", send = true)), endpoint!!)
        assertEquals(201, receipt.status)
        println("e2e: stored report ${receipt.reportId} at ${receipt.receivedAt}")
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

/** An HTTP server on 127.0.0.1 answering each request with the next of [replies] (the last one repeats). */
private class TestServer(vararg replies: Pair<Int, String>) : AutoCloseable {
    /** Each request's content type and body. */
    val requests: List<Pair<String, ByteArray>> get() = synchronized(received) { received.toList() }
    private val received = mutableListOf<Pair<String, ByteArray>>()
    private val queue = ArrayDeque(replies.toList())
    private val socket = ServerSocket(0, 50, InetAddress.getLoopbackAddress())
    val url = "http://127.0.0.1:${socket.localPort}/"

    init {
        thread(isDaemon = true) { while (true) socket.runCatching { accept() }.getOrNull()?.use { c -> runCatching { serve(c) } } ?: break }
    }

    private fun serve(c: java.net.Socket) {
        val input = c.getInputStream().buffered()
        val head = StringBuilder()
        while (!head.endsWith("\r\n\r\n")) head.append(input.read().takeIf { it >= 0 }?.toChar() ?: return)
        val header = { name: String -> head.lines().first { it.startsWith("$name:", ignoreCase = true) }.substringAfter(':').trim() }
        val body = input.readNBytes(header("content-length").toInt())
        val (status, reply) = synchronized(received) {
            received += header("content-type") to body
            if (queue.size > 1) queue.removeFirst() else queue.first()
        }
        val bytes = reply.toByteArray()
        c.getOutputStream().write("HTTP/1.1 $status Reply\r\nContent-Type: application/json\r\nContent-Length: ${bytes.size}\r\nConnection: close\r\n\r\n".toByteArray() + bytes)
    }

    override fun close() = socket.close()
}
