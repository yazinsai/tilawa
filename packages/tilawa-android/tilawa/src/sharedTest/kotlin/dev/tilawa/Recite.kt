package dev.tilawa

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.sin
import kotlin.math.abs
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue

/** A mono 16-bit PCM WAV, decoded as @tilawa/core's decodeWav does (sample / 32768). */
class Clip(val sampleRate: Int, val samples: FloatArray) {
    val seconds get() = samples.size.toDouble() / sampleRate

    /**
     * The clip at 16 kHz, as the microphone delivers it, with the engine's own windowed sinc (packages/sdk/src/audio.ts)
     * in one pass. Benchmarks use it: pushed at 44.1 kHz, QuickJS spends most of its time in that resampler instead.
     */
    fun at16k(): Clip {
        if (sampleRate == 16000) return this
        val ratio = sampleRate / 16000.0
        val cutoff = minOf(1.0, 16000.0 / sampleRate) * 0.95
        val taps = ceil(16 / cutoff).toInt()
        val out = FloatArray((samples.size / ratio).toInt())
        for (i in out.indices) {
            val pos = i * ratio
            val c = floor(pos).toInt()
            var s = 0.0
            var norm = 0.0
            for (k in c - taps + 1..c + taps) {
                val x = (k - pos) * cutoff
                val h = (if (x == 0.0) 1.0 else sin(PI * x) / (PI * x)) * (0.5 + 0.5 * cos(PI * (k - pos) / (taps + 1)))
                norm += h
                if (k >= 0 && k < samples.size) s += samples[k] * h
            }
            out[i] = (s / norm).toFloat()
        }
        return Clip(16000, out)
    }

    /** The clip without `[fromMs, toMs)`. */
    fun cut(fromMs: Int, toMs: Int) = Clip(sampleRate, samples.copyOfRange(0, sampleRate * fromMs / 1000) + samples.copyOfRange(sampleRate * toMs / 1000, samples.size))

    companion object {
        fun wav(bytes: ByteArray): Clip {
            val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            var rate = 0
            var o = 12
            while (o + 8 <= bytes.size) {
                val id = String(bytes, o, 4, Charsets.US_ASCII)
                val size = b.getInt(o + 4)
                if (id == "fmt ") {
                    check(b.getShort(o + 8).toInt() == 1 && b.getShort(o + 10).toInt() == 1 && b.getShort(o + 22).toInt() == 16) { "Not mono 16-bit PCM" }
                    rate = b.getInt(o + 12)
                } else if (id == "data") {
                    val n = minOf(size, bytes.size - o - 8) / 2
                    return Clip(rate, FloatArray(n) { b.getShort(o + 8 + 2 * it) / 32768f })
                }
                o += 8 + size + (size and 1)
            }
            error("No data chunk")
        }
    }
}

/**
 * Recites `clip` into `session` in 100 ms pushes, as scripts/expected-events.mjs does on Node, then ends it. Returns every
 * event the session's flow delivered, as the engine's JSON, and the milliseconds spent in pushAudio and end.
 */
suspend fun recite(session: TilawaSession, clip: Clip): Pair<List<String>, Long> = coroutineScope {
    val events = mutableListOf<TilawaEvent>()
    val collecting = launch(start = CoroutineStart.UNDISPATCHED) { session.events.toList(events) }
    val chunk = clip.sampleRate / 10
    val t0 = System.nanoTime()
    for (a in clip.samples.indices step chunk) session.pushAudio(clip.samples.copyOfRange(a, minOf(a + chunk, clip.samples.size)), clip.sampleRate)
    session.end()
    val ms = (System.nanoTime() - t0) / 1_000_000
    collecting.join()
    session.dispose()
    events.map { it.json } to ms
}

/** Two listeners at the same frame count must not share the encoder's history. */
suspend fun checkInterleaved(tilawa: Tilawa, clip: Clip) {
    val chunks = List(8) { i -> clip.samples.copyOfRange(i * clip.sampleRate, (i + 1) * clip.sampleRate) }
    suspend fun run(interleave: Boolean): List<String> {
        val a = tilawa.startFreeRecitation()
        val b = if (interleave) tilawa.startFreeRecitation() else null
        val events = mutableListOf<String>()
        for ((i, samples) in chunks.withIndex()) {
            a.pushAudio(samples, clip.sampleRate).mapTo(events) { it.json }
            // Same clock, different audio. Exercise posted pushes and drain B before A.
            b?.send(chunks[chunks.lastIndex - i], clip.sampleRate)
        }
        b?.end()
        b?.dispose()
        a.end().mapTo(events) { it.json }
        a.dispose()
        return events
    }
    val solo = run(false)
    assertTrue("the clip must produce positions", solo.any { JSONObject(it).getString("type") == "position" })
    assertEquals(solo, run(true))
}

/** Node's expected events, with the host's backend name in place of onnxruntime-node's. */
fun expected(jsonl: String) = jsonl.trim().lines().map { it.replace("\"backend\":\"onnxruntime-node\"", "\"backend\":\"onnxruntime-android\"") }

/** The lite model's scenarios in scripts/expected-events.mjs: each expected file's name, with the events and milliseconds. */
suspend fun reciteLite(tilawa: Tilawa, silence: Clip, yasin: Clip) = listOf(
    "lite-silence-free" to recite(tilawa.startFreeRecitation(), silence),
    "lite-yasin-free" to recite(tilawa.startFreeRecitation(), yasin),
    // Ayah 3 cut out: a skipped_passage, suspected then confirmed.
    "lite-yasin-skip3-36-1-5" to recite(tilawa.startMemorization(Passage(36, 1, 5)), yasin.cut(9800, 15900)),
)

/**
 * The same events, field for field, except the scores (`confidence`, `cost`, `per`), which may differ by `tolerance`.
 * ONNX Runtime's int8 kernels differ between CPUs: on the same input, onnxruntime-android on arm64 and the macOS build
 * Node uses return log-probabilities up to 0.23 apart, so a mean confidence can move in its second decimal.
 */
fun sameEvents(expected: List<String>, actual: List<String>, tolerance: Double): Boolean =
    expected.size == actual.size && expected.indices.all { same(JSONObject(expected[it]), JSONObject(actual[it]), tolerance, null) }

private fun same(e: Any?, a: Any?, tolerance: Double, key: String?): Boolean = when {
    e is JSONObject && a is JSONObject -> e.keys().asSequence().toSet() == a.keys().asSequence().toSet() && e.keys().asSequence().all { same(e.get(it), a.get(it), tolerance, it) }
    e is JSONArray && a is JSONArray -> e.length() == a.length() && (0 until e.length()).all { same(e.get(it), a.get(it), tolerance, key) }
    e is Number && a is Number && key in setOf("confidence", "cost", "per") -> abs(e.toDouble() - a.toDouble()) <= tolerance
    else -> e == a
}
