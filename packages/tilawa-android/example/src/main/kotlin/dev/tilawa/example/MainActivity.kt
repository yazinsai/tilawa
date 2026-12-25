package dev.tilawa.example

import android.Manifest
import android.os.Bundle
import android.os.SystemClock
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.lifecycleScope
import dev.tilawa.Microphone
import dev.tilawa.Passage
import dev.tilawa.Tilawa
import dev.tilawa.TilawaEvent
import dev.tilawa.TilawaOptions
import dev.tilawa.TilawaSession
import dev.tilawa.WordRef
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.sin
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Downloads the lite model, listens (or plays the debug clip) and shows the tracked words and the mistakes. */
class MainActivity : ComponentActivity() {
    private var tilawa: Tilawa? = null
    private var status by mutableStateOf("Loading the model…")
    private var position by mutableStateOf<TilawaEvent.Position?>(null)
    private val words = mutableStateListOf<WordRef>()
    private val mistakes = mutableStateMapOf<String, TilawaEvent.Checker>()
    private var running by mutableStateOf<Job?>(null)
    private var session: TilawaSession? = null
    private var microphone: Microphone? = null
    private var cost by mutableStateOf("")
    /** The debug build's clip, at 16 kHz like the microphone. */
    private var clip by mutableStateOf<FloatArray?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if ("yasin.wav" in assets.list("").orEmpty()) lifecycleScope.launch(Dispatchers.Default) {
            clip = wav(assets.open("yasin.wav").use { it.readBytes() }).let { (rate, samples) -> to16k(rate, samples) }
        }
        lifecycleScope.launch {
            val t0 = SystemClock.elapsedRealtime()
            status = try {
                tilawa = Tilawa.create(applicationContext, TilawaOptions(onProgress = { p -> status = "Downloading ${p.key}: ${100 * p.loaded / p.total}%" }))
                "Ready: ${tilawa!!.model.id}, create ${SystemClock.elapsedRealtime() - t0} ms"
            } catch (e: Exception) {
                "Could not load: ${e.message}"
            }
        }
        setContent { MaterialTheme { Screen() } }
    }

    override fun onDestroy() {
        super.onDestroy()
        // lifecycleScope is cancelled by now: a coroutine launched in it would never start.
        tilawa?.let { CoroutineScope(Dispatchers.Default).launch { it.dispose() } }
    }

    @Composable
    private fun Screen() {
        val askMic = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted -> if (granted) listen() }
        Column(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text("Tilawa for Android", style = MaterialTheme.typography.headlineSmall)
            Text(status, style = MaterialTheme.typography.bodySmall)
            val ready = tilawa != null && running == null
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = { askMic.launch(Manifest.permission.RECORD_AUDIO) }, enabled = ready) { Text("Listen") }
                OutlinedButton(onClick = ::stop, enabled = running != null) { Text("Stop") }
            }
            clip?.let { samples ->
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { play(samples, null) }, enabled = ready) { Text("Play Yā-Sīn 1–5") }
                    OutlinedButton(onClick = { play(samples.cut(9800, 15900), Passage(36, 1, 5)) }, enabled = ready) { Text("…skipping ayah 3") }
                }
            }
            val p = position
            Text(p?.observed?.firstOrNull()?.word?.let { "Surah ${it.surah} · Ayah ${it.ayah} · Word ${it.word}" } ?: "Recite to begin", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
            Text("Tracker: ${p?.state ?: "–"}" + (p?.expected?.let { " · expecting ${it.surah}:${it.ayah}:${it.word}" } ?: ""))
            Text("Words heard", style = MaterialTheme.typography.titleSmall)
            Text(words.joinToString("  ") { "${it.surah}:${it.ayah}:${it.word}" }.ifEmpty { "–" })
            Text("Mistakes", style = MaterialTheme.typography.titleSmall)
            if (mistakes.isEmpty()) Text("None")
            mistakes.values.forEach { Text("⚠ ${it.errorClass.replace('_', ' ')} at ${it.location.surah}:${it.location.ayah}:${it.location.word} (${if (it.due) "owed" else it.state})", color = MaterialTheme.colorScheme.error) }
            if (cost.isNotEmpty()) Text(cost, style = MaterialTheme.typography.bodySmall)
        }
    }

    /** Collects a session's events into the screen, from before the first audio. */
    private fun begin(session: TilawaSession) {
        this.session = session
        position = null
        words.clear()
        mistakes.clear()
        lifecycleScope.launch(start = CoroutineStart.UNDISPATCHED) { session.events.collect(::show) }
    }

    private fun show(e: TilawaEvent) {
        when (e) {
            is TilawaEvent.Position -> {
                position = e
                e.observed.firstOrNull()?.word?.takeIf { e.state == "locked" && it != words.lastOrNull() }?.let { words += it }
            }
            // Show a mistake once confirmed (or owed), take it down if it ends resolved or uncertain.
            is TilawaEvent.Checker -> if (e.state == "confirmed" || e.due) mistakes[e.id] = e else if (e.state != "suspected") mistakes.remove(e.id)
            else -> {}
        }
    }

    private fun listen() {
        running = lifecycleScope.launch {
            val session = tilawa!!.startFreeRecitation()
            begin(session)
            microphone = session.listen()
            status = "Listening…"
        }
    }

    /** The debug clip in real time, 100 ms at a time, as the microphone delivers it. */
    private fun play(samples: FloatArray, passage: Passage?) {
        running = lifecycleScope.launch {
            val session = passage?.let { tilawa!!.startMemorization(it) } ?: tilawa!!.startFreeRecitation()
            begin(session)
            status = "Playing the clip…"
            // Off the main thread, as a recorder thread would push, so the timing doesn't include waits for the UI.
            val busy = withContext(Dispatchers.Default) {
                var busy = 0L
                for (a in samples.indices step 1600) {
                    val t0 = SystemClock.elapsedRealtime()
                    session.pushAudio(samples.copyOfRange(a, minOf(a + 1600, samples.size)))
                    val spent = SystemClock.elapsedRealtime() - t0
                    busy += spent
                    delay(maxOf(0, 100 - spent))
                }
                val t0 = SystemClock.elapsedRealtime()
                session.end()
                busy + SystemClock.elapsedRealtime() - t0
            }
            val seconds = samples.size / 16000.0
            cost = "JS + inference: %.0f ms per audio second (%.1f s clip)".format(busy / seconds, seconds)
            status = "Done"
            session.dispose()
            running = null
        }
    }

    private fun stop() {
        lifecycleScope.launch {
            val mic = microphone
            microphone = null
            if (mic != null) mic.stop() else running?.cancel()
            session?.dispose()
            running = null
            status = "Stopped"
        }
    }
}

/** A mono 16-bit PCM WAV: its sample rate and samples. */
private fun wav(bytes: ByteArray): Pair<Int, FloatArray> {
    val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    var o = 12
    var rate = 16_000
    while (o + 8 <= bytes.size) {
        val id = String(bytes, o, 4, Charsets.US_ASCII)
        val size = b.getInt(o + 4)
        if (id == "fmt ") rate = b.getInt(o + 12)
        if (id == "data") return rate to FloatArray(minOf(size, bytes.size - o - 8) / 2) { b.getShort(o + 8 + 2 * it) / 32768f }
        o += 8 + size + (size and 1)
    }
    error("No data chunk")
}

/**
 * 16 kHz, with the engine's windowed sinc in one pass. pushAudio takes any rate, but the engine then resamples in JS,
 * which in QuickJS costs several times the rest of the session.
 */
private fun to16k(rate: Int, samples: FloatArray): FloatArray {
    if (rate == 16_000) return samples
    val ratio = rate / 16_000.0
    val cutoff = minOf(1.0, 16_000.0 / rate) * 0.95
    val taps = ceil(16 / cutoff).toInt()
    return FloatArray((samples.size / ratio).toInt()) { i ->
        val pos = i * ratio
        var s = 0.0
        var norm = 0.0
        for (k in floor(pos).toInt() - taps + 1..floor(pos).toInt() + taps) {
            val x = (k - pos) * cutoff
            val h = (if (x == 0.0) 1.0 else sin(PI * x) / (PI * x)) * (0.5 + 0.5 * cos(PI * (k - pos) / (taps + 1)))
            norm += h
            if (k in samples.indices) s += samples[k] * h
        }
        (s / norm).toFloat()
    }
}

private fun FloatArray.cut(fromMs: Int, toMs: Int) = copyOfRange(0, 16 * fromMs) + copyOfRange(16 * toMs, size)
