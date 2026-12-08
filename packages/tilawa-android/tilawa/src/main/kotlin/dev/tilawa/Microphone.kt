package dev.tilawa

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlin.concurrent.thread
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** The microphone streaming into a session, from [TilawaSession.listen]. */
class Microphone internal constructor(private val session: TilawaSession, context: Context?) {
    @Volatile private var running = true
    private val record: AudioRecord
    private val reader: Thread

    init {
        if (context?.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_DENIED) {
            throw TilawaException("MicrophoneError", "The app doesn't hold RECORD_AUDIO", "denied")
        }
        record = open()
        if (record.state != AudioRecord.STATE_INITIALIZED) {
            record.release()
            throw TilawaException("MicrophoneError", "Could not open the microphone", "unavailable")
        }
        record.startRecording()
        reader = thread(name = "tilawa-microphone") {
            // 100 ms reads. Never call the engine from here: the samples are copied and queued on its thread.
            val pcm = ShortArray(RATE / 10)
            while (running && !session.isEnded) {
                val n = record.read(pcm, 0, pcm.size)
                if (n < 0) break
                session.send(FloatArray(n) { pcm[it] / 32768f }, RATE)
            }
            record.stop()
            record.release()
        }
    }

    // Echo cancellation, noise suppression and gain control off, as on the web: VOICE_RECOGNITION is specified that way.
    @SuppressLint("MissingPermission") // checked above; the app requests it
    private fun open() = AudioRecord(
        MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
        maxOf(AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT), RATE), // ≥ 0.5 s
    )

    /** True until the microphone stops: [stop], the session's [TilawaSession.dispose] or its end. */
    val isRecording get() = reader.isAlive

    /** Stops recording, lets the queued audio through, then ends the session and returns [TilawaSession.end]'s events. */
    suspend fun stop(): List<TilawaEvent> {
        halt()
        withContext(Dispatchers.IO) { reader.join() }
        return session.end()
    }

    /** Stops recording within one read (100 ms), from any thread, without ending the session. */
    internal fun halt() {
        running = false
    }

    private companion object {
        const val RATE = 16_000
    }
}
