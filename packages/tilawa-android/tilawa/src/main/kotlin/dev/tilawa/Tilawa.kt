package dev.tilawa

import android.content.Context
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/** `createTilawa`'s options (docs/api.md). */
data class TilawaOptions(
    /** `"auto"` (lite) or `"lite"`. */
    val tier: String = "auto",
    /** Where models and the reference are fetched from. Default `https://tilawa.dev/v6/`. */
    val assetBase: String? = null,
    /** Inference threads. Default 1. */
    val threads: Int? = null,
    /** ONNX: `"cpu"` (default), `"xnnpack"`, `"nnapi"`. LiteRT: `"xnnpack"` (default) or `"cpu"`. */
    val providers: List<String>? = null,
    val recordEvidence: Boolean = false,
    /** Anonymous usage counts (docs/telemetry.md). `false` turns them off. */
    val telemetry: Boolean = true,
    /** Download progress of the model and the reference. Called on a background thread. */
    val onProgress: ((DownloadProgress) -> Unit)? = null,
    /** Any other `createTilawa` option, passed through as JSON (Map, List, String, Number, Boolean or JSONObject values). */
    val extra: Map<String, Any?> = emptyMap(),
    /** Telemetry's platform name. Default `android`; a wrapper names itself (the Flutter plugin sends `flutter-android`). */
    val telemetryPlatform: String? = null,
)

data class DownloadProgress(val key: String, val loaded: Long, val total: Long)

/** A memorization passage: ayahs `fromAyah..toAyah` of `surah`. */
data class Passage(val surah: Int, val fromAyah: Int, val toAyah: Int)

/** docs/api.md, SessionPolicy. Null fields take the engine's defaults. */
data class SessionPolicy(
    val confirm: Confirm? = null,
    val minConfidence: Double? = null,
    val countSelfCorrections: Boolean? = null,
    val evidenceMs: Int? = null,
    /** Opt-in Pronunciation Mode (Tilawa v6). Null is off. */
    val pronunciation: Pronunciation? = null,
    /** Fields a later engine adds, passed through as JSON. */
    val extra: Map<String, Any?> = emptyMap(),
) {
    /** When a suspected mistake is confirmed: a fixed delay after it (default 2500 ms), or once the next word has begun. */
    sealed interface Confirm {
        data class AfterDelay(val ms: Long) : Confirm
        data object AfterNextWord : Confirm
    }

    /** Pronunciation Mode: check aligned words for makharij, harakat, shadda, madd and tajweed too. */
    sealed interface Pronunciation {
        /** Every pronunciation class. */
        data object All : Pronunciation
        /** Only these classes. */
        data class Only(val classes: List<String>) : Pronunciation
    }

    internal fun toJson() = JSONObject(extra).apply {
        when (confirm) {
            is Confirm.AfterDelay -> put("confirm", JSONObject().put("after", "delay").put("ms", confirm.ms))
            Confirm.AfterNextWord -> put("confirm", JSONObject().put("after", "next-word"))
            null -> {}
        }
        putOpt("minConfidence", minConfidence)
        putOpt("countSelfCorrections", countSelfCorrections)
        putOpt("evidenceMs", evidenceMs)
        when (pronunciation) {
            Pronunciation.All -> put("pronunciation", true)
            is Pronunciation.Only -> put("pronunciation", JSONObject().put("classes", JSONArray(pronunciation.classes)))
            null -> {}
        }
    }
}

/** The loaded model: `version`, `sha256` and `tier` are null for a model outside the registry. */
data class ModelInfo(val id: String, val version: String?, val sha256: String?, val tier: String?, val backend: String)

/**
 * An engine error, named as in docs/api.md (Errors): `TilawaLoadError` (detail: the stage, `model` or `reference`),
 * `SessionEndedError`, `MicrophoneError` (detail: the reason), `RangeError` for a bad passage, `ConsentError`,
 * `ReportSendError` (detail: the HTTP status, null for a network error), or the host's own error.
 */
class TilawaException(val name: String, message: String, val detail: String? = null) : Exception("$name: $message")

/**
 * The engine, loaded: create one per app session with [create], early, and start sessions on it. Runs `@tilawa/core`'s own
 * engine (docs/adr/0002) in QuickJS on a thread of its own.
 */
class Tilawa private constructor(
    internal val engine: Engine,
    private val context: Context?,
    val model: ModelInfo,
    /** The `capabilities` event every session sends first. */
    val capabilities: TilawaEvent.Capabilities,
) {
    private var disposed = false

    /** A session for recitation from anywhere in the Quran: the tracker finds the place. */
    suspend fun startFreeRecitation(policy: SessionPolicy? = null) = start(null, policy)

    /** A session for a declared passage. Throws [TilawaException] (`RangeError`) for an empty or reversed passage. */
    suspend fun startMemorization(passage: Passage, policy: SessionPolicy? = null) = start(passage, policy)

    private suspend fun start(passage: Passage?, policy: SessionPolicy?): TilawaSession {
        val arg = JSONObject().putOpt("policy", policy?.toJson())
        passage?.let { arg.put("passage", JSONObject().put("surah", it.surah).put("fromAyah", it.fromAyah).put("toAyah", it.toAyah)) }
        val started = JSONObject(engine.call("start", arg)[0])
        return TilawaSession(engine, context, started.getString("id"), started.getString("mode"), passage, capabilities)
            .also { engine.sessions[it.id] = it }
    }

    /** Ends every session and releases the model, to the end even when the caller is cancelled. Idempotent. */
    suspend fun dispose() {
        if (disposed) return
        disposed = true
        withContext(NonCancellable) {
            engine.call("dispose")
            engine.close()
        }
    }

    companion object {
        /** The Tilawa team's report collection (docs/reporting.md, Sending reports to Tilawa). */
        const val REPORTS_ENDPOINT = "https://tilawa.dev/help/api/v2/reports"

        /** Sends a report to the Tilawa team ([REPORTS_ENDPOINT]). See the overload with an endpoint. */
        suspend fun sendReport(report: TilawaReport, retries: Int = 3, backoffMs: Long = 500) =
            upload(report, REPORTS_ENDPOINT, emptyMap(), retries, backoffMs)

        /**
         * POSTs the report as `multipart/form-data` (`report`: report.json, `audio`: audio.wav), as `@tilawa/core/report`'s
         * `sendReport` does. Retries the same bytes on network errors, 429 and 5xx, waiting [backoffMs], doubled each time:
         * servers deduplicate on `reportId`, so a retry never stores a report twice. Throws [TilawaException] named
         * `ConsentError` unless the report's consent has `send = true`, and `ReportSendError` (detail: the HTTP status) for any
         * other 4xx or when the retries run out.
         */
        suspend fun sendReport(report: TilawaReport, endpoint: String, headers: Map<String, String> = emptyMap(), retries: Int = 3, backoffMs: Long = 500) =
            upload(report, endpoint, headers, retries, backoffMs)

        /**
         * Loads the model and the Quran reference (downloading them on first use into the app's no-backup files) and builds
         * the engine's tables. Takes seconds on a phone: call it early and show loading. Throws [TilawaException]
         * (`TilawaLoadError`) when a file can't be fetched or fails verification.
         */
        suspend fun create(context: Context, options: TilawaOptions = TilawaOptions()): Tilawa {
            val app = context.applicationContext
            val bundle = withContext(Dispatchers.IO) { app.assets.open("tilawa/tilawa-embedded.js").use { it.readBytes() } }
            val prefs = app.getSharedPreferences("dev.tilawa", Context.MODE_PRIVATE)
            val store = object : KeyValueStore {
                override fun get(key: String) = prefs.getString(key, null)
                override fun set(key: String, value: String) = prefs.edit().putString(key, value).apply()
            }
            return create(bundle, File(app.noBackupFilesDir, "tilawa"), app.packageName, store, options, app)
        }

        internal suspend fun create(
            bundle: ByteArray,
            cacheDir: File,
            app: String,
            store: KeyValueStore?,
            options: TilawaOptions,
            context: Context? = null,
            runtime: ModelRuntime = androidRuntime,
        ): Tilawa {
            val o = JSONObject(options.extra).put("tier", if (options.tier == "auto") "lite" else options.tier).put("recordEvidence", options.recordEvidence)
                .putOpt("assetBase", options.assetBase).putOpt("threads", options.threads).putOpt("providers", options.providers?.let(::JSONArray))
            if (!options.telemetry) o.put("telemetry", false)
            runtime.validate(o)
            val engine = Engine(cacheDir, store, options.onProgress, runtime)
            try {
                engine.boot(bundle)
                val (model, capabilities) = engine.call("create", JSONObject().put("options", o).put("app", app)
                    .putOpt("platform", options.telemetryPlatform).put("backend", runtime.name))
                val m = JSONObject(model)
                val info = ModelInfo(m.getString("id"), m.str("version"), m.str("sha256"), m.str("tier"), m.getString("backend"))
                val caps = TilawaEvent.parse(capabilities) as? TilawaEvent.Capabilities
                    ?: throw TilawaException("TilawaError", "create resolved without capabilities")
                return Tilawa(engine, context, info, caps)
            } catch (e: Throwable) {
                engine.close()
                throw e
            }
        }

        private fun JSONObject.str(k: String) = if (isNull(k)) null else getString(k)
    }
}

/** One take: push audio (or [listen]) and collect [events]. */
class TilawaSession internal constructor(
    private val engine: Engine,
    private val context: Context?,
    val id: String,
    /** `"free"` or `"memorization"`. */
    val mode: String,
    val passage: Passage?,
    val capabilities: TilawaEvent.Capabilities,
) {
    private val channels = mutableListOf<Channel<TilawaEvent>>()
    private var ended = false
    /** The inference error that ended the session, if one did. */
    private var failure: TilawaException? = null
    @Volatile private var microphone: Microphone? = null

    /** True once the session has ended (after [end], an inference failure or [dispose]). */
    val isEnded get() = synchronized(channels) { ended }

    /**
     * [capabilities], then every event from the moment collection starts, as `@tilawa/core`'s `subscribe`: start collecting
     * before pushing audio. Completes when the session ends or is disposed, and throws the [TilawaException] that ended it
     * if an inference failure did (a push from [listen] included). Events are produced on the engine thread.
     */
    val events: Flow<TilawaEvent> = flow {
        val channel = Channel<TilawaEvent>(Channel.UNLIMITED)
        val (live, error) = synchronized(channels) { if (!ended) channels += channel; !ended to failure }
        try {
            emit(capabilities)
            if (live) for (e in channel) emit(e) else error?.let { throw it }
        } finally {
            synchronized(channels) { channels -= channel }
        }
    }

    /**
     * Mono float samples at any rate (16 kHz skips a resample). Pushes run one at a time in call order. Returns the events
     * this audio produced. Throws [TilawaException] (`SessionEndedError`) once the session has ended.
     */
    suspend fun pushAudio(samples: FloatArray, sampleRate: Int = 16_000): List<TilawaEvent> =
        engine.call("push", JSONObject().put("session", id).put("sampleRate", sampleRate), samples).map(TilawaEvent::parse)

    /** Drains the audio still in the model and decides every open mistake. Idempotent. Returns the events it produced. */
    suspend fun end(): List<TilawaEvent> = engine.call("end", JSONObject().put("session", id)).map(TilawaEvent::parse)

    /** The confirmed mistakes so far (plus resolved ones with `countSelfCorrections`). */
    suspend fun mistakes(): List<TilawaEvent.Checker> =
        engine.call("mistakes", JSONObject().put("session", id)).map(TilawaEvent::parse).filterIsInstance<TilawaEvent.Checker>()

    /**
     * Starts keeping this session's recent audio in memory, for reports (docs/reporting.md): the last 45 s, until
     * [TilawaRecorder.dispose] or 10 minutes after the session ends. Call it right after starting the session. Nothing
     * leaves the device unless you pass a report to [Tilawa.sendReport]. A report needs [consent] with `send = true`, here
     * or in [TilawaRecorder.report]. [source] names your app (1 to 128 characters, such as its package name).
     */
    suspend fun startRecording(source: String, consent: ReportConsent? = null, contributor: String? = null): TilawaRecorder {
        val options = JSONObject().put("source", source).putOpt("consent", consent?.toJson()).putOpt("contributor", contributor)
        return TilawaRecorder(engine, engine.call("record", JSONObject().put("session", id).put("options", options))[0])
    }

    /** Stops [listen]'s microphone, drops the session's state and rejects queued pushes; [events] completes. Doesn't release the model. */
    fun dispose() {
        microphone?.halt()
        // The engine answers with `ended`, which completes events and drops the session from the engine.
        engine.post("disposeSession", JSONObject().put("session", id))
    }

    /**
     * Records the microphone (16 kHz mono, `VOICE_RECOGNITION`) into this session until [Microphone.stop], [dispose] or the
     * session's end. The app must hold `RECORD_AUDIO`; without it this throws [TilawaException] (`MicrophoneError`, detail
     * `denied`).
     */
    fun listen(): Microphone = Microphone(this, context).also { microphone = it }

    /** Queues audio without waiting for its events (the microphone's path). */
    internal fun send(samples: FloatArray, sampleRate: Int) = engine.post("push", JSONObject().put("session", id).put("sampleRate", sampleRate), samples)

    /** An event, from the engine thread. */
    internal fun deliver(json: String) {
        val event = TilawaEvent.parse(json)
        synchronized(channels) { channels.toList() }.forEach { it.trySend(event) }
    }

    /** The session has ended, with the inference error that ended it, if one did. On the engine thread. */
    internal fun finish(error: TilawaException?) {
        val targets = synchronized(channels) {
            ended = true
            failure = error
            channels.toList()
        }
        microphone?.halt()
        targets.forEach { it.close(error) }
    }
}
