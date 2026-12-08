package dev.tilawa.flutter

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import dev.tilawa.IncidentKind
import dev.tilawa.Microphone
import dev.tilawa.Passage
import dev.tilawa.ReportClaim
import dev.tilawa.ReportConsent
import dev.tilawa.SessionPolicy
import dev.tilawa.Tilawa
import dev.tilawa.TilawaException
import dev.tilawa.TilawaOptions
import dev.tilawa.TilawaRecorder
import dev.tilawa.TilawaReport
import dev.tilawa.TilawaSession
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.embedding.engine.plugins.activity.ActivityAware
import io.flutter.embedding.engine.plugins.activity.ActivityPluginBinding
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.PluginRegistry
import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import org.json.JSONObject

/**
 * The Android host of the plugin's channels (lib/tilawa_sdk.dart), over the Tilawa Kotlin SDK. Calls and events run on the
 * main thread.
 */
class TilawaPlugin : FlutterPlugin, MethodChannel.MethodCallHandler, EventChannel.StreamHandler, ActivityAware,
    PluginRegistry.RequestPermissionsResultListener {
    private lateinit var context: Context
    private lateinit var methods: MethodChannel
    private lateinit var events: EventChannel
    private val scope = MainScope()
    private var sink: EventChannel.EventSink? = null
    private var activity: ActivityPluginBinding? = null
    private var permission: CompletableDeferred<Boolean>? = null

    private val tilawas = HashMap<Int, HostedTilawa>()
    private val sessions = HashMap<String, HostedSession>()
    /** Each recorder's session, by the recorder's id. */
    private val recorders = HashMap<String, HostedSession>()

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        context = binding.applicationContext
        methods = MethodChannel(binding.binaryMessenger, "dev.tilawa/methods").also { it.setMethodCallHandler(this) }
        events = EventChannel(binding.binaryMessenger, "dev.tilawa/events").also { it.setStreamHandler(this) }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        methods.setMethodCallHandler(null)
        events.setStreamHandler(null)
        scope.cancel()
        permission?.complete(false)
        val engines = tilawas.values.map(::drop)
        tilawas.clear()
        CoroutineScope(Dispatchers.Default).launch { engines.forEach { it.dispose() } }
    }

    /**
     * Forgets the session and disposes it and its recorders at once, so no call that resumes later finds them. The
     * session's disposal halts its microphone without draining.
     */
    private fun forget(h: HostedSession) {
        h.disposed = true
        sessions.remove(h.session.id)
        h.owner.sessions.remove(h.session.id)
        for ((id, r) in h.recorders) {
            recorders.remove(id)
            r.dispose()
        }
        h.session.dispose()
    }

    /** Forgets every session the Tilawa owns before anything waits. The caller disposes the Tilawa, releasing its model. */
    private fun drop(t: HostedTilawa): Tilawa {
        t.disposed = true
        t.sessions.values.toList().forEach(::forget)
        return t.tilawa
    }

    override fun onListen(arguments: Any?, events: EventChannel.EventSink) {
        sink = events
    }

    override fun onCancel(arguments: Any?) {
        sink = null
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        scope.launch(start = CoroutineStart.UNDISPATCHED) {
            try {
                result.success(handle(call))
            } catch (e: TilawaException) {
                result.error(e.name, e.message?.removePrefix("${e.name}: "), e.detail)
            } catch (e: CancellationException) {
                throw e
            } catch (e: NotImplementedError) {
                result.notImplemented()
            } catch (e: Throwable) {
                result.error("Error", e.message ?: e.toString(), null)
            }
        }
    }

    private suspend fun handle(call: MethodCall): Any? {
        fun tilawaDisposed() = TilawaException("Error", "This Tilawa is disposed")
        fun sessionDisposed() = TilawaException("SessionEndedError", "The session is disposed")
        fun tilawa() = tilawas[call.argument<Int>("tilawa")] ?: throw tilawaDisposed()
        fun session() = sessions[call.argument<String>("session")] ?: throw sessionDisposed()
        return when (call.method) {
            "create" -> {
                val id = call.argument<Int>("id")!!
                val o = call.argument<Map<String, Any?>>("options")!!
                // A hot restart reuses ids: the old Tilawa goes first, so its microphone stops and two models never load.
                tilawas.remove(id)?.let(::drop)?.dispose()
                val t = Tilawa.create(context, TilawaOptions(
                    tier = o["tier"] as String,
                    models = o["models"] as String? ?: "v2",
                    assetBase = o["assetBase"] as String?,
                    threads = o["threads"] as Int?,
                    telemetry = o["telemetry"] as Boolean,
                    telemetryPlatform = "flutter-android",
                    onProgress = { p ->
                        val stage = if (p.key.startsWith("reference/")) "reference" else "model"
                        scope.launch { sink?.success(mapOf("tilawa" to id, "progress" to mapOf("stage" to stage, "loaded" to p.loaded, "total" to p.total))) }
                    },
                ))
                tilawas.put(id, HostedTilawa(t))?.let(::drop)?.dispose() // another create with this id finished meanwhile
                val m = t.model
                val model = JSONObject().put("id", m.id).putOpt("version", m.version).putOpt("sha256", m.sha256).putOpt("tier", m.tier).put("backend", m.backend)
                mapOf("model" to model.toString(), "capabilities" to t.capabilities.json)
            }
            "start" -> {
                val t = tilawa()
                // Every policy field, typed or not, passes through as JSON.
                val policy = call.argument<Map<String, Any?>>("policy")?.let { SessionPolicy(extra = it) }
                val p = call.argument<Map<String, Int>>("passage")
                val s = if (p == null) t.tilawa.startFreeRecitation(policy) else t.tilawa.startMemorization(Passage(p["surah"]!!, p["fromAyah"]!!, p["toAyah"]!!), policy)
                if (t.disposed) {
                    s.dispose()
                    throw tilawaDisposed()
                }
                val h = HostedSession(t, s)
                t.sessions[s.id] = h
                sessions[s.id] = h
                scope.launch(start = CoroutineStart.UNDISPATCHED) { forward(h) }
                mapOf("id" to s.id, "mode" to s.mode)
            }
            "push" -> {
                val s = session().session
                val samples = call.argument<FloatArray>("samples")!!
                val rate = call.argument<Int>("sampleRate")!!
                // Queued in call order (each push enters the engine's queue before this returns). Its events, and an
                // inference failure that ends the session, go to `events`.
                scope.launch(start = CoroutineStart.UNDISPATCHED) {
                    try {
                        s.pushAudio(samples, rate)
                    } catch (_: TilawaException) {
                    }
                }
                null
            }
            // Ended now, not once the engine's `ended` arrives: a listen after this fails at once.
            "end" -> session().let { h -> h.session.end().also { h.ended = true }.map { it.json } }
            "mistakes" -> session().session.mistakes().map { it.json }
            "listen" -> {
                val h = session()
                fun ended() = TilawaException("SessionEndedError", "listen() on a session that has ended")
                if (h.ended || h.session.isEnded) throw ended()
                if (h.listening) throw TilawaException("MicrophoneError", "This session is already listening", "busy")
                h.listening = true
                try {
                    askForMicrophone()
                    // It ended or went while the user answered the permission prompt: nothing else would stop a microphone now.
                    if (h.ended || h.disposed || h.session.isEnded) throw ended()
                    h.microphone = h.session.listen()
                } catch (e: Throwable) {
                    h.listening = false
                    throw e
                }
                null
            }
            "stop" -> {
                val h = session()
                (h.microphone?.stop() ?: h.session.end()).also { h.ended = true }.map { it.json }
            }
            "disposeSession" -> {
                sessions[call.argument<String>("session")]?.let(::forget)
                null
            }
            "dispose" -> {
                tilawas.remove(call.argument<Int>("tilawa"))?.let(::drop)?.dispose()
                null
            }
            "record" -> {
                val h = session()
                val r = h.session.startRecording(call.argument<String>("source")!!, consent(call.argument("consent")), call.argument("contributor"))
                if (h.disposed) {
                    r.dispose()
                    throw sessionDisposed()
                }
                java.util.UUID.randomUUID().toString().also { h.recorders[it] = r; recorders[it] = h }
            }
            "report" -> {
                val id = call.argument<String>("recorder")
                val r = recorders[id]?.recorders?.get(id) ?: throw TilawaException("RecorderError", "The recorder is disposed", "disposed")
                val kind = IncidentKind.entries.firstOrNull { it.json == call.argument<String>("kind") } ?: throw TilawaException("TypeError", "Unknown incident kind")
                val c = call.argument<Map<String, Any?>>("claim") ?: emptyMap()
                val answer = (c["answer"] as String?)?.let { a -> ReportClaim.Answer.entries.first { it.name.equals(a, ignoreCase = true) } }
                val claim = ReportClaim(answer, c["question"] as String?, c["note"] as String?, c["text"] as String?)
                val report = r.report(kind, call.argument("eventId"), call.argument<Double>("atMs"), claim, consent(call.argument("consent")))
                mapOf("json" to report.json, "wav" to report.wav)
            }
            "disposeRecorder" -> {
                val id = call.argument<String>("recorder")
                recorders.remove(id)?.recorders?.remove(id)?.dispose()
                null
            }
            "sendReport" -> {
                val report = TilawaReport(call.argument<String>("json")!!, call.argument<ByteArray>("wav")!!)
                val endpoint = call.argument<String>("endpoint")
                val receipt = if (endpoint == null) Tilawa.sendReport(report) else Tilawa.sendReport(report, endpoint, call.argument<Map<String, String>>("headers") ?: emptyMap())
                mapOf("reportId" to receipt.reportId, "receivedAt" to receipt.receivedAt, "deleteToken" to receipt.deleteToken, "duplicate" to receipt.duplicate, "status" to receipt.status)
            }
            else -> throw NotImplementedError()
        }
    }

    private fun consent(c: Map<String, Any?>?) = c?.let {
        ReportConsent(it["policy"] as String, it["version"] as String, it["send"] == true, it["training"] == true, it["publicDataset"] == true)
    }

    /**
     * Sends the session's events, then `ended` (with the inference error that ended it, if one did). Its microphone has
     * stopped itself. The session stays until it or its Tilawa is disposed: `mistakes` still answers.
     */
    private suspend fun forward(h: HostedSession) {
        val s = h.session
        val e = try {
            s.events.collect { sink?.success(mapOf("session" to s.id, "event" to it.json)) }
            null
        } catch (e: TilawaException) {
            e
        }
        h.ended = true
        val error = e?.let { mapOf("name" to it.name, "message" to it.message?.removePrefix("${it.name}: "), "detail" to it.detail) }
        sink?.success(mapOf("session" to s.id, "ended" to true, "error" to error))
    }

    /**
     * Asks for RECORD_AUDIO when the app declares it and doesn't hold it yet; a second `listen` meanwhile waits for the same
     * answer. Leaving the activity answers no. [TilawaSession.listen] reports a denial.
     */
    private suspend fun askForMicrophone() {
        if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) return
        val answer = permission ?: run {
            val a = activity?.activity ?: return
            CompletableDeferred<Boolean>().also {
                permission = it
                try {
                    a.requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST)
                } catch (_: RuntimeException) {
                    // No request is pending, so no answer will come: listen reports the denial.
                    permission = null
                    it.complete(false)
                }
            }
        }
        answer.await()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray): Boolean {
        if (requestCode != REQUEST) return false
        permission?.complete(grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED)
        permission = null
        return true
    }

    override fun onAttachedToActivity(binding: ActivityPluginBinding) {
        activity = binding
        binding.addRequestPermissionsResultListener(this)
    }

    override fun onDetachedFromActivity() {
        onDetachedFromActivityForConfigChanges()
        // No activity will deliver the answer to a pending request.
        permission?.complete(false)
        permission = null
    }

    override fun onReattachedToActivityForConfigChanges(binding: ActivityPluginBinding) = onAttachedToActivity(binding)

    // The recreated activity delivers a pending request's answer.
    override fun onDetachedFromActivityForConfigChanges() {
        activity?.removeRequestPermissionsResultListener(this)
        activity = null
    }

    private companion object {
        const val REQUEST = 0x7177
    }
}

/** A Tilawa and the sessions it owns. [disposed] is set before its teardown waits on anything; a call that waits re-checks it. */
private class HostedTilawa(val tilawa: Tilawa) {
    val sessions = HashMap<String, HostedSession>()
    var disposed = false
}

/** A session and what it owns. [ended] and [disposed] are set the moment they happen; a call that waits re-checks them. */
private class HostedSession(val owner: HostedTilawa, val session: TilawaSession) {
    var microphone: Microphone? = null
    /** Set from the moment `listen` is called, so a second `listen` fails instead of starting another microphone. */
    var listening = false
    val recorders = HashMap<String, TilawaRecorder>()
    var ended = false
    var disposed = false
}
