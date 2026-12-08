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
import kotlinx.coroutines.Job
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

    private val tilawas = HashMap<Int, Tilawa>()
    private val sessions = HashMap<String, TilawaSession>()
    private val microphones = HashMap<String, Microphone>()
    private val recorders = HashMap<String, TilawaRecorder>()
    private val lastPush = HashMap<String, Job>()
    private val failures = HashMap<String, TilawaException>()

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        context = binding.applicationContext
        methods = MethodChannel(binding.binaryMessenger, "dev.tilawa/methods").also { it.setMethodCallHandler(this) }
        events = EventChannel(binding.binaryMessenger, "dev.tilawa/events").also { it.setStreamHandler(this) }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        methods.setMethodCallHandler(null)
        events.setStreamHandler(null)
        scope.cancel()
        val engines = tilawas.values.toList()
        CoroutineScope(Dispatchers.Default).launch { engines.forEach { it.dispose() } }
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
        fun tilawa() = tilawas[call.argument<Int>("tilawa")] ?: throw TilawaException("Error", "This Tilawa is disposed")
        fun session() = sessions[call.argument<String>("session")] ?: throw TilawaException("SessionEndedError", "The session is disposed")
        return when (call.method) {
            "create" -> {
                val id = call.argument<Int>("id")!!
                val o = call.argument<Map<String, Any?>>("options")!!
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
                tilawas.put(id, t)?.dispose() // a hot restart reuses ids
                val m = t.model
                val model = JSONObject().put("id", m.id).putOpt("version", m.version).putOpt("sha256", m.sha256).putOpt("tier", m.tier).put("backend", m.backend)
                mapOf("model" to model.toString(), "capabilities" to t.capabilities.json)
            }
            "start" -> {
                val t = tilawa()
                // Every policy field, typed or not, passes through as JSON.
                val policy = call.argument<Map<String, Any?>>("policy")?.let { SessionPolicy(extra = it) }
                val p = call.argument<Map<String, Int>>("passage")
                val s = if (p == null) t.startFreeRecitation(policy) else t.startMemorization(Passage(p["surah"]!!, p["fromAyah"]!!, p["toAyah"]!!), policy)
                sessions[s.id] = s
                scope.launch(start = CoroutineStart.UNDISPATCHED) { forward(s) }
                mapOf("id" to s.id, "mode" to s.mode)
            }
            "push" -> {
                val s = session()
                val samples = call.argument<FloatArray>("samples")!!
                val rate = call.argument<Int>("sampleRate")!!
                // Queued in call order (each push enters the engine's queue before this returns); its events go to `events`.
                lastPush[s.id] = scope.launch(start = CoroutineStart.UNDISPATCHED) {
                    try {
                        s.pushAudio(samples, rate)
                    } catch (e: TilawaException) {
                        if (e.name != "SessionEndedError") failures[s.id] = e
                    }
                }
                null
            }
            "end" -> session().end().map { it.json }
            "mistakes" -> session().mistakes().map { it.json }
            "listen" -> {
                val s = session()
                askForMicrophone()
                microphones[s.id] = s.listen()
                null
            }
            "stop" -> {
                val s = session()
                (microphones.remove(s.id)?.stop() ?: s.end()).map { it.json }
            }
            "disposeSession" -> {
                val id = call.argument<String>("session")
                microphones.remove(id) // its recording thread stops when the session ends
                sessions.remove(id)?.dispose()
                null
            }
            "dispose" -> {
                tilawas.remove(call.argument<Int>("tilawa"))?.dispose()
                null
            }
            "record" -> {
                val r = session().startRecording(call.argument<String>("source")!!, consent(call.argument("consent")), call.argument("contributor"))
                java.util.UUID.randomUUID().toString().also { recorders[it] = r }
            }
            "report" -> {
                val r = recorders[call.argument<String>("recorder")] ?: throw TilawaException("RecorderError", "The recorder is disposed", "disposed")
                val kind = IncidentKind.entries.firstOrNull { it.json == call.argument<String>("kind") } ?: throw TilawaException("TypeError", "Unknown incident kind")
                val c = call.argument<Map<String, Any?>>("claim") ?: emptyMap()
                val answer = (c["answer"] as String?)?.let { a -> ReportClaim.Answer.entries.first { it.name.equals(a, ignoreCase = true) } }
                val claim = ReportClaim(answer, c["question"] as String?, c["note"] as String?, c["text"] as String?)
                val report = r.report(kind, call.argument("eventId"), call.argument<Double>("atMs"), claim, consent(call.argument("consent")))
                mapOf("json" to report.json, "wav" to report.wav)
            }
            "disposeRecorder" -> {
                recorders.remove(call.argument<String>("recorder"))?.dispose()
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

    /** Sends the session's events, then `ended` (with the inference error that ended it, if one did). */
    private suspend fun forward(s: TilawaSession) {
        s.events.collect { sink?.success(mapOf("session" to s.id, "event" to it.json)) }
        lastPush.remove(s.id)?.join()
        val e = failures.remove(s.id)
        val error = e?.let { mapOf("name" to it.name, "message" to it.message?.removePrefix("${it.name}: "), "detail" to it.detail) }
        sink?.success(mapOf("session" to s.id, "ended" to true, "error" to error))
    }

    /** Asks for RECORD_AUDIO when the app declares it and doesn't hold it yet. [TilawaSession.listen] reports a denial. */
    private suspend fun askForMicrophone() {
        if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) return
        val a = activity?.activity ?: return
        val answer = CompletableDeferred<Boolean>().also { permission = it }
        a.requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST)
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
        activity?.removeRequestPermissionsResultListener(this)
        activity = null
    }

    override fun onReattachedToActivityForConfigChanges(binding: ActivityPluginBinding) = onAttachedToActivity(binding)

    override fun onDetachedFromActivityForConfigChanges() = onDetachedFromActivity()

    private companion object {
        const val REQUEST = 0x7177
    }
}
