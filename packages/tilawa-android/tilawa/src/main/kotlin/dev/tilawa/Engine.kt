package dev.tilawa

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.concurrent.Executors
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/** One QuickJS runtime. Every method must run on the thread that made it. */
internal class QuickJs(private val onHost: (op: String, arg: String?, buffers: Array<ByteBuffer>?) -> Any?) {
    private var ptr = create()

    fun eval(code: ByteArray, name: String) = eval(ptr, code, name)

    fun call(fn: String, arg: String, pcm: FloatArray? = null): String? = call(ptr, fn, arg, pcm)

    fun close() {
        if (ptr != 0L) free(ptr)
        ptr = 0L
    }

    @Suppress("unused") // called by tilawa_jni.c for the JS global __host
    private fun host(op: String, arg: String?, buffers: Array<ByteBuffer>?): Any? = onHost(op, arg, buffers)

    private external fun create(): Long
    private external fun eval(ptr: Long, code: ByteArray, name: String)
    private external fun call(ptr: Long, fn: String, arg: String, pcm: FloatArray?): String?
    private external fun free(ptr: Long)

    companion object {
        init {
            System.loadLibrary("tilawa")
        }
    }
}

/** Where the engine keeps the install id for telemetry (SharedPreferences on Android). */
internal interface KeyValueStore {
    fun get(key: String): String?
    fun set(key: String, value: String)
}

/**
 * The host of docs/adr/0002: the embedded engine on its own thread in QuickJS, ONNX Runtime for the model, the file cache
 * and telemetry's HTTP. Calls go through [call]; the engine answers each with lines of JSON (events stay as the engine
 * serialised them).
 */
internal class Engine(
    private val cacheDir: File,
    private val store: KeyValueStore?,
    private val onProgress: ((DownloadProgress) -> Unit)?,
) {
    private val executor = Executors.newSingleThreadExecutor { Thread(null, it, "tilawa-engine", STACK_BYTES) }
    private val thread = executor.asCoroutineDispatcher()
    private val io = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val ort = OrtEnvironment.getEnvironment()
    private lateinit var js: QuickJs

    // Engine-thread state.
    private val models = HashMap<String, OrtSession>()
    private val calls = HashMap<Int, CompletableDeferred<Reply>>()
    private var nextId = 0
    private var nextModel = 0
    @Volatile private var closed = false

    /** Open sessions by id, for routing their events. */
    val sessions = java.util.concurrent.ConcurrentHashMap<String, TilawaSession>()

    suspend fun boot(bundle: ByteArray) = withContext(thread) {
        js = QuickJs(::host)
        js.eval(bundle, "tilawa-embedded.js")
        js.eval(GLUE.toByteArray(), "tilawa-android.js")
    }

    /** An op's result: lines of JSON, and the bytes of the ArrayBuffer it returned, if it returned one. */
    class Reply(val lines: List<String>, val bytes: ByteArray?)

    /** Runs `op` in the engine; resolves with its result lines or throws its error as a [TilawaException]. */
    suspend fun call(op: String, arg: JSONObject = JSONObject(), pcm: FloatArray? = null): List<String> = request(op, arg, pcm).lines

    /** [call], with the bytes an op can return beside its lines (a report's audio.wav). */
    suspend fun request(op: String, arg: JSONObject = JSONObject(), pcm: FloatArray? = null): Reply {
        val done = CompletableDeferred<Reply>()
        withContext(thread) {
            check(!closed) { "Tilawa is disposed" }
            val id = ++nextId
            calls[id] = done
            try {
                js.call("__tilawa", JSONObject().put("id", id).put("op", op).put("arg", arg).toString(), pcm)
            } catch (e: Throwable) {
                calls.remove(id)
                done.completeExceptionally(e) // no-op when the call settled before the throw
            }
        }
        return done.await()
    }

    /** Queues `op` without waiting for it (the microphone's pushes). A failed push reaches the session's events. */
    fun post(op: String, arg: JSONObject, pcm: FloatArray? = null) = onThread {
        js.call("__tilawa", JSONObject().put("id", 0).put("op", op).put("arg", arg).toString(), pcm)
    }

    /**
     * Frees the runtime once queued work has run, failing calls still waiting. The engine's own dispose should run first.
     * Runs to its end in a cancelled coroutine too: a cancelled `create` closes its engine from there.
     */
    suspend fun close() = withContext(NonCancellable) {
        withContext(thread) {
            closed = true
            val disposed = TilawaException("SessionEndedError", "Tilawa is disposed")
            calls.values.forEach { it.completeExceptionally(disposed) }
            calls.clear()
            sessions.values.forEach { it.finish(null) }
            sessions.clear()
            if (::js.isInitialized) js.close()
            models.values.forEach { it.close() }
            models.clear()
        }
        executor.shutdown()
        io.cancel()
    }

    private fun onThread(work: () -> Unit) {
        try {
            executor.execute { if (!closed) work() }
        } catch (_: java.util.concurrent.RejectedExecutionException) {
            // Disposed: nothing left to run it.
        }
    }

    /** `__host(op, arg, buffers)` from the glue. */
    private fun host(op: String, arg: String?, buffers: Array<ByteBuffer>?): Any? = when (op) {
        "done" -> done(JSONObject(arg!!), buffers)
        "event" -> JSONObject(arg!!).let { sessions[it.getString("session")]?.deliver(it.getString("event")) }
        "ended" -> JSONObject(arg!!).let { sessions.remove(it.getString("session"))?.finish(it.optJSONObject("error")?.let(::error)) }
        "uuid" -> java.util.UUID.randomUUID().toString() // SecureRandom
        "loadModel" -> loadModel(JSONObject(arg!!))
        "run" -> run(JSONObject(arg!!), buffers!!)
        "release" -> models.remove(arg!!)?.close()
        "loadText" -> ensure(JSONObject(arg!!)).readBytes()
        "storeGet" -> store?.get(arg!!)
        "storeSet" -> JSONArray(arg!!).let { store?.set(it.getString(0), it.getString(1)) }
        "fetch" -> fetch(JSONObject(arg!!))
        "setTimeout" -> JSONObject(arg!!).let { t ->
            io.launch {
                delay(t.getDouble("ms").toLong())
                onThread { js.call("__timeout", t.getInt("id").toString()) }
            }
            null
        }
        else -> error("Unknown host op $op")
    }.let { if (it is Unit) null else it }

    private fun done(msg: JSONObject, buffers: Array<ByteBuffer>?) {
        val id = msg.getInt("id")
        val call = calls.remove(id)
        if (msg.getBoolean("ok")) {
            val lines = msg.getJSONArray("lines")
            // The buffer is a view of JS memory, valid only during this call: copy it.
            val bytes = buffers?.firstOrNull()?.let { b -> ByteArray(b.remaining()).also { b.get(it) } }
            call?.complete(Reply(List(lines.length()) { lines.getString(it) }, bytes))
        } else {
            // A posted push (id 0) has no caller: its failure reaches the session's events with `ended`.
            call?.completeExceptionally(error(msg.getJSONObject("error")))
        }
    }

    private fun error(e: JSONObject) = TilawaException(e.getString("name"), e.getString("message"), e.optString("detail").ifEmpty { null })

    private fun loadModel(file: JSONObject): String {
        val options = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(file.optInt("threads", 1))
            val providers = file.optJSONArray("providers") ?: JSONArray()
            for (i in 0 until providers.length()) when (val p = providers.getString(i)) {
                "cpu" -> {}
                "xnnpack" -> addXnnpack(emptyMap())
                "nnapi" -> addNnapi()
                else -> throw IllegalArgumentException("Unsupported ONNX Runtime provider: $p")
            }
        }
        val id = (++nextModel).toString()
        models[id] = ort.createSession(ensure(file).path, options)
        return id
    }

    /** One inference: every output, as `[outputs' JSON, bytes, bytes, ...]`. */
    private fun run(req: JSONObject, buffers: Array<ByteBuffer>): Array<Any> {
        val session = models[req.getString("model")] ?: error("No model ${req.getString("model")}")
        val feeds = req.getJSONArray("feeds")
        val inputs = HashMap<String, OnnxTensor>()
        try {
            for (i in 0 until feeds.length()) {
                val f = feeds.getJSONObject(i)
                val dims = f.getJSONArray("dims").let { d -> LongArray(d.length()) { d.getLong(it) } }
                val type = TYPES[f.getString("type")] ?: error("Unsupported tensor type ${f.getString("type")}")
                // A direct buffer over the JS ArrayBuffer: ONNX Runtime reads it in place.
                inputs[f.getString("name")] = OnnxTensor.createTensor(ort, buffers[i].order(ByteOrder.nativeOrder()), dims, type)
            }
            session.run(inputs).use { result ->
                val meta = JSONArray()
                val out = arrayListOf<Any>("")
                for ((name, value) in result) {
                    val t = value as OnnxTensor
                    meta.put(JSONObject().put("name", name).put("type", NAMES[t.info.type]).put("dims", JSONArray(t.info.shape)))
                    // byteBuffer is already a copy on a heap array of exactly the tensor's size: hand that array over as-is.
                    out += t.byteBuffer.let { b -> if (b.hasArray() && b.arrayOffset() == 0 && b.remaining() == b.array().size) b.array() else ByteArray(b.remaining()).also { b.get(it) } }
                }
                out[0] = meta.toString()
                return out.toTypedArray()
            }
        } finally {
            inputs.values.forEach { it.close() }
        }
    }

    /** The cached file for `file.key`, downloaded and verified when missing or the wrong size (ADR 0002, Files). */
    private fun ensure(file: JSONObject): File {
        val key = file.getString("key")
        val bytes = file.getLong("bytes")
        val target = File(cacheDir, key)
        require(target.canonicalPath.startsWith(cacheDir.canonicalPath + File.separator)) { "Bad cache key $key" }
        if (target.length() == bytes) return target
        target.parentFile!!.mkdirs()
        val part = File(target.path + ".part")
        val digest = MessageDigest.getInstance("SHA-256")
        var n = 0L
        val conn = URL(file.getString("url")).openConnection().apply { connectTimeout = 30_000; readTimeout = 30_000 }
        if (conn is HttpURLConnection && conn.responseCode !in 200..299) throw IOException("HTTP ${conn.responseCode} fetching ${file.getString("url")}")
        conn.getInputStream().use { input ->
            part.outputStream().use { output ->
                val buf = ByteArray(1 shl 16)
                while (true) {
                    val r = input.read(buf)
                    if (r < 0) break
                    n += r
                    if (n > bytes) break
                    digest.update(buf, 0, r)
                    output.write(buf, 0, r)
                    onProgress?.invoke(DownloadProgress(key, n, bytes))
                }
            }
        }
        val sha256 = digest.digest().joinToString("") { "%02x".format(it) }
        if (n != bytes || sha256 != file.getString("sha256")) {
            part.delete()
            throw IOException("$key failed verification: ${if (n > bytes) "over" else n} of $bytes bytes, sha256 $sha256")
        }
        if (!part.renameTo(target)) throw IOException("Could not store $key")
        // Storing id@version drops the id's other versions.
        val top = key.substringBefore('/')
        if ('@' in top) cacheDir.listFiles()?.filter { it.name.startsWith(top.substringBefore('@') + "@") && it.name != top }?.forEach { it.deleteRecursively() }
        return target
    }

    /** Telemetry's HTTP request, sent off the engine thread; the glue's promise settles when it returns. */
    private fun fetch(msg: JSONObject) {
        val id = msg.getInt("id")
        val req = msg.getJSONObject("arg")
        io.launch {
            val res = runCatching {
                val conn = URL(req.getString("url")).openConnection() as HttpURLConnection
                conn.requestMethod = req.getString("method")
                conn.connectTimeout = 10_000
                conn.readTimeout = 10_000
                req.optJSONObject("headers")?.let { h -> h.keys().forEach { conn.setRequestProperty(it, h.getString(it)) } }
                if (!req.isNull("body")) conn.apply { doOutput = true }.outputStream.use { it.write(req.getString("body").toByteArray()) }
                val status = conn.responseCode
                val body = (if (status < 400) conn.inputStream else conn.errorStream)?.use { it.readBytes().decodeToString() } ?: ""
                conn.disconnect()
                JSONObject().put("status", status).put("body", body)
            }
            val settle = JSONObject().put("id", id).put("ok", res.isSuccess)
            res.fold({ settle.put("value", it) }, { settle.put("error", it.toString()) })
            onThread { js.call("__settle", settle.toString()) }
        }
    }

    companion object {
        private const val STACK_BYTES = 4L shl 20 // QuickJS's own limit is 1 MB; ONNX Runtime and JNI run on top
        private val TYPES = mapOf(
            "float32" to OnnxJavaType.FLOAT, "float64" to OnnxJavaType.DOUBLE, "float16" to OnnxJavaType.FLOAT16,
            "bfloat16" to OnnxJavaType.BFLOAT16, "int8" to OnnxJavaType.INT8, "uint8" to OnnxJavaType.UINT8,
            "int16" to OnnxJavaType.INT16, "int32" to OnnxJavaType.INT32, "int64" to OnnxJavaType.INT64, "bool" to OnnxJavaType.BOOL,
        )
        private val NAMES = TYPES.entries.associate { (k, v) -> v to k }

        /** Runs after the bundle: the host object for Tilawa.create, and the ops Kotlin calls through `__tilawa`. */
        private val GLUE = """
            (() => {
              const host = globalThis.__host;
              // QuickJS has no crypto: ids (sessions, installs, reports) come from the platform's CSPRNG, not Math.random.
              globalThis.crypto = { randomUUID: () => host("uuid") };
              const sessions = new Map(), waiting = new Map(), recorders = new Map(), timers = new Map();
              const lastPush = new Map(), failures = new Map();
              const errorJson = (e) => ({ name: e?.name ?? "Error", message: String(e?.message ?? e), detail: e?.stage ?? e?.reason });
              let tilawa = null, seq = 0, timerSeq = 0, recorderSeq = 0;
              // A report recorder's expiry: QuickJS has no timers of its own.
              globalThis.setTimeout = (fn, ms) => {
                const id = ++timerSeq;
                timers.set(id, fn);
                host("setTimeout", JSON.stringify({ id, ms: Math.max(0, +ms || 0) }));
                return id;
              };
              globalThis.clearTimeout = (id) => void timers.delete(id);
              globalThis.__timeout = (id) => {
                const fn = timers.get(+id);
                timers.delete(+id);
                fn?.();
              };
              const later = (op, arg) => new Promise((resolve, reject) => {
                const id = ++seq;
                waiting.set(id, [resolve, reject]);
                host(op, JSON.stringify({ id, arg }));
              });
              globalThis.__settle = (json) => {
                const { id, ok, value, error } = JSON.parse(json);
                const [resolve, reject] = waiting.get(id);
                waiting.delete(id);
                ok ? resolve(value) : reject(new Error(error));
              };
              const native = {
                platform: "android",
                backend: "onnxruntime-android",
                loadModel: (file) => host("loadModel", JSON.stringify(file)),
                run(model, feeds) {
                  const out = host("run", JSON.stringify({ model, feeds: feeds.map(({ name, type, dims }) => ({ name, type, dims })) }), feeds.map((f) => f.data));
                  return JSON.parse(out[0]).map((t, i) => ({ ...t, data: out[i + 1] }));
                },
                release: (model) => void host("release", model),
                loadText: (file) => host("loadText", JSON.stringify(file)),
                store: { get: (k) => host("storeGet", k) ?? null, set: (k, v) => void host("storeSet", JSON.stringify([k, v])) },
                fetch: (request) => later("fetch", request),
              };
              const lines = (events) => events.map((e) => JSON.stringify(e));
              const session = (id) => {
                const s = sessions.get(id);
                if (!s) throw Object.assign(new Error("The session is disposed"), { name: "SessionEndedError" });
                return s;
              };
              const ops = {
                async create({ options, app, platform = native.platform }) {
                  tilawa = await Tilawa.create(options, { ...native, app, platform });
                  return [JSON.stringify(tilawa.model), JSON.stringify(tilawa.capabilities)];
                },
                start({ passage, policy }) {
                  const s = passage ? tilawa.startMemorization(passage, policy) : tilawa.startFreeRecitation(policy);
                  sessions.set(s.id, s);
                  let live = false; // subscribe hands over capabilities at once; Kotlin has them already
                  s.subscribe((e) => live && host("event", JSON.stringify({ session: s.id, event: JSON.stringify(e) })));
                  live = true;
                  // After the last push settles, so an inference failure that ended the session rides along.
                  s.onEnded(() => Promise.resolve(lastPush.get(s.id)).then(() => {
                    const error = failures.get(s.id);
                    lastPush.delete(s.id);
                    failures.delete(s.id);
                    host("ended", JSON.stringify({ session: s.id, error: error && errorJson(error) }));
                  }));
                  return [JSON.stringify({ id: s.id, mode: s.mode })];
                },
                push({ session: id, sampleRate }, pcm) {
                  const s = session(id);
                  // An ended session's push only rejects (SessionEndedError): nothing for `ended` to wait for or keep.
                  const active = s.state === "active";
                  const pushed = s.pushAudio(new Float32Array(pcm), sampleRate);
                  if (active) lastPush.set(id, pushed.catch((e) => void (e?.name !== "SessionEndedError" && failures.set(id, e))));
                  return pushed.then(lines);
                },
                end: ({ session: id }) => session(id).end().then(lines),
                mistakes: ({ session: id }) => lines(session(id).mistakes()),
                record({ session: id, options }) {
                  const key = String(++recorderSeq);
                  recorders.set(key, Tilawa.createRecorder(session(id), options));
                  return [key];
                },
                async report({ recorder, input }) {
                  const r = recorders.get(recorder);
                  if (!r) throw Object.assign(new Error("The recorder is disposed"), { name: "RecorderError", reason: "disposed" });
                  const { json, wav } = Tilawa.encodeReport(await r.report(input));
                  return { lines: [json], bytes: wav.buffer.slice(wav.byteOffset, wav.byteOffset + wav.byteLength) };
                },
                disposeRecorder({ recorder }) {
                  recorders.get(recorder)?.dispose();
                  recorders.delete(recorder);
                  return [];
                },
                disposeSession({ session: id }) {
                  sessions.get(id)?.dispose();
                  sessions.delete(id);
                  return [];
                },
                async dispose() {
                  await tilawa?.dispose();
                  sessions.clear();
                  return [];
                },
                // What the glue still holds, for the JVM tests: an ended or disposed session leaves nothing behind.
                retained: () => [JSON.stringify({ sessions: sessions.size, lastPush: lastPush.size, failures: failures.size, recorders: recorders.size })],
              };
              globalThis.__tilawa = (json, pcm) => {
                const { id, op, arg } = JSON.parse(json);
                Promise.resolve()
                  .then(() => ops[op](arg, pcm))
                  .then(
                    (r) => host("done", JSON.stringify({ id, ok: true, lines: r.lines ?? r }), r.bytes && [r.bytes]),
                    (e) => host("done", JSON.stringify({ id, ok: false, error: errorJson(e) })),
                  );
              };
            })();
        """.trimIndent()
    }
}
