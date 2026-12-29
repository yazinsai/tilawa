package dev.tilawa

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.json.JSONArray
import org.json.JSONObject

internal val androidRuntime: ModelRuntime = OnnxRuntime

internal object OnnxRuntime : ModelRuntime {
    override val name = "onnxruntime-android"

    override fun load(modelFile: File, spec: JSONObject): ModelRunner {
        val ort = OrtEnvironment.getEnvironment()
        return OrtSession.SessionOptions().use { options ->
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            options.setIntraOpNumThreads(spec.optInt("threads", 1))
            val providers = spec.optJSONArray("providers") ?: JSONArray()
            for (i in 0 until providers.length()) when (val p = providers.getString(i)) {
                "cpu" -> Unit
                "xnnpack" -> options.addXnnpack(emptyMap())
                "nnapi" -> options.addNnapi()
                else -> throw IllegalArgumentException("Unsupported ONNX Runtime provider: $p")
            }
            OnnxRunner(ort, ort.createSession(modelFile.path, options))
        }
    }
}

private class OnnxRunner(private val ort: OrtEnvironment, private val session: OrtSession) : ModelRunner {
    override fun run(req: JSONObject, buffers: Array<ByteBuffer>): Array<Any> {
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

    override fun close() = session.close()

    companion object {
        private val TYPES = mapOf(
            "float32" to OnnxJavaType.FLOAT, "float64" to OnnxJavaType.DOUBLE, "float16" to OnnxJavaType.FLOAT16,
            "bfloat16" to OnnxJavaType.BFLOAT16, "int8" to OnnxJavaType.INT8, "uint8" to OnnxJavaType.UINT8,
            "int16" to OnnxJavaType.INT16, "int32" to OnnxJavaType.INT32, "int64" to OnnxJavaType.INT64, "bool" to OnnxJavaType.BOOL,
        )
        private val NAMES = TYPES.entries.associate { (k, v) -> v to k }
    }
}
