package dev.tilawa

import java.io.File
import java.nio.ByteBuffer
import org.json.JSONObject

/** One backend per Android artifact. JVM tests run the same bridge with desktop ONNX Runtime. */
internal interface ModelRuntime {
    val name: String
    fun validate(options: JSONObject) {}
    fun load(modelFile: File, spec: JSONObject): ModelRunner
}

internal interface ModelRunner : AutoCloseable {
    fun run(req: JSONObject, buffers: Array<ByteBuffer>): Array<Any>
    fun endSession(id: String) {}
}
