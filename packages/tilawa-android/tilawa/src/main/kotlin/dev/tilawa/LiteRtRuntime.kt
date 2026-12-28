package dev.tilawa

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.json.JSONArray
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter

/**
 * LiteRT (TFLite + XNNPACK) inference backend for Tilawa v6 on Android.
 *
 * Replaces ONNX Runtime (`~38 MB/ABI`) with `com.google.ai.edge.litert:litert` (`~6.2 MB` arm64 / `~4.0 MB` armv7),
 * and eliminates per-chunk QuickJS JNI state copies (`1.25 MB` in + `1.25 MB` out every 320 ms) by pinning the 80
 * streaming Zipformer2 states in native ping-pong direct [ByteBuffer]s.
 *
 * Supports:
 * 1. Streaming model (`stream_int8.tflite`): single `serving_default` signature with `fbank` + `state_in_0..79`.
 * 2. Multi-bucket verifier (`verifier_multi4_int8.tflite` / `verifier_multi_int8.tflite` / `verifier_200_int8.tflite`):
 *    dispatches variable-length `feats_83` (`1..600` frames) to the smallest matching `verify_<B>` signature with zero
 *    truncation and slices outputs back to exact `lengths_20ms`.
 */
internal interface ModelRunner : AutoCloseable {
    fun run(req: JSONObject, buffers: Array<ByteBuffer>): Array<Any>
}

internal object LiteRtRuntime {
    fun load(modelFile: File, threads: Int, useXnnpack: Boolean = true): ModelRunner {
        val opts = Interpreter.Options().apply {
            setNumThreads(threads.coerceAtLeast(1))
            setUseXNNPACK(useXnnpack)
        }
        val interpreter = Interpreter(modelFile, opts)
        try {
            val sigKeys = interpreter.signatureKeys ?: emptyArray()
            if (sigKeys.any { it.startsWith("verify_") }) {
                return LiteRtVerifierRunner(interpreter, sigKeys)
            }
            val defaultSig = sigKeys.firstOrNull() ?: "serving_default"
            val inputs = interpreter.getSignatureInputs(defaultSig)?.toSet() ?: emptySet()
            return when {
                "fbank" in inputs && "state_in_0" in inputs -> LiteRtStreamRunner(interpreter, defaultSig)
                "feats_83" in inputs -> LiteRtVerifierRunner(interpreter, arrayOf(defaultSig))
                else -> error("Unsupported LiteRT model signature '$defaultSig' with inputs: ${inputs.take(8)}")
            }
        } catch (t: Throwable) {
            interpreter.close()
            throw t
        }
    }
}

/**
 * Zero-copy native-state-pinned runner for `stream_int8.tflite`.
 *
 * Works with BOTH `stream_manifest.json` (`out_04_state_00..out_83_state_79`) and upstream ONNX `models-v6.json`
 * (`state_out_0..79`) without modifying `@tilawa/core`.
 */
private class LiteRtStreamRunner(
    private val interpreter: Interpreter,
    private val sigKey: String,
) : ModelRunner {
    private val nStates = 80
    private val stateInNames = Array(nStates) { "state_in_$it" }
    private val stateOutTflNames: Array<String>
    private val headTflNames: Map<String, String>
    private val stateByteSizes = IntArray(nStates)
    private val fbankBytes: Int
    private val fbankBuf: ByteBuffer
    private val headBufs: Array<ByteBuffer>
    private val headDims: Array<IntArray>
    private val headJsNames = arrayOf("stream_phonemes", "vad_probs", "prosody_holds", "signal_quality")

    private val slots = LinkedHashMap<Int, StateSlot>(4, 0.75f, true)
    private var nextSlotId = 1

    private class StateSlot(
        val id: Int,
        val useLitertOutNames: Boolean,
        var bankA: Array<ByteBuffer>,
        var bankB: Array<ByteBuffer>,
        var procFrames: Int = 0,
    ) {
        val inMap = HashMap<String, Any>(81)
        val outMap = HashMap<String, Any>(84)
    }

    init {
        val outNames = interpreter.getSignatureOutputs(sigKey) ?: error("Missing signature outputs for $sigKey")
        fun findOut(suffix: String): String =
            outNames.firstOrNull { it == suffix || it.endsWith("_$suffix") }
                ?: error("Missing LiteRT output matching '$suffix' in ${outNames.take(8)}")

        headTflNames = mapOf(
            "stream_phonemes" to findOut("stream_phonemes"),
            "vad_probs" to findOut("vad_probs"),
            "prosody_holds" to findOut("prosody_holds"),
            "signal_quality" to findOut("signal_quality"),
        )
        stateOutTflNames = Array(nStates) { i ->
            val pad = "%02d".format(i)
            outNames.firstOrNull { it == "state_out_$i" || it.endsWith("_state_$pad") }
                ?: error("Missing LiteRT state output $i")
        }

        fbankBytes = interpreter.getInputTensorFromSignature("fbank", sigKey).numBytes()
        fbankBuf = ByteBuffer.allocateDirect(fbankBytes).order(ByteOrder.nativeOrder())

        for (i in 0 until nStates) {
            stateByteSizes[i] = interpreter.getInputTensorFromSignature(stateInNames[i], sigKey).numBytes()
        }

        headBufs = Array(headJsNames.size) { idx ->
            val t = interpreter.getOutputTensorFromSignature(headTflNames.getValue(headJsNames[idx]), sigKey)
            ByteBuffer.allocateDirect(t.numBytes()).order(ByteOrder.nativeOrder())
        }
        headDims = Array(headJsNames.size) { idx ->
            interpreter.getOutputTensorFromSignature(headTflNames.getValue(headJsNames[idx]), sigKey).shape()
        }
    }

    private fun allocateSlot(useLitertOutNames: Boolean): StateSlot {
        if (slots.size >= MAX_SLOTS) {
            val eldestKey = slots.keys.first()
            slots.remove(eldestKey)
        }
        val id = nextSlotId++
        val bankA = Array(nStates) { i -> ByteBuffer.allocateDirect(stateByteSizes[i]).order(ByteOrder.nativeOrder()) }
        val bankB = Array(nStates) { i -> ByteBuffer.allocateDirect(stateByteSizes[i]).order(ByteOrder.nativeOrder()) }
        return StateSlot(id, useLitertOutNames, bankA, bankB).also { slots[id] = it }
    }

    private fun zeroBank(bank: Array<ByteBuffer>) {
        for (buf in bank) {
            buf.clear()
            val n = buf.capacity()
            var off = 0
            while (off < n) {
                val step = minOf(ZERO_PAGE.size, n - off)
                buf.put(ZERO_PAGE, 0, step)
                off += step
            }
            buf.rewind()
        }
    }

    override fun run(req: JSONObject, buffers: Array<ByteBuffer>): Array<Any> {
        val feeds = req.getJSONArray("feeds")
        var fbankIdx = -1
        var state79Idx = -1
        var state4IsNhwc = false

        for (i in 0 until feeds.length()) {
            val f = feeds.getJSONObject(i)
            when (val name = f.getString("name")) {
                "fbank" -> fbankIdx = i
                "state_in_79" -> state79Idx = i
                "state_in_4" -> {
                    val d = f.getJSONArray("dims")
                    // LiteRT stream_manifest.json has NHWC [1, 15, 160]; ONNX models-v6.json has NCHW [1, 160, 30]
                    state4IsNhwc = d.length() == 3 && d.getInt(1) == 15 && d.getInt(2) == 160
                }
                else -> if (name.startsWith("state_in_")) Unit
            }
        }
        require(fbankIdx >= 0 && state79Idx >= 0) { "Stream model requires fbank and state_in_79" }

        val s79Buf = buffers[state79Idx].duplicate().order(ByteOrder.nativeOrder())
        val token: Long = when (s79Buf.remaining()) {
            8 -> s79Buf.getLong(0)
            4 -> s79Buf.getInt(0).toLong()
            else -> 0L
        }

        val slot = if (token == 0L) {
            // Fresh session or inter-ayah pause reset (`initStates()`). Reuse slot 1 when only 1 slot exists to avoid allocs.
            val reused = if (slots.size == 1 && slots.values.first().useLitertOutNames == state4IsNhwc) {
                slots.values.first().also {
                    zeroBank(it.bankA)
                    it.procFrames = 0
                }
            } else {
                allocateSlot(state4IsNhwc).also { zeroBank(it.bankA) }
            }
            reused
        } else {
            val slotId = (token ushr 32).toInt()
            slots[slotId] ?: allocateSlot(state4IsNhwc).also { zeroBank(it.bankA) }
        }

        // Copy fbank (14.4 KB) into reusable direct buffer.
        val srcFbank = buffers[fbankIdx].duplicate()
        fbankBuf.clear()
        fbankBuf.put(srcFbank)
        fbankBuf.rewind()

        // Wire ping-pong native state buffers (0 bytes copied across QuickJS JNI!).
        slot.inMap["fbank"] = fbankBuf
        for (i in 0 until nStates) {
            slot.bankA[i].rewind()
            slot.bankB[i].clear()
            slot.inMap[stateInNames[i]] = slot.bankA[i]
            slot.outMap[stateOutTflNames[i]] = slot.bankB[i]
        }
        for (idx in headJsNames.indices) {
            headBufs[idx].clear()
            slot.outMap[headTflNames.getValue(headJsNames[idx])] = headBufs[idx]
        }

        interpreter.runSignature(slot.inMap, slot.outMap, sigKey)

        // Swap ping-pong banks in O(1): bankB becomes the next chunk's input states!
        val tmp = slot.bankA
        slot.bankA = slot.bankB
        slot.bankB = tmp
        slot.bankA[nStates - 1].rewind()
        slot.procFrames = slot.bankA[nStates - 1].getInt(0)

        // Pack 4 real head outputs (1,888 bytes total) + 79 tiny 4-byte placeholders + 8-byte int64 token.
        val meta = JSONArray()
        val out = ArrayList<Any>(1 + headJsNames.size + nStates)
        out.add("")
        for (idx in headJsNames.indices) {
            val buf = headBufs[idx]
            buf.rewind()
            val bytes = ByteArray(buf.capacity())
            buf.get(bytes)
            meta.put(
                JSONObject()
                    .put("name", headJsNames[idx])
                    .put("type", "float32")
                    .put("dims", JSONArray(headDims[idx])),
            )
            out.add(bytes)
        }

        val stateJsNames = if (slot.useLitertOutNames) LITERT_STATE_OUT_NAMES else ONNX_STATE_OUT_NAMES
        for (i in 0 until nStates - 1) {
            meta.put(
                JSONObject()
                    .put("name", stateJsNames[i])
                    .put("type", "float32")
                    .put("dims", PLACEHOLDER_DIMS),
            )
            out.add(PLACEHOLDER_F32)
        }
        val nextToken = (slot.id.toLong() shl 32) or (slot.procFrames.toLong() and 0xFFFFFFFFL)
        val tokenBytes = ByteArray(8)
        ByteBuffer.wrap(tokenBytes).order(ByteOrder.nativeOrder()).putLong(nextToken)
        meta.put(
            JSONObject()
                .put("name", stateJsNames[nStates - 1])
                .put("type", "int64")
                .put("dims", PLACEHOLDER_DIMS),
        )
        out.add(tokenBytes)

        out[0] = meta.toString()
        return out.toTypedArray()
    }

    override fun close() {
        slots.clear()
        interpreter.close()
    }

    companion object {
        private const val MAX_SLOTS = 4
        private val ZERO_PAGE = ByteArray(4096)
        private val PLACEHOLDER_F32 = ByteArray(4)
        private val PLACEHOLDER_DIMS = JSONArray(intArrayOf(1))
        private val ONNX_STATE_OUT_NAMES = Array(80) { "state_out_$it" }
        private val LITERT_STATE_OUT_NAMES = Array(80) { "out_%02d_state_%02d".format(it + 4, it) }
    }
}

/**
 * Multi-bucket LiteRT runner for `verifier_multi4_int8.tflite` (`verify_100`, `verify_200`, `verify_400`, `verify_600`)
 * or single-signature `verifier_200_int8.tflite`.
 *
 * Accepts variable-length `feats_83: [1, T, 83]` (`float32`) + `lengths_10ms: [1]` (`int64`), pads to the smallest
 * matching bucket `B >= T`, runs XNNPACK, slices the 3 output heads to exact `outLen = lengths_20ms`, and converts
 * `lengths_20ms` back to `int64`.
 */
private class LiteRtVerifierRunner(
    private val interpreter: Interpreter,
    sigKeys: Array<String>,
) : ModelRunner {
    private class Bucket(
        val maxFrames10ms: Int,
        val sigKey: String,
        val featDim: Int,
        val vocabSize: Int,
        val holdsDim: Int,
        val qualityDim: Int,
    ) {
        val featsBuf: ByteBuffer = ByteBuffer.allocateDirect(maxFrames10ms * featDim * 4).order(ByteOrder.nativeOrder())
        val lenInBuf: ByteBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())
        val maxFrames20ms = (maxFrames10ms + 1) / 2
        val phonemesBuf: ByteBuffer = ByteBuffer.allocateDirect(maxFrames20ms * vocabSize * 4).order(ByteOrder.nativeOrder())
        val holdsBuf: ByteBuffer = ByteBuffer.allocateDirect(maxFrames20ms * holdsDim * 4).order(ByteOrder.nativeOrder())
        val qualityBuf: ByteBuffer = ByteBuffer.allocateDirect(maxFrames20ms * qualityDim * 4).order(ByteOrder.nativeOrder())
        val lenOutBuf: ByteBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())

        val inMap: Map<String, Any> = mapOf("feats_83" to featsBuf, "lengths_10ms" to lenInBuf)
        val outMap: Map<String, Any> = mapOf(
            "verifier_phonemes" to phonemesBuf,
            "verifier_holds" to holdsBuf,
            "verifier_quality" to qualityBuf,
            "lengths_20ms" to lenOutBuf,
        )
    }

    private val bucketSpecs: List<Pair<Int, String>>
    private val buckets = HashMap<Int, Bucket>()

    init {
        val list = ArrayList<Pair<Int, String>>(sigKeys.size)
        for (sk in sigKeys) {
            val shape = interpreter.getInputTensorFromSignature("feats_83", sk).shape()
            require(shape.size == 3 && shape[0] == 1) { "Unexpected verifier feats_83 shape ${shape.contentToString()} for $sk" }
            list.add(shape[1] to sk)
        }
        list.sortBy { it.first }
        bucketSpecs = list
    }

    private fun bucketFor(frames10ms: Int): Bucket {
        val chosen = bucketSpecs.firstOrNull { it.first >= frames10ms } ?: bucketSpecs.last()
        return buckets.getOrPut(chosen.first) {
            val sk = chosen.second
            val featShape = interpreter.getInputTensorFromSignature("feats_83", sk).shape()
            val phShape = interpreter.getOutputTensorFromSignature("verifier_phonemes", sk).shape()
            val hShape = interpreter.getOutputTensorFromSignature("verifier_holds", sk).shape()
            val qShape = interpreter.getOutputTensorFromSignature("verifier_quality", sk).shape()
            val lenType = interpreter.getInputTensorFromSignature("lengths_10ms", sk).dataType()
            require(lenType == DataType.INT32) { "Expected INT32 lengths_10ms in LiteRT verifier, got $lenType" }
            Bucket(
                maxFrames10ms = featShape[1],
                sigKey = sk,
                featDim = featShape[2],
                vocabSize = phShape[2],
                holdsDim = hShape[2],
                qualityDim = qShape[2],
            )
        }
    }

    override fun run(req: JSONObject, buffers: Array<ByteBuffer>): Array<Any> {
        val feeds = req.getJSONArray("feeds")
        var featsIdx = -1
        var lensIdx = -1
        var feedFrames = 0
        for (i in 0 until feeds.length()) {
            val f = feeds.getJSONObject(i)
            when (f.getString("name")) {
                "feats_83" -> {
                    featsIdx = i
                    feedFrames = f.getJSONArray("dims").getInt(1)
                }
                "lengths_10ms" -> lensIdx = i
            }
        }
        require(featsIdx >= 0 && lensIdx >= 0) { "Verifier requires feats_83 and lengths_10ms" }

        val lenBuf = buffers[lensIdx].duplicate().order(ByteOrder.nativeOrder())
        val rawLen = when (lenBuf.remaining()) {
            8 -> lenBuf.getLong(0).toInt()
            4 -> lenBuf.getInt(0)
            else -> feedFrames
        }
        val maxSupported = bucketSpecs.last().first
        val tReal = rawLen.coerceIn(1, maxSupported)
        val bucket = bucketFor(tReal)

        // Copy up to bucket.maxFrames10ms frames and zero-pad the tail.
        val copyFrames = minOf(feedFrames, bucket.maxFrames10ms)
        val copyBytes = copyFrames * bucket.featDim * 4
        val src = buffers[featsIdx].duplicate()
        src.limit(src.position() + copyBytes)
        bucket.featsBuf.clear()
        bucket.featsBuf.put(src)
        var rem = bucket.featsBuf.capacity() - copyBytes
        while (rem > 0) {
            val step = minOf(ZERO_PAGE.size, rem)
            bucket.featsBuf.put(ZERO_PAGE, 0, step)
            rem -= step
        }
        bucket.featsBuf.rewind()

        bucket.lenInBuf.clear()
        bucket.lenInBuf.putInt(tReal)
        bucket.lenInBuf.rewind()

        bucket.phonemesBuf.clear()
        bucket.holdsBuf.clear()
        bucket.qualityBuf.clear()
        bucket.lenOutBuf.clear()

        interpreter.runSignature(bucket.inMap, bucket.outMap, bucket.sigKey)

        bucket.lenOutBuf.rewind()
        val outLen = bucket.lenOutBuf.getInt(0).coerceIn(0, bucket.maxFrames20ms)

        fun sliceOut(buf: ByteBuffer, dim: Int): ByteArray {
            buf.rewind()
            val bytes = ByteArray(outLen * dim * 4)
            buf.get(bytes)
            return bytes
        }

        val lenOut64 = ByteArray(8)
        ByteBuffer.wrap(lenOut64).order(ByteOrder.nativeOrder()).putLong(outLen.toLong())

        val meta = JSONArray()
            .put(JSONObject().put("name", "verifier_phonemes").put("type", "float32").put("dims", JSONArray(intArrayOf(1, outLen, bucket.vocabSize))))
            .put(JSONObject().put("name", "verifier_holds").put("type", "float32").put("dims", JSONArray(intArrayOf(1, outLen, bucket.holdsDim))))
            .put(JSONObject().put("name", "verifier_quality").put("type", "float32").put("dims", JSONArray(intArrayOf(1, outLen, bucket.qualityDim))))
            .put(JSONObject().put("name", "lengths_20ms").put("type", "int64").put("dims", JSONArray(intArrayOf(1))))

        return arrayOf(
            meta.toString(),
            sliceOut(bucket.phonemesBuf, bucket.vocabSize),
            sliceOut(bucket.holdsBuf, bucket.holdsDim),
            sliceOut(bucket.qualityBuf, bucket.qualityDim),
            lenOut64,
        )
    }

    override fun close() {
        buckets.clear()
        interpreter.close()
    }

    companion object {
        private val ZERO_PAGE = ByteArray(4096)
    }
}
