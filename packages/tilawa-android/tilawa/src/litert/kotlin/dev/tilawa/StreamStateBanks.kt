package dev.tilawa

import java.nio.ByteBuffer
import java.nio.ByteOrder

/** One pair of direct state banks per live listener, accessed on the engine thread. */
internal class StreamStateBanks(private val sizes: IntArray) {
    private val sessions = mutableMapOf<String, Banks>()

    class Banks(sizes: IntArray, val useLiteRtNames: Boolean) {
        var input = allocate(sizes)
            private set
        var output = allocate(sizes)
            private set
        val inMap = HashMap<String, Any>(sizes.size + 1)
        val outMap = HashMap<String, Any>(sizes.size + 4)

        fun swap(): Long {
            val previous = input
            input = output
            output = previous
            return frames(input.last())
        }

        private fun allocate(sizes: IntArray) = Array(sizes.size) {
            ByteBuffer.allocateDirect(sizes[it]).order(ByteOrder.nativeOrder())
        }
    }

    fun forChunk(id: String, counter: ByteBuffer, useLiteRtNames: Boolean): Banks {
        val count = frames(counter.slice().order(ByteOrder.nativeOrder()))
        val banks = sessions[id]
        if (count != 0L) {
            check(banks != null && frames(banks.input.last()) == count) { "Missing or stale stream state" }
            return banks
        }
        // initStates() restores the full manifest shapes. On other chunks JS only has placeholders.
        if (banks == null) return Banks(sizes, useLiteRtNames).also { sessions[id] = it }

        // Inter-ayah pause. Only the input needs clearing: inference overwrites every output.
        for (buf in banks.input) {
            buf.clear()
            while (buf.hasRemaining()) buf.put(ZERO_PAGE, 0, minOf(buf.remaining(), ZERO_PAGE.size))
            buf.rewind()
        }
        return banks
    }

    fun endSession(id: String) {
        sessions.remove(id)
    }

    fun clear() = sessions.clear()

    private companion object {
        val ZERO_PAGE = ByteArray(4096)

        fun frames(buf: ByteBuffer): Long = when (buf.capacity()) {
            4 -> buf.getInt(0).toLong()
            8 -> buf.getLong(0)
            else -> error("Expected an int32 or int64 frame count in state_in_79")
        }
    }
}
