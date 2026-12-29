package dev.tilawa

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamStateBanksTest {
    private val states = StreamStateBanks(intArrayOf(8, 4))

    private fun chunk(id: String, frames: Long, liteRt: Boolean = false) =
        states.forChunk(id, ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putLong(0, frames), liteRt)

    private fun StreamStateBanks.Banks.advance(value: Long, frames: Int) {
        output.first().putLong(0, value)
        output.last().putInt(0, frames)
        assertEquals(frames.toLong(), swap())
    }

    @Test fun sixListenersAtTheSameFrameKeepTheirOwnHistoryAcrossSwaps() {
        for (i in 1..6) {
            val banks = chunk("listener$i", 0, liteRt = i % 2 == 0)
            assertEquals(0L, banks.input.first().getLong(0))
            val written = banks.output.first()
            assertTrue(written.isDirect)
            banks.advance(100L + i, 8)
            assertSame(written, banks.input.first())
        }
        for (i in 1..6) {
            val banks = chunk("listener$i", 8)
            assertEquals(i % 2 == 0, banks.useLiteRtNames)
            assertEquals(100L + i, banks.input.first().getLong(0))
            banks.advance(200L + i, 16)
        }
        for (i in 6 downTo 1) {
            assertEquals(200L + i, chunk("listener$i", 16).input.first().getLong(0))
        }
    }

    @Test fun pauseAndEndOnlyAffectTheNamedListener() {
        val a = chunk("a", 0, liteRt = true)
        a.advance(11, 8)
        chunk("b", 0).advance(22, 8)
        val zero32 = ByteBuffer.allocate(4)
        val reset = states.forChunk("a", zero32, useLiteRtNames = true)
        assertSame(a, reset)
        assertEquals(0L, reset.input.first().getLong(0))
        assertEquals(0, reset.input.last().getInt(0))
        reset.advance(33, 8)
        assertEquals(22L, chunk("b", 8).input.first().getLong(0))

        states.endSession("b")
        assertThrows(IllegalStateException::class.java) { chunk("b", 8) }
        assertEquals(0L, chunk("b", 0).input.first().getLong(0))
        assertEquals(33L, chunk("a", 8).input.first().getLong(0))
        states.clear()
        assertNotSame(a, chunk("a", 0))
    }
}
