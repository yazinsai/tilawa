package dev.tilawa

import java.io.File
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The JNI shim and the engine's call bookkeeping, without a model. Runs on the JVM and on the device, where a debug build
 * has CheckJNI on: a JNI call made with a Java exception pending, or a string in the wrong UTF-8, aborts the process there.
 */
class BridgeTest {
    private val hostCalls = mutableListOf<Pair<String, String?>>()

    private fun quickJs(host: (String, String?) -> Any? = { _, _ -> null }) = QuickJs { op, arg, _ -> hostCalls += op to arg; host(op, arg) }

    private fun QuickJs.eval(code: String) = eval(code.toByteArray(), "test.js")

    @Test fun jsErrorReachesJavaAfterThePendingJobsWhichCanCallTheHost() {
        val js = quickJs()
        val e = assertThrows(RuntimeException::class.java) {
            js.eval("Promise.resolve().then(() => __host('job', 'eval')); throw new TypeError('boom')")
        }
        assertTrue(e.message!!, e.message!!.startsWith("TypeError: boom\n"))
        js.eval("globalThis.f = (a) => { Promise.resolve().then(() => __host('job', a)); throw new Error('bad ' + a) }")
        val e2 = assertThrows(RuntimeException::class.java) { js.call("f", "call") }
        assertTrue(e2.message!!, e2.message!!.startsWith("Error: bad call\n"))
        assertEquals(listOf("job" to "eval", "job" to "call"), hostCalls)
        js.close()
    }

    @Test fun hostExceptionDuringTheDrainBecomesAJsErrorWhileTheCallsOwnErrorReachesJava() {
        val js = quickJs { op, _ -> if (op == "fail") error("host failed") else null }
        js.eval("globalThis.caught = null; globalThis.get = () => caught")
        val e = assertThrows(RuntimeException::class.java) {
            js.eval("Promise.resolve().then(() => { try { __host('fail') } catch (e) { caught = e.message } }); throw new Error('first')")
        }
        assertTrue(e.message!!, e.message!!.startsWith("Error: first\n"))
        assertEquals("java.lang.IllegalStateException: host failed", js.call("get", ""))
        js.close()
    }

    @Test fun stringsOutsideTheBmpCrossBothWaysIntact() {
        val text = "قل 😀 𝕏 🕌" // U+1F600, U+1D54F and U+1F54C: surrogate pairs in Java, 4-byte UTF-8 in QuickJS
        val js = quickJs { op, arg ->
            when (op) {
                "echo" -> "$arg|$text"
                "parts" -> arrayOf<Any>(text, byteArrayOf(1, 2, 3))
                "bytes" -> text.toByteArray()
                else -> throw IllegalArgumentException("bad $text")
            }
        }
        js.eval(
            """
            globalThis.echo = (s) => __host('echo', s + '🕋');
            globalThis.parts = () => { const r = __host('parts'); return [r[0], r[1].byteLength, __host('bytes'), [...r[0]].length].join(':') };
            globalThis.fail = () => { try { __host('fail') } catch (e) { return e.message } };
            globalThis.raise = (m) => { throw new Error(m) };
            """,
        )
        assertEquals("$text🕋|$text", js.call("echo", text))
        assertEquals("echo" to "$text🕋", hostCalls.single())
        assertEquals("$text:3:$text:${text.codePointCount(0, text.length)}", js.call("parts", ""))
        assertEquals("java.lang.IllegalArgumentException: bad $text", js.call("fail", ""))
        val e = assertThrows(RuntimeException::class.java) { js.call("raise", text) }
        assertTrue(e.message!!, e.message!!.startsWith("Error: $text\n"))
        js.close()
    }

    @Test fun closeFailsTheCallsStillWaiting() = runBlocking {
        val engine = Engine(File("unused"), null, null)
        engine.boot("globalThis.Tilawa = { create: () => new Promise(() => {}) };".toByteArray())
        // Undispatched: the call is queued on the engine thread before close is.
        val pending = async(start = CoroutineStart.UNDISPATCHED) { runCatching { engine.call("create", JSONObject().put("options", JSONObject())) } }
        engine.close()
        val e = pending.await().exceptionOrNull()
        assertTrue("$e", e is TilawaException && e.name == "SessionEndedError")
    }

    @Test fun callWhoseJsThrowsFailsAtOnce() = runBlocking {
        val engine = Engine(File("unused"), null, null)
        // A no-op setter keeps the glue from installing __tilawa: every call throws in JS before it can settle.
        engine.boot("Object.defineProperty(globalThis, '__tilawa', { get: () => () => { throw new Error('broken') }, set() {} });".toByteArray())
        val e = runCatching { engine.call("start") }.exceptionOrNull()
        assertTrue("$e", e is RuntimeException && e.message!!.startsWith("Error: broken\n"))
        engine.close()
    }
}
