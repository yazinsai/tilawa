package dev.tilawa

import java.io.File
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class LiteRtRegistryTest {
    @get:Rule val tmp = TemporaryFolder()

    @Test fun rejectsMissingOrOnnxManifestsBeforeDownloadingEitherModel() {
        val core = File(System.getProperty("tilawa.core")!!)
        val stream = JSONObject(File(core, "test/fixtures/tiny-v6/manifest.json").readText())
        val verifier = JSONObject(File(core, "test/fixtures/tiny-v6/verifier-manifest.json").readText())
        val bundle = File(System.getProperty("tilawa.assets")!!, "tilawa/tilawa-embedded.js").readBytes()
        fun rejected(key: String, extra: Map<String, Any> = emptyMap()) {
            val cache = tmp.newFolder()
            val options = TilawaOptions(assetBase = tmp.root.toURI().toString(), telemetry = false, extra = extra)
            val error = assertThrows(TilawaException::class.java) {
                runBlocking { Tilawa.create(bundle, cache, "dev.tilawa.test", null, options) }
            }
            assertEquals("TilawaLoadError", error.name)
            assertEquals("model", error.detail)
            assertTrue(error.message!!, error.message!!.contains(key))
            assertTrue(cache.listFiles()!!.isEmpty())
        }
        rejected("manifest")
        rejected("manifest", mapOf("manifest" to stream, "verifierManifest" to verifier))
        stream.put("file", "stream.tflite")
        rejected("verifierManifest", mapOf("manifest" to stream))
        rejected("verifierManifest", mapOf("manifest" to stream, "verifierManifest" to verifier))
    }
}
