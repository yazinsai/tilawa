package dev.tilawa

import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.UUID
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.json.JSONObject

/** What the reader agreed to, in your app's own consent screen (docs/reporting.md, Consent). Reports need `send = true`. */
data class ReportConsent(
    /** Which policy text the reader saw, and its version. */
    val policy: String,
    val version: String,
    /** The reader agreed to send this report. Required. */
    val send: Boolean,
    /** The reader agreed to model training and testing. */
    val training: Boolean = false,
    /** The reader agreed to publication in a public dataset. */
    val publicDataset: Boolean = false,
) {
    internal fun toJson() = JSONObject().put("policy", policy).put("version", version).put("send", send)
        .put("training", training).put("publicDataset", publicDataset)
}

/** What the reader is reporting (docs/reporting.md, The artifact). */
enum class IncidentKind(val json: String) {
    Warning("warning"), FalseWarning("false_warning"), MissedMistake("missed_mistake"), WrongPosition("wrong_position"),
    Stumble("stumble"), UnflaggedSample("unflagged_sample"), Other("other"),
}

/** What the reader said about the moment. [note] and [text] are at most 2000 characters. */
data class ReportClaim(val answer: Answer? = null, val question: String? = null, val note: String? = null, val text: String? = null) {
    enum class Answer { Yes, No, Unsure, Skipped }

    internal fun toJson() = JSONObject().put("answer", answer?.name?.lowercase() ?: JSONObject.NULL)
        .putOpt("question", question).putOpt("note", note).putOpt("text", text)
}

/**
 * One report's files: [json] (`report.json`) and [wav] (`audio.wav`, PCM16 mono 16 kHz). Build one from saved files to
 * send it later; throws [TilawaException] (`ReportValidationError`) when [json] has no `reportId` or `consent`.
 */
class TilawaReport(val json: String, val wav: ByteArray) {
    val reportId: String
    val consent: ReportConsent

    init {
        val o = runCatching { JSONObject(json) }.getOrNull()
        val c = o?.optJSONObject("consent")
        val id = o?.opt("reportId")
        if (id !is String || c == null || c.opt("policy") !is String || c.opt("version") !is String)
            throw TilawaException("ReportValidationError", "report.json needs a reportId and a consent")
        reportId = id
        consent = ReportConsent(c.getString("policy"), c.getString("version"), c.opt("send") == true, c.opt("training") == true, c.opt("publicDataset") == true)
    }
}

/** The server's answer to [Tilawa.sendReport]. Show [deleteToken] to the reader once: it deletes the report. */
data class ReportReceipt(val reportId: String, val receivedAt: String?, val deleteToken: String?, val duplicate: Boolean, val status: Int)

/** Keeps a session's recent audio in memory and builds reports from it. From [TilawaSession.startRecording]. */
class TilawaRecorder internal constructor(private val engine: Engine, private val id: String) {
    /**
     * Cuts a clip around the moment, 10 s before to 5 s after, and returns it with what the engine showed. The moment is
     * [atMs] on the session clock, else the checker event [eventId]'s time, else now. Waits for the 5 s after it, or for the
     * session to end. Throws [TilawaException] (`ConsentError`) without consent, here or in [TilawaSession.startRecording].
     */
    suspend fun report(kind: IncidentKind, eventId: String? = null, atMs: Double? = null, claim: ReportClaim = ReportClaim(), consent: ReportConsent? = null): TilawaReport {
        val input = JSONObject().put("kind", kind.json).putOpt("eventId", eventId).putOpt("atMs", atMs).put("claim", claim.toJson()).putOpt("consent", consent?.toJson())
        val reply = engine.request("report", JSONObject().put("recorder", id).put("input", input))
        return TilawaReport(reply.lines[0], reply.bytes!!)
    }

    /** Drops every retained sample. Pending reports fail. Idempotent. */
    fun dispose() = engine.post("disposeRecorder", JSONObject().put("recorder", id))
}

/** [Tilawa.sendReport]: a multipart POST of the report's two files, as `@tilawa/core/report`'s `sendReport`. */
internal suspend fun upload(report: TilawaReport, endpoint: String, headers: Map<String, String>, retries: Int, backoffMs: Long): ReportReceipt {
    if (!report.consent.send) throw TilawaException("ConsentError", "Reporting needs consent with send: true")
    require(endpoint.isNotEmpty()) { "sendReport: endpoint must be a URL" }
    val boundary = "tilawa-${UUID.randomUUID()}"
    val body = java.io.ByteArrayOutputStream().apply {
        fun part(name: String, file: String, type: String, bytes: ByteArray) {
            write("--$boundary\r\nContent-Disposition: form-data; name=\"$name\"; filename=\"$file\"\r\nContent-Type: $type\r\n\r\n".toByteArray())
            write(bytes)
            write("\r\n".toByteArray())
        }
        part("report", "report.json", "application/json", report.json.toByteArray())
        part("audio", "audio.wav", "audio/wav", report.wav)
        write("--$boundary--\r\n".toByteArray())
    }.toByteArray()

    var last = TilawaException("ReportSendError", "Report upload failed")
    for (attempt in 0..maxOf(0, retries)) {
        if (attempt > 0) delay(backoffMs shl (attempt - 1))
        val (status, text) = try {
            withContext(Dispatchers.IO) {
                val conn = URL(endpoint).openConnection() as HttpURLConnection
                try {
                    conn.requestMethod = "POST"
                    conn.connectTimeout = 30_000
                    conn.readTimeout = 30_000
                    conn.doOutput = true
                    conn.setFixedLengthStreamingMode(body.size)
                    headers.forEach { (k, v) -> conn.setRequestProperty(k, v) }
                    conn.setRequestProperty("Content-Type", "multipart/form-data; boundary=$boundary")
                    conn.outputStream.use { it.write(body) }
                    val status = conn.responseCode
                    status to ((if (status < 400) conn.inputStream else conn.errorStream)?.use { it.readBytes().decodeToString() } ?: "")
                } finally {
                    conn.disconnect()
                }
            }
        } catch (e: IOException) {
            last = TilawaException("ReportSendError", "Network error sending report: $e")
            continue
        }
        if (status in 200..299) return receipt(report.reportId, status, text)
        last = TilawaException("ReportSendError", "Report upload failed with HTTP $status: $text", status.toString())
        if (status != 429 && status < 500) throw last
    }
    throw last
}

private fun receipt(reportId: String, status: Int, text: String): ReportReceipt {
    val body = runCatching { JSONObject(text) }.getOrElse { JSONObject() }
    val id = body.opt("reportId")
    if (id is String && id != reportId) throw TilawaException("ReportSendError", "The server acknowledged report $id, not $reportId", status.toString())
    return ReportReceipt(reportId, body.opt("receivedAt") as? String, body.opt("deleteToken") as? String, status == 200 || body.opt("duplicate") == true, status)
}
