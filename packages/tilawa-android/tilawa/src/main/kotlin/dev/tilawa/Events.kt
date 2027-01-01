package dev.tilawa

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject

/** `{ surah, ayah, word }`, all 1-based. `word` indexes the ayah's words as the reference lists them (Uthmani text). */
data class WordRef(val surah: Int, val ayah: Int, val word: Int)

/**
 * An engine event, schema v1 (docs/api.md, Events). [json] is the event exactly as the engine serialised it, with every
 * field, including ones this SDK version doesn't type: forward it as is (a Flutter event channel) or read new fields from
 * it. Event types this version doesn't know arrive as [Other].
 */
sealed interface TilawaEvent {
    val type: String
    val json: String

    /** Sent first to every collector: what this model checks. */
    data class Capabilities(
        val modelVersion: String,
        val modelRelease: String?,
        val referenceVersion: String,
        val supported: List<String>,
        val unsupported: List<String>,
        val sdkVersion: String?,
        val modelSha256: String?,
        val tier: String?,
        val backend: String?,
        override val json: String,
    ) : TilawaEvent {
        override val type get() = "capabilities"
    }

    /** Where the reader is. `state`: `acquiring`, `locked`, `ambiguous` or `lost`. */
    data class Position(
        val timeMs: Long,
        val referenceVersion: String,
        val state: String,
        /** Memorization: the passage word the reader should be on. Null in free recitation. */
        val expected: WordRef?,
        /** Candidate places, best first. */
        val observed: List<Candidate>,
        val hold: String?,
        val relocated: Pair<WordRef, WordRef>?,
        val spanHold: Boolean,
        val withdrawn: List<WordRef>,
        val hypotheses: List<Candidate>,
        override val json: String,
        /** Memorization: the reader left their place, and this is the word heard there. [observed] stays at the place left. */
        val away: WordRef? = null,
    ) : TilawaEvent {
        override val type get() = "position"
    }

    /**
     * A possible mistake, keyed by [id]. Show it once `confirmed` (or `suspected` with [due]), and take it down if the same
     * id later ends `resolved` or `uncertain`.
     */
    data class Checker(
        val id: String,
        val timeMs: Long,
        val state: String,
        val errorClass: String,
        val location: WordRef,
        val expected: String?,
        val observed: String?,
        val confidence: Double,
        val occurrence: Int?,
        val due: Boolean,
        override val json: String,
    ) : TilawaEvent {
        override val type get() = "checker"
    }

    /** An event type this SDK version doesn't know (a later engine's). */
    data class Other(override val type: String, override val json: String) : TilawaEvent

    /** A candidate place: [word] is the most recently recited word, the span the words its evidence covers. */
    data class Candidate(val word: WordRef, val spanStart: WordRef, val spanEnd: WordRef, val confidence: Double, val cost: Double, val per: Double, val prefix: String?)

    companion object {
        /**
         * Decodes one event; fields it doesn't know are ignored (they stay in [json]). An event that doesn't decode (a later
         * engine changed a known type's shape) arrives as [Other], as does one without a type (type `""`).
         */
        fun parse(json: String): TilawaEvent {
            val o = try { JSONObject(json) } catch (_: JSONException) { return Other("", json) }
            val type = o.optString("type")
            return try { decode(type, o, json) } catch (_: JSONException) { Other(type, json) }
        }

        private fun decode(type: String, o: JSONObject, json: String): TilawaEvent =
            when (type) {
                "capabilities" -> Capabilities(
                    o.getString("modelVersion"), o.str("modelRelease"), o.getString("referenceVersion"),
                    o.getJSONArray("supported").strings(), o.getJSONArray("unsupported").strings(),
                    o.str("sdkVersion"), o.str("modelSha256"), o.str("tier"), o.str("backend"), json,
                )
                "position" -> Position(
                    o.getLong("timeMs"), o.getString("referenceVersion"), o.getString("state"), o.optJSONObject("expected")?.word(),
                    o.getJSONArray("observed").candidates(), o.str("hold"),
                    o.optJSONObject("relocated")?.let { it.getJSONObject("from").word() to it.getJSONObject("to").word() },
                    o.optBoolean("spanHold"), o.optJSONArray("withdrawn")?.let { a -> List(a.length()) { a.getJSONObject(it).word() } } ?: emptyList(),
                    o.optJSONArray("hypotheses")?.candidates() ?: emptyList(), json, o.optJSONObject("away")?.word(),
                )
                "checker" -> Checker(
                    o.getString("id"), o.getLong("timeMs"), o.getString("state"), o.getString("errorClass"), o.getJSONObject("location").word(),
                    o.str("expected"), o.str("observed"), o.getDouble("confidence"), if (o.isNull("occurrence")) null else o.getInt("occurrence"),
                    o.optBoolean("due"), json,
                )
                else -> Other(type, json)
            }

        private fun JSONObject.str(k: String) = if (isNull(k)) null else getString(k)
        private fun JSONObject.word() = WordRef(getInt("surah"), getInt("ayah"), getInt("word"))
        private fun JSONArray.strings() = List(length()) { getString(it) }
        private fun JSONArray.candidates() = List(length()) { i ->
            getJSONObject(i).run {
                val span = getJSONObject("span")
                Candidate(getJSONObject("word").word(), span.getJSONObject("start").word(), span.getJSONObject("end").word(), getDouble("confidence"), getDouble("cost"), getDouble("per"), str("prefix"))
            }
        }
    }
}
