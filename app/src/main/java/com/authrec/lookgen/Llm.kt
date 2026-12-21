package com.authrec.lookgen

import android.content.Context
import com.authrec.color.LookParams
import org.json.JSONObject
import java.io.File

/**
 * Text → look with Gemma 4 E2B on the CPU (llama.cpp, cpp/lookgen/). The fixed part of the prompt
 * (system prompt and examples, assets/lookgen/prompt.json from tools/lookgen/export_android.py)
 * is evaluated once in [load] (and kept in a state file, so later loads skip it); each [describe]
 * only adds the user's words and samples JSON under a grammar, so the answer always parses.
 * Not thread-safe: one caller at a time; a [Progress] is read and cancelled from any thread.
 */
class Llm private constructor(private var handle: Long, private val prompt: Prompt) {

    /** The look and the dials, which the look itself doesn't carry. */
    data class Result(val params: LookParams, val texture: Int, val clarity: Int, val dehaze: Int, val grain: Int,
                      val json: String, val stats: Stats)

    data class Stats(val loadMs: Long, val prefixTokens: Long, val prefixMs: Long, val promptTokens: Long,
                     val promptMs: Long, val genTokens: Long, val genMs: Long, val forcedTokens: Long, val steps: Long) {
        override fun toString() = ("load %.1f s (prompt %d tokens in %.1f s); this one: %d + %d tokens in %d steps, " +
            "%.1f s").format(loadMs / 1e3, prefixTokens, prefixMs / 1e3, promptTokens, genTokens, steps,
            (promptMs + genMs) / 1e3)
    }

    class Prompt(val prefix: String, val suffix: String, val grammar: String, val bands: List<String>,
                 val keys: Array<String>, val entryKeys: Array<String>) {
        companion object {
            fun read(context: Context): Prompt {
                val j = JSONObject(context.assets.open("lookgen/prompt.json").bufferedReader().readText())
                fun list(k: String) = j.getJSONArray(k).let { a -> Array(a.length()) { a.getString(it) } }
                return Prompt(j.getString("prefix"), j.getString("suffix"), j.getString("grammar"), list("bands").toList(),
                    list("keys"), list("entryKeys"))
            }
        }
    }

    /**
     * [fastKeys]: feed the keys the grammar forces in one step each instead of a token at a time.
     * About 1.5× faster on the Mac, but ~4 points fewer desk checks passed over three seeds (the
     * batched path computes slightly different numbers): off by default.
     *
     * [take] 1 is the model's surest answer, the same every time for the same words. Later takes
     * use their own seed and a higher temperature: at the first take's 0.2 another seed mostly
     * gave a look that couldn't be told apart (tools/lookgen/DESIGN.md, section 6).
     */
    fun describe(words: String, progress: Progress? = null, take: Int = 1, fastKeys: Boolean = false): Result {
        check(handle != 0L) { "closed" }
        // The words go into the model's chat turn as they are: strip the turn markers so typed text
        // can't end the turn early.
        val clean = words.replace("<|turn>", "").replace("<turn|>", "").trim().take(300)
        val none = emptyArray<String>()
        val json = cancellable { nativeGenerate(handle, prompt.suffix.replace("{prompt}", clean), prompt.grammar,
            if (fastKeys) prompt.keys else none, if (fastKeys) prompt.entryKeys else none, 400, if (take <= 1) 0.2f else 0.8f, take, progress?.handle ?: 0L) }
        return parse(json, prompt.bands, stats())
    }

    fun stats(): Stats = nativeStats(handle).let { Stats(it[0], it[1], it[2], it[3], it[4], it[5], it[6], it[7], it[8]) }

    fun close() {
        if (handle != 0L) nativeFree(handle)
        handle = 0L
    }

    /**
     * What a [load] or [describe] is doing, for a progress bar, and its cancel: the call then
     * throws [Cancelled] (within a second or two). Reusable; [close] it when done.
     */
    class Progress {
        internal var handle = nativeProgressNew()
            private set

        enum class Stage { IDLE, LOADING, READING_PROMPT, READING_WORDS, WRITING }

        /** [done] of [total]: per mille of the file (LOADING), tokens (READING_*), tokens written so far of at most [total] (WRITING). */
        data class State(val stage: Stage, val done: Int, val total: Int, val fromState: Boolean)

        fun read(): State = nativeProgressRead(handle).let { State(Stage.entries[it[0]], it[1], it[2], it[3] != 0) }
        /** The answer so far (WRITING). */
        fun text(): String = nativeProgressText(handle)
        fun cancel() = nativeProgressCancel(handle)
        fun close() {
            if (handle != 0L) nativeProgressFree(handle)
            handle = 0L
        }
    }

    class Cancelled : java.io.IOException("cancelled")

    companion object {
        init { System.loadLibrary("authrec_lookgen") }

        /**
         * Big cores only would be 4 on most phones; more threads than big cores slows decoding.
         * [state]: where the evaluated prompt is kept between loads (~15 MB); used only when it
         * was made from the same tokens.
         * The context holds the prompt (1,718 tokens), 300 characters of words and an answer of up to 400.
         */
        fun load(model: File, prompt: Prompt, state: File? = null, progress: Progress? = null, threads: Int = 4): Llm =
            Llm(cancellable { nativeLoad(model.absolutePath, prompt.prefix, threads, 2560, state?.absolutePath ?: "", progress?.handle ?: 0L) }, prompt)

        /** The native side says "cancelled" in an IOException. */
        private inline fun <T> cancellable(f: () -> T): T = try {
            f()
        } catch (e: java.io.IOException) {
            throw if (e.message == "cancelled") Cancelled() else e
        }

        private fun f(j: JSONObject, k: String, lo: Float, hi: Float, def: Float) =
            j.optDouble(k, def.toDouble()).toFloat().coerceIn(lo, hi)

        /** The model's JSON → look, clamped into the editor's ranges (the grammar fixes the form, not the range). */
        fun parse(json: String, bands: List<String>, stats: Stats): Result {
            val j = JSONObject(json)
            val hue = MutableList(8) { 0f }; val sat = MutableList(8) { 0f }; val lum = MutableList(8) { 0f }
            j.optJSONArray("mixer")?.let { a ->
                for (i in 0 until a.length()) {
                    val e = a.getJSONObject(i)
                    val b = bands.indexOf(e.optString("band")).takeIf { it >= 0 } ?: continue
                    hue[b] = f(e, "hue", -30f, 30f, 0f); sat[b] = f(e, "sat", -1f, 1f, 0f); lum[b] = f(e, "lum", -1f, 1f, 0f)
                }
            }
            val p = LookParams(
                exposure = f(j, "exposure", -2f, 2f, 0f), contrast = f(j, "contrast", -1f, 1f, 0f),
                highlights = f(j, "highlights", -1f, 1f, 0f), shadows = f(j, "shadows", -1f, 1f, 0f),
                fade = f(j, "fade", 0f, 1f, 0f), temperature = f(j, "temperature", -1f, 1f, 0f),
                tint = f(j, "tint", -1f, 1f, 0f), saturation = f(j, "saturation", 0f, 2f, 1f),
                vibrance = f(j, "vibrance", -1f, 1f, 0f),
                shadowHue = (j.optDouble("shadowHue", 210.0).toFloat() % 360f + 360f) % 360f,
                shadowTint = f(j, "shadowTint", 0f, 1f, 0f),
                highlightHue = (j.optDouble("highlightHue", 40.0).toFloat() % 360f + 360f) % 360f,
                highlightTint = f(j, "highlightTint", 0f, 1f, 0f),
                mono = j.optBoolean("mono", false), mixHue = hue, mixSat = sat, mixLum = lum,
            )
            fun dial(k: String, lo: Int) = j.optInt(k, 0).coerceIn(lo, 100)
            // The model answers with `haze` (+ = haze and glow), the opposite of the app's dial: asked for a
            // Dehaze below 0, it gave "dreamy, bloomy" +50.
            return Result(p, dial("texture", -100), dial("clarity", -100), -dial("haze", -100), dial("grain", 0), json, stats)
        }

        @JvmStatic private external fun nativeLoad(path: String, prefix: String, threads: Int, ctx: Int, state: String, progress: Long): Long
        @JvmStatic private external fun nativeGenerate(h: Long, prompt: String, grammar: String, keys: Array<String>,
                                                       entryKeys: Array<String>, maxTokens: Int, temp: Float,
                                                       seed: Int, progress: Long): String
        @JvmStatic private external fun nativeProgressNew(): Long
        @JvmStatic private external fun nativeProgressFree(p: Long)
        @JvmStatic private external fun nativeProgressCancel(p: Long)
        @JvmStatic private external fun nativeProgressRead(p: Long): IntArray
        @JvmStatic private external fun nativeProgressText(p: Long): String
        @JvmStatic private external fun nativeStats(h: Long): LongArray
        @JvmStatic private external fun nativeFree(h: Long)
    }
}
