package com.authrec.lookgen

import android.content.Context
import com.authrec.color.LookParams
import org.json.JSONObject
import java.io.File

/**
 * Text → look with Gemma 4 E2B on the CPU (llama.cpp, cpp/lookgen/). The fixed part of the prompt
 * (system prompt and examples, assets/lookgen/prompt.json from tools/lookgen/export_android.py)
 * is evaluated once in [load]; each [describe] only adds the user's words and samples JSON under
 * a grammar, so the answer always parses. Not thread-safe: one caller at a time.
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
     */
    fun describe(words: String, seed: Int = 1, fastKeys: Boolean = false): Result {
        check(handle != 0L) { "closed" }
        // The words go into the model's chat turn as they are: strip the turn markers so typed text
        // can't end the turn early.
        val clean = words.replace("<|turn>", "").replace("<turn|>", "").trim().take(300)
        val none = emptyArray<String>()
        val json = nativeGenerate(handle, prompt.suffix.replace("{prompt}", clean), prompt.grammar,
            if (fastKeys) prompt.keys else none, if (fastKeys) prompt.entryKeys else none, 400, 0.2f, seed)
        return parse(json, prompt.bands, stats())
    }

    fun cancel() { if (handle != 0L) nativeCancel(handle) }

    fun stats(): Stats = nativeStats(handle).let { Stats(it[0], it[1], it[2], it[3], it[4], it[5], it[6], it[7], it[8]) }

    fun close() {
        if (handle != 0L) nativeFree(handle)
        handle = 0L
    }

    companion object {
        init { System.loadLibrary("authrec_lookgen") }

        /** Big cores only would be 4 on most phones; more threads than big cores slows decoding. */
        fun load(model: File, prompt: Prompt, threads: Int = 4): Llm =
            Llm(nativeLoad(model.absolutePath, prompt.prefix, threads, 2048), prompt)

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
            return Result(p, dial("texture", -100), dial("clarity", -100), dial("dehaze", -100), dial("grain", 0), json, stats)
        }

        @JvmStatic private external fun nativeLoad(path: String, prefix: String, threads: Int, ctx: Int): Long
        @JvmStatic private external fun nativeGenerate(h: Long, prompt: String, grammar: String, keys: Array<String>,
                                                       entryKeys: Array<String>, maxTokens: Int, temp: Float,
                                                       seed: Int): String
        @JvmStatic private external fun nativeCancel(h: Long)
        @JvmStatic private external fun nativeStats(h: Long): LongArray
        @JvmStatic private external fun nativeFree(h: Long)
    }
}
