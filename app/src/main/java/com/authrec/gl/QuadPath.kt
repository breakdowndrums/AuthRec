package com.authrec.gl

import android.opengl.GLES30
import android.opengl.GLES31
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

/**
 * The shorter way through the GPU without colour NR, for full-size recordings and for the viewfinder
 * between recordings: the passes of [QuadShaders] and their images. [Renderer] decides per frame
 * whether it goes this way; every other case (colour NR, 2K clips, an encoder that takes a smaller
 * frame, photos, a GPU without 16-bit fixed-point images) keeps the passes it had. GL thread, main context.
 */
internal class QuadPath(private val w: Int, private val h: Int, redOffset: Pair<Int, Int>) {

    private val redX = redOffset.first
    private val redY = redOffset.second

    /** A program and its uniforms' places, looked up once. */
    private class Program(val id: Int) {
        private val at = HashMap<String, Int>()
        operator fun get(name: String) = at.getOrPut(name) { Gl.uniform(id, name) }
    }

    /** What this path runs, in the order they're compiled ([compileNext]). */
    private enum class Pass { PREP, PREP_PLAIN, VIEWFINDER, MEASURE, DOWN, UP, LOG, VIEW, FOR_DIALS, FINISH }

    /** The programs by pass; [Pass.FOR_DIALS] apart, as it has a clip's settings written in. */
    private val programs = HashMap<Pass, Program>()
    private val forDials = HashMap<Pair<Int, Boolean>, Program>()

    private fun source(pass: Pass) = when (pass) {
        Pass.PREP -> QuadShaders.prep
        Pass.PREP_PLAIN -> QuadShaders.prepPlain
        Pass.LOG -> QuadShaders.developLog
        Pass.VIEW -> QuadShaders.developView
        Pass.VIEWFINDER -> QuadShaders.viewfinder
        Pass.MEASURE -> QuadShaders.measureQuads
        Pass.FOR_DIALS -> error("see forDials")
        Pass.DOWN -> QuadShaders.down
        Pass.UP -> QuadShaders.up
        Pass.FINISH -> QuadShaders.finish
    }

    private fun program(pass: Pass) = programs.getOrPut(pass) {
        val source = QuadShaders.forRed(source(pass), redX, redY)
        Program(if (pass in COMPUTE) Gl.computeProgram(source) else Gl.renderProgram(QuadShaders.vertex, source))
    }

    private fun forDials(curve: Int, oneTable: Boolean) = forDials.getOrPut(curve to oneTable) {
        Program(Gl.computeProgram(QuadShaders.forRed(QuadShaders.developForDials(curve, oneTable), redX, redY)))
    }

    /** Compiles one program not there yet for clips with the log [curve]; false: all are. One a viewfinder frame, so REC never waits for a shader. */
    fun compileNext(curve: Int): Boolean {
        for (pass in PASSES) if (pass != Pass.FOR_DIALS && pass !in programs) {
            program(pass)
            return true
        }
        // The look is one table but for the moment after a change to it.
        for (oneTable in booleanArrayOf(true, false)) if (curve to oneTable !in forDials) {
            forDials(curve, oneTable)
            return true
        }
        return false
    }

    // ---- The images: only while a clip (or a comparison) needs them, [release] ----

    /** The prepared RAW ([QuadShaders.prep]). */
    private var quads = 0
    /** The view packed for the dials, their pyramid, and what [QuadShaders.up] makes of it. */
    private var viewA = 0
    private var viewB = 0
    private val levels = IntArray(LEVELS)
    private val levelW = sizes(w)
    private val levelH = sizes(h)
    private var coarse = 0
    /** The viewfinder's image of the frame. */
    var small = 0
        private set
    var smallW = 0
        private set
    var smallH = 0
        private set
    private var framebuffer = 0

    /** The packing of [quads]: value × [scale] + [low] × [scale]. */
    private var scale = 1f
    private var low = 0f

    /** [make]s images, and throws when the GPU has no room for them or doesn't know their format. */
    private fun images(what: String, make: () -> Unit) {
        clearErrors()
        make()
        checkGl(what)
    }

    /** Errors from before, that nobody asked about, aren't ours. */
    private fun clearErrors() { while (GLES30.glGetError() != GLES30.GL_NO_ERROR) Unit }

    private fun checkGl(what: String) {
        val error = GLES30.glGetError()
        check(error == GLES30.GL_NO_ERROR) { "$what: GL error 0x${error.toString(16)}" }
    }

    private fun bindTarget(tex: Int, width: Int, height: Int) {
        if (framebuffer == 0) framebuffer = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }[0]
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, framebuffer)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, tex, 0)
        // All of it is drawn: without this a tile GPU loads what was there first.
        GLES30.glInvalidateFramebuffer(GLES30.GL_FRAMEBUFFER, 1, ATTACHMENT, 0)
        GLES30.glViewport(0, 0, width, height)
        GLES30.glDisable(GLES30.GL_BLEND)
        GLES30.glDisable(GLES30.GL_SCISSOR_TEST)
    }

    /**
     * The RAW in [raw] → the image of quads, with or without the pixel [fix]. Per channel (R, G_even,
     * G_odd, B): [black] ([white] in RAW counts too), the white balance [wb], and the highest gain
     * [most] in the [shading] map.
     */
    fun prep(raw: Int, shading: Int, black: FloatArray, white: Float, wb: FloatArray, most: FloatArray, fix: Boolean) {
        if (quads == 0) images("the image of quads") { quads = Gl.texture2D(GL_RGBA16, w / 2, h / 2, linear = true) }
        // The values' range: up to where the neutral clip is highest, down to what a RAW count of 0 gives.
        var top = Float.MAX_VALUE
        low = 0f
        for (c in 0..3) {
            top = minOf(top, most[c] * wb[c])
            low = maxOf(low, black[c] / maxOf(1f, white - black[c]) * most[c] * wb[c])
        }
        scale = 1f / (maxOf(top, 1e-3f) + low)
        val p = program(if (fix) Pass.PREP else Pass.PREP_PLAIN)
        bindTarget(quads, w / 2, h / 2)
        GLES30.glUseProgram(p.id)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, raw)
        Gl.bindTexture(1, GLES30.GL_TEXTURE_2D, shading)
        GLES30.glUniform4f(p["uBlack"], black[0], black[1], black[2], black[3])
        GLES30.glUniform1f(p["uWhite"], white)
        GLES30.glUniform4f(p["uWb"], wb[0], wb[1], wb[2], wb[3])
        GLES30.glUniform2f(p["uPack"], scale, low * scale)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    /** Texture, Clarity and Dehaze, −1..1. */
    class Dials(val texture: Float, val clarity: Float, val dehaze: Float)

    /**
     * What developing needs to know of colour: camera RGB → target gamut ([camToTarget], row-major),
     * the linear [gain], the log [curve], whether the look is [oneTable] ([QuadShaders.developForDials]), and
     * [view]: binds the LUT (unit 1) and sets [PipelineShaders.viewCommon]'s uniforms on a program.
     */
    class Colour(val camToTarget: DoubleArray, val gain: Float, val curve: Int, val oneTable: Boolean, val view: (Int) -> Unit)

    private fun setColour(p: Program, c: Colour, view: Boolean) {
        if (view) c.view(p.id)
        // The packing undone in the same step (the demosaic's weights add up to 1, so its offset stays what it is).
        val m = FloatArray(9) { i -> (c.camToTarget[(i % 3) * 3 + i / 3] * c.gain / scale).toFloat() } // GL: column by column
        GLES30.glUniformMatrix3fv(p["uCamToTarget"], 1, false, m, 0)
        val o = FloatArray(3) { r -> (-low * c.gain * (c.camToTarget[r * 3] + c.camToTarget[r * 3 + 1] + c.camToTarget[r * 3 + 2])).toFloat() }
        GLES30.glUniform3f(p["uCamOffset"], o[0], o[1], o[2])
        GLES30.glUniform1i(p["uCurve"], c.curve)
    }

    private fun setDials(p: Program, d: Dials) {
        GLES30.glUniform1f(p["uTexture"], d.texture)
        GLES30.glUniform1f(p["uClarity"], d.clarity)
        GLES30.glUniform1f(p["uDehaze"], d.dehaze)
        Gl.bindTexture(5, GLES30.GL_TEXTURE_2D, levels[0])
        Gl.bindTexture(6, GLES30.GL_TEXTURE_2D, levels[1])
        Gl.bindTexture(7, GLES30.GL_TEXTURE_2D, coarse)
    }

    /** With dials, before [draw]: the frame developed into the packed view and the pyramid's level 0. */
    fun developForDials(c: Colour, dials: Dials) {
        if (viewA == 0) images("the packed view") {
            viewA = Gl.texture2D(GLES30.GL_RGBA32UI, w / 2, h / 2, linear = false)
            viewB = Gl.texture2D(GLES30.GL_RGBA16F, w / 2, h / 2, linear = false)
        }
        needLevels()
        val p = forDials(c.curve, c.oneTable)
        GLES30.glUseProgram(p.id)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, quads)
        GLES31.glBindImageTexture(0, viewA, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA32UI)
        GLES31.glBindImageTexture(1, viewB, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        GLES31.glBindImageTexture(2, levels[0], 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        setColour(p, c, view = true)
        GLES30.glUniform1f(p["uDehaze"], dials.dehaze)
        GLES31.glDispatchCompute((w / 2 + 7) / 8, (h / 2 + 7) / 8, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
    }

    private fun needLevels() {
        if (coarse == 0) images("the dials' pyramid") {
            for (k in 0 until LEVELS) levels[k] = Gl.texture2D(GLES30.GL_RGBA16F, levelW[k], levelH[k], linear = true)
            coarse = Gl.texture2D(GLES30.GL_RGBA16F, levelW[1], levelH[1], linear = true)
        }
    }

    /** With dials between clips, before [pyramid] and [viewfinder]: the pyramid's level 0 from the quads. */
    fun measure(c: Colour, dials: Dials) {
        needLevels()
        val p = program(Pass.MEASURE)
        GLES30.glUseProgram(p.id)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, quads)
        GLES31.glBindImageTexture(0, levels[0], 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        setColour(p, c, view = true)
        GLES30.glUniform1f(p["uDehaze"], dials.dehaze)
        GLES31.glDispatchCompute((w / 2 + 7) / 8, (h / 2 + 7) / 8, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
    }

    /** With dials, after [developForDials] or [measure]: the pyramid's other levels, and the coarse ones blended ([QuadShaders.up]). */
    fun pyramid(dials: Dials) {
        val down = program(Pass.DOWN)
        GLES30.glUseProgram(down.id)
        for (k in 1 until LEVELS) {
            Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, levels[k - 1])
            GLES31.glBindImageTexture(0, levels[k], 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
            GLES31.glDispatchCompute((levelW[k] + 15) / 16, (levelH[k] + 15) / 16, 1)
            GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
        }
        val up = program(Pass.UP)
        GLES30.glUseProgram(up.id)
        for (k in 1 until LEVELS) Gl.bindTexture(k - 1, GLES30.GL_TEXTURE_2D, levels[k])
        GLES31.glBindImageTexture(0, coarse, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        GLES30.glUniform1f(up["uDehaze"], dials.dehaze)
        GLES31.glDispatchCompute((levelW[1] + 15) / 16, (levelH[1] + 15) / 16, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
    }

    /**
     * The frame, drawn into the surface or framebuffer that is bound, one image pixel per fragment:
     * [map] is the image's pixel at its fragment (0, 0) and the step per fragment (x, y; ±1). The
     * log, or the [view], or that with the [dials] ([developForDials] and [pyramid] done).
     */
    fun draw(c: Colour, view: Boolean, dials: Dials?, map: IntArray) {
        val p = program(if (dials != null) Pass.FINISH else if (view) Pass.VIEW else Pass.LOG)
        GLES30.glUseProgram(p.id)
        if (dials != null) {
            Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, viewA)
            Gl.bindTexture(4, GLES30.GL_TEXTURE_2D, viewB)
            setDials(p, dials)
        } else {
            Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, quads)
            setColour(p, c, view)
        }
        GLES30.glUniform4i(p["uMap"], map[0], map[1], map[2], map[3])
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
    }

    /** [draw] of the whole image into [tex], a full-size image the other passes know (its row 0 the image's). */
    fun drawInto(tex: Int, c: Colour, view: Boolean, dials: Dials?) {
        bindTarget(tex, w, h)
        draw(c, view, dials, WHOLE)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    /** [drawInto], and throws if this GPU can't draw into such an image (half floats: not every one can). */
    fun tryDrawInto(tex: Int, c: Colour, view: Boolean, dials: Dials?) {
        clearErrors()
        drawInto(tex, c, view, dials)
        checkGl("drawing into an image")
    }

    /** The viewfinder's image of the frame into [small], [width]×[height] (at most half the frame's size). */
    fun viewfinder(c: Colour, dials: Dials?, width: Int, height: Int) {
        if (small == 0 || smallW != width || smallH != height) {
            if (small != 0) GLES30.glDeleteTextures(1, intArrayOf(small), 0)
            small = Gl.texture2D(GLES30.GL_RGB10_A2, width, height, linear = true)
            smallW = width
            smallH = height
        }
        val p = program(Pass.VIEWFINDER)
        bindTarget(small, width, height)
        GLES30.glUseProgram(p.id)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, quads)
        setColour(p, c, view = true)
        GLES30.glUniform2f(p["uSize"], width.toFloat(), height.toFloat())
        GLES30.glUniform1i(p["uDials"], if (dials != null) 1 else 0)
        if (dials != null) setDials(p, dials)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    /** What two pictures of the same frame differ by, in codes of 10 bits (R, G, B). */
    class Difference {
        private val largest = IntArray(3)
        private val sum = LongArray(3)
        private var over1 = 0L
        private var over8 = 0L
        private var pixels = 0L

        fun add(a: java.nio.IntBuffer, b: java.nio.IntBuffer, n: Int) {
            pixels += n
            for (i in 0 until n) {
                val va = a.get(i)
                val vb = b.get(i)
                if ((va xor vb) and 0x3FFFFFFF == 0) continue
                for (ch in 0..2) {
                    val d = abs(((va ushr (10 * ch)) and 1023) - ((vb ushr (10 * ch)) and 1023))
                    if (d > largest[ch]) largest[ch] = d
                    sum[ch] += d.toLong()
                    if (d > 1) over1++
                    if (d > 8) over8++
                }
            }
        }

        /**
         * Rounding, not another picture: the hardest input of tools/glbench gave 0.2 codes on average
         * and next to nothing over 8 (a steep look makes more of it; a wrong shader is tens of codes off).
         */
        val same get() = pixels > 0 && sum.max() < 2 * pixels && over8 * 50 < pixels * 3
        override fun toString() = "largest ${largest.joinToString("/")} codes of 1023, mean ${sum.joinToString("/") { "%.3f".format(it.toDouble() / pixels) }}, %.4f %% over 1, %.5f %% over 8"
            .format(over1 * 100.0 / 3 / pixels, over8 * 100.0 / 3 / pixels)
    }

    private var copyProgram = 0
    private var patternProgram = 0

    /** [QuadShaders.pattern] into the RAW image [raw] ([black] per 2×2 position, as [Renderer]'s metadata has it). */
    fun drawPattern(raw: Int, black: FloatArray, white: Float) {
        if (patternProgram == 0) patternProgram = Gl.renderProgram(QuadShaders.vertex, QuadShaders.pattern)
        bindTarget(raw, w, h)
        GLES30.glUseProgram(patternProgram)
        GLES30.glUniform4fv(Gl.uniform(patternProgram, "uBlack"), 1, black, 0)
        GLES30.glUniform1f(Gl.uniform(patternProgram, "uWhite"), white)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    private fun copy(image: Int, map: IntArray) {
        if (copyProgram == 0) copyProgram = Gl.renderProgram(QuadShaders.vertex, QuadShaders.copy)
        GLES30.glUseProgram(copyProgram)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, image)
        GLES30.glUniform4iv(Gl.uniform(copyProgram, "uMap"), 1, map, 0)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
    }

    /**
     * This frame drawn both ways at 10 bits, over the [width]×[height] pixels at ([x], [y]): [other],
     * the long way's image, as it is, against [draw]'s, or against the image [short] of the same size;
     * what they differ by goes [into] the count. Waits for the GPU: never during a clip.
     */
    fun compare(into: Difference, other: Int, short: Int, c: Colour, view: Boolean, dials: Dials?, x: Int, y: Int, width: Int, height: Int) {
        clearErrors()
        val target = Gl.texture2D(GLES30.GL_RGB10_A2, width, height, linear = false)
        val map = intArrayOf(x, y, 1, 1)
        fun read(): java.nio.IntBuffer {
            val out = ByteBuffer.allocateDirect(width * height * 4).order(ByteOrder.nativeOrder())
            GLES30.glReadPixels(0, 0, width, height, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_INT_2_10_10_10_REV, out)
            return out.asIntBuffer()
        }
        bindTarget(target, width, height)
        copy(other, map)
        val a = read()
        bindTarget(target, width, height)
        if (short == 0) draw(c, view, dials, map) else copy(short, map)
        val b = read()
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glDeleteTextures(1, intArrayOf(target), 0)
        checkGl("comparing")
        into.add(a, b, width * height)
    }

    /** Frees what only a clip with dials needs. */
    fun releaseView() {
        if (viewA == 0) return
        GLES30.glDeleteTextures(2, intArrayOf(viewA, viewB), 0)
        viewA = 0
        viewB = 0
    }

    /** Frees the images; the programs stay. */
    fun release() {
        if (framebuffer == 0) return // nothing drawn, nothing made
        val all = intArrayOf(quads, viewA, viewB, coarse, small) + levels
        GLES30.glDeleteTextures(all.size, all, 0) // 0s are ignored
        quads = 0
        viewA = 0
        viewB = 0
        coarse = 0
        small = 0
        levels.fill(0)
        if (framebuffer != 0) GLES30.glDeleteFramebuffers(1, intArrayOf(framebuffer), 0)
        framebuffer = 0
    }

    companion object {
        /** GL_RGBA16_EXT (EXT_texture_norm16). */
        private const val GL_RGBA16 = 0x805B
        /** The dials' levels, down to 1/64 of the frame (as [Renderer]'s FinishTarget). */
        private const val LEVELS = 6
        private val COMPUTE = setOf(Pass.MEASURE, Pass.DOWN, Pass.UP)
        private val PASSES = Pass.entries
        private val ATTACHMENT = intArrayOf(GLES30.GL_COLOR_ATTACHMENT0)
        private val WHOLE = intArrayOf(0, 0, 1, 1)
        private fun sizes(full: Int): IntArray {
            var s = full
            return IntArray(LEVELS) { s = maxOf(1, (s + 1) / 2); s }
        }

        /** Whether this GPU can draw and filter 16-bit fixed-point images, for a frame of [w]×[h]. */
        fun possible(w: Int, h: Int) = w % 2 == 0 && h % 2 == 0 &&
            GLES30.glGetString(GLES30.GL_EXTENSIONS)?.split(' ')?.contains("GL_EXT_texture_norm16") == true
    }
}
