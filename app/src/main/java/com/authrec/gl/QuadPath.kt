package com.authrec.gl

import android.opengl.GLES30
import android.opengl.GLES31
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

/**
 * The shorter way through the GPU, for full-size recordings and, without colour NR, for 2K ones ([superpixel]) and
 * the viewfinder between recordings: the passes of [QuadShaders] and their images. [Renderer] decides per
 * frame whether it goes this way. What is developed at half size with colour NR (2K clips, the viewfinder) starts
 * with this one's first pass and keeps its others; every other case (an encoder that takes a smaller
 * frame, photos, a GPU without 16-bit fixed-point images) keeps all the passes it had. GL thread, main context.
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
    private enum class Pass {
        PREP, PREP_PLAIN, VIEWFINDER, MEASURE, DOWN, UP, LOG, VIEW, FOR_DIALS, FINISH, BLOCKS, UNPACKED, UNPACKED_VIEW,
        SP_LOG, SP_LOG_PLAIN, SP_VIEW, SP_VIEW_PLAIN, SP_LEVEL, SP_FINISH, SP_LOOK, COPY
    }

    /** The programs by pass; [Pass.FOR_DIALS] apart, as it has a clip's settings written in, and so has develop with colour NR. */
    private val programs = HashMap<Pass, Program>()
    private val forDials = HashMap<Pair<Int, Boolean>, Program>()
    private val withNr = HashMap<NrKey, Program>()

    private data class NrKey(val curve: Int, val oneTable: Boolean, val fast: Boolean, val onLog: Boolean, val dials: Boolean)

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
        Pass.BLOCKS -> QuadShaders.blocks
        Pass.UNPACKED -> QuadShaders.unpacked
        Pass.UNPACKED_VIEW -> QuadShaders.unpackedView
        Pass.SP_LOG -> QuadShaders.superpixelLog
        Pass.SP_LOG_PLAIN -> QuadShaders.plain(QuadShaders.superpixelLog)
        Pass.SP_VIEW -> QuadShaders.superpixelView
        Pass.SP_VIEW_PLAIN -> QuadShaders.plain(QuadShaders.superpixelView)
        Pass.SP_LEVEL -> QuadShaders.superpixelLevel
        Pass.SP_FINISH -> QuadShaders.superpixelFinish
        Pass.SP_LOOK -> QuadShaders.superpixelLook
        Pass.COPY -> QuadShaders.copy
    }

    private fun program(pass: Pass) = programs.getOrPut(pass) {
        val source = QuadShaders.forRed(source(pass), redX, redY)
        Program(if (pass in COMPUTE) Gl.computeProgram(source) else Gl.renderProgram(QuadShaders.vertex, source))
    }

    private fun forDials(curve: Int, oneTable: Boolean) = forDials.getOrPut(curve to oneTable) {
        Program(Gl.computeProgram(QuadShaders.forRed(QuadShaders.developForDials(curve, oneTable), redX, redY)))
    }

    private fun withNr(key: NrKey) = withNr.getOrPut(key) {
        Program(Gl.computeProgram(QuadShaders.forRed(QuadShaders.developNr(key.curve, key.oneTable, key.fast, key.onLog, key.dials), redX, redY)))
    }

    /**
     * Compiles one program not there yet for clips with the log [curve], and those of colour NR's variant ([nrFast]; null: no NR);
     * false: all are. One a viewfinder frame, so REC never waits for a shader.
     */
    fun compileNext(curve: Int, nrFast: Boolean?): Boolean {
        if (compileOneOf(if (nrFast == null) PASSES else PASSES + NR_PASSES)) return true
        // The look is one table but for the moment after a change to it.
        for (oneTable in booleanArrayOf(true, false)) if (curve to oneTable !in forDials) {
            forDials(curve, oneTable)
            return true
        }
        if (nrFast == null) return false
        val missing = listOf(NrKey(curve, true, nrFast, onLog = true, dials = false), NrKey(curve, true, nrFast, onLog = false, dials = false),
            NrKey(curve, true, nrFast, onLog = false, dials = true), NrKey(curve, false, nrFast, onLog = false, dials = false),
            NrKey(curve, false, nrFast, onLog = false, dials = true)).find { it !in withNr } ?: return false
        withNr(missing)
        return true
    }

    /** [compileNext] for 2K clips. */
    fun compileNextSuperpixel() = compileOneOf(SP_PASSES)

    private fun compileOneOf(passes: List<Pass>): Boolean {
        program(passes.find { it !in programs } ?: return false)
        return true
    }

    /** The passes before develop, for [Renderer]'s own develop passes ([give]); with colour [nr] the change test's blocks. */
    fun compileFirst(nr: Boolean) {
        program(Pass.PREP)
        program(Pass.PREP_PLAIN)
        if (nr) program(Pass.BLOCKS)
    }

    // ---- The images: only while a clip (or a comparison) needs them, [release] ----

    /** The prepared RAW ([QuadShaders.prep]). */
    private var quads = 0
    /** The view packed for the dials (with colour NR the frame as it's recorded, [packed]), their pyramid, and what [QuadShaders.up] makes of it. */
    private var viewA = 0
    private var viewB = 0
    private val levels = IntArray(LEVELS)
    private val levelW = sizes(w)
    private val levelH = sizes(h)
    private var coarse = 0
    /** A 2K clip's frame, as it's recorded ([superpixel]): one of [wholes], in 10 bits or in half floats. */
    var whole = 0
        private set
    private val wholes = IntArray(2)
    /** The viewfinder's image of the frame. */
    var small = 0
        private set
    var smallW = 0
        private set
    var smallH = 0
        private set
    private var framebuffer = 0

    /** What [developNr] made of this frame, if it ran: the view, or the log. */
    private enum class Packed { NOTHING, VIEW, LOG }
    private var packed = Packed.NOTHING

    /** The packing of [quads]: value × [scale] + [low] × [scale]. */
    private var scale = 1f
    private var low = 0f

    /** [make]s images, and throws when the GPU has no room for them or doesn't know their format. */
    private fun images(what: String, make: () -> Unit) {
        Gl.clearErrors()
        make()
        Gl.check(what)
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
        packed = Packed.NOTHING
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
        setRaw(p, raw, shading, black, white, wb)
        GLES30.glUniform2f(p["uPack"], scale, low * scale)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    private fun setRaw(p: Program, raw: Int, shading: Int, black: FloatArray, white: Float, wb: FloatArray) {
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, raw)
        Gl.bindTexture(2, GLES30.GL_TEXTURE_2D, shading)
        GLES30.glUniform4f(p["uBlack"], black[0], black[1], black[2], black[3])
        GLES30.glUniform1f(p["uWhite"], white)
        GLES30.glUniform4f(p["uWb"], wb[0], wb[1], wb[2], wb[3])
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

    /** A clip's colour NR: its [fast] variant or Quality, [onLog] or on the view; [set] binds its history and sets its numbers on a program, [colours] is what this frame left there. */
    class ColourNr(val fast: Boolean, val onLog: Boolean, val set: (Int) -> Unit, val colours: () -> Int)

    /** The prepared RAW for a develop pass of [Renderer]'s own ([PipelineShaders.developQuads]), whose program is in use. */
    fun give(program: Int) {
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, quads)
        GLES30.glUniform2f(Gl.uniform(program, "uUnpack"), 1f / scale, -low)
    }

    /** Colour NR's 4×4 blocks of the RAW ([PipelineShaders.coarseColour]) into [out], for its change test. */
    fun blocks(out: Int) {
        val p = program(Pass.BLOCKS)
        GLES30.glUseProgram(p.id)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, quads)
        GLES31.glBindImageTexture(0, out, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        GLES30.glUniform2f(p["uUnpack"], 1f / scale, -low)
        GLES31.glDispatchCompute((w / 4 + 15) / 16, (h / 4 + 15) / 16, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
    }

    /** With colour NR, before [draw]: the frame developed and denoised into the packed picture, and with [dials] their pyramid's level 0. */
    fun developNr(c: Colour, dials: Dials?, nr: ColourNr) {
        if (dials != null) needLevels() // first: making an image binds it, over one of [nr]'s textures
        val p = withNr(NrKey(c.curve, c.oneTable || nr.onLog, nr.fast, nr.onLog, dials != null))
        bindPacked(p, c)
        nr.set(p.id)
        GLES30.glUniform2f(p["uUnpack"], 1f / scale, -low)
        if (dials != null) {
            GLES31.glBindImageTexture(3, levels[0], 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
            GLES30.glUniform1f(p["uDehaze"], dials.dehaze)
        }
        GLES31.glDispatchCompute((w / 2 + 7) / 8, (h / 2 + 7) / 8, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
        packed = if (nr.onLog) Packed.LOG else Packed.VIEW
    }

    /** Develop's program [p] in use, reading the quads, writing the packed picture. */
    private fun bindPacked(p: Program, c: Colour) {
        if (viewA == 0) images("the packed view") {
            viewA = Gl.texture2D(GLES30.GL_RGBA32UI, w / 2, h / 2, linear = false)
            viewB = Gl.texture2D(GLES30.GL_RGBA16F, w / 2, h / 2, linear = false)
        }
        GLES30.glUseProgram(p.id)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, quads)
        GLES31.glBindImageTexture(0, viewA, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA32UI)
        GLES31.glBindImageTexture(1, viewB, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        setColour(p, c, view = true)
    }

    /** With dials, before [draw]: the frame developed into the packed view and the pyramid's level 0. */
    fun developForDials(c: Colour, dials: Dials) {
        needLevels()
        val p = forDials(c.curve, c.oneTable)
        bindPacked(p, c)
        GLES31.glBindImageTexture(2, levels[0], 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        GLES30.glUniform1f(p["uDehaze"], dials.dehaze)
        GLES31.glDispatchCompute((w / 2 + 7) / 8, (h / 2 + 7) / 8, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
    }

    /** The pyramid's images [from] that level on: a 2K clip has no use for level 0, as large as its frame. */
    private fun needLevels(from: Int = 0) {
        if (coarse != 0 && levels[from] != 0) return
        images("the dials' pyramid") {
            for (k in from until LEVELS) if (levels[k] == 0) levels[k] = Gl.texture2D(GLES30.GL_RGBA16F, levelW[k], levelH[k], linear = true)
            if (coarse == 0) coarse = Gl.texture2D(GLES30.GL_RGBA16F, levelW[1], levelH[1], linear = true)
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

    /** With dials, after [developForDials] or [measure]: the pyramid's levels [from] that one on, and the coarse ones blended ([QuadShaders.up]). */
    fun pyramid(dials: Dials, from: Int = 1) {
        val down = program(Pass.DOWN)
        GLES30.glUseProgram(down.id)
        for (k in from until LEVELS) {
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
     * log, or the [view], or that with the [dials] ([developForDials] and [pyramid] done); what
     * [developNr] made of the frame where that is it (the log beside a view with colour NR never had any).
     * [share]: for an encoder ([PipelineShaders.SHARE]).
     */
    fun draw(c: Colour, view: Boolean, dials: Dials?, map: IntArray, share: Boolean = false) {
        val pass = when {
            dials != null -> Pass.FINISH
            packed == Packed.LOG -> if (view) Pass.UNPACKED_VIEW else Pass.UNPACKED
            packed == Packed.VIEW && view -> Pass.UNPACKED
            else -> if (view) Pass.VIEW else Pass.LOG
        }
        val p = program(pass)
        GLES30.glUseProgram(p.id)
        if (dials != null || pass == Pass.UNPACKED || pass == Pass.UNPACKED_VIEW) {
            Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, viewA)
            Gl.bindTexture(4, GLES30.GL_TEXTURE_2D, viewB)
            if (dials != null) setDials(p, dials) else if (pass == Pass.UNPACKED_VIEW) setColour(p, c, view = true)
        } else {
            Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, quads)
            setColour(p, c, view)
        }
        GLES30.glUniform4i(p["uMap"], map[0], map[1], map[2], map[3])
        GLES30.glUniform1i(p["uShare"], if (share) 1 else 0)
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
        Gl.clearErrors()
        drawInto(tex, c, view, dials)
        Gl.check("drawing into an image")
    }

    /**
     * A 2K clip's frame from the RAW ([raw] and what goes with it: see [prep]) into [whole], the log or the
     * [view] ([QuadShaders.superpixelView]); with dials into [half] instead, an image of half floats of that size, for [superpixelDials].
     * [whole] has 10 bits, as an encoder takes them pixel for pixel; [fine], where one doesn't (8 bits, zoomed), half
     * floats, so that nothing is rounded twice.
     */
    fun superpixel(raw: Int, shading: Int, black: FloatArray, white: Float, wb: FloatArray, fix: Boolean, c: Colour, view: Boolean, half: Int, fine: Boolean) {
        val i = if (fine) 1 else 0
        if (wholes[i] == 0) images("a 2K clip's frame") { wholes[i] = Gl.texture2D(if (fine) GLES30.GL_RGBA16F else GLES30.GL_RGB10_A2, w / 2, h / 2, linear = true) }
        whole = wholes[i]
        packed = Packed.NOTHING
        scale = 1f // nothing to unpack
        low = 0f
        val p = program(if (view) (if (fix) Pass.SP_VIEW else Pass.SP_VIEW_PLAIN) else if (fix) Pass.SP_LOG else Pass.SP_LOG_PLAIN)
        bindTarget(if (half != 0) half else whole, w / 2, h / 2)
        GLES30.glUseProgram(p.id)
        setRaw(p, raw, shading, black, white, wb)
        setColour(p, c, view)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    /** With [dials]: what [superpixel] left in [half] → [whole]. */
    fun superpixelDials(half: Int, dials: Dials) {
        needLevels(from = 1)
        val level = program(Pass.SP_LEVEL)
        GLES30.glUseProgram(level.id)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, half)
        GLES31.glBindImageTexture(0, levels[1], 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        GLES30.glUniform1f(level["uDehaze"], dials.dehaze)
        GLES31.glDispatchCompute((levelW[1] + 15) / 16, (levelH[1] + 15) / 16, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
        pyramid(dials, from = 2)
        val p = program(Pass.SP_FINISH)
        bindTarget(whole, w / 2, h / 2)
        GLES30.glUseProgram(p.id)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, half)
        setDials(p, dials)
        GLES30.glUniform4iv(p["uMap"], 1, WHOLE, 0)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    /** [whole] as it is into the surface that is bound; [map]: see [draw]. */
    fun drawWhole(map: IntArray, share: Boolean) = copy(whole, map, share)

    /** The viewfinder's image of a [whole] that is log, into [small]: see [viewfinder]. */
    fun superpixelLook(c: Colour, width: Int, height: Int) {
        needSmall(width, height)
        val p = program(Pass.SP_LOOK)
        bindTarget(small, width, height)
        GLES30.glUseProgram(p.id)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, whole)
        c.view(p.id)
        GLES30.glUniform1i(p["uCurve"], c.curve)
        GLES30.glUniform2f(p["uSize"], width.toFloat(), height.toFloat())
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    private fun needSmall(width: Int, height: Int) {
        if (small != 0 && smallW == width && smallH == height) return
        if (small != 0) GLES30.glDeleteTextures(1, intArrayOf(small), 0)
        small = Gl.texture2D(GLES30.GL_RGB10_A2, width, height, linear = true)
        smallW = width
        smallH = height
    }

    /** The viewfinder's image of the frame into [small], [width]×[height] (at most half the frame's size), with the colours [nr] left in its history. */
    fun viewfinder(c: Colour, dials: Dials?, nr: ColourNr?, width: Int, height: Int) {
        needSmall(width, height)
        val p = program(Pass.VIEWFINDER)
        bindTarget(small, width, height)
        GLES30.glUseProgram(p.id)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, quads)
        setColour(p, c, view = true)
        GLES30.glUniform2f(p["uSize"], width.toFloat(), height.toFloat())
        GLES30.glUniform1i(p["uDials"], if (dials != null) 1 else 0)
        if (dials != null) setDials(p, dials)
        GLES30.glUniform1i(p["uNr"], if (nr == null) 0 else if (nr.fast) 2 else 1)
        if (nr != null) {
            Gl.bindTexture(2, GLES30.GL_TEXTURE_2D, nr.colours())
            GLES30.glUniform1i(p["uNrOnLog"], if (nr.onLog) 1 else 0)
        }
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
         * Rounding, not another picture. A clip's: at most half a code on average and one value in 1000 more than 8
         * off (the X14 has 0.26 and one in 2300 at most; a pixel fix that does nothing, on [QuadShaders.pattern], over twice that).
         * The [viewfinder]'s reads the pyramid more simply, which alone puts up to 2 % over 8 there.
         */
        fun same(viewfinder: Boolean) = pixels > 0 &&
            if (viewfinder) sum.max() < 2 * pixels && over8 * 100 < pixels * 3 * 6 else sum.max() * 2 < pixels && over8 * 1000 < pixels * 3
        override fun toString() = "largest ${largest.joinToString("/")} codes of 1023, mean ${sum.joinToString("/") { "%.3f".format(it.toDouble() / pixels) }}, %.4f %% over 1, %.5f %% over 8"
            .format(over1 * 100.0 / 3 / pixels, over8 * 100.0 / 3 / pixels)
    }

    private var patternProgram = 0

    /** [QuadShaders.pattern] into the RAW image [raw] ([black] per 2×2 position, as [Renderer]'s metadata has it), with [noise] of its own. */
    fun drawPattern(raw: Int, black: FloatArray, white: Float, noise: Int) {
        if (patternProgram == 0) patternProgram = Gl.renderProgram(QuadShaders.vertex, QuadShaders.pattern)
        bindTarget(raw, w, h)
        GLES30.glUseProgram(patternProgram)
        GLES30.glUniform4fv(Gl.uniform(patternProgram, "uBlack"), 1, black, 0)
        GLES30.glUniform1f(Gl.uniform(patternProgram, "uWhite"), white)
        GLES30.glUniform1i(Gl.uniform(patternProgram, "uNoise"), noise)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    private fun copy(image: Int, map: IntArray, share: Boolean = false) {
        val p = program(Pass.COPY)
        GLES30.glUseProgram(p.id)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, image)
        GLES30.glUniform4iv(p["uMap"], 1, map, 0)
        GLES30.glUniform1i(p["uShare"], if (share) 1 else 0)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
    }

    /**
     * This frame drawn both ways at 10 bits, over the [width]×[height] pixels at ([x], [y]): [other],
     * the long way's image, as it is, against [draw]'s, or against the image [short] of the same size;
     * what they differ by goes [into] the count. Waits for the GPU: never during a clip.
     */
    fun compare(into: Difference, other: Int, short: Int, c: Colour, view: Boolean, dials: Dials?, x: Int, y: Int, width: Int, height: Int) {
        Gl.clearErrors()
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
        Gl.check("comparing")
        into.add(a, b, width * height)
    }

    /** Frees what only a clip needs: with dials or colour NR, or in 2K. */
    fun releaseView() {
        if (viewA == 0 && whole == 0) return
        GLES30.glDeleteTextures(4, intArrayOf(viewA, viewB) + wholes, 0) // 0s are ignored
        viewA = 0
        viewB = 0
        whole = 0
        wholes.fill(0)
    }

    /** Frees all but the image of quads: what isn't needed where only [prep] runs. */
    fun releaseRest() {
        releaseView()
        if (coarse == 0 && small == 0) return
        val all = intArrayOf(coarse, small) + levels
        GLES30.glDeleteTextures(all.size, all, 0)
        coarse = 0
        small = 0
        levels.fill(0)
    }

    /** Frees the images; the programs stay. */
    fun release() {
        if (framebuffer == 0) return // nothing drawn, nothing made
        releaseRest()
        GLES30.glDeleteTextures(1, intArrayOf(quads), 0)
        quads = 0
        GLES30.glDeleteFramebuffers(1, intArrayOf(framebuffer), 0)
        framebuffer = 0
    }

    companion object {
        /** GL_RGBA16_EXT (EXT_texture_norm16). */
        private const val GL_RGBA16 = 0x805B
        /** The dials' levels, down to 1/64 of the frame (as [Renderer]'s FinishTarget). */
        private const val LEVELS = 6
        private val COMPUTE = setOf(Pass.MEASURE, Pass.DOWN, Pass.UP, Pass.BLOCKS, Pass.SP_LEVEL)
        /** What only colour NR runs, or only 2K clips; the rest every full-size clip may. */
        private val NR_PASSES = listOf(Pass.BLOCKS, Pass.UNPACKED, Pass.UNPACKED_VIEW)
        private val SP_PASSES = listOf(Pass.SP_VIEW, Pass.SP_LOG, Pass.SP_LEVEL, Pass.DOWN, Pass.UP, Pass.SP_FINISH, Pass.SP_LOOK, Pass.COPY, Pass.SP_VIEW_PLAIN, Pass.SP_LOG_PLAIN)
        private val PASSES = Pass.entries - NR_PASSES - SP_PASSES + listOf(Pass.DOWN, Pass.UP) - Pass.FOR_DIALS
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
