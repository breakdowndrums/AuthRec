package com.authrec.gl

import android.opengl.GLES30
import android.os.SystemClock
import android.util.Log

/** A control's glass shape in surface pixels (top-left origin), drawn only inside [clip]. */
class GlassRect(val left: Float, val top: Float, val right: Float, val bottom: Float, val radius: Float, val alpha: Float,
                val clip: android.graphics.RectF? = null,
                /**
                 * The part of [clip] where it shows in full: between the two it fades out, as the
                 * rows of a scrolling list do towards the list's edge (the views fade themselves
                 * there; a row's glass, cut by a straight line while its label faded, looked cut off).
                 */
                val solid: android.graphics.RectF? = null,
                /** That fade's curve: strength = the share of the way from [clip]'s edge to [solid]'s, to this power. */
                val fadePower: Float = 1f,
                /**
                 * For a control on a glass pane, drawn as a lens in it (`GlassBackdrop.bendStyle`):
                 * that pane. The lens shows what the pane shows, bent once more, clear or frosted
                 * as the pane is.
                 */
                val pane: GlassRect? = null)

/**
 * What the Glass layout's controls show of the image behind them. The preview is a SurfaceView
 * drawn by our GL thread, so Android's view blur can't see it; instead every control's rounded
 * shape is filled with the image as if it were a slab of glass: buttons clear (the preview image
 * itself, sharp, or the bending can't be seen; owner: "not bending like real glass" when they
 * showed a blurred copy), panels holding text frosted (a quarter-size blurred copy). How it
 * bends the image is hand-tuned ([bendStyle] 3: the middle magnified 2 to 4 %, the rim showing what
 * lies beyond the edge, pulled in, a pane's ends domed, round controls on a pane lenses). Kept for
 * later: refraction worked out ([bendStyle] 4, the shader's `refracted`): glass of index 1.5, flat on
 * top, its edge rounded off over a width that follows the control's size; Snell's law at that
 * surface says where each pixel shows the image from. The flat part shows it as it is, the edge
 * draws it together (what it shows comes from up to 4 dp further inside, a little more for blue
 * than for red), and round controls on a pane are lenses. Over bright scenes the glass darkens so white labels stay readable. The views then draw only a light
 * tint and a hairline rim on top.
 *
 * The rim (owner, 2026-12-19, with a reference: "see the shimmer/shine around", and: the edges
 * could "reflect or shine a little bit" of the scene, "the same way glass would"): a fine line
 * whose brightness runs round the shape as [sheen] says, brightest at the lit top-left corner,
 * nearly gone half way, a second, fainter light at the far corner; the views draw the same
 * gradient as their hairline (`GlassSheen`), this adds its soft inner fall-off. On top of that
 * the scene's own light: the rim takes the colour of the image nearest to it (a tiny, widely
 * blurred copy of the screen, [amb]), all round for glass over the image, on the side facing the
 * image and fading with distance for glass on the black margins.
 *
 * Cost on the X14 (`glasstiming` adb hook, which glFinishes around the screen draw): screen draw
 * 1.8 ms a frame without glass, ~3.3 ms with ~18 shapes and a fresh blur every frame. The
 * renderer refreshes the blur every other frame between recordings (the whole screen pass 1.9 →
 * 1.45 ms of GPU time, 2026-10-21) and twice a second while recording, but every frame while a
 * frosted panel is open, whose background would lag the image round it (+0.56 ms a frame then,
 * settings sheet open, 2026-12-21). Nothing at all while
 * [GlassRect]s are empty (Classic layout). GL thread only; created on first use. The scene's
 * light on the rims (two more passes into an 83×37 target per blur refresh, worked out at the
 * corners of a 4×4 grid per shape) costs ~0.07 ms a frame on the X14's main screen, inside the
 * noise, and ~0.2 ms with the settings sheet open (2026-12-19; per pixel it was 0.2 and 0.65 ms,
 * with an 8×8 grid 0.15 and 0.26): see CLAUDE.md, "Glass rim".
 */
internal class GlassBackdrop {
    private val downProgram = Gl.renderProgram(PipelineShaders.displayVertex, DOWN_FRAGMENT)
    private val blurProgram = Gl.renderProgram(PLAIN_VERTEX, BLUR_FRAGMENT)
    private val glassProgram = Gl.renderProgram(GLASS_VERTEX, GLASS_FRAGMENT)
    /** 0: the small screen, then the light blur; 1: scratch; 2: the heavy blur. */
    private val tex = IntArray(3)
    private val fbo = IntArray(3)
    private var bw = 0
    private var bh = 0
    /**
     * The scene's light: the heavy blur at an eighth of its size again (1/32 of the screen),
     * blurred once more, so a sample is the average colour of a hand's width of the image.
     * 0: the result, eased towards each new one; 1: scratch.
     */
    private val amb = IntArray(2)
    private val ambFbo = IntArray(2)
    private var aw = 0
    private var ah = 0
    private var ambFresh = true

    /** Debug: measure the GPU time of [draw] (with glFinish around it) and log the average. */
    var timing = false
    private var timedFrames = 0
    private var timedNs = 0L

    private var t0 = 0L

    // The image and how the screen shows it, from [prepare], for the clear glass.
    private var image = 0
    private var rotation = 0
    private var mirror = false
    private val letterbox = IntArray(4)
    private var frameKeep = 1f
    private var bandAcross = true
    /**
     * The part of the image the screen shows (x, y, w, h in its own axes, as the display shader's
     * uCrop): the middle 1/zoom with the renderer's digital zoom, less what a filling viewfinder
     * puts past the screen. The glass shows the same.
     */
    private val crop = floatArrayOf(0f, 0f, 1f, 1f)

    /**
     * Step 1, before anything is drawn to the window: [image] as the screen shows it ([rotation]
     * quarter turns, its [crop] inside [letterbox] = x, y, w, h in GL pixels; the recorded frame
     * [frameKeep] of that across the band, [bandAcross] = along the screen's width), small and blurred. Doing this
     * first keeps the window's own render pass in one piece: switching to our buffers half way
     * made a tile-based GPU (Adreno) write the whole screen out and read it back, ~2 ms a frame.
     * [refresh] = false keeps the last blurred copy (while recording, every GPU millisecond counts).
     */
    fun prepare(image: Int, imageW: Int, imageH: Int, rotation: Int, mirror: Boolean, letterbox: IntArray, viewW: Int, viewH: Int,
                frameKeep: Float, refresh: Boolean, crop: FloatArray? = null, bandAcross: Boolean = rotation % 2 == 0) {
        if (timing) { GLES30.glFinish(); t0 = SystemClock.elapsedRealtimeNanos() }
        this.image = image
        this.rotation = rotation
        this.mirror = mirror
        letterbox.copyInto(this.letterbox)
        this.frameKeep = frameKeep
        this.bandAcross = bandAcross
        (crop ?: FULL).copyInto(this.crop)
        val w = (viewW / SCALE).coerceAtLeast(1)
        val h = (viewH / SCALE).coerceAtLeast(1)
        val fresh = w != bw || h != bh
        ensureTargets(w, h)
        if (refresh || fresh) blurScreen(image, imageW, imageH, rotation, mirror, letterbox)
    }

    /** Step 2, on the window surface after the image: the controls' glass shapes. */
    fun drawShapes(rects: List<GlassRect>, viewW: Int, viewH: Int, density: Float) {
        drawShapesNow(rects, viewW, viewH, density)
        if (timing) {
            GLES30.glFinish()
            timedNs += SystemClock.elapsedRealtimeNanos() - t0
            if (++timedFrames == 90) {
                Log.i("AuthRec", "glass + screen draw: %.2f ms a frame (%d shapes, blur %dx%d)".format(timedNs / 90 / 1e6, rects.size, bw, bh))
                timedFrames = 0
                timedNs = 0
            }
        }
    }

    private fun blurScreen(image: Int, imageW: Int, imageH: Int, rotation: Int, mirror: Boolean, letterbox: IntArray) {
        // 1. The screen at a quarter size: black margins plus the image, 4 taps a pixel.
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo[0])
        GLES30.glViewport(0, 0, bw, bh)
        GLES30.glClearColor(0f, 0f, 0f, 1f)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        GLES30.glViewport(letterbox[0] / SCALE, letterbox[1] / SCALE, letterbox[2] / SCALE, letterbox[3] / SCALE)
        GLES30.glUseProgram(downProgram)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, image)
        GLES30.glUniform1i(Gl.uniform(downProgram, "uImage"), 0)
        GLES30.glUniform1i(Gl.uniform(downProgram, "uRotation"), rotation)
        GLES30.glUniform1i(Gl.uniform(downProgram, "uMirror"), if (mirror) 1 else 0)
        GLES30.glUniform4f(Gl.uniform(downProgram, "uCrop"), crop[0], crop[1], crop[2], crop[3])
        // Each output pixel covers roughly imageW / (letterbox width / SCALE) source texels.
        val spread = (imageW.toFloat() / (letterbox[2].coerceAtLeast(1) / SCALE) / 4f).coerceAtLeast(0.5f)
        GLES30.glUniform2f(Gl.uniform(downProgram, "uTexel"), spread / imageW, spread / imageH)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)

        // 2. Separable Gaussian: once each way for the light blur (~12 px at full size), once
        // more into its own texture for the heavy one (~18 px).
        GLES30.glViewport(0, 0, bw, bh)
        GLES30.glUseProgram(blurProgram)
        GLES30.glUniform1i(Gl.uniform(blurProgram, "uTex"), 0)
        blurPass(tex[0], fbo[1], 1f / bw, 0f)
        blurPass(tex[1], fbo[0], 0f, 1f / bh)
        blurPass(tex[0], fbo[1], 1f / bw, 0f)
        blurPass(tex[1], fbo[2], 0f, 1f / bh)

        // 3. The scene's light for the rims: the heavy blur, tiny and blurred again (~100 px at
        // full size). Eased in over a few refreshes, so noise and flicker don't make the rims
        // shimmer and the colour doesn't step while recording (two refreshes a second).
        if (rimStyle >= 2) {
            GLES30.glViewport(0, 0, aw, ah)
            blurPass(tex[2], ambFbo[1], 1f / aw, 0f)
            if (!ambFresh) {
                GLES30.glEnable(GLES30.GL_BLEND)
                GLES30.glBlendColor(0f, 0f, 0f, AMBIENT_EASE)
                GLES30.glBlendFunc(GLES30.GL_CONSTANT_ALPHA, GLES30.GL_ONE_MINUS_CONSTANT_ALPHA)
            }
            blurPass(amb[1], ambFbo[0], 0f, 1f / ah)
            GLES30.glDisable(GLES30.GL_BLEND)
            ambFresh = false
        } else ambFresh = true
    }

    private fun drawShapesNow(rects: List<GlassRect>, viewW: Int, viewH: Int, density: Float) {
        // 3. The controls' shapes on the window surface.
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glViewport(0, 0, viewW, viewH)
        GLES30.glUseProgram(glassProgram)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, image)
        Gl.bindTexture(1, GLES30.GL_TEXTURE_2D, tex[2])
        Gl.bindTexture(2, GLES30.GL_TEXTURE_2D, amb[0])
        GLES30.glUniform1i(Gl.uniform(glassProgram, "uImage"), 0)
        GLES30.glUniform1i(Gl.uniform(glassProgram, "uHeavy"), 1)
        GLES30.glUniform1i(Gl.uniform(glassProgram, "uAmbient"), 2)
        // Sheen on the rim (0 = the uniform line of before) and the scene's light on it; none
        // of that before its first copy exists.
        val style = if (ambFresh) rimStyle.coerceAtMost(1) else rimStyle
        GLES30.glUniform2f(Gl.uniform(glassProgram, "uRim"), if (style >= 1) 1f else 0f,
            when (style) { 2 -> 1.7f; 3 -> 2.1f; else -> 0f })
        val g = grid.coerceIn(1, 16)
        GLES30.glUniform1i(Gl.uniform(glassProgram, "uGrid"), g)
        GLES30.glUniform2f(Gl.uniform(glassProgram, "uScreen"), viewW.toFloat(), viewH.toFloat())
        GLES30.glUniform4f(Gl.uniform(glassProgram, "uLetterbox"), letterbox[0].toFloat(), letterbox[1].toFloat(),
            letterbox[2].toFloat(), letterbox[3].toFloat())
        GLES30.glUniform1i(Gl.uniform(glassProgram, "uRotation"), rotation)
        GLES30.glUniform1i(Gl.uniform(glassProgram, "uMirror"), if (mirror) 1 else 0)
        GLES30.glUniform1f(Gl.uniform(glassProgram, "uFrameKeep"), frameKeep)
        GLES30.glUniform4f(Gl.uniform(glassProgram, "uCrop"), crop[0], crop[1], crop[2], crop[3])
        GLES30.glUniform1i(Gl.uniform(glassProgram, "uBandAcross"), if (bandAcross) 1 else 0)
        GLES30.glUniform1f(Gl.uniform(glassProgram, "uDp"), density)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)
        GLES30.glEnable(GLES30.GL_SCISSOR_TEST)
        val rectLoc = Gl.uniform(glassProgram, "uRect")
        val radiusLoc = Gl.uniform(glassProgram, "uRadius")
        val alphaLoc = Gl.uniform(glassProgram, "uAlpha")
        val frostLoc = Gl.uniform(glassProgram, "uFrost")
        val bendLoc = Gl.uniform(glassProgram, "uBend")
        val paneLoc = Gl.uniform(glassProgram, "uPane")
        val paneRadiusLoc = Gl.uniform(glassProgram, "uPaneRadius")
        val bend = bendStyle
        val overLoc = Gl.uniform(glassProgram, "uOver")
        val clipLoc = Gl.uniform(glassProgram, "uClip")
        val solidLoc = Gl.uniform(glassProgram, "uSolid")
        val fadeLoc = Gl.uniform(glassProgram, "uFadePower")
        val gl = glass
        GLES30.glUniform4f(Gl.uniform(glassProgram, "uGlass"), gl[0], gl[1], gl[2], gl[3])
        GLES30.glUniform2f(Gl.uniform(glassProgram, "uGlassCap"), gl[4], 0f)
        for (r in rects) {
            // GL's origin is bottom-left.
            val bottom = viewH - r.bottom
            val top = viewH - r.top
            val c = r.clip
            val x0 = maxOf(r.left, c?.left ?: 0f).toInt().coerceIn(0, viewW)
            val y0 = maxOf(bottom, c?.let { viewH - it.bottom } ?: 0f).toInt().coerceIn(0, viewH)
            val x1 = (minOf(r.right, c?.right ?: viewW.toFloat()).toInt() + 1).coerceIn(0, viewW)
            val y1 = (minOf(top, c?.let { viewH - it.top } ?: viewH.toFloat()).toInt() + 1).coerceIn(0, viewH)
            if (x1 <= x0 || y1 <= y0) continue
            GLES30.glScissor(x0, y0, x1 - x0, y1 - y0)
            GLES30.glUniform4f(rectLoc, r.left, bottom, r.right, top)
            GLES30.glUniform1f(radiusLoc, r.radius)
            GLES30.glUniform1f(alphaLoc, r.alpha)
            val s = r.solid
            GLES30.glUniform1f(fadeLoc, r.fadePower)
            if (c != null && s != null) {
                GLES30.glUniform4f(clipLoc, c.left, viewH - c.bottom, c.right, viewH - c.top)
                GLES30.glUniform4f(solidLoc, s.left, viewH - s.bottom, s.right, viewH - s.top)
            } else {
                GLES30.glUniform4f(clipLoc, -1e6f, -1e6f, 1e6f, 1e6f)
                GLES30.glUniform4f(solidLoc, -1e6f, -1e6f, 1e6f, 1e6f)
            }
            // Where its brightness is judged: the middle of what lies over the image. A chip half
            // on the margin (a filling 16:9 viewfinder) has its own middle on the image's edge,
            // where the blur is half black: over a bright scene it stayed clear, its label unreadable.
            val l = maxOf(r.left, letterbox[0].toFloat())
            val rt = minOf(r.right, (letterbox[0] + letterbox[2]).toFloat())
            val b = maxOf(bottom, letterbox[1].toFloat())
            val t = minOf(top, (letterbox[1] + letterbox[3]).toFloat())
            if (rt > l && t > b) GLES30.glUniform2f(overLoc, (l + rt) / 2f, (b + t) / 2f)
            else GLES30.glUniform2f(overLoc, (r.left + r.right) / 2f, (bottom + top) / 2f)
            // Panels that hold text are frosted; buttons clear, so the bend shows.
            val sized = r.pane ?: r
            GLES30.glUniform1f(frostLoc, if (frosted(sized, viewH)) 1f else 0f)
            GLES30.glUniform2f(bendLoc, when (bend) { 1, 3 -> 1f; 4 -> 2f; else -> 0f }, if (r.pane != null) 1f else 0f)
            r.pane?.let {
                GLES30.glUniform4f(paneLoc, it.left, viewH - it.bottom, it.right, viewH - it.top)
                GLES30.glUniform1f(paneRadiusLoc, it.radius)
            }
            GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 6 * g * g)
        }
        GLES30.glDisable(GLES30.GL_SCISSOR_TEST)
        GLES30.glDisable(GLES30.GL_BLEND)
    }

    private fun blurPass(src: Int, dst: Int, dx: Float, dy: Float) {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, dst)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, src)
        GLES30.glUniform2f(Gl.uniform(blurProgram, "uStep"), dx * 1.5f, dy * 1.5f)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
    }

    private fun ensureTargets(w: Int, h: Int) {
        if (w == bw && h == bh) return
        release()
        GLES30.glGenFramebuffers(3, fbo, 0)
        for (i in 0..2) {
            tex[i] = Gl.texture2D(GLES30.GL_RGBA8, w, h, linear = true)
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo[i])
            GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, tex[i], 0)
        }
        aw = (w / AMBIENT_SCALE).coerceAtLeast(1)
        ah = (h / AMBIENT_SCALE).coerceAtLeast(1)
        GLES30.glGenFramebuffers(2, ambFbo, 0)
        for (i in 0..1) {
            amb[i] = Gl.texture2D(GLES30.GL_RGBA8, aw, ah, linear = true)
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, ambFbo[i])
            GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, amb[i], 0)
            GLES30.glClearColor(0f, 0f, 0f, 1f)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        }
        ambFresh = true
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        bw = w
        bh = h
    }

    fun release() {
        if (bw == 0) return
        GLES30.glDeleteFramebuffers(3, fbo, 0)
        GLES30.glDeleteTextures(3, tex, 0)
        GLES30.glDeleteFramebuffers(2, ambFbo, 0)
        GLES30.glDeleteTextures(2, amb, 0)
        bw = 0
        bh = 0
    }

    companion object {
        /**
         * Whether shape [r] is a panel that holds text, drawn frosted over the blurred copy; the
         * smaller ones are clear glass over the image itself.
         */
        fun frosted(r: GlassRect, viewH: Int) = minOf(r.right - r.left, r.bottom - r.top) > viewH * 0.16f

        private const val SCALE = 4
        private val FULL = floatArrayOf(0f, 0f, 1f, 1f)
        private const val AMBIENT_SCALE = 8
        /**
         * A shape is drawn as grid × grid squares; the sheen and the scene's light are worked out
         * at their corners. 4: against 8 no pixel differs by more than 16/255 (190 pixels of a
         * screen by more than 8), 2 shows kinks. adb `--ei glassgrid N`.
         */
        @Volatile var grid = 4
        /**
         * How a lit shape (an "on" chip, the selection pill, a dialog's main button) is filled, see
         * `GlassSheen.drawLit`: 1 = the accent with a faint gradient (owner: "bland… flat"),
         * 2 = tinted glass up to the edge: light caught inside the rim, a shaded far side, a rounder
         * body (what ships), 3 = that with the tint thinning out over its last dp (more of the rim's
         * light through it, at the price of a faint line inside the rim), 4 = 2 with a soft gloss on
         * the upper half, 5 = 2 with the rim left clear (owner: "looks like there is a border in
         * between"). adb `--ei glasslit N`.
         */
        @Volatile var litStyle = 2
        /**
         * How the glass bends what is behind it (owner, 2026-12-21, of the image's edge seen
         * through the hint: "just a straight line when it should curve a little at bottom and
         * top, and so does button"). 0 = the hand-tuned curve along the outline's normal, controls
         * on a pane bend nothing (1.0.0); 1 = a pane's ends domed like a drop's, a line near an
         * end bows (hand-tuned: no glass of a believable thickness does that); 2 = round
         * controls on a pane are lenses in it (`GlassRect.pane`); 3 = both, what ships (the owner,
         * 2026-12-21, having seen 4 beside it: "lets do 3. for now, but dont scrap 4; can be
         * worked on in the future"); 4 = refraction worked out from the control's size
         * (`refracted` in the shader), with those lenses ("isnt it 'physics'?"). There a
         * line that crosses a straight edge squarely stays straight, as behind real glass; it
         * curves at corners and through the lenses. GPU time on the X14 against 0: the same with
         * a hint up (3.83 / 3.86 ms a frame, 3: 4.06), +0.16 ms with the settings sheet open
         * (4.09 / 3.93, 3: 4.27). adb `--ei glassbend N`.
         */
        @Volatile var bendStyle = 3
        /**
         * The glass's size for [bendStyle] 4 (the shader's `refracted`). Physics: the index 1.5,
         * Snell's law at the surface, the straight path from there down to the image. Chosen, to
         * look like glass without the strong body effects the owner found "too strong": the
         * rounded edge is half the control's smaller half-size wide [0], 16 dp at most [1]
         * (4 dp at least); the glass is 0.85 of that thick [2] (1 would be a quarter circle,
         * upright at the rim, which draws the image together without limit there); the image
         * lies a quarter of the thickness under the glass [3]; a lens is 0.3 of its half-width
         * high [4]. With these a 38 dp button moves what it shows by 2.4 dp at most, a pane by
         * 4 dp, always from further inside (the hand-tuned curve pulled 6 to 20 dp in from
         * beyond the rim): `feedback/samples/2026-12-21-glass-bend/bend-curves.png`.
         * Also chosen: red and blue 5 % apart (about nine times a window glass's spread).
         * adb `--es glass a,b,c,d,e`.
         */
        @Volatile var glass = floatArrayOf(0.5f, 16f, 0.85f, 0.25f, 0.3f)
        /** Share of each new ambient copy taken (the rest stays from before). */
        private const val AMBIENT_EASE = 0.5f

        /**
         * The rim's look: 0 = the uniform hairline of before (kept to compare), 1 = the sheen
         * alone, 2 = sheen + the scene's light on the rims (what ships), 3 = that light stronger.
         * adb `--ei glassrim N`. Read by the GL thread and by the views (`GlassSheen`).
         */
        @Volatile var rimStyle = 2

        // The sheen round a shape, shared by the shader below and the views' hairline.
        const val SHEEN_PEAK = 0.66f
        const val SHEEN_BASE = 0.07f
        const val SHEEN_SECOND = 0.32f
        /** How far from the lit corner (as [sheen]'s u) the full light reaches. */
        const val SHEEN_REACH = 0.7f

        /**
         * The rim's brightness (a white's alpha) at a point of a shape. [u]: 1 at the lit
         * top-left corner of the shape's box, -1 at the far corner, 0 along the other diagonal
         * (u = y - x, with x rightwards and y upwards as shares, 0..1, of the box).
         */
        fun sheen(u: Float): Float {
            fun s(x: Float): Float { val t = (x / SHEEN_REACH).coerceIn(0f, 1f); return t * t * (3f - 2f * t) }
            return SHEEN_BASE + (SHEEN_PEAK - SHEEN_BASE) * s(u) + (SHEEN_SECOND - SHEEN_BASE) * s(-u)
        }

        /** Full-viewport triangle with texture coordinates in GL's own orientation (FBO to FBO). */
        private val PLAIN_VERTEX = """
            #version 300 es
            out vec2 vUv;
            void main() {
                vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
                gl_Position = vec4(pos, 0.0, 1.0);
                vUv = pos * 0.5 + 0.5;
            }
        """.trimIndent()

        /** Four bilinear taps (16 texels) per output pixel, so the small copy doesn't shimmer. */
        private val DOWN_FRAGMENT = """
            #version 300 es
            precision mediump float;
            in vec2 vUv;
            uniform sampler2D uImage;
            uniform vec2 uTexel;
            out vec4 fragColor;
            void main() {
                vec3 c = texture(uImage, vUv + vec2(-uTexel.x, -uTexel.y)).rgb + texture(uImage, vUv + vec2(uTexel.x, -uTexel.y)).rgb +
                         texture(uImage, vUv + vec2(-uTexel.x, uTexel.y)).rgb + texture(uImage, vUv + vec2(uTexel.x, uTexel.y)).rgb;
                fragColor = vec4(c * 0.25, 1.0);
            }
        """.trimIndent()

        /** 9-tap Gaussian (sigma 2 taps) along [uStep]. */
        private val BLUR_FRAGMENT = """
            #version 300 es
            precision mediump float;
            in vec2 vUv;
            uniform sampler2D uTex;
            uniform vec2 uStep;
            out vec4 fragColor;
            void main() {
                const float w0 = 0.2041637, w1 = 0.1801738, w2 = 0.1238315, w3 = 0.0662822, w4 = 0.0276306;
                vec3 c = texture(uTex, vUv).rgb * w0;
                c += (texture(uTex, vUv + uStep).rgb + texture(uTex, vUv - uStep).rgb) * w1;
                c += (texture(uTex, vUv + 2.0 * uStep).rgb + texture(uTex, vUv - 2.0 * uStep).rgb) * w2;
                c += (texture(uTex, vUv + 3.0 * uStep).rgb + texture(uTex, vUv - 3.0 * uStep).rgb) * w3;
                c += (texture(uTex, vUv + 4.0 * uStep).rgb + texture(uTex, vUv - 4.0 * uStep).rgb) * w4;
                fragColor = vec4(c, 1.0);
            }
        """.trimIndent()

        /**
         * A control's box as a grid of squares. The scene's light on it is worked out here, at
         * the grid's corners, and interpolated: it changes slowly across a shape (the ambient
         * copy is blurred a hand's width), and per pixel it cost 0.2 ms a frame on the main
         * screen and 0.65 ms with the settings sheet open (X14, 2026-12-19); here, nothing
         * measurable.
         */
        private val GLASS_VERTEX = """
            #version 300 es
            precision highp float;
            uniform vec2 uScreen;
            uniform vec4 uRect;          // left, bottom, right, top in GL pixels
            uniform vec4 uLetterbox;     // the image on screen: x, y, w, h in GL pixels
            uniform float uDp;
            uniform sampler2D uAmbient;  // the screen, tiny and blurred wide: the light the scene throws
            uniform vec2 uRim;           // sheen on the rim (0: the old line), the scene's light on it
            uniform int uGrid;           // squares a side
            out vec4 vLight;             // rgb: the scene's light reaching this part of the shape; a: the sheen here
            out vec3 vToImage;           // xy: the way to the image; z: 0 over the image, 1 off it
            void main() {
                int square = gl_VertexID / 6;
                int corner = gl_VertexID - square * 6;   // 00 10 01, 10 11 01
                vec2 t = vec2(float(square % uGrid + ((corner == 1 || corner == 3 || corner == 4) ? 1 : 0)),
                              float(square / uGrid + ((corner == 2 || corner == 4 || corner == 5) ? 1 : 0))) / float(uGrid);
                vec2 p = mix(uRect.xy - 1.0, uRect.zw + 1.0, t);
                gl_Position = vec4(p / uScreen * 2.0 - 1.0, 0.0, 1.0);
                // The sheen round the shape (GlassBackdrop.sheen): u = 1 at the lit top-left
                // corner, -1 at the far one. GL y points up.
                float u = t.y - t.x;
                vLight = vec4(0.0, 0.0, 0.0, $SHEEN_BASE + ${SHEEN_PEAK - SHEEN_BASE} * smoothstep(0.0, $SHEEN_REACH, u)
                    + ${SHEEN_SECOND - SHEEN_BASE} * smoothstep(0.0, $SHEEN_REACH, -u));
                vToImage = vec3(0.0);
                if (uRim.y <= 0.0) return;

                // Where this part of the glass looks: the image under it, or the nearest of it
                // from the margins (a little way in: the ambient copy fades into the black there).
                vec2 inset = min(vec2(24.0 * uDp), 0.5 * uLetterbox.zw);
                vec2 v = clamp(p, uLetterbox.xy + inset, uLetterbox.xy + uLetterbox.zw - inset) - p;
                float dist = length(v);
                vec3 amb = textureLod(uAmbient, (p + v) / uScreen, 0.0).rgb;
                // Its colour more than its brightness: a dim room still tints the rim, a bright
                // window doesn't flood it; black gives nothing.
                amb /= max(amb.r, max(amb.g, amb.b)) + 0.22;
                amb = max(mix(vec3(dot(amb, vec3(0.2126, 0.7152, 0.0722))), amb, 1.35), 0.0);
                float reach = 140.0 * uDp;
                float fall = 1.0 / (1.0 + dist * dist / (reach * reach));
                // Glass over the image is lit from all round: a little less there, or over a
                // bright scene the rim is one even line again and the sheen is lost in it.
                float share = 0.65 + 0.35 * smoothstep(22.0 * uDp, 60.0 * uDp, dist);
                vLight.rgb = amb * fall * share * uRim.y;
                vToImage = vec3(v / max(dist, 1.0), smoothstep(0.0, 16.0 * uDp, dist));
            }
        """.trimIndent()

        /**
         * One control as a slab of glass (see the class comment). The rounded rectangle's signed
         * distance gives the antialiased outline, the rim's normal and the bend. highp: pixel
         * coordinates beyond 2048 don't fit mediump.
         */
        private val GLASS_FRAGMENT = """
            #version 300 es
            precision highp float;
            uniform sampler2D uImage;    // the preview image (clear glass)
            uniform sampler2D uHeavy;    // the screen, small and well blurred (frosted glass)
            uniform vec2 uScreen;
            uniform vec4 uRect;          // left, bottom, right, top in GL pixels
            uniform float uRadius;
            uniform float uAlpha;
            uniform vec4 uClip;          // what its ancestors let it show, as uRect
            uniform vec4 uSolid;         // the part of that where it shows in full; it fades out between the two
            uniform float uFadePower;    // that fade's curve
            uniform vec2 uOver;          // the middle of its part over the image (GL pixels)
            uniform float uFrost;        // 0 = clear (buttons), 1 = frosted (panels holding text)
            uniform vec2 uBend;          // x: 1 = ends domed like a drop's, 2 = refraction worked out; y: 1 = a control on a pane, a lens in it
            uniform vec4 uPane;          // for a lens: its pane, as uRect
            uniform vec4 uGlass;         // the glass's size, see GlassBackdrop.glass
            uniform vec2 uGlassCap;
            uniform float uPaneRadius;
            uniform vec4 uLetterbox;     // the image on screen: x, y, w, h in GL pixels
            uniform vec4 uCrop;          // the part of the image the screen shows (x, y, w, h; the zoom, a filling viewfinder)
            uniform int uRotation;       // as the screen draws it
            uniform bool uMirror;
            uniform float uFrameKeep;    // share of the image on screen the recorded frame keeps; the rest is dimmed
            uniform bool uBandAcross;    // that band runs along the screen's width
            uniform float uDp;
            uniform vec2 uRim;           // sheen on the rim (0: the old line), the scene's light on it
            in vec4 vLight;              // from the vertex shader: the scene's light (rgb), the sheen (a)
            in vec3 vToImage;
            out vec4 fragColor;

            /**
             * What the screen shows at [p] (GL pixels): the image, dimmed outside the frame, black
             * around it. [w]: how many screen pixels one pixel of the glass takes in there; the
             * image's edge and the frame's are blended over that, or a bent edge shows steps.
             */
            vec3 screenAt(vec2 p, float w) {
                if (uFrost > 0.5) {
                    // A pane over the image shows the image, bent or not: past the image's edge
                    // the blurred copy runs into the black beside it, and a rim that draws in
                    // what lies beyond it showed that as a dark strip along the pane's edge.
                    // (Per axis, and only where the pane's own pixel is over the image.)
                    vec2 lo = uLetterbox.xy + 8.0 * uDp;
                    vec2 hi = uLetterbox.xy + uLetterbox.zw - 8.0 * uDp;
                    vec2 over = step(lo, gl_FragCoord.xy) * step(gl_FragCoord.xy, hi);
                    return texture(uHeavy, mix(p, clamp(p, lo, hi), over) / uScreen).rgb;
                }
                vec2 lo = p - uLetterbox.xy;
                vec2 hi = uLetterbox.xy + uLetterbox.zw - p;
                float cover = clamp(min(min(lo.x, lo.y), min(hi.x, hi.y)) / w + 0.5, 0.0, 1.0);
                if (cover <= 0.0) return vec3(0.0);
                vec2 uv = clamp(lo / uLetterbox.zw, 0.0, 1.0);
                uv.y = 1.0 - uv.y;  // texture row 0 = top of the screen
                float along = uBandAcross ? uv.y : uv.x;
                float size = uBandAcross ? uLetterbox.w : uLetterbox.z;
                float dim = mix(1.0, 0.38, clamp((abs(along - 0.5) - 0.5 * uFrameKeep) * size / w + 0.5, 0.0, 1.0)) * cover;
                if (uMirror) uv.x = 1.0 - uv.x;
                for (int i = 0; i < uRotation; i++) uv = vec2(uv.y, 1.0 - uv.x);
                uv = uCrop.xy + uv * uCrop.zw;
                return texture(uImage, uv).rgb * dim;
            }

            /**
             * Where glass of this outline, seen at [p], shows the screen from: the middle
             * magnified a little, the rim turned down steeply. [pane]: frosted, with text on it
             * (a gentler bend). [nOut]: the outline's outward normal at p; [eOut]: 1 at the rim,
             * 0 on the flat part.
             */
            vec2 through(vec2 p, vec4 rect, float radius, bool pane, out vec2 nOut, out float eOut) {
                vec2 c = 0.5 * (rect.xy + rect.zw);
                vec2 hs = 0.5 * (rect.zw - rect.xy);
                float r = min(radius, min(hs.x, hs.y));
                vec2 rel = p - c;
                vec2 q = abs(rel) - (hs - r);
                float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
                // Outward normal of the outline (the distance field's gradient).
                vec2 n = (q.x > 0.0 || q.y > 0.0) ? normalize(max(q, vec2(1e-3))) : (q.x > q.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
                n *= sign(rel + vec2(1e-4));
                float band = clamp(min(hs.x, hs.y) * (pane ? 0.25 : 0.5), 8.0, 90.0);
                float e = 1.0 - clamp(-d / band, 0.0, 1.0);
                // The way the surface turns down: along the outline's normal, or (a drop) towards
                // the outline of a pill of the same size with ends twice as long as it is thick,
                // so near an end the bend also leans along the edge and a line bows there.
                vec2 nb = n;
                float reach = band;
                if (uBend.x > 0.5) {
                    float rp = min(hs.x, hs.y);
                    vec2 k = hs.x > hs.y ? vec2(2.0, 1.0) : vec2(1.0, 2.0);
                    vec2 qp = (abs(rel) - max(hs - rp * k, 0.0)) / (k * k);
                    nb = normalize(max(qp, vec2(1e-3))) * sign(rel + vec2(1e-4));
                    reach = max(band, min(rp * 0.5, 90.0));
                }
                nOut = n;
                eOut = e;
                return c + rel / (pane ? 1.02 : 1.04) + nb * reach * 0.75 * pow(e, 2.2);
            }

            /** Red, green and blue of the screen for glass at [p] that looks [off] away: red bends a little less than blue. */
            vec3 spread(vec2 p, vec2 off, float w) {
                return vec3(screenAt(p + off * 1.05, w).r, screenAt(p + off, w).g, screenAt(p + off * 0.95, w).b);
            }

            /** The thickness of a control's glass: its edge's width (x) and its height on the flat part (y). */
            vec2 slab(vec2 hs) {
                float reach = clamp(uGlass.x * min(hs.x, hs.y), 4.0 * uDp, uGlass.y * uDp);
                return vec2(reach, uGlass.z * reach);
            }

            /**
             * Refraction worked out (owner, 2026-12-21: "cant it be calculated how much it bends
             * dependent on the shape, size of the element… isnt it 'physics'?"). The control is
             * glass of index 1.5 lying over the image, flat on top, its edge rounded off as a
             * circle's arc ([slab]); with [cap] (a round control on a pane) it is a lens instead:
             * a cap of that arc over its whole width, a quarter as high as its half-width, on glass
             * [under] thick. The eye looks straight down. Where the surface slopes by m, Snell's
             * law turns the ray towards the glass's inside by the angle whose tangent is
             * m (q - 1) / (q + m²), q = √(n² + (n² - 1) m²), and it reaches the image that far
             * times the glass under it further in. So the flat part shows the image as it is,
             * the edge draws it together, a lens magnifies. Returns where [p] shows the screen from.
             */
            vec2 refracted(vec2 p, vec4 rect, float radius, bool cap, float under, out vec2 nOut, out float eOut) {
                vec2 c = 0.5 * (rect.xy + rect.zw);
                vec2 hs = 0.5 * (rect.zw - rect.xy);
                float r = min(radius, min(hs.x, hs.y));
                vec2 rel = p - c;
                vec2 q = abs(rel) - (hs - r);
                float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
                vec2 n = (q.x > 0.0 || q.y > 0.0) ? normalize(max(q, vec2(1e-3))) : (q.x > q.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
                n *= sign(rel + vec2(1e-4));
                vec2 edge = cap ? vec2(1.0, uGlassCap.x) * min(hs.x, hs.y) : slab(hs);
                float rc = (edge.x * edge.x + edge.y * edge.y) / (2.0 * edge.y);   // the arc's radius
                float x = clamp(edge.x + d, 0.0, edge.x);                          // from where the flat part ends
                float w = sqrt(rc * rc - x * x);
                float m = x / w;                                                   // the surface's slope
                float depth = w - (rc - edge.y) + (cap ? under : uGlass.w * edge.y);   // glass under the surface, and the image a little below it
                float qn = sqrt(2.25 + 1.25 * m * m);
                nOut = n;
                eOut = x / edge.x;
                return p - n * depth * m * (qn - 1.0) / (qn + m * m);
            }

            void main() {
                vec2 p = gl_FragCoord.xy;
                vec2 c = 0.5 * (uRect.xy + uRect.zw);
                vec2 hs = 0.5 * (uRect.zw - uRect.xy);
                float r = min(uRadius, min(hs.x, hs.y));
                vec2 rel = p - c;
                vec2 q = abs(rel) - (hs - r);
                float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
                float a = clamp(0.5 - d, 0.0, 1.0) * uAlpha;
                // A scrolling list's rows fade out towards its edges: their glass with them.
                vec2 fadeLo = clamp((p - uClip.xy) / max(uSolid.xy - uClip.xy, vec2(0.01)), 0.0, 1.0);
                vec2 fadeHi = clamp((uClip.zw - p) / max(uClip.zw - uSolid.zw, vec2(0.01)), 0.0, 1.0);
                float fade = fadeLo.x * fadeLo.y * fadeHi.x * fadeHi.y;
                if (fade < 1.0) a *= pow(fade, uFadePower);

                bool frosted = uFrost > 0.5;
                bool lens = uBend.y > 0.5;
                vec2 n;
                float e;
                vec2 src;
                if (uBend.x > 1.5) {
                    // A lens stands on its pane: that glass and the gap under it lie below it.
                    src = refracted(p, uRect, uRadius, lens, (1.0 + uGlass.w) * slab(0.5 * (uPane.zw - uPane.xy)).y, n, e);
                } else {
                    src = through(p, uRect, uRadius, frosted && !lens, n, e);
                    if (lens) {
                        // A control on a pane: what the pane shows where this glass looks.
                        vec2 paneN;
                        float paneE;
                        src = through(src, uPane, uPaneRadius, frosted, paneN, paneE);
                    }
                }
                // How many screen pixels one pixel here takes in (worked out before the discard:
                // it needs the neighbours' values).
                float w = max(max(length(dFdx(src)), length(dFdy(src))), 1.0);
                if (a <= 0.0) discard;
                vec2 off = src - p;
                vec3 col;
                if (w > 1.3 && !frosted) {
                    // The edge draws the image together: two samples across what the pixel takes
                    // in, or fine detail flickers there as it moves.
                    vec2 half_ = 0.25 * min(w, 4.0) * n;
                    col = 0.5 * (spread(p, off - half_, w) + spread(p, off + half_, w));
                } else {
                    col = spread(p, off, w);
                }

                // Darker over bright scenes, so white labels stay readable.
                float bright = dot(texture(uHeavy, uOver / uScreen).rgb, vec3(0.2126, 0.7152, 0.0722));
                col *= 1.0 - (frosted ? 0.25 : 0.4) * smoothstep(0.35, 0.85, bright);

                // A little shade inside the far side (the light comes from the top left; GL y
                // points up), and the rim.
                float away = max(dot(n, normalize(vec2(0.55, -0.85))), 0.0);
                float inside = max(-d, 0.0);
                if (uRim.x <= 0.0) {
                    // Before 2026-12-19: one line, as bright all along every edge that faces the light.
                    float facing = max(dot(n, normalize(vec2(-0.55, 0.85))), 0.0);
                    col += exp(-inside / (1.2 * uDp)) * (0.10 + 0.55 * facing * facing) - 0.10 * e * e * e * away;
                    fragColor = vec4(col, a);
                    return;
                }
                // The sheen: under the views' hairline (the same gradient), its soft fall-off inwards.
                float line = exp(-inside / (0.9 * uDp));
                col += line * 0.5 * vLight.a * vec3(0.92, 0.97, 1.0) - 0.10 * e * e * e * away;

                // The scene's light (from the vertex shader): full where the rim faces the image,
                // a little round the corner, none on the far side; all round over the image.
                // On the line, and as a soft glow a few dp into the glass.
                float toward = mix(1.0, clamp((dot(n, vToImage.xy) + 0.35) / 1.35, 0.0, 1.0), vToImage.z);
                float glow = max(1.0 - inside / (13.0 * uDp), 0.0);
                col += vLight.rgb * (0.55 * line + 0.18 * glow * glow * glow) * toward;
                fragColor = vec4(col, a);
            }
        """.trimIndent()
    }
}
