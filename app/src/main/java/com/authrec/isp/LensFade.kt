package com.authrec.isp

import com.authrec.stab.LensMatch
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * One change of lens inside the ISP source's stream, made soft. The camera has only one lens in the stream at a
 * time, so the last picture of the old one is kept and lies over the new one's: first exactly where it was, the
 * new one moved, sized and tinted to fit under it ([LensMatch]); then it fades out, while the view goes on to where
 * the new lens really points and to its own colours.
 *
 * Places are shares of the shown picture ("w", 0..1 across what the zoom leaves). What is at w of the kept picture is at
 * ½ + (w − ½) · [size] + ([x], [y]) of the new one's. pace: how fast the picture grew just before the change (the
 * logarithm of a frame's step), rush: how much faster than that the camera zooms now (the same, a second): a long lens
 * asked for less than its whole frame stands still while the camera zooms on, and the next one would set off at full speed. Only numbers here; [IspRenderer] draws.
 */
internal class LensFade(size: Float, x: Float, y: Float, val tint: FloatArray?, bend: FloatArray?, pace: Float = 0f, private val rush: Float = 0f, room: Float = 9f) {
    var size = size; private set
    var x = x; private set
    var y = y; private set
    /** Seconds since the change. */
    var t = 0f; private set
    /** How the two lay to each other at first: where the view starts from. */
    private val size0 = size / exp(pace)
    /**
     * Only as far to the side as costs little: a new picture that lies far off (the phone moves its crop to line its lenses up,
     * and now and then by a sixth of the picture to the wrong place) would have to be enlarged by half to fill the
     * screen from there: a lunge into the corner (fork, 2026-12-22). The rest is left to the fade, the kept picture staying where it is.
     */
    private val far = max(0f, room - min(size, 1f) + 0.06f) / 2f
    private val x0 = x.coerceIn(-far, far)
    private val y0 = y.coerceIn(-far, far)
    private val leftX = x - x0
    private val leftY = y - y0
    /** Where the kept picture is drawn: as [x], [y], but for what isn't made up for. */
    val keptX get() = x - leftX
    val keptY get() = y - leftY
    /** Place by place on top of that (LensMatch.Fit.bend), and the size the new picture was looked at with. */
    val bend = FloatArray(LensMatch.GX * LensMatch.GY * 2).also { b -> bend?.copyInto(b) }
    var looked = size; private set

    val over get() = t >= TINT_S
    /** The kept picture is still to be seen. */
    val fading get() = t < FADE_S

    fun step(dt: Float) { t += dt }

    /** The new lens's picture, looked at [by] times its shown size, was found to lie so. */
    fun found(by: Float, fit: LensMatch.Fit) {
        looked = by
        size = by * fit.whole.scale
        x = by * fit.whole.dx
        y = by * fit.whole.dy
        for (i in bend.indices) bend[i] += (fit.bend[i] - bend[i]) * 0.5f
    }
    /** Not found this time: the camera has zoomed on by [times], nothing else is known. */
    fun assume(times: Float) { size *= times; x *= times; y *= times; looked *= times }

    /** How much of the kept picture is seen. The first frame of the new lens has some of it already, or the picture would stand still for one. */
    val alpha get() = 1f - smooth(t / FADE_S)
    /** From the kept picture's shape (0) to the new one's (1). */
    val bent get() = smooth(t / FADE_S)
    /** How much of the kept picture's colours the new one has. */
    val tinted get() = 1f - smooth((t - FADE_S) / (TINT_S - FADE_S))

    /** The part of the new picture shown: at w of the screen, ½ + (w − ½) · [0] + ([1], [2]) of it. [room]: 1 / the share of the image that is shown, so how far there is picture past the edge. */
    fun view(room: Float): FloatArray {
        val left = 1f - smooth((t - MOVE_AT_S) / MOVE_S)
        val dx = x0 * left
        val dy = y0 * left
        val since = (t - FRAME_S).coerceIn(0f, MOVE_S)
        val s = size0.pow(left) * exp(rush * since * (1f - since / MOVE_S).pow(2))
        // Where the new picture ends short of the edge, a little larger: well before the kept one is gone.
        val fits = min(s, room - 2f * max(abs(dx), abs(dy)))
        return floatArrayOf(s + (fits - s) * smooth(t / REACH_S), dx, dy)
    }

    companion object {
        const val FADE_S = 0.24f
        private const val REACH_S = 0.14f
        private const val FRAME_S = 1 / 30f
        private const val MOVE_AT_S = 0.06f
        private const val MOVE_S = 0.5f
        const val TINT_S = 1.5f
        fun smooth(v: Float): Float = v.coerceIn(0f, 1f).let { it * it * (3f - 2f * it) }

        /** [crop] (x, y, width, height; shares of the image, of which the middle 1/[room] is shown) seen through [view], again in shares of the image. */
        fun newCrop(crop: FloatArray, view: FloatArray, room: Float) = floatArrayOf(
            0.5f + (crop[0] - 0.5f) * view[0] + view[1] / room, 0.5f + (crop[1] - 0.5f) * view[0] + view[2] / room, crop[2] * view[0], crop[3] * view[0])
        /** The same places in the kept picture (shares of that). */
        fun keptCrop(crop: FloatArray, view: FloatArray, room: Float, size: Float, x: Float, y: Float) = floatArrayOf(
            0.5f + ((crop[0] - 0.5f) * room * view[0] + view[1] - x) / size, 0.5f + ((crop[1] - 0.5f) * room * view[0] + view[2] - y) / size,
            crop[2] * room * view[0] / size, crop[3] * room * view[0] / size)
    }
}
