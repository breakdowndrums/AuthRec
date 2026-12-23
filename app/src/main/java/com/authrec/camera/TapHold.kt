package com.authrec.camera

import kotlin.math.log2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * How long a tapped spot keeps the focus: until the camera looks at something else. A tap helps the
 * autofocus out, it doesn't end it ("AF: Auto" stays on the button), but nothing ever took it back:
 * tapped at 20 cm and turned to the far side of the room, focus stayed at 20 cm (owner, 2026-12-23,
 * "bothering me for the longest time"). Watching the spot's sharpness can't tell: that is only
 * comparable with itself, and another scene out of focus may well measure as sharp.
 *
 * So the picture itself is compared with the one of the tap, in coarse cells: its pattern of light
 * and dark in stops, so a change of exposure doesn't count, moved about by up to [MAX_SHIFT_X] cells,
 * so framing the shot anew or an unsteady hand doesn't either. It's never brought up to date: a slow
 * pan leaves the scene as well as a quick one. And while what was tapped is still where it was tapped
 * (a subject followed past a changing background), it keeps the focus.
 *
 * A long press ("AF: Locked") holds whatever comes; this isn't asked then. No Android in here:
 * tools/evosim runs it on real clips.
 */
class TapHold(private val u: Float, private val v: Float) {
    /**
     * The picture in [COLS] × [ROWS] cells, brightness in stops with the exposure taken out. What
     * was over [ceiling] was clipped, what was under [floor] lost in the dark.
     */
    class Shot(val cells: FloatArray, val floor: Float, val ceiling: Float)

    private var before: Shot? = null
    private var gone = -1L
    /** How much of the tap's scene is still there, and of the spot: 1 all of it, 0 nothing (for the log). */
    var scene = 1f
        private set
    var spot = 1f
        private set
    /** The best a shot of the same scene has matched: in the dark noise alone keeps that well under 1. */
    private var best = 0f
    private var shots = 0

    /** The newest [shot], a few times a second. True: the tap's scene is gone, focus is the camera's again. */
    fun look(ms: Long, shot: Shot): Boolean {
        val then = before
        if (then == null) {
            before = shot
            return false
        }
        scene = alike(then, shot, 0, 0, 0, COLS - 1, 0, ROWS - 1)
        if (scene < SAME) for (dy in -MAX_SHIFT_Y..MAX_SHIFT_Y) for (dx in -MAX_SHIFT_X..MAX_SHIFT_X) {
            scene = max(scene, alike(then, shot, dx, dy, 0, COLS - 1, 0, ROWS - 1) - SHIFT_COSTS * sqrt((dx * dx + dy * dy).toFloat()))
        }
        if (shots < 5) shots++
        best = max(best, scene)
        spot = spotAlike(then, shot)
        // Too dark to know even the same scene again: nothing to go by.
        val left = shots >= 5 && best > KNOWN && scene < min(SAME, best * 0.65f) && spot < SPOT_SAME
        if (!left) {
            gone = -1
            return false
        }
        if (gone < 0) gone = ms
        return ms - gone >= GONE_MS
    }

    /** What's around the spot against the tap's (a cell's play either way), 0 if there was too little to know it by. */
    private fun spotAlike(then: Shot, now: Shot): Float {
        val cx = (u * COLS).toInt().coerceIn(2, COLS - 3)
        val cy = (v * ROWS).toInt().coerceIn(2, ROWS - 3)
        if (contrast(then, cx - 2, cx + 2, cy - 2, cy + 2) < SPOT_CONTRAST) return 0f
        var most = 0f
        for (dy in -1..1) for (dx in -1..1) most = max(most, alike(then, now, dx, dy, cx - 2, cx + 2, cy - 2, cy + 2))
        return most
    }

    private fun contrast(s: Shot, x0: Int, x1: Int, y0: Int, y1: Int): Float {
        var sum = 0f
        var squares = 0f
        var n = 0
        for (y in y0..y1) for (x in x0..x1) {
            val a = s.cells[y * COLS + x].coerceIn(s.floor, s.ceiling)
            sum += a
            squares += a * a
            n++
        }
        return sqrt(max(0f, squares / n - (sum / n) * (sum / n)))
    }

    /**
     * How alike [a]'s cells x0..x1, y0..y1 and [b]'s are, those moved by [dx], [dy]: 1 the same pattern,
     * 0 nothing in common. Two pictures with hardly a pattern count as the same ([FLAT]). Both are cut
     * to the range both could see.
     */
    private fun alike(a: Shot, b: Shot, dx: Int, dy: Int, x0: Int, x1: Int, y0: Int, y1: Int): Float {
        val lo = max(a.floor, b.floor)
        val hi = max(lo, min(a.ceiling, b.ceiling))
        val ca = a.cells
        val cb = b.cells
        var sa = 0f
        var sb = 0f
        var aa = 0f
        var bb = 0f
        var ab = 0f
        var n = 0
        for (y in max(y0, -dy)..min(y1, ROWS - 1 - dy)) {
            var i = y * COLS + max(x0, -dx)
            var j = (y + dy) * COLS + max(x0, -dx) + dx
            for (x in max(x0, -dx)..min(x1, COLS - 1 - dx)) {
                var p = ca[i++]
                var q = cb[j++]
                if (p < lo) p = lo else if (p > hi) p = hi
                if (q < lo) q = lo else if (q > hi) q = hi
                sa += p
                sb += q
                aa += p * p
                bb += q * q
                ab += p * q
                n++
            }
        }
        if (n == 0) return 0f
        val va = aa / n - (sa / n) * (sa / n)
        val vb = bb / n - (sb / n) * (sb / n)
        val cov = ab / n - (sa / n) * (sb / n)
        return (cov + FLAT) / ((va + vb) / 2f + FLAT)
    }

    companion object {
        const val COLS = 21
        const val ROWS = 15
        /** The scene may have moved by a quarter of the picture. */
        private const val MAX_SHIFT_X = 5
        private const val MAX_SHIFT_Y = 4
        private const val SAME = 0.65f
        /** Off the likeness for every cell moved: far-off matches are more often chance. */
        private const val SHIFT_COSTS = 0.03f
        private const val KNOWN = 0.45f
        private const val SPOT_SAME = 0.75f
        /** Stops of contrast around the spot for it to be known again by. */
        private const val SPOT_CONTRAST = 0.3f
        /** (Stops squared.) */
        private const val FLAT = 0.02f
        private const val GONE_MS = 600L

        /** Cells of [grid] (linear, black off, [shade] = the lens shading's gain), sampled [cols] wide, summed over [frames] frames. */
        fun shot(sums: FloatArray, frames: Int, exposure: Double): Shot {
            val off = if (exposure.isNaN() || exposure <= 0.0) 0f else log2(exposure.toFloat())
            val per = 1f / (frames * SAMPLES)
            return Shot(FloatArray(COLS * ROWS) { log2(max(sums[it] * per, 1e-5f)) - off }, log2(DARK) - off, log2(CLIPPED) - off)
        }
        /** Grid samples a side of a cell, and what of the sensor's range counts as too dark, and as clipped. */
        const val SIDE = 3
        private const val SAMPLES = SIDE * SIDE
        private const val DARK = 0.001f
        private const val CLIPPED = 0.8f
    }
}
