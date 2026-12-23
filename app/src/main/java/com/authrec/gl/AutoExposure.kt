package com.authrec.gl

import kotlin.math.abs
import kotlin.math.log2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * Auto exposure of the app's own, for a lens opened by itself that the phone runs through a combined
 * camera (camera.LensRoutes). By itself the phone's own may not be up to it: the X14's telephoto
 * measures once, when the camera opens or the request changes, and then holds that, "converged",
 * whatever the light does (six times as much of it for four seconds: not a step). It also never
 * exposes longer than 1/100 s, and its ISP shows a dim room 1 to 2.5 EV darker than the combined
 * camera (2026-12-22). White balance and focus work there.
 *
 * So the app aims where the phone's own exposure does on its other lenses: at the mean brightness of
 * the picture as a display shows it, less in the dark. What was measured on the X14's main camera and
 * on its 2.6x through the combined camera lies on one line over 6 EV of light ([AIM], [AIM_PER_EV]).
 * Another phone's may lie off it, and daylight wasn't measured: [habit] says how far, from the way the
 * last lens left the picture, and this one goes as far.
 *
 * "Exposure" here is log2(ISO × ns ÷ f-number²), as in [LevelHandover], and the light is the RAW's
 * brightness less that: the same on every lens. No Android in here: tools/evosim runs it on made-up scenes.
 */
class AutoExposure(private val cols: Int, private val rows: Int, /** EV this phone's own exposure lies above the line ([habit]). */ private val offset: Float = 0f) {

    // Means of 3 × 3 samples: in the dark a single one is all noise, and the brightness of noise isn't the picture's.
    private val cellCols = cols / CELL
    private val cellRows = rows / CELL
    private val shown = FloatArray(cellCols * cellRows)
    private val weight = FloatArray(cellCols * cellRows)
    private var weights = 0f
    private var logMean = 0f

    /** Takes in a frame's RAW samples with their shading gains. [spot]: a tapped point (x, y, 0..1) that counts more than the rest. */
    private fun measure(grid: FloatArray, shade: FloatArray, spot: FloatArray?) {
        var logs = 0f
        var near = 0
        for (cy in 0 until cellRows) for (cx in 0 until cellCols) {
            var sum = 0f
            for (y in cy * CELL until (cy + 1) * CELL) for (x in cx * CELL until (cx + 1) * CELL) sum += grid[y * cols + x] * shade[y * cols + x]
            val v = max(sum / (CELL * CELL), DARKEST)
            val i = cy * cellCols + cx
            shown[i] = v.pow(1 / GAMMA)
            logs += log2(v)
            weight[i] = 1f
            if (spot != null && abs((cx + 0.5f) / cellCols - spot[0]) < SPOT && abs((cy + 0.5f) / cellRows - spot[1]) < SPOT) {
                weight[i] = 0f // for now: marked
                near++
            }
        }
        logMean = logs / shown.size
        if (near > 0) for (i in weight.indices) if (weight[i] == 0f) weight[i] = SPOT_SHARE / (1 - SPOT_SHARE) * (shown.size - near) / near
        weights = weight.sum()
    }

    /** The picture's mean brightness on a display (0..1) with [gain] EV on top of the RAW. */
    private fun brightness(gain: Float): Float {
        val k = 2f.pow(gain / GAMMA)
        var sum = 0f
        for (i in shown.indices) sum += weight[i] * min(shown[i] * k, 1f)
        return sum / weights
    }

    private fun aim(light: Float) = (AIM + AIM_PER_EV * (light - AIM_LIGHT)).coerceIn(AIM_LEAST, AIM_MOST)

    /**
     * How many EV more exposure (or less) this frame needed: with [gain] EV of digital gain (the user's
     * EV not in it) it has the brightness aimed at. [exposure]: the frame's.
     */
    fun missing(grid: FloatArray, shade: FloatArray, gain: Float, exposure: Float, spot: FloatArray? = null): Float {
        measure(grid, shade, spot)
        light = logMean - exposure
        val aim = aim(light)
        var low = -MOST
        var high = MOST
        repeat(12) {
            val middle = (low + high) / 2
            if (brightness(gain + middle) < aim) low = middle else high = middle
        }
        return (low + high) / 2 + offset
    }

    /** How much light a frame shows, taken with [exposure]. */
    fun light(grid: FloatArray, shade: FloatArray, exposure: Float): Float {
        measure(grid, shade, null)
        light = logMean - exposure
        return light
    }

    /** How many EV above the line the phone's own exposure left this picture (without [offset]). */
    fun habit(grid: FloatArray, shade: FloatArray, gain: Float, exposure: Float) =
        (offset - missing(grid, shade, gain, exposure)).also { shownMean = brightness(gain) }

    /** For the log: the light and the picture's brightness, as last measured. */
    var light = 0f
        private set
    var shownMean = 0f
        private set

    // ---- The way there, ten times a second ----

    private var resting = false
    private var off = 0

    /**
     * The next exposure (ISO × ns) on the way from [now] to [wanted]. Once there it stays until the
     * picture has been a fifth of a stop off for a moment: a subject moving about isn't a change of
     * light. [moved]: the user moved EV, which shows at once. [opening]: the camera has only just
     * opened, and gets there without ado.
     */
    fun step(now: Double, wanted: Double, moved: Boolean, opening: Boolean = false): Double {
        val ev = log2(wanted / now)
        if (moved || opening) resting = false
        if (resting) {
            off = if (abs(ev) > 0.2) off + 1 else 0
            if (off < 3) return now
            resting = false
        }
        off = 0
        if (abs(ev) < 0.04) resting = true
        return now * 2.0.pow(if (opening) ev * 0.7 else (ev * 0.35).coerceIn(-FASTEST, FASTEST))
    }

    companion object {
        private const val CELL = 3
        private const val GAMMA = 2.2f
        private const val DARKEST = 1e-4f
        /** The aim at [AIM_LIGHT] (a dim room), how much more it is per EV of light, and its limits. */
        private const val AIM = 0.185f
        private const val AIM_PER_EV = 0.041f
        private const val AIM_LIGHT = -41.8f
        private const val AIM_LEAST = 0.08f
        private const val AIM_MOST = 0.50f
        private const val MOST = 6f
        /** EV in a tenth of a second. */
        private const val FASTEST = 0.5
        /** Half the side of the spot around a tap (as the phone's metering region has it), and its share of the whole. */
        private const val SPOT = 0.06f
        private const val SPOT_SHARE = 0.8f
        /** Of a frame's time, how much of it the shutter may be open. */
        private const val ROOM = 0.97

        /**
         * ISO and shutter for [exposure] (ISO × ns): the lowest ISO first, up to two periods of the lamps'
         * flicker (1/50 s; [flickerNs] is one), then ISO, all of it, and only when that falls short by
         * half a stop the longest shutter the frame has room for ([now], the shutter it has, keeps it from
         * going back and forth there). What's missing until then is made up by gain (Renderer's
         * exposureComp). The X14's own goes to 1/33 s from ISO 1900 of 3200 on, but by the main camera's
         * needs: its 2.6x is still at 1/50 s in the light that would take by itself, and shows more of
         * every movement. Never between one and two periods: that flickers. And never the whole frame,
         * the sensor needs a moment between two: at 1/25 s the X14 came to 24.96 fps instead of 25
         * (2026-12-22; its own exposure stays at 1/33 s there).
         */
        fun split(exposure: Double, isoLeast: Int, isoMost: Int, shortestNs: Long, frameNs: Double, flickerNs: Double, now: Long = 0): Pair<Int, Long> {
            val room = frameNs * ROOM
            val periods = (room / flickerNs).toInt()
            val longest = if (periods >= 1) periods * flickerNs else room
            val usual = min(2 * flickerNs, longest)
            val t = when {
                exposure > isoMost * (if (now > usual * 1.01) 1.25 else 1.4) * usual -> longest
                exposure >= isoLeast * usual -> usual
                exposure >= isoLeast * flickerNs && flickerNs < usual -> flickerNs
                else -> max(exposure / isoLeast, shortestNs.toDouble())
            }
            return (exposure / t).toInt().coerceIn(isoLeast, isoMost) to t.toLong()
        }
    }
}
