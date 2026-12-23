package com.authrec.gl

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Carries the picture's brightness over a lens change. Every lens meters for itself: its exposure
 * starts anywhere, takes up to a second to settle, and can settle a stop or more away from the lens
 * before it (X14: the telephoto by itself exposes 1.7 EV less than with the main camera metering
 * for it). So the picture keeps the brightness it had, evened out against each frame's own
 * exposure, until the new lens has settled, and then goes over to that lens's own level: in about
 * two seconds in a clip, one without.
 *
 * What the same brightness is on another lens gets measured: the part of the scene both see is
 * compared cell by cell in their RAW, white-balanced, with ISO, shutter and f-number taken out
 * ([measure]). The rest is the lenses', not the scene's (their glass, what each sensor calls ISO 100),
 * so the activity remembers it per pair of lenses ([known]): it stands in where the first frames are too
 * dark or too bright to compare, and keeps a measurement within bounds that was taken while the phone
 * was being turned.
 *
 * All values are EV (log2). "Exposure" is log2(ISO × ns ÷ f-number²), a "level" exposure plus digital
 * gain: the exposure the picture looks like. No Android in here: tools/evosim runs it on made-up scenes.
 */
class LevelHandover(private val from: Level, ratio: Float, private val known: Float, private val easeSeconds: Float) {

    /**
     * How a lens left the picture: its last frame's level and exposure and the user's EV in it. And one of
     * its last few to compare with: how bright that was at each point of a grid before any gain
     * (Renderer.sampleShown; NaN: clipped), its exposure and its RAW's noise (FrameMeta.noise), if the lens says.
     */
    class Level(
        val lens: String,
        val equivMm: Float,
        val level: Float,
        val exposure: Float,
        val userEv: Float,
        val grid: FloatArray,
        val cols: Int,
        val rows: Int,
        val gridExposure: Float,
        val noise: FloatArray?,
        val atMs: Long,
    )

    /** The lens it took over from, and when that one's last frame was (elapsedRealtime). */
    val lens get() = from.lens
    val leftMs get() = from.atMs

    enum class Phase { HOLD, EASE, DONE }
    /** Holding the old brightness, on the way to the lens's own, or there (nothing left to do). */
    var phase = Phase.HOLD
        private set
    /** EV of gain to add to the last frame. */
    var ev = 0f
        private set

    /** How much more exposure this lens needs for the same brightness, as used; the frames it was measured on, and how far off that can be. */
    var difference = if (known.isNaN()) 0f else known
        private set
    var frames = 0
        private set
    var error = Float.NaN
        private set
    /** How far the lens's own level was from the brightness it took over, when it set out for it. */
    var offAtStart = 0f
        private set
    var seconds = 0f
        private set

    // The part of the frame both lenses see: its side in the old lens's frame and in this one's (0..1), a little inside its edge.
    private val sizeBefore = if (ratio > 1f) SEEN_BY_BOTH / ratio else SEEN_BY_BOTH
    private val sizeHere = if (ratio > 1f) SEEN_BY_BOTH else SEEN_BY_BOTH * ratio
    // Cells of about three samples a side in the lens that has fewer of them there.
    private val cellCols = (from.cols * min(sizeBefore, sizeHere) / 3f).toInt().coerceIn(2, 8)
    private val cellRows = (from.rows * min(sizeBefore, sizeHere) / 3f).toInt().coerceIn(2, 6)
    private val sum = FloatArray(cellCols * cellRows)
    private val count = IntArray(cellCols * cellRows)
    private val clipped = IntArray(cellCols * cellRows)
    // Each cell's mean, and how sure that is (its noise), in the old lens's last frame and in this one's.
    private val before = FloatArray(cellCols * cellRows)
    private val beforeNoise = FloatArray(cellCols * cellRows)
    private val here = FloatArray(cellCols * cellRows)
    private val hereNoise = FloatArray(cellCols * cellRows)
    private val measured = FloatArray(MATCH_FRAMES)
    private val errors = FloatArray(MATCH_FRAMES)

    private var level = Float.NaN
    private var speed = 0f
    private var eased = 0f
    private var still = 0
    private var lastOwn = Float.NaN

    init {
        cells(from.grid, from.noise, sizeBefore, before, beforeNoise)
    }

    /** The measured difference between the two lenses, if it's sure enough to be remembered (else NaN). */
    fun worthRemembering() = if (frames < 4 || error > 0.15f) Float.NaN else median(measured, frames).let { if (abs(it) < MOST_APART) it else Float.NaN }

    /** The next frames are still to be compared. */
    val measuring get() = phase != Phase.DONE && frames < MATCH_FRAMES && seconds < MATCH_SECONDS

    /**
     * One frame of the new lens: its [exposure] (NaN: not known), all the gain it would have by
     * itself ([gain]) and the user's EV in the two, and while [measuring] its [grid] (as [Level.grid])
     * and its RAW's [noise]. [locked]: exposure is locked, so the brightness stays as it was locked,
     * whatever this lens would do. Returns [ev].
     */
    fun frame(exposure: Float, gain: Float, userEv: Float, grid: FloatArray?, noise: FloatArray?, locked: Boolean, dt: Float): Float {
        val compare = grid != null && measuring
        seconds += dt
        if (phase == Phase.DONE) return ev
        if (exposure.isNaN()) { // it doesn't come: nothing to go by
            if (!level.isNaN() || seconds > HOLD_MOST) finish()
            return ev
        }
        val first = level.isNaN()
        if (compare) measure(grid!!, noise, exposure, first)
        // The user's EV apart: it's theirs to move at any time, and shows at once.
        val own = exposure + gain - userEv
        still = if (abs(own - lastOwn) < 0.02f) still + 1 else 0
        lastOwn = own
        if (phase == Phase.HOLD) {
            level = from.level - from.userEv + difference
            if (!locked && seconds >= HOLD_LEAST && (still >= STILL_FRAMES || seconds >= HOLD_MOST)) {
                phase = Phase.EASE
                offAtStart = own - level
            }
        } else if (!locked) {
            eased += dt
            // Critically damped, so it sets out and arrives gently. After a while it follows ever more
            // closely, or a scene that keeps changing (a pan) would never let it arrive.
            val lag = easeSeconds * (1f - smooth((eased - 3f) / 2f))
            if (lag < 0.03f) {
                level = own
                speed = 0f
            } else ease(own, lag, dt)
            if (abs(own - level) < 0.015f && abs(speed) < 0.05f) {
                finish()
                return ev
            }
        }
        // Never under 0 EV of gain (unless the lens is there by itself): what the sensor clipped would turn
        // grey. And not without end: a lens can start in near darkness.
        ev = (level - own).coerceIn(min(0f, -max(gain, 0f)), max(0f, MOST - gain))
        return ev
    }

    private fun finish() {
        phase = Phase.DONE
        ev = 0f
    }

    private fun ease(target: Float, lag: Float, dt: Float) {
        val w = 2f / lag
        val x = w * dt
        val decay = 1f / (1f + x + 0.48f * x * x + 0.235f * x * x * x)
        val most = FASTEST / easeSeconds * lag
        val off = (level - target).coerceIn(-most, most)
        val near = level - off
        val step = (speed + w * off) * dt
        speed = (speed - w * step) * decay
        level = near + (off + step) * decay
    }

    /**
     * Compares this frame with the one the old lens left; the median of the frames so far counts.
     *
     * The cells vote on it: the difference is the one at which as many of them are brighter here as
     * there. Each has one vote and no more, and less of one where noise, or how well the two pictures
     * can lie on top of each other, leaves it open. So one lamp decides nothing, as it does in any
     * sum of them (X14 in a dim room, 1x to 2.6x: 0.5 to 1.3 EV from change to change; by votes 1.2
     * to 1.45, 2026-12-22), and cells that say nothing one by one, for noise, still do together.
     */
    private fun measure(grid: FloatArray, noise: FloatArray?, exposure: Float, first: Boolean) {
        cells(grid, noise, sizeHere, here, hereNoise)
        var both = 0
        for (i in here.indices) if (!before[i].isNaN() && !here[i].isNaN()) both++
        if (both < max(4, here.size / 5)) return
        val apart = from.gridExposure - exposure
        var low = -MOST_APART - 1f
        var high = MOST_APART + 1f
        repeat(12) {
            val middle = (low + high) / 2f
            if (vote(middle + apart) > 0f) low = middle else high = middle
        }
        val at = (low + high) / 2f
        // How far the votes, being as scattered as they are, can have moved it.
        val slope = (vote(at + apart - 0.1f) - vote(at + apart + 0.1f)) / 0.2f
        vote(at + apart)
        val off = sqrt(scatter) / max(slope, 1e-3f)
        if (off > 0.5f) return
        measured[frames] = at
        errors[frames] = off
        frames++
        error = median(errors, frames)
        val now = median(measured, frames)
        // Cells that disagree among themselves say the phone was moved: then what's known counts for more.
        val bound = OFF_KNOWN * (1f - smooth((error - 0.1f) / 0.2f))
        val wanted = when {
            !known.isNaN() -> known + (now - known).coerceIn(-bound, bound)
            // Nothing known: no two lenses are further apart than this, whatever the phone was turned from and to.
            else -> now.coerceIn(-MOST_APART, MOST_APART)
        }
        // The first frame's counts at once; what the next ones correct isn't to be seen.
        difference = if (first || (frames == 1 && known.isNaN() && seconds < 0.1f)) wanted else difference + (wanted - difference) * 0.25f
    }

    /** How many more cells are brighter in the old lens's frame than here, with this one lifted by [ev]; [scatter]: their votes squared and summed. */
    private fun vote(ev: Float): Float {
        val lift = 2f.pow(ev)
        var votes = 0f
        scatter = 0f
        for (i in here.indices) {
            val a = before[i]
            val b = here[i] * lift
            if (a.isNaN() || b.isNaN()) continue
            val overlay = OVERLAY * max((a + b) / 2f, 0f)
            val open = beforeNoise[i] * beforeNoise[i] + BLACK * BLACK + (hereNoise[i] * hereNoise[i] + BLACK * BLACK) * lift * lift + overlay * overlay
            val v = ((a - b) / sqrt(open)).coerceIn(-1f, 1f)
            votes += v
            scatter += v * v
        }
        return votes
    }
    private var scatter = 0f

    /** The mean of each cell of the middle [size] of a frame (NaN: clipped in part) and its noise. */
    private fun cells(grid: FloatArray, noise: FloatArray?, size: Float, out: FloatArray, outNoise: FloatArray) {
        val shot = noise?.getOrNull(0) ?: 2e-3f
        val read = noise?.getOrNull(1) ?: 1e-5f
        sum.fill(0f)
        count.fill(0)
        clipped.fill(0)
        for (gy in 0 until from.rows) {
            val v = ((gy + 1f) / (from.rows + 1) - 0.5f) / size + 0.5f
            if (v < 0f || v >= 1f) continue
            val row = (v * cellRows).toInt() * cellCols
            for (gx in 0 until from.cols) {
                val u = ((gx + 1f) / (from.cols + 1) - 0.5f) / size + 0.5f
                if (u < 0f || u >= 1f) continue
                val i = row + (u * cellCols).toInt()
                val x = grid[gy * from.cols + gx]
                if (x.isNaN()) clipped[i]++ else sum[i] += x
                count[i]++
            }
        }
        for (i in out.indices) {
            out[i] = if (count[i] < 2 || clipped[i] * 8 > count[i]) Float.NaN else sum[i] / (count[i] - clipped[i])
            outNoise[i] = if (count[i] < 2) 0f else sqrt((shot * max(out[i], 0f) + read) / count[i])
        }
    }

    private val sorted = FloatArray(MATCH_FRAMES)

    private fun median(a: FloatArray, n: Int): Float {
        a.copyInto(sorted, 0, 0, n)
        sorted.sort(0, n)
        return if (n % 2 == 1) sorted[n / 2] else (sorted[n / 2 - 1] + sorted[n / 2]) / 2f
    }

    private fun smooth(t: Float) = t.coerceIn(0f, 1f).let { it * it * (3f - 2f * it) }

    companion object {
        /** The easing's time constant (s), in a clip and without; nine tenths of the way take about twice that. */
        const val EASE_CLIP = 0.8f
        const val EASE_VIEW = 0.35f
        /** A brightness older than this isn't one to start from. */
        const val TOO_OLD_MS = 6000L
        private const val SEEN_BY_BOTH = 0.94f
        private const val MATCH_FRAMES = 12
        private const val MATCH_SECONDS = 1f
        /** How far a measurement may take the difference from what is known of the two lenses; how far apart two lenses can be at all. */
        private const val OFF_KNOWN = 0.3f
        private const val MOST_APART = 2f
        /** The old brightness is held until exposure and gain have stood still for a few frames; these are its limits (s). */
        private const val STILL_FRAMES = 5
        private const val HOLD_LEAST = 0.25f
        private const val HOLD_MOST = 1.2f
        /** The most EV a second, times the easing's time constant; the most gain in all. */
        private const val FASTEST = 1.6f
        private const val MOST = 8f
        /** Of a cell's mean: how far two lenses' pictures of the same spot differ anyway (they don't lie exactly on top of each other), and how well the black level is known. */
        private const val OVERLAY = 0.2f
        private const val BLACK = 0.0002f
    }
}
