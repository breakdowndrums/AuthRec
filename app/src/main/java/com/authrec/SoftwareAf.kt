package com.authrec

import android.os.Handler
import android.os.SystemClock
import com.authrec.gl.Renderer
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Contrast-detect autofocus for lenses whose ISP autofocus doesn't run for third-party apps
 * (Xiaomi's hidden telephoto). Sweeps the lens coarsely across its range, then finely around the
 * sharpest position, and fits a parabola through the best three points.
 *
 * Timing matters more than anything else here: the camera *reports* a new focus distance at
 * once, but the lens physically takes ~4–5 frames to get there, and a measurement taken early is
 * the previous position's sharpness. So the coarse pass moves fast (it only has to find the
 * neighbourhood, and its fine window is wide enough to absorb the lag) and the fine pass waits
 * [FINE_SETTLE_FRAMES] frames per position, only counting frames exposed after the move.
 *
 * In continuous mode it keeps watching the same region after locking and refocuses when
 * sharpness drops and stays down (subject or framing changed): a short local search first,
 * a full sweep only if the peak has moved outside it.
 *
 * A tapped spot ([start] with spot = true) is handled as "this subject": of the coarse sweep's
 * peaks it takes the nearest clear one rather than the strongest (a subject in front of busy
 * background has the weaker peak: on the X14's 2.6x and the 15 Ultra's telephotos focus went to
 * the leaves behind a tapped berry), and following it waits longer before refocusing and only
 * ever searches near it, so a gust or a shaky hand can't send focus back to the background.
 * It goes by whichever measure of detail stands clear of the noise ([FocusCurve]); if none does,
 * or the spot has gone where searching near it finds nothing any more, it says so ([onNothing])
 * instead of settling just anywhere. (Another scene altogether: camera.TapHold.)
 *
 * Positions are spaced evenly in sqrt(diopters), which puts more of them near infinity.
 */
class SoftwareAf(
    private val handler: Handler,
    private val renderer: Renderer,
    private val minFocusDiopters: Float,
    /** Now, on the clock the camera's frame timestamps use. */
    private val sensorClockNs: () -> Long,
    private val moveLens: (diopters: Float) -> Unit,
    private val onLocked: (diopters: Float) -> Unit,
    /** A tapped spot shows nothing to focus on, or not any more; the search is over. */
    private val onNothing: () -> Unit = {},
) {
    private enum class Phase { IDLE, COARSE, FINE, LOCAL, MONITOR }

    private var phase = Phase.IDLE
    private var continuous = false
    private var spot = false
    /** Times a spot's local search has been moved along because its peak sat at the edge. */
    private var localShifts = 0
    private var plan: List<Float> = emptyList()
    private val results = mutableListOf<Pair<Float, Float>>()
    private var step = 0
    private var minFrame = 0L
    private var stepStarted = 0L
    private var locked = 0f
    private var baseline = 0f
    private var lowFrames = 0
    private var lastFrameSeen = 0L
    /** Frames exposed before this (sensor clock) predate the current move and are ignored. */
    private var movedAtNs = 0L
    /** A spot's search: what it has seen, the measure it goes by, and what that shows out of focus. */
    private val curve = FocusCurve(Renderer.SPOT_MEASURES)
    private var measure = 0
    private var floor = 0f
    /** The first of a position's two readings, and its frame. */
    private var reading: FloatArray? = null
    private var readingFrame = 0L
    /** What a followed spot shows lately, over a few frames, and from how many. */
    private var lately = 0f
    private var latelyFrames = 0

    /** [region]: left, top, right, bottom in 0..1 image coordinates. [spot]: a tapped subject. */
    fun start(region: FloatArray, continuous: Boolean, spot: Boolean = false) {
        cancel()
        this.continuous = continuous
        this.spot = spot
        renderer.spotWanted = spot
        localShifts = 0
        renderer.sharpnessRegion = region
        sweep(Phase.COARSE, List(COARSE_STEPS) { i -> toDiopters(i / (COARSE_STEPS - 1f)) })
    }

    fun cancel() {
        phase = Phase.IDLE
        handler.removeCallbacks(tick)
        renderer.sharpnessRegion = null
        renderer.spotWanted = false
    }

    val isSearching get() = phase == Phase.COARSE || phase == Phase.FINE || phase == Phase.LOCAL

    private fun sweep(p: Phase, positions: List<Float>) {
        phase = p
        // Warm-up: travel to the first position and discard that reading. A pass can start far
        // from where the lens is (e.g. after manual focus), and the first frames would otherwise
        // carry the previous position's sharpness into the curve.
        plan = listOf(positions.first()) + positions
        results.clear()
        curve.clear()
        reading = null
        step = 0
        moveTo(plan[0])
        handler.removeCallbacks(tick)
        handler.post(tick)
    }

    private fun moveTo(d: Float) {
        movedAtNs = sensorClockNs()
        moveLens(d)
        val settle = if (phase == Phase.COARSE) COARSE_SETTLE_FRAMES else FINE_SETTLE_FRAMES
        // The warm-up move can be a long way: allow double.
        minFrame = renderer.frameCounter + if (step == 0) settle * 2 else settle
        stepStarted = SystemClock.elapsedRealtime()
    }

    /** The newest measurement comes from a frame exposed after the move, once the lens had time to arrive. */
    private fun settledFrame() = renderer.frameCounter >= minFrame && renderer.sharpnessTimestamp > movedAtNs

    private val tick: Runnable = object : Runnable {
        override fun run() {
            when (phase) {
                Phase.IDLE -> return
                Phase.MONITOR -> if (spot) monitorSpot() else monitor()
                else -> if (spot) spotStep() else searchStep()
            }
            if (phase != Phase.IDLE) handler.postDelayed(this, 15)
        }
    }

    private fun searchStep() {
        // On timeout, settle for any frame exposed after the move (never one from before it).
        val timedOut = SystemClock.elapsedRealtime() - stepStarted > STEP_TIMEOUT_MS &&
            renderer.sharpnessTimestamp > movedAtNs
        if (!settledFrame() && !timedOut) return
        if (step > 0) results += plan[step] to renderer.sharpness
        step++
        if (step < plan.size) {
            moveTo(plan[step])
            return
        }
        val bestIndex = results.indices.maxBy { results[it].second }
        val chosen = bestIndex
        android.util.Log.d("AuthRec", "contrast AF $phase: " + results.joinToString { (d, v) -> "%.2fD=%.6f".format(d, v) })
        when (phase) {
            Phase.COARSE -> {
                // The coarse pass runs far → near and reads each position before the lens has quite
                // arrived, so its peak shows up about a step too near (X14 2.6x: 6.7 D coarse, 5.0 D
                // fine). The fine window spans 3 coarse steps, two of them on the far side.
                fineSearch(results[chosen].first)
            }
            Phase.LOCAL -> {
                val atEdge = bestIndex == 0 || bestIndex == results.lastIndex
                when {
                    !atEdge -> lock(refine(bestIndex))
                    // Peak at the edge of the local window: it moved further, do a full sweep.
                    else -> sweep(Phase.COARSE, List(COARSE_STEPS) { i -> toDiopters(i / (COARSE_STEPS - 1f)) })
                }
            }
            else -> lock(refine(bestIndex))
        }
    }

    /** The fine pass around the coarse one's peak at [d]. */
    private fun fineSearch(d: Float) {
        val step = 1f / (COARSE_STEPS - 1)
        val from = toUnit(d) - 2 * step
        sweep(Phase.FINE, List(FINE_STEPS) { i -> toDiopters((from + 3 * step * i / (FINE_STEPS - 1)).coerceIn(0f, 1f)) })
    }

    /** A tapped spot's [searchStep]: two readings at every position, and [FocusCurve] to judge them. */
    private fun spotStep() {
        val timedOut = SystemClock.elapsedRealtime() - stepStarted > STEP_TIMEOUT_MS && renderer.sharpnessTimestamp > movedAtNs
        if (!settledFrame() && !timedOut) return
        if (step > 0) {
            val before = reading
            if (before == null || renderer.frameCounter == readingFrame && !timedOut) {
                if (before == null) {
                    reading = renderer.spotDetail
                    readingFrame = renderer.frameCounter
                }
                return
            }
            curve.add(before, renderer.spotDetail)
            reading = null
        }
        step++
        if (step < plan.size) {
            moveTo(plan[step])
            return
        }
        val at = plan.drop(1)
        if (phase == Phase.COARSE) {
            val m = curve.measure(Renderer.SPOT_NEAR)
            describe(if (m < 0) 0 else m, at, if (m < 0) "nothing but noise" else "by measure $m")
            if (m < 0) return nothing()
            measure = m
            floor = curve.floor(m)
            return fineSearch(at[curve.peak(m, nearest = m < Renderer.SPOT_NEAR)])
        }
        val top = curve.top(measure)
        describe(measure, at, "top at step %.1f".format(top))
        val i = top.toInt().coerceAtMost(at.size - 2)
        val best = toDiopters(toUnit(at[i]) + (toUnit(at[i + 1]) - toUnit(at[i])) * (top - i))
        if (phase == Phase.LOCAL && (top == 0f || top == at.lastIndex.toFloat())) {
            // Walk the window along towards its peak, never a full sweep (that's what used to jump back to the background).
            if (localShifts++ < MAX_LOCAL_SHIFTS) return localSearch(best)
            // Not found again there either: the spot is somewhere else altogether.
            if (curve.values(measure).max() - floor < (baseline - floor) * SPOT_REFOCUS_DROP) return nothing()
        }
        lock(best)
    }

    private fun describe(m: Int, at: List<Float>, what: String) {
        val v = curve.values(m)
        android.util.Log.d("AuthRec", "contrast AF $phase: " + at.indices.joinToString { "%.2fD=%.6f".format(at[it], v[it]) } + " (noise %.6f), $what".format(curve.noise(m)))
        if (phase == Phase.COARSE) android.util.Log.d("AuthRec", "contrast AF by measure, rise over noise: " +
            (0 until Renderer.SPOT_MEASURES).joinToString { "%.1f (+%.0f %%)".format(curve.clarity(it), 100 * (curve.values(it).max() / curve.floor(it) - 1)) })
    }

    private fun nothing() {
        cancel()
        onNothing()
    }

    /** A short sweep of ±1 coarse step around [d]. */
    private fun localSearch(d: Float) {
        val u = toUnit(d)
        val span = 1f / (COARSE_STEPS - 1)
        sweep(Phase.LOCAL, List(LOCAL_STEPS) { i -> toDiopters((u - span + 2 * span * i / (LOCAL_STEPS - 1)).coerceIn(0f, 1f)) })
    }

    /** Parabola through the best point and its neighbours (in sqrt-diopter space) for a sub-step peak. */
    private fun refine(i: Int): Float {
        if (i == 0 || i == results.lastIndex) return results[i].first
        val (d0, s0) = results[i - 1]
        val (d1, s1) = results[i]
        val (d2, s2) = results[i + 1]
        val u0 = toUnit(d0)
        val u1 = toUnit(d1)
        val u2 = toUnit(d2)
        val denom = s0 - 2 * s1 + s2
        if (denom >= 0f) return d1 // not a peak shape; keep the measured best
        val h = (u2 - u0) / 2
        val offset = (h * (s0 - s2) / (2 * denom)).coerceIn(-h, h)
        return toDiopters((u1 + offset).coerceIn(0f, 1f))
    }

    private fun lock(d: Float) {
        locked = d
        moveTo(d)
        onLocked(d)
        if (continuous) {
            phase = Phase.MONITOR
            baseline = 0f
            lowFrames = 0
            latelyFrames = 0
            lastFrameSeen = renderer.frameCounter
        } else {
            phase = Phase.IDLE
            renderer.sharpnessRegion = null
            renderer.spotWanted = false
        }
    }

    /** [monitor] for a tapped spot: by the measure its search went by, over what that shows out of focus anyway. */
    private fun monitorSpot() {
        val frame = renderer.frameCounter
        if (frame == lastFrameSeen || frame < minFrame) return
        lastFrameSeen = frame
        val s = renderer.spotDetail[measure]
        lately = if (latelyFrames == 0) s else lately + (s - lately) * max(1f / (latelyFrames + 1), 0.15f)
        if (++latelyFrames < 8) return
        if (baseline == 0f) baseline = lately
        if (lately - floor > (baseline - floor) * SPOT_REFOCUS_DROP) {
            baseline = baseline * 0.98f + lately * 0.02f
            lowFrames = 0
            return
        }
        if (++lowFrames < SPOT_REFOCUS_FRAMES) return
        localShifts = 0
        localSearch(locked)
    }

    /**
     * Continuous mode: remember the in-focus sharpness once the lens is back on the peak, then
     * refocus if sharpness stays below [REFOCUS_DROP] of it for [REFOCUS_FRAMES] frames.
     */
    private fun monitor() {
        val frame = renderer.frameCounter
        if (frame == lastFrameSeen || frame < minFrame) return
        lastFrameSeen = frame
        val s = renderer.sharpness
        if (baseline == 0f) {
            baseline = s
            return
        }
        // Slowly follow gentle changes (light, small movement) so only real defocus triggers.
        if (s > baseline * REFOCUS_DROP) {
            baseline = baseline * 0.98f + s * 0.02f
            lowFrames = 0
            return
        }
        if (++lowFrames < REFOCUS_FRAMES) return
        localSearch(locked)
    }

    private fun toDiopters(u: Float) = minFocusDiopters * u * u
    private fun toUnit(d: Float) = sqrt((d / minFocusDiopters).coerceIn(0f, 1f))

    companion object {
        private const val COARSE_STEPS = 12
        private const val FINE_STEPS = 9
        private const val COARSE_SETTLE_FRAMES = 3
        private const val FINE_SETTLE_FRAMES = 6
        private const val LOCAL_STEPS = 5
        private const val STEP_TIMEOUT_MS = 800L
        private const val REFOCUS_DROP = 0.6f
        private const val REFOCUS_FRAMES = 15
        /** A followed spot is more patient: leaves in the wind or a shaky hand dip it for a moment. */
        private const val SPOT_REFOCUS_DROP = 0.5f
        private const val SPOT_REFOCUS_FRAMES = 30
        private const val MAX_LOCAL_SHIFTS = 2
    }
}
