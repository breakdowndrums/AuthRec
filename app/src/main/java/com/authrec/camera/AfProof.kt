package com.authrec.camera

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Whether a lens opened by itself really focuses by itself. Phones report autofocus that isn't
 * there (the X14's telephoto did on earlier firmware), so what's reported only counts with a
 * picture that bears it out:
 * - either the autofocus did it of its own accord, as the lens came up or later: it searched, moved
 *   the lens and came to rest, and the picture was far less sharp where it came from;
 * - or, if there was nothing for it to do, the lens is thrown out of focus by hand, which has to
 *   cost most of the sharpness, and handed back: the autofocus has to search and bring it back.
 *   The one thing the user sees of it: the picture goes soft for about a second, once. It waits
 *   for a moment in which the picture stands still and shows more than noise.
 *
 * Fed one frame at a time ([frame]); says what to do next. No Android in here: tools/evosim runs
 * it on made-up lenses.
 */
class AfProof(private val minFocusDiopters: Float) {

    /** WAIT: nothing to do; THROW: by hand to [thrownTo]; LET_GO: the phone's autofocus again; then how it ended. */
    enum class Step { WAIT, THROW, LET_GO, WORKS, FAILS, UNCLEAR }

    private enum class Phase { SETTLE, THROWN, RETURN, OVER }
    private var phase = Phase.SETTLE

    /** Where the lens was thrown to, in diopters (NaN: it wasn't). */
    var thrownTo = Float.NaN
        private set
    /** The lens is out of focus by hand, and not handed back: whoever ends the check, or finds it ended, has to do that. */
    var out = false
        private set
    /**
     * The autofocus has moved this lens in search of focus and come to rest, as it reports itself:
     * no proof, but enough to stay with it for now when the picture couldn't tell.
     */
    var alive = false
        private set

    /** In focus, out of it and back: sharpness and distance, for the log. */
    private var focused = Float.NaN
    /** Where the autofocus had the lens in focus, before the check moved it. */
    var focusedAt = Float.NaN
        private set
    private var soft = Float.NaN
    private var softAt = Float.NaN
    private var back = Float.NaN
    private var backAt = Float.NaN
    private var took = 0L
    val summary get() = listOfNotNull(
        focused.takeIf { !it.isNaN() }?.let { "sharpness %.4f at %.2f D".format(it, focusedAt) } ?: "never at rest",
        soft.takeIf { !it.isNaN() }?.let { "%.4f %s %.2f D".format(it, if (thrownTo.isNaN()) "before, at" else "thrown to", softAt) },
        back.takeIf { !it.isNaN() }?.let { "back to %.4f at %.2f D after %.1f s".format(it, backAt, took / 1000f) },
    ).joinToString()

    private class Frame(val sharpness: Float, val at: Float, val exposure: Float, val state: Int)
    private val seen = ArrayDeque<Frame>()
    private var startedMs = -1L
    private var phaseMs = 0L
    private var count = 0
    private var searched = false
    private var searchingSince = -1L
    private var spoke = false
    private var steady = 0
    private var sum = 0f
    private var best = 0f

    /**
     * One frame: when it came, how sharp it is (any measure that grows with it and leaves out the
     * brightness) and how sharp noise alone would make it, its exposure in EV, where the lens is, and
     * what the autofocus says of itself (CaptureResult.CONTROL_AF_STATE). [mayThrow]: nobody is
     * touching the screen.
     */
    fun frame(ms: Long, seenSharpness: Float, noise: Float, exposureEv: Float, diopters: Float, afState: Int, mayThrow: Boolean): Step {
        val sharpness = max(0f, seenSharpness - noise)
        if (startedMs < 0) {
            startedMs = ms
            phaseMs = ms
        }
        count++
        if (phase == Phase.OVER) return Step.WAIT
        seen.addLast(Frame(sharpness, diopters, exposureEv, afState))
        if (seen.size > MOST_FRAMES) seen.removeFirst()
        return when (phase) {
            Phase.SETTLE -> settle(ms, noise, afState, mayThrow)
            Phase.THROWN -> thrown(ms, sharpness, diopters)
            else -> comeBack(ms, afState)
        }
    }

    private fun settle(ms: Long, noise: Float, afState: Int, mayThrow: Boolean): Step {
        if (afState != SEARCHING) searchingSince = -1 else if (searchingSince < 0) searchingSince = ms
        if (afState == SEARCHING) searched = true
        if (afState != INACTIVE) spoke = true
        if (searched && resting(afState) && seen.any { abs(it.at - seen.last().at) > 0.05f }) alive = true
        val now = seen.last()
        steady = if (afState != SEARCHING && still()) steady + 1 else 0
        if (ms - startedMs < SETTLE_LEAST_MS) return Step.WAIT
        if (steady >= 4) {
            focused = lately()
            focusedAt = now.at
            // A dark room, a plain wall: there's as good as only noise to see, in focus or out of it.
            val shows = focused > PLAIN * noise
            // What the autofocus has just done by itself. The first frames of a lens can be black or
            // blown out: only those exposed about as this one is can be compared with it.
            if (shows && searched && afState == FOCUSED) {
                val before = lastSearch().filter { abs(it.at - now.at) >= max(0.15f, 0.015f * minFocusDiopters) && abs(it.exposure - now.exposure) < 0.7f }
                if (before.size >= 3 && before.maxOf { it.sharpness } <= 0.55f * focused) {
                    soft = before.maxOf { it.sharpness }
                    softAt = before.last().at
                    return over(Step.WORKS, ms)
                }
            }
            if (shows && mayThrow && spoke) {
                val far = max(2f, 0.2f * minFocusDiopters)
                thrownTo = if (now.at < minFocusDiopters / 2f) min(minFocusDiopters, now.at + far) else max(0f, now.at - far)
                next(Phase.THROWN, ms)
                out = true
                return Step.THROW
            }
        }
        if (!spoke && ms - startedMs > SILENT_MS) return over(Step.FAILS, ms) // no autofocus at all: no need to look
        if (searchingSince >= 0 && ms - searchingSince > SEARCH_MOST_MS) {
            alive = false
            return over(Step.UNCLEAR, ms)
        }
        return if (ms - startedMs > if (alive) SETTLE_MOST_MS else LIFELESS_MS) over(Step.UNCLEAR, ms) else Step.WAIT
    }

    private fun thrown(ms: Long, sharpness: Float, diopters: Float): Step {
        // The request takes a few frames to get to the lens, the lens 4–5 more to where it's going, whatever it reports.
        if (count <= THROW_FRAMES) return Step.WAIT
        sum += sharpness
        if (count < THROW_FRAMES + 3) return Step.WAIT
        soft = sum / 3
        softAt = diopters
        // Nothing to focus on (a plain wall, a dark room), or something sharp there too: this says nothing.
        if (soft > focused * 0.6f) return over(Step.UNCLEAR, ms)
        next(Phase.RETURN, ms)
        out = false
        return Step.LET_GO
    }

    private fun comeBack(ms: Long, afState: Int): Step {
        if (afState == SEARCHING) searched = true
        fun gained(s: Float) = (s - soft) / (focused - soft)
        if (seen.size >= 5) {
            val s = seen.toList().takeLast(5).map { it.sharpness }.sorted()[2]
            if (s > best) best = s
            if (searched && afState == FOCUSED) alive = true
            steady = if (searched && afState == FOCUSED && gained(s) >= 0.6f) steady + 1 else 0
        }
        if (steady < 5 && ms - phaseMs < RETURN_MOST_MS) return Step.WAIT
        back = if (steady >= 5) lately() else best
        backAt = seen.last().at
        return over(when {
            steady >= 5 -> Step.WORKS
            gained(best) < 0.35f && afState != SEARCHING -> Step.FAILS
            else -> Step.UNCLEAR
        }, ms)
    }

    /** The last frames alike in sharpness, exposure and distance. */
    private fun still(): Boolean {
        if (seen.size < 8) return false
        val last = seen.toList().takeLast(8)
        fun span(of: (Frame) -> Float) = last.maxOf(of) - last.minOf(of)
        return last.minOf { it.sharpness } > last.maxOf { it.sharpness } * 0.75f && span { it.exposure } < 0.2f && span { it.at } < 0.1f
    }

    /** The frames of the autofocus's last search, and what the picture was like just before. */
    private fun lastSearch(): List<Frame> {
        val all = seen.toList()
        val end = all.indexOfLast { it.state == SEARCHING }
        val start = all.subList(0, end + 1).indexOfLast { it.state != SEARCHING }
        return all.subList(max(0, start - 9), end + 1)
    }

    private fun lately() = seen.toList().takeLast(5).map { it.sharpness }.average().toFloat()

    private fun resting(state: Int) = state == FOCUSED || state == UNFOCUSED

    private fun next(p: Phase, ms: Long) {
        phase = p
        phaseMs = ms
        count = 0
        steady = 0
        searched = false
        seen.clear()
    }

    private fun over(how: Step, ms: Long): Step {
        took = ms - phaseMs
        phase = Phase.OVER
        return how
    }

    private companion object {
        // CaptureResult.CONTROL_AF_STATE_INACTIVE, _PASSIVE_SCAN, _PASSIVE_FOCUSED, _PASSIVE_UNFOCUSED.
        const val INACTIVE = 0
        const val SEARCHING = 1
        const val FOCUSED = 2
        const val UNFOCUSED = 6
        const val SETTLE_LEAST_MS = 500L
        const val SETTLE_MOST_MS = 20_000L
        /** The same for an autofocus that says it's fine but hasn't been seen to do anything: the picture may well be out of focus. */
        const val LIFELESS_MS = 6000L
        const val SILENT_MS = 2000L
        const val SEARCH_MOST_MS = 4000L
        const val THROW_FRAMES = 10
        const val RETURN_MOST_MS = 2500L
        const val MOST_FRAMES = 240
        /** The picture in focus has to be this many times the noise, or it tells nothing. (Out of focus in a dim room it's about 2.) */
        const val PLAIN = 5f
    }
}
