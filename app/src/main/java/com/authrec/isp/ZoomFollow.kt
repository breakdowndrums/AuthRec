package com.authrec.isp

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * The zoom behind a finger: a critically damped spring, a step a frame. A finger that means to go evenly doesn't quite;
 * so while it is near, the zoom follows softly and evens that out, and the further the finger gets ahead the tighter it
 * follows. It never swings past the finger's place. [soft], [tight]: its rates (1/s); it is 2 / rate behind an even move.
 */
internal class ZoomFollow(private val soft: Float, private val tight: Float) {
    /** Doublings (natural logarithm) a second, now. */
    var speed = 0f

    /**
     * From [now] on towards [to], [dt] seconds later; [to] itself once it's there. No faster than [most] (natural logarithm
     * a second), and gaining no more than [gain] a second.
     */
    fun step(now: Float, to: Float, dt: Float, most: Float = Float.MAX_VALUE, gain: Float = Float.MAX_VALUE): Float {
        var x = ln(now)
        val goal = ln(to)
        val n = 4
        repeat(n) {
            val far = LensFade.smooth((abs(goal - x) - NEAR) / (FAR - NEAR))
            val w = soft + (tight - soft) * far
            val h = dt / n
            // Exact for a goal that stands still, so no step is too long for it.
            val off = x - goal
            val c = speed + w * off
            val e = exp(-w * h)
            val next = goal + (off + c * h) * e
            val free = (speed - w * c * h) * e
            // Getting faster has its limits, braking is the spring's own.
            val top = min(most, if (free * speed >= 0f) abs(speed) + gain * h else gain * h)
            if (abs(free) > top) {
                val held = if (free > 0f) top else -top
                x += (speed.coerceIn(-top, top) + held) / 2f * h
                speed = held
            } else {
                x = if (abs(next - x) > top * h * 1.5f) x + (if (next > x) top else -top) * h else next
                speed = free
            }
        }
        if (abs(x - goal) < 0.0012f && abs(speed) < 0.03f) {
            speed = 0f
            return to
        }
        return exp(x)
    }

    companion object {
        private const val NEAR = 0.12f
        private const val FAR = 0.6f
    }
}

/**
 * The zoom on screen behind a finger, made of the camera's (which is some ten frames late) and enlarging. Zoomed in on
 * more than the camera has yet, a picture is soft and off to the side of the next lens's; and further out than the camera
 * it can't be at all. So towards both the zoom gets slower in good time, and then goes at the camera's pace: also when the
 * finger turns round while the camera is still on the old way (it dropped by an eighth in one frame, crept up again
 * and waited; fork, 2026-12-22).
 */
internal class ZoomShown {
    private val follow = ZoomFollow(13f, 26f)
    val speed get() = follow.speed
    fun start() { follow.speed = 0f }

    /**
     * [now]: what is shown; [finger]: where it is to go; [real]: what the camera's frame has; [least], [most]: the extremes of
     * what is on its way from the camera; [cameraSpeed]: how fast it goes (natural logarithm a second).
     */
    fun step(now: Float, finger: Float, real: Float, least: Float, most: Float, cameraSpeed: Float, dt: Float): Float {
        val next = if (finger > now) {
            follow.step(now, finger, dt, min(max(cameraSpeed, 0f) + max(ln(min(real, least) * ENLARGED / now), 0f) / 0.2f, FASTEST), GAIN)
        } else {
            follow.step(now, finger, dt, max(-cameraSpeed, 0f) + max(ln(now / max(real, most)), 0f) / 0.2f, GAIN)
        }
        if (next >= real) return next
        follow.speed = cameraSpeed
        return real
    }

    companion object {
        private const val ENLARGED = 1.4f
        private const val FASTEST = 4.5f
        private const val GAIN = 30f
    }
}

/**
 * One slide of a finger zooms one way (fork, 2026-12-22): having reached its end a finger drifts
 * or springs back, up to a tenth and more, and none of that is meant. Only from where it has then lain still for a moment
 * does it count the other way again. Any measure of zoom (a ratio, a focal length); times in ms.
 */
internal class OneWay {
    /** Where the finger is by itself. */
    var raw = 0f
        private set
    private var at = 0f
    private var way = 0
    /** The finger's place that means [at], since it last turned round. */
    private var anchor = 0f
    private var restFrom = 0f
    private var restMs = 0L

    /** A finger comes down: nothing is settled. */
    fun begin() { at = 0f; raw = 0f; way = 0 }
    val begun get() = at > 0f

    /** The zoom for a finger at [x], between [least] and [most]. */
    fun of(x: Float, least: Float, most: Float, nowMs: Long): Float {
        raw = x
        if (at == 0f) {
            at = x; anchor = x; restFrom = x; restMs = nowMs
            return at
        }
        val rested = nowMs - restMs >= REST_MS
        if (x > restFrom * STILL || x < restFrom / STILL) {
            // It moves on from a place it lay at: from there it counts afresh, whichever way.
            if (rested && way != 0 && (x > restFrom) != (way > 0)) {
                anchor = restFrom
                way = 0
            }
            restFrom = x
            restMs = nowMs
        }
        val to = placed(x, least, most)
        if (way == 0) {
            if (to in at / STILL..at * STILL) return at
            way = if (to > at) 1 else -1
        }
        if ((to > at) == (way > 0)) at = to
        return at
    }

    /** So that the finger's place [anchor] is [at] of then, and both ends stay where they are. */
    private var base = 0f
    private var baseAnchor = 0f
    private fun placed(x: Float, least: Float, most: Float): Float {
        if (anchor != baseAnchor) { baseAnchor = anchor; base = at }
        val end = if (x > anchor) most else least
        val whole = ln(end / anchor)
        if (abs(whole) < 0.01f) return if (abs(ln(x / end)) < 0.01f) end else x
        val share = (ln(x / anchor) / whole).coerceIn(0f, 1f)
        return base * exp(ln(end / base) * share)
    }

    companion object {
        private const val STILL = 1.02f
        private const val REST_MS = 220L
    }
}
