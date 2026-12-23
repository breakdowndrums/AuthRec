package com.authrec.isp

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.pow

/**
 * The way of a tap from one zoom to another: slow at both ends, as long as it is far. The camera is asked for it a step
 * a frame. (Making up for what the camera is behind by enlarging its picture went wrong: during a fast zoom the X14's
 * pictures are further on than the ratio reported with them, so 2.6x was overshot and the way back began with a jerk;
 * fork, 2026-12-22.)
 */
internal class ZoomGlide(val from: Float, val to: Float) {
    val seconds = 0.45f + 0.35f * abs(ln(to / from)) / ln(2f)
    /** [s]: seconds since the tap. */
    fun at(s: Float): Float {
        val t = (s / seconds).coerceIn(0f, 1f)
        return if (t >= 1f) to else from * (to / from).pow(t * t * t * (t * (6f * t - 15f) + 10f))
    }
}
