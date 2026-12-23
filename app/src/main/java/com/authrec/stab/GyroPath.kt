package com.authrec.stab

import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** Unit quaternions as DoubleArray(4) = w, x, y, z. Every function writes [out], which may be one of its inputs. */
internal object Quat {
    fun identity() = doubleArrayOf(1.0, 0.0, 0.0, 0.0)

    fun mul(a: DoubleArray, b: DoubleArray, out: DoubleArray) {
        val w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]
        val x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2]
        val y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1]
        val z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]
        val n = 1.0 / sqrt(w * w + x * x + y * y + z * z)
        out[0] = w * n; out[1] = x * n; out[2] = y * n; out[3] = z * n
    }

    /** conj([a]) · [b]: [b] as seen from [a]. */
    fun between(a: DoubleArray, b: DoubleArray, out: DoubleArray) {
        val w = a[0]; val x = -a[1]; val y = -a[2]; val z = -a[3]
        val rw = w * b[0] - x * b[1] - y * b[2] - z * b[3]
        val rx = w * b[1] + x * b[0] + y * b[3] - z * b[2]
        val ry = w * b[2] - x * b[3] + y * b[0] + z * b[1]
        val rz = w * b[3] + x * b[2] - y * b[1] + z * b[0]
        out[0] = rw; out[1] = rx; out[2] = ry; out[3] = rz
    }

    /** The rotation by the vector (x, y, z): its direction the axis, its length the angle in radians. */
    fun exp(x: Double, y: Double, z: Double, out: DoubleArray) {
        val angle = sqrt(x * x + y * y + z * z)
        val s = if (angle < 1e-9) 0.5 else sin(angle / 2) / angle
        out[0] = cos(angle / 2); out[1] = x * s; out[2] = y * s; out[3] = z * s
    }

    /** The inverse of [exp], the short way round; [out] has three values. */
    fun log(q: DoubleArray, out: DoubleArray) {
        val sign = if (q[0] < 0) -1.0 else 1.0
        val s = sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        val k = sign * (if (s < 1e-9) 2.0 else 2.0 * atan2(s, sign * q[0]) / s)
        out[0] = q[1] * k; out[1] = q[2] * k; out[2] = q[3] * k
    }
}

/**
 * How the phone has turned, from its gyroscope: the last few seconds' orientations (the phone's
 * axes → a world that stands still), to be read at any moment in between. Written by the sensor's
 * thread, read by the GL threads. The heading drifts slowly, which doesn't matter: only
 * differences over fractions of a second are ever used.
 */
internal class GyroPath {
    private val times = LongArray(SIZE)
    private val quats = Array(SIZE) { Quat.identity() }
    /** Samples written so far; the newest is at (count − 1) % SIZE. */
    private var count = 0L
    /** The oldest sample that still belongs to this run (a gap in the sensor's stream starts a new one). */
    private var first = 0L
    private val lastRate = DoubleArray(3)
    private val step = DoubleArray(4)

    /** One gyroscope reading: rad/s about the phone's x, y and z at [timeNs] (elapsedRealtimeNanos). */
    @Synchronized
    fun add(timeNs: Long, x: Double, y: Double, z: Double) {
        val i = (count % SIZE).toInt()
        if (count == first) {
            quats[i][0] = 1.0; quats[i][1] = 0.0; quats[i][2] = 0.0; quats[i][3] = 0.0
        } else {
            val prev = ((count - 1) % SIZE).toInt()
            val gap = timeNs - times[prev]
            if (gap <= 0) return
            if (gap > MAX_GAP_NS) {
                first = count
                add(timeNs, x, y, z)
                return
            }
            val dt = gap / 1e9 / 2
            Quat.exp((lastRate[0] + x) * dt, (lastRate[1] + y) * dt, (lastRate[2] + z) * dt, step)
            Quat.mul(quats[prev], step, quats[i])
        }
        times[i] = timeNs
        lastRate[0] = x; lastRate[1] = y; lastRate[2] = z
        count++
        if (count - first > SIZE) first = count - SIZE
    }

    @Synchronized
    fun clear() { first = count }

    /** The newest reading's time, or Long.MIN_VALUE without one. */
    @Synchronized
    fun latest(): Long = if (count == first) Long.MIN_VALUE else times[((count - 1) % SIZE).toInt()]

    /**
     * The orientation at [timeNs]. False (and [out] untouched) where the path doesn't reach: before
     * its start, or more than [SLACK_NS] past its end (up to there it's taken to have held still).
     */
    @Synchronized
    fun at(timeNs: Long, out: DoubleArray): Boolean {
        if (count - first < 2) return false
        var lo = first
        var hi = count - 1
        if (timeNs < times[(lo % SIZE).toInt()]) return false
        val end = times[(hi % SIZE).toInt()]
        if (timeNs >= end) {
            if (timeNs - end > SLACK_NS) return false
            quats[(hi % SIZE).toInt()].copyInto(out)
            return true
        }
        while (hi - lo > 1) {
            val mid = (lo + hi) / 2
            if (times[(mid % SIZE).toInt()] <= timeNs) lo = mid else hi = mid
        }
        val a = quats[(lo % SIZE).toInt()]
        val b = quats[(hi % SIZE).toInt()]
        val ta = times[(lo % SIZE).toInt()]
        val f = (timeNs - ta).toDouble() / (times[(hi % SIZE).toInt()] - ta)
        // Neighbours a few milliseconds apart: a normalised blend is the arc between them to 1e-9 rad.
        val dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
        val g = if (dot < 0) -f else f
        var n = 0.0
        for (k in 0 until 4) { out[k] = a[k] * (1 - f) + b[k] * g; n += out[k] * out[k] }
        n = 1.0 / sqrt(n)
        for (k in 0 until 4) out[k] *= n
        return true
    }

    companion object {
        /** 8 s at 500 readings a second. */
        const val SIZE = 4096
        private const val MAX_GAP_NS = 100_000_000L
        private const val SLACK_NS = 25_000_000L
    }
}
