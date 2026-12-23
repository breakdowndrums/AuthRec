package com.authrec.stab

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.sqrt

/**
 * Electronic stabilization from the gyroscope. The picture is shown as a camera that turns
 * smoothly would have seen it: each frame is warped from where the phone really pointed to where
 * that smooth camera points, inside the margin the crop leaves ([Shot.keep]).
 *
 * Every row of the frame gets its own correction, at the moment that row was exposed (rolling
 * shutter): one correction a frame leaves the picture wobbling like jelly on a tremor.
 *
 * The smooth camera follows the phone as a critically damped spring does: nearly still while the
 * hand only trembles, faster the more of the margin is used up, so a pan is followed without the
 * picture ever hitting the edge hard. What the gyroscope has already recorded after the frame
 * (frames reach the GPU 50–100 ms late) lets it set off a little ahead of a pan.
 *
 * Only turning is corrected. Moving the phone sideways shifts near and far things differently,
 * which no gyroscope sees. Not thread safe: one per renderer, on its GL thread.
 */
internal class Stabilizer(private val path: GyroPath) {

    /** What a frame's correction depends on. */
    class Shot {
        /** Start of the first row's exposure, on the gyroscope's clock (elapsedRealtimeNanos). */
        var timestampNs = 0L
        var exposureNs = 0L
        /** From the first row's start to the last row's (SENSOR_ROLLING_SHUTTER_SKEW). */
        var skewNs = 0L
        /** Focal length over the image's width and over its height. */
        var focalX = 1.0
        var focalY = 1.0
        /** Share of the image's width and height that is shown (the crop's margin and the digital zoom together). */
        var keep = 1.0
        /** Where the shown part's middle lies off the image's (shares of its size). */
        var offX = 0.0
        var offY = 0.0
        /**
         * The margin the smooth camera may count on, as a share of what is shown; 0: all there is.
         * Zoomed in on a lens there is a lot, but the next lens, which takes over at its whole
         * frame, has only this: a picture stabilized with more would jump back at the change.
         */
        var marginShare = 0.0
    }

    /** Phone axes the image's right, down and forward point along (three rows of three). */
    private val axes = DoubleArray(9)

    /**
     * [sensorOrientation]: how far the image must be turned clockwise to stand upright on the
     * phone in its natural pose (SENSOR_ORIENTATION).
     */
    fun mount(sensorOrientation: Int, front: Boolean) {
        // Upright, as the phone is held in its natural pose, the image's right is the phone's +x
        // (a front camera looks back at it: −x) and its down is −y.
        val r = doubleArrayOf(if (front) -1.0 else 1.0, 0.0, 0.0)
        val d = doubleArrayOf(0.0, -1.0, 0.0)
        val (right, down) = when (((sensorOrientation % 360) + 360) % 360) {
            90 -> d to neg(r)
            180 -> neg(r) to neg(d)
            270 -> neg(d) to r
            else -> r to d
        }
        val forward = doubleArrayOf(0.0, 0.0, if (front) 1.0 else -1.0)
        for (k in 0 until 3) { axes[k] = right[k]; axes[3 + k] = down[k]; axes[6 + k] = forward[k] }
    }

    init { mount(90, front = false) }

    private fun neg(v: DoubleArray) = DoubleArray(3) { -v[it] }

    /**
     * For [ROWS] rows spread evenly over the image, the 3×3 matrix (column-major, for GL) that
     * takes a place in the steady picture (0..1 on both axes, times 1) to the place in the camera's image.
     */
    val warp = FloatArray(ROWS * 9)

    /** How much of the margin the last frame used (1 = all of it); for the log. */
    var load = 0.0
        private set
    /** Frames corrected, and those whose correction the margin cut short, since [reset]. */
    var frames = 0
        private set
    var limited = 0
        private set

    private val steady = Quat.identity()
    private val before = Quat.identity()
    private val real = Quat.identity()
    private val ahead = Quat.identity()
    private val tmp = Quat.identity()
    private val rows = Array(ROWS) { Quat.identity() }
    private val matrices = DoubleArray(ROWS * 9)
    private val velocity = DoubleArray(3)
    private val offset = DoubleArray(3)
    private var started = false
    private var lastNs = 0L
    private var lead = 0.0

    /** Forgets where it was: the next frame starts from where the phone points. */
    fun reset() {
        started = false
        frames = 0
        limited = 0
    }

    /** Where the smooth camera points and how it turns: the same world for every lens that goes by the same [path]. */
    class Pose(internal val steady: DoubleArray, internal val velocity: DoubleArray, internal val timeNs: Long, internal val lead: Double)

    fun pose(): Pose? = if (started) Pose(steady.copyOf(), velocity.copyOf(), lastNs, lead) else null

    /** Goes on from another lens's [pose], so that the picture doesn't jump sideways from one to the other. */
    fun adopt(pose: Pose) {
        pose.steady.copyInto(steady)
        pose.velocity.copyInto(velocity)
        lastNs = pose.timeNs
        lead = pose.lead
        started = true
    }

    /** Works out [warp] for one frame; false where the gyroscope has nothing for it (show the frame as it is). */
    fun update(shot: Shot): Boolean {
        val first = shot.timestampNs + shot.exposureNs / 2
        val middle = first + shot.skewNs / 2
        if (!path.at(middle, real)) {
            started = false
            return false
        }
        for (i in 0 until ROWS) if (!path.at(first + shot.skewNs * i / (ROWS - 1), rows[i])) {
            started = false
            return false
        }
        val room = ((1.0 - shot.keep) / 2).let { if (shot.marginShare > 0) minOf(it, shot.marginShare * shot.keep) else it }
        val dt = (middle - lastNs) / 1e9
        if (started && dt <= 0 && dt > -0.25) {
            // Another lens's pose, a moment ahead of this lens's frame: it stands until time has caught up.
        } else if (!started || dt <= 0 || dt > 0.25) {
            real.copyInto(steady)
            velocity.fill(0.0)
            started = true
            lead = 0.0
        } else {
            follow(shot, room, middle, dt)
        }
        if (dt > 0 || dt <= -0.25) lastNs = middle
        limit(shot, room, dt)
        for (i in 0 until matrices.size / 9) for (r in 0 until 3) for (c in 0 until 3) warp[i * 9 + c * 3 + r] = matrices[i * 9 + r * 3 + c].toFloat()
        frames++
        return true
    }

    /** Moves the smooth camera on by [dt] towards where the phone points (or is about to). */
    private fun follow(shot: Shot, room: Double, middle: Long, dt: Double) {
        steady.copyInto(before)
        // Evened out: how late frames come varies, and a target that jumps by that would shake the picture.
        val known = ((path.latest() - middle) / 1e9).coerceIn(0.0, MAX_LEAD_S)
        lead += (known - lead) * 0.1
        if (known < lead) lead = known
        if (!path.at(middle + (lead * 1e9).toLong(), ahead)) real.copyInto(ahead)
        val steps = ceil(dt * 240).toInt().coerceIn(1, 60)
        val h = dt / steps
        repeat(steps) {
            Quat.between(steady, ahead, tmp)
            Quat.log(tmp, offset)
            val e = ((used(shot, room, offset) - CALM) / (1 - CALM)).coerceIn(0.0, 1.0)
            val w = SLOW + (FAST - SLOW) * e * e * (3 - 2 * e)
            for (k in 0 until 3) velocity[k] += (w * w * offset[k] - 2 * w * velocity[k]) * h
            Quat.exp(velocity[0] * h, velocity[1] * h, velocity[2] * h, tmp)
            Quat.mul(steady, tmp, steady)
        }
    }

    /** The share of the margin a turn by [v] (phone axes) takes up at the picture's edge. */
    private fun used(shot: Shot, room: Double, v: DoubleArray): Double {
        if (room < 1e-4) return 1.0
        val pitch = abs(axes[0] * v[0] + axes[1] * v[1] + axes[2] * v[2])
        val yaw = abs(axes[3] * v[0] + axes[4] * v[1] + axes[5] * v[2])
        val roll = abs(axes[6] * v[0] + axes[7] * v[1] + axes[8] * v[2]) * shot.keep / 2
        return maxOf(yaw * shot.focalX + roll * shot.focalX / shot.focalY, pitch * shot.focalY + roll * shot.focalY / shot.focalX) / room
    }

    /** Brings the smooth camera back towards the phone as far as it takes for the picture to stay inside the frame. */
    private fun limit(shot: Shot, room: Double, dt: Double) {
        Quat.between(real, steady, tmp)
        val away = DoubleArray(3)
        Quat.log(tmp, away)
        load = used(shot, room, away)
        if (fits(shot, away, 1.0)) return
        var lo = 0.0
        var hi = 1.0
        repeat(9) {
            val mid = (lo + hi) / 2
            if (fits(shot, away, mid)) lo = mid else hi = mid
        }
        fits(shot, away, lo) // leaves its matrices
        limited++
        Quat.exp(away[0] * lo, away[1] * lo, away[2] * lo, tmp)
        Quat.mul(real, tmp, steady)
        // From here on it moves as it really did, not as it would have without the edge.
        if (dt > 0 && dt <= 0.25) {
            Quat.between(before, steady, tmp)
            Quat.log(tmp, velocity)
            for (k in 0 until 3) velocity[k] /= dt
        }
    }

    /** Fills [matrices] for the smooth camera [share] of [away] from the phone; whether the shown crop then stays inside the image. */
    private fun fits(shot: Shot, away: DoubleArray, share: Double): Boolean {
        val q = Quat.identity()
        Quat.exp(away[0] * share, away[1] * share, away[2] * share, q)
        Quat.mul(real, q, q)
        for (i in 0 until ROWS) {
            Quat.between(rows[i], q, tmp)
            matrix(shot, tmp, i * 9)
        }
        for (gy in 0..2) for (gx in 0..2) {
            if (gx == 1 && gy == 1) continue
            val x = (1 - shot.keep) / 2 + shot.offX + shot.keep * gx / 2
            val y = (1 - shot.keep) / 2 + shot.offY + shot.keep * gy / 2
            map(x, y, y)
            map(x, y, mapped[1])
            if (mapped[0] < 0 || mapped[0] > 1 || mapped[1] < 0 || mapped[1] > 1) return false
        }
        return true
    }

    private val mapped = DoubleArray(2)

    /** As the vertex shader ([StabShader]): where ([x], [y]) of the steady picture lies in the image, by the correction of [row]. */
    private fun map(x: Double, y: Double, row: Double) {
        val f = row.coerceIn(0.0, 1.0) * (ROWS - 1)
        val i = f.toInt().coerceAtMost(ROWS - 2)
        val t = f - i
        fun line(r: Int): Double {
            fun of(k: Int) = matrices[k * 9 + r * 3] * x + matrices[k * 9 + r * 3 + 1] * y + matrices[k * 9 + r * 3 + 2]
            return of(i) * (1 - t) + of(i + 1) * t
        }
        val z = line(2)
        mapped[0] = line(0) / z
        mapped[1] = line(1) / z
    }

    private val turn = DoubleArray(9)
    private val inImage = DoubleArray(9)

    /** K · axes · R([q]) · axesᵀ · K⁻¹ (row-major) into [matrices] at [at], K in shares of the image's size. */
    private fun matrix(shot: Shot, q: DoubleArray, at: Int) {
        val (w, x, y, z) = q
        turn[0] = 1 - 2 * (y * y + z * z); turn[1] = 2 * (x * y - w * z); turn[2] = 2 * (x * z + w * y)
        turn[3] = 2 * (x * y + w * z); turn[4] = 1 - 2 * (x * x + z * z); turn[5] = 2 * (y * z - w * x)
        turn[6] = 2 * (x * z - w * y); turn[7] = 2 * (y * z + w * x); turn[8] = 1 - 2 * (x * x + y * y)
        for (r in 0 until 3) for (c in 0 until 3) {
            var s = 0.0
            for (i in 0 until 3) for (j in 0 until 3) s += axes[r * 3 + i] * turn[i * 3 + j] * axes[c * 3 + j]
            inImage[r * 3 + c] = s
        }
        val fx = shot.focalX
        val fy = shot.focalY
        for (r in 0 until 3) {
            // K⁻¹ = [1/fx 0 −½/fx; 0 1/fy −½/fy; 0 0 1]
            val a = inImage[r * 3] / fx
            val b = inImage[r * 3 + 1] / fy
            tmpRow[r * 3] = a; tmpRow[r * 3 + 1] = b; tmpRow[r * 3 + 2] = inImage[r * 3 + 2] - a / 2 - b / 2
        }
        for (c in 0 until 3) {
            matrices[at + c] = fx * tmpRow[c] + tmpRow[6 + c] / 2
            matrices[at + 3 + c] = fy * tmpRow[3 + c] + tmpRow[6 + c] / 2
            matrices[at + 6 + c] = tmpRow[6 + c]
        }
    }
    private val tmpRow = DoubleArray(9)

    companion object {
        const val ROWS = 9
        /** The spring's rate (rad/s) with the margin untouched, and with it used up. */
        private const val SLOW = 1.6
        private const val FAST = 20.0
        /** Up to this share of the margin the spring stays at [SLOW]. */
        private const val CALM = 0.5
        private const val MAX_LEAD_S = 0.08
    }
}
