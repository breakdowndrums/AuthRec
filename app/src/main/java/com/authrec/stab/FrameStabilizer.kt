package com.authrec.stab

import android.os.SystemClock
import com.authrec.EventLog

/**
 * A renderer's side of stabilization: turns what it knows of a frame into the [Stabilizer]'s
 * terms, and says once in the event log what it works with. GL thread, but for [strength].
 */
internal class FrameStabilizer(private val gyro: GyroSource, sensorOrientation: Int, front: Boolean, private val boottime: Boolean,
                               /** Focal length over the image's width and height; 0: unknown, so nothing is stabilized. */
                               private val focalX: Float, private val focalY: Float) {
    private val stabilizer = Stabilizer(gyro.path).apply { mount(sensorOrientation, front) }
    private val shot = Stabilizer.Shot()

    /** Share of the picture given up for it on each axis: 0 = off, 0.1 = the middle 90 % is shown. */
    @Volatile var strength = 0f

    /** Another lens takes over further in: no more margin than that one has (Stabilizer.Shot.marginShare). */
    @Volatile var lensFollows = false

    val on get() = strength > 0f && focalX > 0f && focalY > 0f && gyro.available
    /** What the crop comes to as a zoom, on top of the digital one. */
    val zoom get() = if (on) 1f / (1f - strength) else 1f

    /** The correction of the frame last given to [frame]; null: show it as it is. */
    var warp: FloatArray? = null
        private set
    /** For the lens that takes over from this one; written with every frame. */
    @Volatile private var pose: Stabilizer.Pose? = null
    @Volatile private var adopted: Stabilizer.Pose? = null

    /** From the next frame on, goes on from where [other] has got to. Any thread. */
    fun follow(other: FrameStabilizer) { adopted = other.pose }

    /**
     * Points where this one points, frame by frame: while two lenses' pictures lie over each other
     * both are to be steadied by the same hand. Left to themselves they drift apart within
     * tenths of a second, each by its own margin.
     */
    @Volatile var tiedTo: FrameStabilizer? = null

    private var announced = false
    private var missed = 0

    /**
     * The frame with sensor time [timestamp], shown at digital zoom [zoom]; the image has the
     * lens's own field of view divided by [lensZoom] (a camera that zooms by itself).
     */
    fun frame(timestamp: Long, exposureNs: Long, skewNs: Long, zoom: Float, lensZoom: Float = 1f, offX: Float = 0f, offY: Float = 0f) {
        if (!on) {
            if (warp != null) stabilizer.reset()
            warp = null
            return
        }
        shot.timestampNs = timestamp + debugShiftNs + if (boottime) 0L else SystemClock.elapsedRealtimeNanos() - System.nanoTime()
        shot.exposureNs = exposureNs
        shot.skewNs = if (skewNs > 0) skewNs else SKEW_GUESS_NS
        shot.focalX = focalX.toDouble() * lensZoom
        shot.focalY = focalY.toDouble() * lensZoom
        shot.keep = ((1.0 - strength) / zoom.coerceAtLeast(1f)).coerceIn(0.02, 0.98)
        shot.offX = offX.toDouble()
        shot.offY = offY.toDouble()
        shot.marginShare = if (lensFollows) strength / 2.0 / (1.0 - strength) else 0.0
        tiedTo?.pose?.let { stabilizer.adopt(it) }
        adopted?.let { stabilizer.adopt(it); adopted = null }
        val ok = stabilizer.update(shot)
        pose = if (ok) stabilizer.pose() else null
        warp = if (ok) stabilizer.warp else null
        if (ok && !announced) {
            announced = true
            EventLog.log("Stabilization on: crop %.0f %%, focal length %.2f × the width, rolling shutter %s".format(strength * 100, focalX,
                if (skewNs > 0) "%.1f ms".format(skewNs / 1e6) else "not reported (%.0f ms assumed)".format(SKEW_GUESS_NS / 1e6)))
        } else if (!ok && ++missed == 60) {
            EventLog.log("Stabilization: no gyroscope readings for 60 frames")
        }
    }

    /** For a clip's line in the event log. */
    fun summary() = if (on) ", stabilized (${stabilizer.limited} of ${stabilizer.frames} frames at the crop's edge since the lens opened)" else ""

    companion object {
        private const val SKEW_GUESS_NS = 16_000_000L
        /** adb stabshift: the frames' times against the gyroscope's, to find out whether they are apart on this phone. */
        @Volatile var debugShiftNs = 0L
    }
}
