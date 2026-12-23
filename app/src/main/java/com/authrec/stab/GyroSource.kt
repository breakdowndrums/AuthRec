package com.authrec.stab

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import android.os.SystemClock
import com.authrec.EventLog
import kotlin.math.abs

/**
 * The phone's gyroscope into a [GyroPath], while the app is in the foreground and stabilizes
 * (it draws a few milliwatts). One for the activity: the path runs on through lens changes.
 */
internal class GyroSource(context: Context) : SensorEventListener {
    val path = GyroPath()
    private val manager = context.getSystemService(SensorManager::class.java)
    private val sensor: Sensor? = manager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    /** Without a gyroscope there is nothing to stabilize by. */
    val available get() = sensor != null

    private var thread: HandlerThread? = null
    /** Added to the sensor's times to make them elapsedRealtimeNanos (sensor thread; MIN_VALUE: not known yet). */
    private var toBoottime = Long.MIN_VALUE
    private var seen = 0
    private var firstNs = 0L

    fun start() {
        if (thread != null || sensor == null) return
        path.clear()
        toBoottime = Long.MIN_VALUE
        seen = 0
        val t = HandlerThread("gyro", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
        thread = t
        if (!manager.registerListener(this, sensor, PERIOD_US, 0, Handler(t.looper))) {
            EventLog.log("Stabilization: the gyroscope couldn't be started")
            stop()
        }
    }

    fun stop() {
        val t = thread ?: return
        manager.unregisterListener(this)
        t.quitSafely()
        thread = null
    }

    override fun onSensorChanged(e: SensorEvent) {
        if (toBoottime == Long.MIN_VALUE) {
            // Sensor times are the phone's time since boot, by Android's documentation; some phones
            // count without the time asleep, as System.nanoTime does.
            val boot = SystemClock.elapsedRealtimeNanos()
            val awake = System.nanoTime()
            toBoottime = if (abs(boot - e.timestamp) <= abs(awake - e.timestamp)) 0L else boot - awake
            firstNs = e.timestamp
        }
        path.add(e.timestamp + toBoottime, e.values[0].toDouble(), e.values[1].toDouble(), e.values[2].toDouble())
        if (++seen == 500) EventLog.log("Stabilization: gyroscope ${sensor?.name}, %.0f readings a second%s".format(
            499e9 / (e.timestamp - firstNs).coerceAtLeast(1), if (toBoottime != 0L) ", on a clock of its own" else ""))
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    companion object {
        /** 500 readings a second (HIGH_SAMPLING_RATE_SENSORS in the manifest: 200 at most without it). */
        private const val PERIOD_US = 2000
    }
}
