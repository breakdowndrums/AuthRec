package com.authrec.camera

import android.content.Context
import android.hardware.HardwareBuffer
import android.os.Build
import com.authrec.EventLog
import java.util.concurrent.ConcurrentHashMap

/**
 * Whether [lens]'s RAW stream says that the GPU reads it too (it does: gl/RawBuffers). A stream that
 * only the CPU reads is a photo to Xiaomi's camera service: the X14 gave it the boost for taking a
 * picture about once a second, lowest CPU clocks of 1.7–2.8 GHz and the memory at its top speed,
 * for as long as the camera was open. The mark ends that: about 1.5 W less with the viewfinder open,
 * 3 W in a 4K clip (whole phone, 2026-12-22); the RAW, its exposure and noise are the same.
 * The camera service then lets only the newest frame wait in the reader: Renderer takes them out
 * as they land.
 *
 * A session that fails with the mark is tried without; when that one works, no lens gets the mark
 * until the app's next start, and after two starts in a row not until the phone's next system
 * update. A lens that takes over a running clip ([inClip]) gets it only where it has worked before:
 * a refusal would end the clip.
 */
internal class RawMark(context: Context, private val lens: String, private val wanted: Boolean, inClip: Boolean) {
    private val store = context.getSharedPreferences("rawmark", Context.MODE_PRIVATE)
    private val key = "RAW marked as the GPU's: lens $lens, ${Build.FINGERPRINT}"
    /** Starts of the app in a row at which it failed on this lens; -1: it works. */
    private val failures = store.getInt(key, 0)
    /** What the reader was made with: it stays so after [fails], a paused app opens the same reader again. */
    @Volatile var used = wanted && !off && !failed.containsKey(lens) && !failed.containsValue(true) && (!inClip || failures < 0) &&
        store.all.none { (k, v) -> k.endsWith(Build.FINGERPRINT) && v is Int && v >= 2 }

    val usage get() = HardwareBuffer.USAGE_CPU_READ_OFTEN or if (used) HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE else 0L

    /** Frames came: the mark is fine, or was what an earlier session failed on (unless this is a plainer layout: then that was). */
    fun works() {
        if (used) {
            failed.remove(lens)
            if (failures >= 0) store.edit().putInt(key, -1).apply()
        } else if (wanted && failed.replace(lens, false, true)) store.edit().putInt(key, maxOf(failures, 0) + 1).apply()
    }

    /** The session failed before its first frame. Whether it had the mark: then the next one goes without. */
    fun fails(): Boolean {
        if (!used) return false
        failed.putIfAbsent(lens, false)
        EventLog.log("Lens $lens: the next session's RAW stream goes without the GPU's mark")
        return true
    }

    companion object {
        /** Lenses that failed with it since the app started, and whether they've worked without it since. */
        private val failed = ConcurrentHashMap<String, Boolean>()
        /** Debug (adb rawmark=false, for the next session: layout=0): no stream is marked, as before 2026-12-22. */
        @Volatile var off = false
    }
}
