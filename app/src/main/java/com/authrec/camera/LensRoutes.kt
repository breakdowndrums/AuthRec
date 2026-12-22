package com.authrec.camera

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.os.Build
import android.os.SystemClock
import android.util.Range
import com.authrec.EventLog

/**
 * Which way to a lens that has two: through a combined ("logical") camera's zoom, or opened by
 * itself. The combined camera can keep a second sensor running for it: the X14's does for its 2.6x
 * (main sensor and telephoto), which costs about 2 W with the viewfinder open and 3 W in a clip
 * (2026-12-22), and leaves out frames on a hot phone. Opened by itself the lens is exposed by the app
 * (gl/AutoExposure; gl/LevelHandover carries the brightness over) and needs autofocus of its own,
 * which phones don't all have.
 *
 * So the lens is opened by itself only where all of this has been seen on this phone and firmware:
 * - the combined camera runs two sensors for it: its results name another lens as the active one
 *   (where the camera's own streams come from) for [RESULTS_TO_TELL] in a row, while the RAW comes
 *   from ours ([sawTwo]). A camera that names ours, or none, proves nothing: it stays as it was.
 *   So does one that has named ours at all since it was opened: the Xiaomi 15 Ultra's 3x runs on
 *   its own lens and goes over to the main one in a dim room now and then, where there's nothing
 *   to save the rest of the time;
 * - it opens and streams by itself (the lens scan's finding: else it isn't in the list), can be
 *   exposed by hand and can do there all it can through the combined camera ([asGood]: frame rates,
 *   torch, stabilization);
 * - its autofocus works there, judged by the picture ([AfProof]), once, as the lens is next chosen;
 * - and it isn't [dark]: that's asked anew each time.
 * Anything else keeps the combined camera, and a lens that then fails by itself goes back to it:
 * at once, and after the second time until the phone's next system update. "Rescan lenses" starts
 * all of this from the beginning.
 */
internal class LensRoutes(context: Context) {
    enum class Force { AUTO, DIRECT, COMBINED }

    private val cm = context.getSystemService(CameraManager::class.java)
    private val store = context.getSharedPreferences("routes", Context.MODE_PRIVATE)
    private fun key(what: String, combined: Lens) = "$what: ${combined.key}, ${Build.FINGERPRINT}"

    /** adb teleroute = auto | direct | combined, kept until it's set again: for comparing, there's no setting. */
    var force: Force = Force.entries.firstOrNull { it.name == store.getString("force", null) } ?: Force.AUTO
        set(value) {
            field = value
            store.edit().apply { if (value == Force.AUTO) remove("force") else putString("force", value.name) }.apply()
        }

    /** Another check of the autofocus in this run of the app wouldn't say more. */
    private val checkedNow = mutableSetOf<String>()

    /** [combined]'s results named lens [other] as the active one all along, while its RAW came. Any thread. */
    fun sawTwo(combined: Lens, other: String) {
        if (runsTwo(combined)) return
        store.edit().putString(key(TWO, combined), other).apply()
        EventLog.log("Lens ${combined.key}: the combined camera runs two sensors for it (lens $other is active, the RAW comes from ${combined.physicalId})")
    }

    private fun runsTwo(combined: Lens) = store.contains(key(TWO, combined))
    private fun verdict(combined: Lens) = store.getInt(key(ALONE, combined), 0)

    /** The lens by itself is known to do all it has to, in the light there is. */
    fun byItself(combined: Lens) = when (force) {
        Force.DIRECT -> true
        Force.COMBINED -> false
        Force.AUTO -> proven(combined) && !dark(combined)
    }
    /** All of it was seen on this phone: two sensors for it through the combined camera, and an autofocus of its own that works. */
    fun proven(combined: Lens) = runsTwo(combined) && verdict(combined) == WORKS

    /**
     * It's too dark for [combined]'s lens by itself: the combined camera has the main sensor's autofocus to go by, which
     * sees more. The lenses by themselves were tried down to about -41 (gl/AutoExposure's light: a room lit by its screens).
     */
    fun dark(combined: Lens) = SystemClock.elapsedRealtime() < (darkUntilMs[combined.key] ?: 0L)
    private val darkUntilMs = mutableMapOf<String, Long>()

    /** The light [combined]'s lens has, or would have, by itself, now and then. Dark comes at once, light again only for good. */
    fun light(combined: Lens, light: Float) {
        if (light < debugDark) darkUntilMs[combined.key] = SystemClock.elapsedRealtime() + 60_000
        else if (light > debugDark + 1f) darkUntilMs.remove(combined.key)
    }

    /** Whether [alone]'s autofocus is worth a check now: a second sensor to save, nothing known, not too many tries without a result. */
    fun checkDue(combined: Lens, alone: Lens) = force == Force.AUTO && !dark(combined) && runsTwo(combined) && combined.key !in checkedNow &&
        verdict(combined) == 0 && store.getInt(key(TRIES, combined), 0) < MOST_TRIES && asGood(alone, combined)

    private val asGood = mutableMapOf<String, Boolean>()

    /** [alone] does by itself what it does through [combined], as far as the cameras say; what it would lose goes to the event log. */
    private fun asGood(alone: Lens, combined: Lens): Boolean = asGood.getOrPut(combined.key) {
        val lost = runCatching {
            val a = cm.getCameraCharacteristics(alone.openId)
            val c = cm.getCameraCharacteristics(combined.openId)
            fun <T> both(k: CameraCharacteristics.Key<T>) = a.get(k) to c.get(k)
            val (rates, had) = both(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            val (flash, hadFlash) = both(CameraCharacteristics.FLASH_INFO_AVAILABLE)
            val (ois, hadOis) = both(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
            val on = CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON
            val byHand = a.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
                ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) == true
            listOfNotNull(
                "auto exposure (the app can't set it)".takeIf { !byHand },
                RATES.filter { Range(it, it).let { r -> had?.contains(r) == true && rates?.contains(r) != true } }.takeIf { it.isNotEmpty() }
                    ?.let { "${it.joinToString("/")} fps" },
                "the torch".takeIf { hadFlash == true && flash != true },
                "stabilization".takeIf { hadOis?.contains(on) == true && ois?.contains(on) != true },
            )
        }.getOrElse { listOf("everything (${it.message})") }
        if (lost.isNotEmpty()) EventLog.log("Lens ${combined.physicalId} by itself would lose ${lost.joinToString()}: through ${combined.key}, as ever")
        lost.isEmpty()
    }

    /**
     * The check ended without telling anything: another time again. Not without end if it moved the
     * lens for it ([tried]) or the autofocus hadn't given a sign of itself (not [alive]); else (there
     * was nothing but noise to see) the next visit is as good an occasion.
     */
    fun unclear(combined: Lens, tried: Boolean, alive: Boolean) {
        if (!tried && alive) return
        checkedNow += combined.key
        store.edit().putInt(key(TRIES, combined), store.getInt(key(TRIES, combined), 0) + 1).apply()
    }

    fun works(combined: Lens) {
        checkedNow += combined.key
        store.edit().putInt(key(ALONE, combined), WORKS).remove(key(TRIES, combined)).remove(key(NOES, combined)).apply()
    }

    /** By itself its autofocus didn't work. Seen twice, in two runs of the app, it stays through the combined camera. */
    fun doesntFocus(combined: Lens) {
        checkedNow += combined.key
        if (silentNow.add(combined.key)) no(combined, NOES, "its autofocus didn't work")
    }
    private val silentNow = mutableSetOf<String>()

    /** By itself it stopped or didn't come up, and the combined camera takes over: twice, and it stays that way. */
    fun failedAlone(combined: Lens) {
        store.edit().remove(key(MINUTES, combined)).apply()
        no(combined, FAILURES, "it failed")
    }

    private fun no(combined: Lens, what: String, why: String) {
        val times = store.getInt(key(what, combined), 0) + 1
        store.edit().putInt(key(what, combined), times).apply {
            // Its autofocus is to be proven again after this; a stream that failed once only starts again.
            if (times >= 2) putInt(key(ALONE, combined), DOESNT) else if (what == NOES) remove(key(ALONE, combined))
        }.apply()
        EventLog.log("Lens ${combined.physicalId} by itself: $why; through ${combined.key} " + if (times >= 2) "until the next system update" else "for now")
    }

    /** Another minute by itself without a failure: after [MINUTES_FINE] of them (over any number of visits) the last one was chance. */
    fun minuteAlone(combined: Lens) {
        if (!store.contains(key(FAILURES, combined)) || verdict(combined) == DOESNT) return
        val minutes = store.getInt(key(MINUTES, combined), 0) + 1
        store.edit().apply {
            if (minutes < MINUTES_FINE) putInt(key(MINUTES, combined), minutes)
            else {
                remove(key(MINUTES, combined))
                remove(key(FAILURES, combined))
            }
        }.apply()
    }

    /** Rescan lenses, adb routeforget: everything found out about it is found out again. */
    fun forget() {
        val f = force
        store.edit().clear().apply()
        checkedNow.clear()
        silentNow.clear()
        asGood.clear()
        force = f
    }

    companion object {
        /** Capture results in a row that have to name another lens (2 s), and none before them ours. */
        const val RESULTS_TO_TELL = 60
        private val RATES = listOf(24, 25, 30)
        private const val DARK = -42f
        /** adb alonedark = <light>: from how little light on it counts as dark, to see that in a room that isn't. */
        @Volatile var debugDark = DARK
        private const val TWO = "two sensors"
        private const val ALONE = "by itself"
        private const val TRIES = "checks without a result"
        private const val NOES = "no autofocus"
        private const val FAILURES = "failed by itself"
        private const val MINUTES = "minutes by itself since"
        private const val MINUTES_FINE = 10
        private const val WORKS = 1
        private const val DOESNT = -1
        private const val MOST_TRIES = 5
    }
}
