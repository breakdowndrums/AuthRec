package com.authrec.gl

import android.content.SharedPreferences
import com.authrec.EventLog

/**
 * What was found out about this phone's GPU, kept across starts of the app in [store]: for [build]
 * (GPU, driver, version of our shaders; what's there for another is dropped) whether something
 * tried on it gave what it should. A driver that takes the app down in a trial can't be asked, and
 * the app would run into it at every start: so a trial leaves its mark on the disk first ([begin]),
 * and what is found marked twice isn't tried again. GL thread.
 */
internal class GpuTrials(private val store: SharedPreferences?, private val build: String) {

    private val known = HashMap<String, Boolean>()
    /** Begun and not over yet. */
    private val open = HashSet<String>()

    init {
        store?.let { s ->
            val old = s.all.keys.filter { !it.startsWith(build) }
            if (old.isNotEmpty()) s.edit().apply { old.forEach(::remove) }.apply()
        }
    }

    private fun mark(what: String) = "${build}trying $what"

    /** Whether [what] works on this phone; null: not tried yet. */
    fun verdict(what: String): Boolean? = known[what]
        ?: store?.takeIf { it.contains(build + what) }?.getBoolean(build + what, false)?.also { known[what] = it }

    fun decided(what: String, works: Boolean) {
        known[what] = works
        open -= what
        store?.edit()?.putBoolean(build + what, works)?.remove(mark(what))?.apply()
    }

    /** [what] is about to be tried (again and again, if that takes several frames). False: twice the app didn't come out of it, or it failed: that's the verdict. */
    fun begin(what: String): Boolean {
        if (what in open) return true
        val before = store?.getInt(mark(what), 0) ?: 0
        if (before >= STRIKES) {
            EventLog.log("Not tried again on this GPU, after $before times without an end: $what")
            decided(what, false)
            return false
        }
        store?.edit()?.putInt(mark(what), before + 1)?.commit() // on the disk before the driver gets to work
        open += what
        return true
    }

    /** [what] failed in a way that may not be the GPU's (no memory, say): one more go at the next start. */
    fun failed(what: String) = open.minusAssign(what)

    /** The trials under way are given up, the app being well: nothing was wrong with them. */
    fun end() {
        if (open.isEmpty()) return
        store?.edit()?.apply { open.forEach { remove(mark(it)) } }?.apply()
        open.clear()
    }

    private companion object { const val STRIKES = 2 }
}
