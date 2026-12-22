package com.authrec.gl

import android.content.SharedPreferences
import com.authrec.EventLog

/**
 * What was found out about this phone's GPU, kept across starts of the app in [store]: for [build]
 * (GPU, driver, version of our shaders; what's there for another is dropped) whether something
 * tried on it gave what it should. A driver that takes the app down in a trial can't be asked, and
 * the app would run into it at every start: so a trial leaves its mark on the disk first ([begin]),
 * and what is found marked twice isn't tried again, nor is anything else ([down]). GL thread.
 */
internal class GpuTrials(private val store: SharedPreferences?, private val build: String) {

    private val known = HashMap<String, Boolean>()
    /** Begun and not over yet. */
    private val open = HashSet<String>()

    /**
     * One trial took the app down twice. There are a dozen more, and a driver that dies in one may in each:
     * with it nothing is tried any more, and nothing used that was found to work.
     */
    var down = false
        private set

    init {
        store?.let { s ->
            val old = s.all.keys.filter { !it.startsWith(build) }
            if (old.isNotEmpty()) s.edit().apply { old.forEach(::remove) }.apply()
            down = s.getBoolean(build + DOWN, false)
        }
        if (down) EventLog.log("Everything goes the long way through the GPU: its driver took the app down before")
    }

    private fun mark(what: String) = "${build}trying $what"
    /** It ended, but with an exception. */
    private fun threw(what: String) = "${build}threw $what"

    /** Whether [what] works on this phone; null: not tried yet. */
    fun verdict(what: String): Boolean? = if (down) false else known[what]
        ?: store?.takeIf { it.contains(build + what) }?.getBoolean(build + what, false)?.also { known[what] = it }

    fun decided(what: String, works: Boolean) {
        known[what] = works
        open -= what
        store?.edit()?.putBoolean(build + what, works)?.remove(mark(what))?.remove(threw(what))?.apply()
    }

    /**
     * [what] is about to be tried (again and again, if that takes several frames). False: twice the app didn't come out of it, or it failed: that's the verdict.
     * [alone]: something of its own; that it takes the app down says nothing about the rest.
     */
    fun begin(what: String, alone: Boolean = false): Boolean {
        if (what in open) return true
        if (down) return false
        val before = store?.getInt(mark(what), 0) ?: 0
        if (before >= STRIKES) {
            EventLog.log("Not tried again on this GPU, after $before times without an end: $what")
            if (!alone && store?.getBoolean(threw(what), false) == false) {
                EventLog.log("Everything goes the long way through the GPU from now on: its driver takes the app down")
                down = true
                store.edit().putBoolean(build + DOWN, true).apply()
            }
            decided(what, false)
            return false
        }
        store?.edit()?.putInt(mark(what), before + 1)?.commit() // on the disk before the driver gets to work
        open += what
        return true
    }

    /** [what] failed in a way that may not be the GPU's (no memory, say): one more go at the next start. */
    fun failed(what: String) {
        if (open.remove(what)) store?.edit()?.putBoolean(threw(what), true)?.apply()
    }

    /** The trials under way are given up, the app being well: nothing was wrong with them. */
    fun end() {
        if (open.isEmpty()) return
        store?.edit()?.apply { open.forEach { remove(mark(it)) } }?.apply()
        open.clear()
    }

    private companion object {
        const val STRIKES = 2
        const val DOWN = "takes the app down"
    }
}
