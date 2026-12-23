package com.authrec

import kotlin.math.abs
import kotlin.math.max

/**
 * What a search for focus on a tapped spot saw: a few measures of detail (Renderer.spotDetail, the
 * finest first) at each lens position, and which of them has something to say. In the dark the finest
 * sees only noise: on the X14's 2.6x in a dim room it came out between 0.0695 and 0.0713 from infinity
 * to 10 cm for a black bottle 20 cm away, and the "nearest clear peak" of that was anywhere (12 cm one
 * time, 10 cm the next; 22 cm for a curtain at a metre; 2026-12-23). So a peak has to stand clear of
 * the noise, which two readings at every position give away; coarser blocks and a wider area come in
 * where the finest doesn't manage that; and if nothing does, there is nothing to focus on.
 *
 * No Android in here: tools/evosim runs it on made-up scenes.
 */
class FocusCurve(private val measures: Int) {
    private val first = mutableListOf<FloatArray>()
    private val second = mutableListOf<FloatArray>()

    /** The two readings at the next position. */
    fun add(a: FloatArray, b: FloatArray) {
        first += a.copyOf()
        second += b.copyOf()
    }

    fun clear() {
        first.clear()
        second.clear()
    }

    val size get() = first.size

    fun values(m: Int) = FloatArray(size) { (first[it][m] + second[it][m]) / 2 }

    /** How far noise alone throws a position's value (one sigma). The median: near its peak a lens still moving isn't noise. */
    fun noise(m: Int): Float {
        val apart = FloatArray(size) { abs(first[it][m] - second[it][m]) }.also { it.sort() }
        return apart[size / 2] / 0.6745f / 2f
    }

    /** Out of focus: what the lower half of the positions show. */
    fun floor(m: Int): Float = values(m).also { it.sort() }[size / 4]

    /** By how many sigmas a measure's peak rises over what it shows out of focus (0: hardly at all). */
    fun clarity(m: Int): Float {
        val floor = floor(m)
        val rise = values(m).max() - floor
        return if (rise > floor * LEAST) rise / max(noise(m), floor * 1e-4f) else 0f
    }

    /**
     * The measure to go by, or -1: none shows more than noise. The finest if it's well clear (the sharpest
     * peak), else the clearest of the spot alone (the first [near]), else of the wider area.
     */
    fun measure(near: Int): Int {
        if (clarity(0) > PLAIN) return 0
        return (0 until near).maxBy { clarity(it) }.takeIf { clarity(it) > CLEAR }
            ?: (near until measures).maxBy { clarity(it) }.takeIf { clarity(it) > CLEAR } ?: -1
    }

    /**
     * The nearest position (the last) that is a real peak by [m], a good share of the strongest and clear
     * of the noise, else the strongest: a subject before a busy background has the weaker peak. By a wide
     * area ([nearest] false) it is the strongest: what's near may be beside the spot there.
     */
    fun peak(m: Int, nearest: Boolean): Int {
        val v = values(m)
        val floor = floor(m)
        val strongest = v.indices.maxBy { v[it] }
        if (!nearest) return strongest
        val least = floor + max((v[strongest] - floor) * NEAR_SHARE, CLEAR * noise(m))
        for (i in v.indices.reversed()) {
            if (v[i] < least || i > 0 && v[i - 1] > v[i] || i < v.lastIndex && v[i + 1] > v[i]) continue
            return i
        }
        return strongest
    }

    /** The best position of a fine pass, in steps: noise evened out over neighbours, then a parabola's top. */
    fun top(m: Int): Float {
        val v = values(m)
        val s = FloatArray(v.size) { i -> (v[max(i - 1, 0)] + 2 * v[i] + v[minOf(i + 1, v.lastIndex)]) / 4 }
        val i = s.indices.maxBy { s[it] }
        if (i == 0 || i == s.lastIndex) return i.toFloat()
        val curve = s[i - 1] - 2 * s[i] + s[i + 1]
        if (curve >= 0f) return i.toFloat()
        return i + ((s[i - 1] - s[i + 1]) / (2 * curve)).coerceIn(-1f, 1f)
    }

    companion object {
        /** Sigmas a peak rises over what's out of focus, and the least share of that. */
        private const val CLEAR = 6f
        private const val PLAIN = 20f
        private const val LEAST = 0.02f
        private const val NEAR_SHARE = 0.45f
    }
}
