package com.authrec.isp

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.log2
import kotlin.math.pow

/**
 * The ISP source's exposure while a clip runs, by hand. The X14 meters its own video another way as
 * soon as an encoder is given frames: on the 2.6x no longer than 1/100 s and without the ISP's gain,
 * 3.6 stops darker in a dim room; neither its exposure lock nor any other automatic setting holds
 * against that, shutter, ISO and gain set by hand do (tools/mac.sh cliptest, remedytest; 2026-12-22).
 * So the clip begins with exactly what the viewfinder had, and from there this keeps the picture
 * as bright as the camera had chosen to make it.
 *
 * [shutterNs], [iso], [gain] (100 = none): the camera's own at the start. [light]: the picture's brightness then ([lightOf]).
 */
internal class IspExposure(shutterNs: Long, iso: Int, gain: Int, light: Float, private val isoMin: Int, private val isoMax: Int, private val gainMax: Int, private val startEv: Float, /** The camera was held back here: [light] is less than it should be. */ heldBack: Boolean = false) {
    class Setting(val shutterNs: Long, val iso: Int, val gain: Int)

    /** Lamps on 60 Hz mains flicker at 120, else at 100: full waves only, as the camera's own metering does it. */
    private val wave = if (shutterNs >= 8_000_000L && abs(shutterNs / 8_333_333.0 - Math.round(shutterNs / 8_333_333.0)) < 0.02 && abs(shutterNs / 1e7 - Math.round(shutterNs / 1e7)) > 0.02) 8_333_333L else 10_000_000L
    /** Shutter × ISO × gain, in ms at ISO 100 without gain. */
    private var total = totalOf(shutterNs, iso, gain)
    /** The most the camera gives a dim room by itself. */
    private val most = maxOf(totalOf(3 * wave, isoMax, 400), total)
    /** At its end the camera was darker than it wanted to be: brighter places than this get an ordinary picture. */
    private val target = if (heldBack || total > most * 0.8f) maxOf(light, ORDINARY) else light

    /** The tone curve's shoulder undone, roughly: nearly white, a picture is far brighter than it looks. */
    private fun open(light: Float) = light / (1f - 0.93f * light.coerceAtMost(1f))

    val now: Setting get() = settingFor(total)

    /**
     * [light] came of [seen] (shutter, ISO, gain of that frame's result): the exposure to ask for from here on.
     * [ev]: the user's EV now. [dt]: seconds since the last call.
     */
    fun step(light: Float, seen: Setting, ev: Float, dt: Float): Setting {
        val wanted = open(target) * 2f.pow(ev - startEv)
        val limit = most * 2f.pow((ev - startEv).coerceIn(0f, 3f))
        // What that frame had, times what it lacked: late frames can't make it run away.
        val to = (totalOf(seen.shutterNs, seen.iso, seen.gain) * (wanted / open(light).coerceAtLeast(1e-4f)).coerceIn(1f / 16, 16f)).coerceIn(0.001f, limit)
        val off = log2(to / total)
        if (abs(off) < 0.12f) return now
        // Quickly out of what is far off (another lens, a door opened), calmly else.
        val pace = if (abs(off) > 0.5f) 0.15f else 0.35f
        total *= 2f.pow(off * (1f - exp(-dt / pace)))
        return now
    }

    /** Another lens, the same exposure still: at once to what this one needs. True: how much more that was is known now ([teleNeeds]). */
    fun otherLens(light: Float, seen: Setting, ev: Float, toTele: Boolean): Setting {
        val had = totalOf(seen.shutterNs, seen.iso, seen.gain)
        val times = (open(target) * 2f.pow(ev - startEv) / open(light).coerceAtLeast(1e-4f)).coerceIn(1f / 16, 16f)
        if (toTele && abs(log2(had / total)) < 0.3f) teleNeeds = times.coerceIn(1.5f, 8f)
        total = (had * times).coerceIn(0.001f, most * 4f)
        return now
    }
    /** About to go back to the shorter lens: what that will need, a moment ahead. */
    fun beforeLeavingTele(): Setting { total /= teleNeeds; return now }

    private fun settingFor(total: Float): Setting {
        // Short for as long as the noise allows, then longer, then the gain.
        val waveMs = wave / 1e6f
        val base = isoMin.coerceAtLeast(50)
        val n = when {
            total <= waveMs * base / 100f -> 0
            total <= waveMs * 8f -> 1 // up to ISO 800
            total <= 2 * waveMs * isoMax / 100f -> 2
            else -> 3
        }
        val ms = if (n == 0) total / (base / 100f) else n * waveMs
        val iso = (total / ms * 100f).coerceIn(base.toFloat(), isoMax.toFloat())
        val gain = (total / ms / iso * 10_000f).coerceIn(100f, gainMax.toFloat())
        return Setting((ms * 1e6f).toLong().coerceAtLeast(60_000L), Math.round(iso), Math.round(gain))
    }

    companion object {
        /** How many times the 1x's exposure the tele needs, as last seen (X14: about 3). */
        @Volatile var teleNeeds = 3f
        /** The brightness ([lightOf]) of an ordinary, well exposed picture. */
        const val ORDINARY = 0.11f
        fun totalOf(shutterNs: Long, iso: Int, gain: Int) = shutterNs / 1e6f * iso / 100f * gain / 100f
        /** How bright a picture is, about linear, from its brightness codes at [RangeSense.SHARES]. */
        fun lightOf(levels: FloatArray, full: Boolean, hlg: Boolean): Float {
            fun lin(i: Int) = ((if (full) levels[i] / 255f else (levels[i] - 16f) / 219f).coerceIn(0f, 1f)).let { if (hlg) it * it / 3f * 2.5f else it.pow(2.2f) }
            return (lin(2) + 2 * lin(3) + lin(4) + 0.5f * lin(5)) / 4.5f + 0.0004f
        }
    }
}
