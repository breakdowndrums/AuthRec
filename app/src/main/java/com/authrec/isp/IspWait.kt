package com.authrec.isp

import android.hardware.camera2.CaptureResult
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.ln

/**
 * Zooms the camera isn't asked for where it would move its picture to the wrong place (why and when: LogicalZoom.waits):
 * between [from] and [to], before its second lens takes over from the first ([wide]), and between [from2] and [to2],
 * before the third. It waits at the lower end instead, and the picture is enlarged ([IspShot.held]). In the first of them
 * the picture is also moved here, evenly, to where the second lens will have it ([aside]).
 */
internal class IspWait(val from: Float, val to: Float, val wide: String, val from2: Float, val to2: Float) {
    private var tof: CaptureResult.Key<*>? = null
    private var crop: CaptureResult.Key<*>? = null
    private var looked = false

    /** What the phone's distance sensor says; about 1 in a room, 2 to 10 with something near by; 0: nothing. */
    var distance = 0f; private set
    /** How far the phone has moved the wide lens's picture, share of its width; the most of it in this zoom. */
    var moved = 0f; private set
    /** It was a lot the last time. */
    private var wild = false
    /** The distance the wait goes by, from its start on. */
    private var at = 0f

    /** The zoom the camera waits at; 0: it doesn't. */
    var waitsAt = 0f; private set
    /** It has waited, and is now asked for the zoom of the second lens. */
    var after = false; private set

    private fun lowerEnd(zoom: Float) = if (zoom > from && zoom < to) from else if (zoom > from2 && zoom < to2) from2 else 0f

    /** The zoom goes [before] → [now]. [fresh]: the camera hasn't changed from its first to its second lens yet. */
    fun step(before: Float, now: Float, fresh: Boolean) {
        val low = lowerEnd(now)
        after = now >= to && now <= from2 && (after || waitsAt == from)
        if (low == 0f) waitsAt = 0f
        else if (low != lowerEnd(before)) {
            if (low == from) {
                // (A zoom that waited on the way out says nothing: the picture wasn't moved.)
                if (moved > 0.005f) wild = moved > WILD
                moved = 0f
            }
            waitsAt = if (distance >= NEAR || low == from && (wild || fresh && now > before)) low else 0f
            at = distance.coerceAtMost(10f)
        }
    }

    /**
     * How far apart the first two lenses' pictures lie, as much of it as belongs to [zoom] on the way from [from] to [to]: shares
     * of the picture at 1x. What the first shows at p the second shows at p + this. By the fades of ten zooms on the X14
     * (2026-12-24, distances 0.7 to 9), right to half a percent mostly; what's left is up to the fade.
     */
    fun aside(zoom: Float): FloatArray {
        val part = LensFade.smooth(ln(zoom / from) / ln(to / from))
        return floatArrayOf((0.003f + 0.0033f * at) * part, -0.024f * part)
    }

    fun note(r: CaptureResult, lens: String?, zoom: Float) {
        if (!looked) {
            looked = true
            for (k in r.keys) if (k.name.endsWith("tofInfo.tofData")) tof = k else if (k.name.endsWith("smoothTransition.UWDisplayCrop")) crop = k
        }
        distance = when (val v = tof?.let { r.get(it) }) {
            is ByteArray -> if (v.size >= 8) ByteBuffer.wrap(v).order(ByteOrder.LITTLE_ENDIAN).getFloat(4) else 0f
            is FloatArray -> v.getOrElse(1) { 0f }
            else -> 0f
        }.takeIf { it.isFinite() } ?: 0f
        if (lens != wide || zoom < from * 1.02f) return
        val c = when (val v = crop?.let { r.get(it) }) {
            is ByteArray -> if (v.size >= 16) ByteBuffer.wrap(v).order(ByteOrder.LITTLE_ENDIAN).let { b -> IntArray(4) { b.getInt(it * 4) } } else null
            is IntArray -> v
            else -> null
        }
        // (Its middle against that of 4096 x 3072.)
        if (c != null && c.size >= 4 && c[2] > 0) moved = maxOf(moved, abs(c[0] + c[2] / 2f - 2048) / c[2], abs(c[1] + c[3] / 2f - 1536) / c[2])
    }

    private companion object {
        const val NEAR = 2f
        const val WILD = 0.06f
    }
}
