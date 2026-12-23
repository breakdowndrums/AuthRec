package com.authrec

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.roundToInt

/**
 * Vertical exposure slider for the side of the screen, where the right thumb reaches it while
 * recording. A drag moves the value by how far the finger travels (never to where it touched, so
 * grabbing it can't make the exposure jump); double-tap resets to 0. Whole stops tick as they pass.
 *
 * The parts of the range the sensor can't deliver (beyond the camera's exposure compensation,
 * so plain digital gain) are drawn amber, and the value turns amber while [warn] is set (high
 * effective ISO: expect noise). [glass]: drawn in a glass capsule with a ringed knob.
 */
class ExposureSlider(context: Context, private val glass: Boolean = false, private val onChange: (Float) -> Unit) : View(context) {

    /** ± range in EV. */
    var range = CameraActivity.EV_RANGE
    var value = 0f
        private set
    /** EV the sensor can reach; outside it the slider is amber. */
    var sensorRange: ClosedFloatingPointRange<Float> = -range..range
        set(v) { field = v; invalidate() }
    var warn = false
        set(v) { if (field != v) { field = v; invalidate() } }

    fun setValue(v: Float) {
        if (v != value) { value = v; invalidate() }
    }

    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xC0FFFFFF.toInt(); strokeWidth = 5f }
    private val amberLine = Paint(line).apply { color = AMBER }
    private val tick = Paint(line).apply { strokeWidth = 3f }
    private val knob = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; setShadowLayer(6f, 0f, 0f, Color.BLACK) }
    private val label = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 36f
        textAlign = Paint.Align.RIGHT
        setShadowLayer(4f, 0f, 0f, Color.BLACK)
    }
    private val title = Paint(label).apply { textSize = 28f; textAlign = Paint.Align.CENTER }

    /**
     * 0..1: how far the value's number has grown and moved left, away from the thumb, while the
     * slider is dragged (owner, 2026-12-19: "so a person can actually see how much they are
     * changing it"). It eases back shortly after the finger lifts.
     */
    private var grow = 0f
    private var growAnimator: android.animation.ValueAnimator? = null

    private fun growTo(target: Float, delayMs: Long, durationMs: Long) {
        growAnimator?.cancel()
        growAnimator = android.animation.ValueAnimator.ofFloat(grow, target).apply {
            startDelay = delayMs
            duration = durationMs
            addUpdateListener { grow = it.animatedValue as Float; invalidate() }
            start()
        }
    }

    override fun onDetachedFromWindow() {
        growAnimator?.cancel()
        grow = 0f
        super.onDetachedFromWindow()
    }

    private val pad = 56f
    /** Glass has its "EV" inside the capsule: the track starts under it (at +8 the knob covered it). */
    private val topPad = if (glass) 84f else pad
    private val trackX get() = width - 44f
    private fun yOf(v: Float) = height - pad - (v + range) / (2 * range) * (height - pad - topPad)

    /** The glass capsule in view coordinates (for the backdrop blur), or null in the classic style. */
    fun glassBox(): RectF? = if (glass && width > 0) RectF(trackX - 30f, 4f, trackX + 30f, height - 4f) else null

    private val capsule = Paint(Paint.ANTI_ALIAS_FLAG)
    private val sheen = com.authrec.ui.GlassSheen()
    private val knobRing = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 5f; color = 0xFF4FD8FF.toInt() }
    private val box = RectF()

    override fun onDraw(c: Canvas) {
        val x = trackX
        if (glass) {
            // A glass capsule around the track, like the other Glass controls: the glass itself is
            // GL's (glassBox), this adds the same light tint and fine rim as GlassDrawable.
            val half = sheen.width / 2
            box.set(x - 30f + half, 4f + half, x + 30f - half, height - 4f - half)
            capsule.color = 0x1F101418
            c.drawRoundRect(box, 30f, 30f, capsule)
            capsule.color = 0x14FFFFFF
            c.drawRoundRect(box, 30f, 30f, capsule)
            sheen.drawRim(c, box, 30f)
        }
        c.drawText("EV", x, if (glass) 42f else 30f, title)
        val lo = sensorRange.start.coerceIn(-range, range)
        val hi = sensorRange.endInclusive.coerceIn(-range, range)
        if (lo > -range) c.drawLine(x, yOf(-range), x, yOf(lo), amberLine)
        c.drawLine(x, yOf(lo), x, yOf(hi), line)
        if (hi < range) c.drawLine(x, yOf(hi), x, yOf(range), amberLine)
        for (ev in -range.toInt()..range.toInt()) {
            val half = if (ev == 0) 22f else 10f
            c.drawLine(x - half, yOf(ev.toFloat()), x + half, yOf(ev.toFloat()), tick)
        }
        val y = yOf(value)
        c.drawCircle(x, y, 20f, knob)
        if (glass) c.drawCircle(x, y, 20f, knobRing)
        label.color = if (warn) AMBER else Color.WHITE
        label.textSize = 36f + 30f * grow
        c.drawText("%+.1f".format(value), x - 34f - 44f * grow, y + 12f + 10f * grow, label)
    }

    private var downY = 0f
    private var downValue = 0f
    private var moved = false
    private var lastTapMs = 0L

    override fun onTouchEvent(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                // The room kept for the grown number isn't the slider's to touch.
                if (e.x < LABEL_ROOM - 40f) return false
                downY = e.y
                downValue = value
                moved = false
                parent?.requestDisallowInterceptTouchEvent(true)
            }
            MotionEvent.ACTION_MOVE -> {
                if (!moved && abs(e.y - downY) < 12f) return true
                if (!moved) growTo(1f, 0, 120)
                moved = true
                val perPx = 2 * range / (height - pad - topPad)
                val v = ((downValue + (downY - e.y) * perPx) * 10).roundToInt() / 10f
                set(v.coerceIn(-range, range))
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (moved) growTo(0f, 500, 250)
                if (!moved && e.actionMasked == MotionEvent.ACTION_UP) {
                    if (e.eventTime - lastTapMs < 350) {
                        set(0f)
                        lastTapMs = 0
                    } else {
                        lastTapMs = e.eventTime
                    }
                }
            }
        }
        return true
    }

    private fun set(v: Float) {
        if (v == value) return
        if (wholeStop(value, v)) performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        value = v
        invalidate()
        onChange(v)
    }

    companion object {
        /**
         * Whether a whole stop is reached or passed on the way [from] → [to] (in steps of 0.1): the same ones up and down.
         * (By their rounding down alone, going down ticked a step late, at 1.9 and 0.9.)
         */
        fun wholeStop(from: Float, to: Float) = if (to > from) floor(to) > floor(from) else kotlin.math.ceil(to) < kotlin.math.ceil(from)

        const val AMBER = 0xFFFFB300.toInt()
        /** Width (px) the layouts add on the slider's left for the number as it grows while dragged. */
        const val LABEL_ROOM = 130
    }
}
