package com.authrec.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.view.HapticFeedbackConstants
import android.view.View
import com.authrec.ExposureSlider
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * Exposure compensation where the picture was tapped (fork, 2026-12-23; in place of the
 * slider that always lay over the image): a sun on a line, which a finger sliding up or down anywhere on the picture
 * moves, brighter upwards. It goes by itself; the value stays, and stands on a chip while it isn't 0.
 *
 * It only shows; [CameraActivity]'s touches on the picture call [grab], [drag] and [letGo].
 */
internal class SunDial(context: Context, private val onChange: (Float) -> Unit) : View(context) {
    /** ± range in EV, and what of it the sensor can deliver (amber beyond, as on [ExposureSlider]). */
    var range = 8f
    var sensorRange: ClosedFloatingPointRange<Float> = -range..range
        set(v) { if (field != v) { field = v; invalidate() } }
    var warn = false
        set(v) { if (field != v) { field = v; invalidate() } }
    var value = 0f
        set(v) { if (field != v) { field = v; invalidate() } }

    /** On the screen, and so ready for a finger. */
    val up get() = visibility == VISIBLE && !going
    private var going = false
    private var held = false
    private var from = 0f
    private var fromY = 0f
    /** The number stands left of the line: the sun is at the screen's right edge. */
    private var leftwards = false

    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { strokeWidth = dp(1.5f); strokeCap = Paint.Cap.ROUND; setShadowLayer(dp(2f), 0f, 0f, 0x99000000.toInt()) }
    private val sun = Paint(Paint.ANTI_ALIAS_FLAG).apply { strokeWidth = dp(2f); strokeCap = Paint.Cap.ROUND; setShadowLayer(dp(2.5f), 0f, 0f, 0xB0000000.toInt()) }
    private val number = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
        setShadowLayer(dp(2.5f), 0f, 0f, 0xC0000000.toInt())
    }
    private val rest = Runnable { fadeOut() }

    init {
        visibility = GONE
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    /** Beside ([x], [y]) of the parent, [beside] px off to its right (or left, where there is no room), inside [inW] × [inH]. */
    fun showAt(x: Float, y: Float, beside: Float, inW: Int, inH: Int) {
        leftwards = x + beside + width0 > inW
        translationX = if (leftwards) x - beside - width0 else x + beside
        translationY = (y - height0 / 2f).coerceIn(0f, (inH - height0).coerceAtLeast(0).toFloat())
        come()
        invalidate()
    }

    /** Again, where it was last, or [showAt] there. False: it hasn't been anywhere yet. */
    private fun come() {
        removeCallbacks(rest)
        animate().cancel()
        going = false
        visibility = VISIBLE
        alpha = 1f
        postDelayed(rest, STAYS_MS)
    }

    fun hide() {
        removeCallbacks(rest)
        animate().cancel()
        held = false
        going = false
        visibility = GONE
    }

    private fun fadeOut() {
        if (held) return
        going = true
        animate().alpha(0f).setDuration(260).withEndAction { if (going) { going = false; visibility = GONE } }.start()
    }

    fun grab(y: Float) {
        held = true
        from = value
        fromY = y
        come()
        removeCallbacks(rest)
        invalidate()
    }

    fun drag(y: Float) {
        if (!held) return
        val v = (Math.round((from + (fromY - y) / dp(PER_STOP_DP)) * 10) / 10f).coerceIn(-range, range)
        if (v == value) return
        if (ExposureSlider.wholeStop(value, v)) performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        value = v
        onChange(v)
    }

    fun letGo() {
        if (!held) return
        held = false
        invalidate()
        removeCallbacks(rest)
        postDelayed(rest, STAYS_MS * 2 / 3)
    }

    private val width0 get() = dp(WIDTH_DP).toInt()
    private val height0 get() = dp(HEIGHT_DP).toInt()
    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) = setMeasuredDimension(width0, height0)

    override fun onDraw(c: Canvas) {
        val x = if (leftwards) width - dp(18f) else dp(18f)
        val mid = height / 2f
        val reach = mid - dp(16f)
        // Even near 0, ever less far out: the whole range fits a short line.
        val y = mid - reach * value / (abs(value) + 2.5f) * (range + 2.5f) / range
        val beyond = value < sensorRange.start - 0.05f || value > sensorRange.endInclusive + 0.05f
        val tone = if (warn || beyond) ExposureSlider.AMBER else Color.WHITE
        val gap = dp(15f)
        line.color = Color.WHITE
        line.alpha = if (held) 210 else 120
        if (y - gap > mid - reach) c.drawLine(x, mid - reach, x, y - gap, line)
        if (y + gap < mid + reach) c.drawLine(x, y + gap, x, mid + reach, line)
        if (abs(y - mid) > gap) c.drawLine(x - dp(4f), mid, x + dp(4f), mid, line)

        sun.color = tone
        sun.style = Paint.Style.FILL
        c.drawCircle(x, y, dp(4.6f), sun)
        sun.style = Paint.Style.STROKE
        for (k in 0 until 8) {
            val a = (k * PI / 4).toFloat()
            c.drawLine(x + cos(a) * dp(7.6f), y + sin(a) * dp(7.6f), x + cos(a) * dp(10.4f), y + sin(a) * dp(10.4f), sun)
        }
        if (held || value != 0f) {
            number.color = tone
            number.textSize = dp(if (held) 20f else 15f)
            number.textAlign = if (leftwards) Paint.Align.RIGHT else Paint.Align.LEFT
            c.drawText(textOf(value), if (leftwards) x - dp(18f) else x + dp(18f), y + number.textSize * 0.36f, number)
        }
    }

    private fun dp(v: Float) = v * resources.displayMetrics.density

    companion object {
        private const val WIDTH_DP = 92f
        private const val HEIGHT_DP = 168f
        /** How far a finger goes for one stop. */
        private const val PER_STOP_DP = 46f
        private const val STAYS_MS = 2400L
        fun textOf(ev: Float) = "%+.1f".format(ev)
    }
}
