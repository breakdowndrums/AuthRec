package com.authrec.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.view.GestureDetector
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import com.authrec.color.ToneCurve
import kotlin.math.abs
import kotlin.math.hypot

/**
 * A look's custom tone curve: brightness in (left dark, right bright) → brightness out, drawn in
 * the eDR curve's hand ([ToneCurveView]) and with the look's own maths ([ToneCurve]), so the line
 * is the curve the LUT gets. Drag the line anywhere to bend it (that puts a point there, up to
 * [MAX_POINTS]); drag a point to move it; the two end points move up and down only (the black
 * and white levels). Double-tap a point, or drag it well off the top or bottom, to take it out.
 */
internal class LookCurveView(
    context: Context,
    private val onStart: () -> Unit,
    /** The points as [com.authrec.color.LookParams.curve] holds them (empty: straight). */
    private val onChange: (List<Float>) -> Unit,
    private val onEnd: () -> Unit,
) : View(context) {

    private var pts = ToneCurve.STRAIGHT.toMutableList()
    private var curve = ToneCurve(pts)

    fun set(points: List<Float>) {
        if (dragging >= 0 || pendingDown) return
        pts = (if (points.size >= 4) points else ToneCurve.STRAIGHT).toMutableList()
        curve = ToneCurve(pts)
        invalidate()
    }

    private val pad = Glass.dp(context, 12f)
    private val reach = Glass.dp(context, 26f)
    private val slop = Glass.dp(context, 5f)
    private val grid = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x30FFFFFF; strokeWidth = 1.5f }
    private val identity = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x55FFFFFF; strokeWidth = 2f; style = Paint.Style.STROKE
        pathEffect = DashPathEffect(floatArrayOf(10f, 8f), 0f)
    }
    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Glass.ACCENT; strokeWidth = Glass.dp(context, 3f); style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        setShadowLayer(Glass.dp(context, 6f), 0f, 0f, Glass.ACCENT)
    }
    private val knob = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; setShadowLayer(6f, 0f, 1f, 0xA0000000.toInt()) }
    private val knobRing = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Glass.ACCENT; style = Paint.Style.STROKE; strokeWidth = Glass.dp(context, 2.5f) }
    private val path = Path()

    init {
        setLayerType(LAYER_TYPE_SOFTWARE, null) // the line's glow (a shadow layer on a path)
    }

    private fun xOf(v: Float) = pad + v * (width - 2 * pad)
    private fun yOf(v: Float) = pad + (1 - v) * (height - 2 * pad)
    private fun valueX(x: Float) = ((x - pad) / (width - 2 * pad)).coerceIn(0f, 1f)
    private fun valueY(y: Float) = (1 - (y - pad) / (height - 2 * pad)).coerceIn(0f, 1f)
    private val count get() = pts.size / 2

    override fun onDraw(c: Canvas) {
        for (i in 0..4) {
            val v = i / 4f
            c.drawLine(xOf(v), yOf(0f), xOf(v), yOf(1f), grid)
            c.drawLine(xOf(0f), yOf(v), xOf(1f), yOf(v), grid)
        }
        c.drawLine(xOf(0f), yOf(0f), xOf(1f), yOf(1f), identity)
        path.reset()
        for (i in 0..96) {
            val v = i / 96f
            val y = yOf(curve.at(v.toDouble()).toFloat())
            if (i == 0) path.moveTo(xOf(v), y) else path.lineTo(xOf(v), y)
        }
        c.drawPath(path, line)
        for (i in 0 until count) {
            val r = Glass.dp(context, if (i == dragging) 9f else 7f)
            c.drawCircle(xOf(pts[2 * i]), yOf(pts[2 * i + 1]), r, knob)
            c.drawCircle(xOf(pts[2 * i]), yOf(pts[2 * i + 1]), r, knobRing)
        }
    }

    /** Index of the point a drag moves, or −1. */
    private var dragging = -1
    /** A finger is down on the line, not on a point: a point is put there once it moves. */
    private var pendingDown = false
    private var downX = 0f
    private var downY = 0f

    private fun nearest(x: Float, y: Float): Int {
        var best = -1
        var bestD = reach
        for (i in 0 until count) {
            val d = hypot(x - xOf(pts[2 * i]), y - yOf(pts[2 * i + 1]))
            if (d < bestD) { bestD = d; best = i }
        }
        return best
    }

    private fun emit() {
        curve = ToneCurve(pts)
        onChange(if (pts == ToneCurve.STRAIGHT) emptyList() else pts.toList())
        invalidate()
    }

    private fun remove(i: Int) {
        if (i <= 0 || i >= count - 1) return
        pts.removeAt(2 * i)
        pts.removeAt(2 * i)
        performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        emit()
    }

    private val gestures = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDoubleTap(e: MotionEvent): Boolean {
            val i = nearest(e.x, e.y)
            if (i < 0) return false
            onStart()
            // An end goes back to its corner; a point between goes.
            if (i == 0 || i == count - 1) {
                pts[2 * i + 1] = if (i == 0) 0f else 1f
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                emit()
            } else remove(i)
            dragging = -1
            pendingDown = false
            onEnd()
            return true
        }
    })

    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (gestures.onTouchEvent(e)) return true
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                downX = e.x
                downY = e.y
                dragging = nearest(e.x, e.y)
                pendingDown = dragging < 0
                onStart()
                invalidate()
            }
            MotionEvent.ACTION_MOVE -> {
                if (pendingDown && (abs(e.x - downX) > slop || abs(e.y - downY) > slop)) {
                    pendingDown = false
                    if (count < MAX_POINTS) {
                        // A new point where the finger took the line, between its neighbours.
                        val x = valueX(downX).coerceIn(GAP, 1 - GAP)
                        var at = 1
                        while (at < count - 1 && pts[2 * at] < x) at++
                        val clear = x - pts[2 * (at - 1)] >= GAP && pts[2 * at] - x >= GAP
                        if (clear) {
                            pts.add(2 * at, x)
                            pts.add(2 * at + 1, curve.at(x.toDouble()).toFloat())
                            dragging = at
                        }
                    }
                }
                val i = dragging
                if (i < 0) return true
                val inner = i > 0 && i < count - 1
                // Pulled well off the top or bottom: the point goes.
                if (inner && (e.y < -reach * 1.5f || e.y > height + reach * 1.5f)) {
                    remove(i)
                    dragging = -1
                    return true
                }
                if (inner) pts[2 * i] = valueX(e.x).coerceIn(pts[2 * (i - 1)] + GAP, pts[2 * (i + 1)] - GAP)
                pts[2 * i + 1] = valueY(e.y)
                emit()
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                dragging = -1
                pendingDown = false
                invalidate()
                onEnd()
            }
        }
        return true
    }

    companion object {
        const val MAX_POINTS = 8
        /** The least distance in x between two points. */
        private const val GAP = 0.04f
    }
}
