package com.authrec.ui

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Rect
import android.view.MotionEvent
import android.view.VelocityTracker
import android.view.ViewConfiguration
import android.view.animation.DecelerateInterpolator
import android.widget.FrameLayout
import kotlin.math.abs

/**
 * A screen a finger pushes away to the right, back to the one before (fork, 2026-12-22): all of it goes with the finger,
 * and let go past a third of the way, or with a flick, it slides out. ([PageSlider] does the same for the
 * gallery's first page.) [holds]: a touch that starts on it is its own, as on a seek bar.
 */
internal class SwipeBack(context: Context) : FrameLayout(context) {
    var onBack: () -> Unit = {}
    /** It begins to move. */
    var onMoves: () -> Unit = {}
    var holds: (Float, Float) -> Boolean = { _, _ -> false }

    private val slop = ViewConfiguration.get(context).scaledTouchSlop
    private val tracker = VelocityTracker.obtain()
    private var downX = 0f
    private var downY = 0f
    private var open = false
    private var dragging = false
    private var leaving = false
    private var slide: ValueAnimator? = null

    override fun onInterceptTouchEvent(e: MotionEvent): Boolean {
        follow(e)
        return dragging || leaving
    }

    @android.annotation.SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (e.actionMasked != MotionEvent.ACTION_DOWN) follow(e)
        // (Its own click, the controls' toggle, as long as it isn't a drag.)
        if (!dragging && !leaving) super.onTouchEvent(e)
        return true
    }

    private fun follow(e: MotionEvent) {
        if (leaving) return
        // In the screen's own coordinates: this view moves under the finger.
        val x = e.rawX
        val still = MotionEvent.obtain(e).apply { offsetLocation(translationX, 0f) }
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                tracker.clear()
                tracker.addMovement(still)
                downX = x
                downY = e.rawY
                dragging = false
                open = !holds(e.x, e.y)
            }
            MotionEvent.ACTION_POINTER_DOWN -> if (!dragging) open = false
            MotionEvent.ACTION_MOVE -> {
                tracker.addMovement(still)
                val dx = x - downX
                val dy = abs(e.rawY - downY)
                if (!dragging && open) {
                    if (dx > slop && dy < dx * 0.7f) {
                        dragging = true
                        onMoves()
                        slide?.cancel()
                        // The press that began with this touch isn't one.
                        val cancel = MotionEvent.obtain(e).apply { action = MotionEvent.ACTION_CANCEL }
                        super.onTouchEvent(cancel)
                        cancel.recycle()
                    } else if (dy > slop || dx < -slop) open = false
                }
                if (dragging) translationX = (dx - slop).coerceAtLeast(0f)
            }
            MotionEvent.ACTION_UP -> if (dragging) {
                tracker.computeCurrentVelocity(1000)
                val v = tracker.xVelocity
                dragging = false
                if (v > dp(300) || v > -dp(300) && translationX > width / 3f) out(v) else home()
            }
            MotionEvent.ACTION_CANCEL -> if (dragging) { dragging = false; home() }
        }
        still.recycle()
    }

    private fun out(v: Float) {
        leaving = true
        slide = ValueAnimator.ofFloat(translationX, width.toFloat()).apply {
            duration = leaveMs(width - translationX, v)
            interpolator = DecelerateInterpolator(1.3f)
            addUpdateListener { translationX = it.animatedValue as Float }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: android.animation.Animator) = onBack()
            })
            start()
        }
    }

    private fun home() {
        slide = ValueAnimator.ofFloat(translationX, 0f).apply {
            duration = 220
            interpolator = DecelerateInterpolator(1.8f)
            addUpdateListener { translationX = it.animatedValue as Float }
            start()
        }
    }

    override fun onLayout(changed: Boolean, left: Int, top: Int, right: Int, bottom: Int) {
        super.onLayout(changed, left, top, right, bottom)
        // From the very edge too: in full screen Android's own back gesture only brings out the system bars at first.
        systemGestureExclusionRects = listOf(Rect(0, 0, dp(32), height))
    }

    companion object {
        /** How long the rest of the way out takes, going on at the finger's speed (px a second). */
        fun leaveMs(left: Float, v: Float): Long = (left / maxOf(v, 1f) * 1300).toLong().coerceIn(110L, 240L)
    }
}
