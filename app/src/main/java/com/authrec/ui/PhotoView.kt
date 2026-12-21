package com.authrec.ui

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.animation.DecelerateInterpolator
import kotlin.math.abs

/**
 * A photo filling the screen (the gallery's viewer): fitted, pinch or double-tap to zoom in and a
 * drag to look around; at the fitted size a sideways swipe goes to the next or previous photo,
 * a tap shows or hides the bars around it. No AndroidX, so a small one of our own.
 */
internal class PhotoView(context: Context) : View(context) {
    /** A tap (not a double tap): the bars. */
    var onTap: () -> Unit = {}
    /** Whether there's a photo that way (+1: the next, swiped leftwards; -1: the previous). */
    var canPage: (Int) -> Boolean = { false }
    /** The photo has slid out that way: the caller [enter]s the next one. */
    var onPage: (Int) -> Unit = {}

    /** Pinched well under the fitted size and let go: back to the pictures. */
    var onShrink: () -> Unit = {}

    private var bitmap: Bitmap? = null
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val m = Matrix()
    /** Bitmap pixels → view pixels: [scale] at [tx], [ty]; [fit] shows the whole photo. */
    private var fit = 1f
    private var scale = 1f
    private var tx = 0f
    private var ty = 0f
    /** Sideways offset of the fitted photo while swiped (and as it slides out and in). */
    private var slide = 0f
    private var anim: ValueAnimator? = null
    private var swiping = false
    private var flung = false

    private val zoomed get() = scale > fit * 1.02f

    /**
     * Shows [b]. [same]: a sharper copy of the photo already shown (the full decode after the
     * thumbnail), kept at the same place and zoom.
     */
    fun setBitmap(b: Bitmap?, same: Boolean = false) {
        val old = bitmap
        bitmap = b
        if (b == null) {
            invalidate()
            return
        }
        if (same && old != null && old.width > 0) {
            scale *= old.width.toFloat() / b.width
            computeFit()
            clamp()
        } else {
            reset()
        }
        invalidate()
    }

    /** The next photo comes in from the side it was swiped towards ([dir] as in [onPage]). */
    fun enter(b: Bitmap?, dir: Int) {
        setBitmap(b)
        slide = dir * width.toFloat()
        animateSlide(0f) {}
    }

    private fun computeFit() {
        val b = bitmap ?: return
        if (width == 0 || height == 0) return
        fit = minOf(width.toFloat() / b.width, height.toFloat() / b.height)
    }

    private fun reset() {
        anim?.cancel()
        computeFit()
        scale = fit
        slide = 0f
        clamp()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        reset()
    }

    /** Centred along an axis where the photo is smaller than the view, else no gap at its edges. */
    private fun clamp() {
        val b = bitmap ?: return
        val sw = b.width * scale
        val sh = b.height * scale
        tx = if (sw <= width) (width - sw) / 2 else tx.coerceIn(width - sw, 0f)
        ty = if (sh <= height) (height - sh) / 2 else ty.coerceIn(height - sh, 0f)
    }

    override fun onDraw(canvas: Canvas) {
        val b = bitmap ?: return
        if (b.isRecycled) return
        m.setScale(scale, scale)
        m.postTranslate(tx + slide, ty)
        canvas.drawBitmap(b, m, paint)
    }

    private fun zoomTo(target: Float, fx: Float, fy: Float) {
        anim?.cancel()
        val s0 = scale
        val x0 = tx
        val y0 = ty
        anim = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 220
            interpolator = DecelerateInterpolator(1.6f)
            addUpdateListener {
                val f = it.animatedValue as Float
                val s = s0 + (target - s0) * f
                val ks = s / s0
                tx = fx - (fx - x0) * ks
                ty = fy - (fy - y0) * ks
                scale = s
                clamp()
                invalidate()
            }
            start()
        }
    }

    private fun animateSlide(to: Float, end: () -> Unit) {
        anim?.cancel()
        anim = ValueAnimator.ofFloat(slide, to).apply {
            duration = 170
            interpolator = DecelerateInterpolator(1.4f)
            addUpdateListener {
                slide = it.animatedValue as Float
                invalidate()
            }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                private var cancelled = false
                override fun onAnimationCancel(animation: android.animation.Animator) { cancelled = true }
                override fun onAnimationEnd(animation: android.animation.Animator) { if (!cancelled) end() }
            })
            start()
        }
    }

    private fun page(dir: Int) {
        swiping = false
        if (!canPage(dir)) return animateSlide(0f) {}
        animateSlide(-dir * width.toFloat()) { onPage(dir) }
    }

    private val scaler = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScaleBegin(d: ScaleGestureDetector): Boolean {
            anim?.cancel()
            slide = 0f
            swiping = false
            return bitmap != null
        }

        override fun onScale(d: ScaleGestureDetector): Boolean {
            val s = (scale * d.scaleFactor).coerceIn(fit * 0.4f, maxScale())
            val k = s / scale
            tx = d.focusX - (d.focusX - tx) * k
            ty = d.focusY - (d.focusY - ty) * k
            scale = s
            clamp()
            invalidate()
            return true
        }

        override fun onScaleEnd(d: ScaleGestureDetector) {
            if (scale < fit * 0.8f) onShrink()
            else if (scale < fit) zoomTo(fit, width / 2f, height / 2f)
        }
    })

    private fun maxScale() = maxOf(fit * 6f, 2f)

    private val gestures = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDown(e: MotionEvent): Boolean {
            flung = false
            return true
        }

        override fun onSingleTapConfirmed(e: MotionEvent): Boolean {
            onTap()
            return true
        }

        override fun onDoubleTap(e: MotionEvent): Boolean {
            if (bitmap == null) return false
            // In to 2.5× the fitted size (where 1:1 pixels would be more, that) at the tap, or back out.
            if (zoomed) zoomTo(fit, width / 2f, height / 2f)
            else zoomTo(minOf(maxScale(), maxOf(fit * 2.5f, 1f)), e.x, e.y)
            return true
        }

        override fun onScroll(e1: MotionEvent?, e2: MotionEvent, dx: Float, dy: Float): Boolean {
            if (scaler.isInProgress) return false
            if (zoomed) {
                tx -= dx
                ty -= dy
                clamp()
            } else {
                // Sideways at the fitted size: the photo follows the finger, reluctantly where
                // there's no photo that way.
                swiping = true
                val dir = if (slide - dx < 0) 1 else -1
                slide -= dx * (if (canPage(dir)) 1f else 0.35f)
            }
            invalidate()
            return true
        }

        override fun onFling(e1: MotionEvent?, e2: MotionEvent, vx: Float, vy: Float): Boolean {
            if (zoomed || scaler.isInProgress || abs(vx) < abs(vy) || abs(vx) < 900f * resources.displayMetrics.density) return false
            flung = true
            page(if (vx < 0) 1 else -1)
            return true
        }
    })

    @android.annotation.SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        scaler.onTouchEvent(e)
        gestures.onTouchEvent(e)
        if ((e.actionMasked == MotionEvent.ACTION_UP || e.actionMasked == MotionEvent.ACTION_CANCEL) && swiping && !flung) {
            swiping = false
            when {
                e.actionMasked == MotionEvent.ACTION_UP && abs(slide) > width * 0.22f -> page(if (slide < 0) 1 else -1)
                else -> animateSlide(0f) {}
            }
        }
        return true
    }
}
