package com.authrec.ui

import android.animation.ValueAnimator
import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.drawable.Drawable

/**
 * The gallery button's face: the newest clip or photo, cropped to a circle inset from the button's
 * edge (so the glass ring and its rim show round it, as the record button's ring does), or a small
 * picture symbol while there is nothing yet. A new thumbnail fades in over the old one.
 * [inset] in px; [corner] < 0 is round, else the corner radius of a rounded square (Classic).
 */
internal class GalleryThumb(private val inset: Float, private val stroke: Float, private val corner: Float = -1f) : Drawable() {
    private val photo = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val edge = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = 0x40000000
    }
    private val icon = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Glass.TEXT
        strokeJoin = Paint.Join.ROUND
    }
    private val box = RectF()
    private val path = Path()
    private val matrix = Matrix()
    private var current: Bitmap? = null
    private var currentShader: BitmapShader? = null
    private var previous: Bitmap? = null
    private var previousShader: BitmapShader? = null
    /** How far [current] has faded in over [previous] (1 = done). */
    private var level = 1f
    private var fade: ValueAnimator? = null
    private var alpha = 255

    /** Shows [bitmap] (null: the symbol); [animate]: fades in over what was there. */
    fun set(bitmap: Bitmap?, animate: Boolean) {
        if (bitmap === current) return
        fade?.cancel()
        previous = if (animate) current else null
        previousShader = if (animate) currentShader else null
        current = bitmap
        currentShader = bitmap?.let { BitmapShader(it, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP) }
        if (!animate || callback == null) {
            level = 1f
            invalidateSelf()
            return
        }
        level = 0f
        fade = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 260
            addUpdateListener {
                level = it.animatedValue as Float
                if (level >= 1f) {
                    previous = null
                    previousShader = null
                }
                invalidateSelf()
            }
            start()
        }
    }

    val hasPicture: Boolean get() = current != null

    override fun draw(canvas: Canvas) {
        val b = bounds
        if (b.isEmpty) return
        box.set(b.left + inset, b.top + inset, b.right - inset, b.bottom - inset)
        val size = minOf(box.width(), box.height())
        box.set(b.exactCenterX() - size / 2, b.exactCenterY() - size / 2, b.exactCenterX() + size / 2, b.exactCenterY() + size / 2)
        val radius = if (corner < 0f) size / 2 else corner.coerceAtMost(size / 2)
        if (level < 1f) drawLayer(canvas, previous, previousShader, radius, 1f)
        drawLayer(canvas, current, currentShader, radius, level)
    }

    private fun drawLayer(canvas: Canvas, bitmap: Bitmap?, shader: BitmapShader?, radius: Float, strength: Float) {
        val a = (alpha * strength).toInt()
        if (a <= 0) return
        if (bitmap == null || shader == null) {
            drawSymbol(canvas, a)
            return
        }
        // Centre crop into the box.
        val scale = maxOf(box.width() / bitmap.width, box.height() / bitmap.height)
        matrix.setScale(scale, scale)
        matrix.postTranslate(box.centerX() - bitmap.width * scale / 2, box.centerY() - bitmap.height * scale / 2)
        shader.setLocalMatrix(matrix)
        photo.shader = shader
        photo.alpha = a
        canvas.drawRoundRect(box, radius, radius, photo)
        // A hairline of shade: a bright photo keeps its edge against the glass ring.
        edge.strokeWidth = stroke * 0.5f
        edge.alpha = (0x40 * strength * alpha / 255).toInt()
        canvas.drawRoundRect(box, radius, radius, edge)
    }

    /** A picture: a rounded frame with a hill and a sun in it, in the label's white. */
    private fun drawSymbol(canvas: Canvas, a: Int) {
        val s = minOf(bounds.width(), bounds.height()).toFloat()
        val w = s * 0.42f
        val h = s * 0.32f
        val l = bounds.exactCenterX() - w / 2
        val t = bounds.exactCenterY() - h / 2
        icon.alpha = a
        icon.style = Paint.Style.STROKE
        icon.strokeWidth = stroke
        val r = s * 0.05f
        canvas.drawRoundRect(l, t, l + w, t + h, r, r, icon)
        icon.style = Paint.Style.FILL
        path.reset()
        path.moveTo(l + w * 0.12f, t + h * 0.82f)
        path.lineTo(l + w * 0.38f, t + h * 0.46f)
        path.lineTo(l + w * 0.56f, t + h * 0.68f)
        path.lineTo(l + w * 0.70f, t + h * 0.54f)
        path.lineTo(l + w * 0.88f, t + h * 0.82f)
        path.close()
        canvas.drawPath(path, icon)
        canvas.drawCircle(l + w * 0.72f, t + h * 0.30f, w * 0.085f, icon)
    }

    override fun setAlpha(alpha: Int) {
        this.alpha = alpha
        invalidateSelf()
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        photo.colorFilter = colorFilter
        icon.colorFilter = colorFilter
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity() = PixelFormat.TRANSLUCENT
}
