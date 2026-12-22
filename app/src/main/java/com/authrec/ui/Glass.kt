package com.authrec.ui

import android.animation.ValueAnimator
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import com.authrec.gl.GlassBackdrop

/**
 * The "Glass" look: clear glass capsules that bend the image behind them (GL, GlassBackdrop) with
 * a fine rim that shines at its lit corner ([GlassSheen]) and catches the scene's colour (GL), an
 * accent for whatever is switched on (a pill that slides between choices), red for recording.
 */
internal object Glass {
    const val ACCENT = 0xFF4FD8FF.toInt()
    const val ACCENT_DEEP = 0xFF1C9BD8.toInt()
    const val REC = 0xFFFF3B30.toInt()
    /** What deletes: a button's text, or its fill where it's the dialog's main one. */
    const val DANGER = 0xFFFF9287.toInt()
    const val DANGER_DEEP = 0xFFD6453A.toInt()
    const val AMBER = 0xFFFFB300.toInt()
    const val TEXT = Color.WHITE
    const val TEXT_DIM = 0xB3FFFFFF.toInt()
    /** A segmented track on a glass panel, the light pill on a chosen tab, a pressed list row. */
    const val TRACK = 0x47000000
    const val TAB_PILL = 0x38FFFFFF
    const val PRESSED = 0x1FFFFFFF

    fun dp(context: Context, v: Float) = v * context.resources.displayMetrics.density
}

internal fun Context.dp(v: Number): Int = (v.toFloat() * resources.displayMetrics.density + 0.5f).toInt()
internal fun View.dp(v: Number): Int = context.dp(v)

/**
 * What makes a flat shape read as glass, shared by everything the views draw in the Glass look
 * (capsules, panels, dialogs, the EV slider, the lit pills): a fine rim whose light runs round the
 * shape instead of a uniform outline (brightest at the lit top-left corner, fading along the top
 * and down the side, a second fainter light at the far corner; owner's reference panel,
 * 2026-12-19), and for lit shapes a fill that is a touch lighter towards the light. The curve is
 * [GlassBackdrop.sheen], which the GL glass under top-level controls draws too (plus the scene's
 * colour, which only GL can see). One per shape: it keeps the gradients, placed on the shape's box.
 */
internal class GlassSheen {
    private val rim = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val body = Paint(Paint.ANTI_ALIAS_FLAG)
    private val matrix = Matrix()
    private var rimShader: LinearGradient? = null
    private var bodyShader: LinearGradient? = null
    private var bodyColor = 0
    private var bodyStyle = 0
    private val glow = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val inner = RectF()
    private val ring = RectF()
    /** Top to bottom on a unit square: a little white, nothing, a little black. */
    private val roundShader = LinearGradient(0f, 0f, 0f, 1f, intArrayOf(0x24FFFFFF, 0x00FFFFFF, 0x00000000, 0x2A000000),
        floatArrayOf(0f, 0.45f, 0.55f, 1f), Shader.TileMode.CLAMP)
    private val glossShader = LinearGradient(0f, 0f, 0f, 1f, intArrayOf(0x30FFFFFF, 0x12FFFFFF, 0x00FFFFFF),
        floatArrayOf(0f, 0.5f, 0.5001f), Shader.TileMode.CLAMP)
    /** Corner to corner: nothing on the lit half, dark towards the far corner. */
    private val shadeShader = LinearGradient(0f, 0f, 1f, 1f, intArrayOf(0x00000000, 0x00000000, 0xFF001018.toInt()),
        floatArrayOf(0f, 0.5f, 1f), Shader.TileMode.CLAMP)
    private val density = android.content.res.Resources.getSystem().displayMetrics.density

    /** The rim's width in px. */
    val width get() = density * if (GlassBackdrop.rimStyle == 0) 1f else RIM_DP

    private fun place(shader: Shader, r: RectF) {
        // The gradients are made on a unit square, corner to corner: on the shape's box that is
        // "how far from the lit corner" whatever its proportions.
        matrix.setScale(r.width(), r.height())
        matrix.postTranslate(r.left, r.top)
        shader.setLocalMatrix(matrix)
    }

    /** The rim of the rounded rectangle [r] ([strength]: 1 = normal; dimmer disabled, brighter pressed). */
    fun drawRim(c: Canvas, r: RectF, radius: Float, strength: Float = 1f) {
        rim.strokeWidth = width
        if (GlassBackdrop.rimStyle == 0) {
            // The hairline of before: top to bottom, the same along each edge.
            rim.shader = LinearGradient(0f, r.top, 0f, r.bottom, 0x66FFFFFF, 0x14FFFFFF, Shader.TileMode.CLAMP)
            rim.alpha = (255 * strength.coerceAtMost(1f)).toInt()
        } else {
            val shader = rimShader()
            place(shader, r)
            rim.shader = shader
            rim.alpha = (255 * (GlassBackdrop.SHEEN_PEAK * strength).coerceAtMost(1f)).toInt()
        }
        c.drawRoundRect(r, radius, radius, rim)
    }

    private fun rimShader() = rimShader ?: LinearGradient(0f, 0f, 1f, 1f, IntArray(STOPS) { i ->
        // u: 1 at the lit corner, -1 at the far one. Full strength; the paint's alpha scales it.
        val a = GlassBackdrop.sheen(1f - 2f * i / (STOPS - 1)) / GlassBackdrop.SHEEN_PEAK
        Color.argb((255 * a).toInt(), Color.red(RIM_LIGHT), Color.green(RIM_LIGHT), Color.blue(RIM_LIGHT))
    }, null, Shader.TileMode.CLAMP).also { rimShader = it }

    /**
     * A lit shape's fill in [color] (an "on" chip, the selection pill, a dialog's main button).
     * As glass with a tint, not paint (owner, 2026-12-19: "the blue buttons look rather bland…
     * flat", "the material doesnt quite match up"): the body runs from lighter at the lit corner
     * to deeper at the far one and from top to bottom, the light the rim catches carries on a
     * few dp inside it, and the far side is shaded, so the shape has an edge with thickness like
     * the clear glass beside it. [GlassBackdrop.litStyle] keeps the plainer and the glossier ones.
     */
    fun drawLit(c: Canvas, r: RectF, radius: Float, color: Int, alpha: Int) {
        val style = if (GlassBackdrop.rimStyle < 2) 0 else GlassBackdrop.litStyle
        if (style <= 1) {
            if (style <= 0) {
                body.shader = null
                body.color = color
            } else {
                if (bodyShader == null || bodyColor != color || bodyStyle != style) {
                    bodyColor = color
                    bodyStyle = style
                    bodyShader = LinearGradient(0f, 0f, 1f, 1f, intArrayOf(blend(color, Color.WHITE, 0.13f), color, blend(color, Color.BLACK, 0.10f)),
                        floatArrayOf(0f, 0.45f, 1f), Shader.TileMode.CLAMP)
                }
                place(bodyShader!!, r)
                body.shader = bodyShader
            }
            body.alpha = alpha
            c.drawRoundRect(r, radius, radius, body)
            return
        }
        val k = alpha / 255f
        // 3: the tint thins out over its last dp, so the rim's light (GL's where there is one,
        // with the scene's colour on it) shows through it as on the clear chips beside it.
        // 5: it stops short of the rim instead, which the owner read as "a border in between".
        val edge = if (style == 3) density else if (style == 5) 0.7f * density else 0f
        inner.set(r)
        inner.inset(edge, edge)
        val rad = (radius - edge).coerceAtLeast(0f)
        if (bodyShader == null || bodyColor != color || bodyStyle != style) {
            bodyColor = color
            bodyStyle = style
            bodyShader = LinearGradient(0f, 0f, 1f, 1f,
                intArrayOf(blend(color, Color.WHITE, 0.22f), blend(color, Color.WHITE, 0.04f), blend(color, Color.BLACK, 0.10f), blend(color, Color.BLACK, 0.24f)),
                floatArrayOf(0f, 0.4f, 0.75f, 1f), Shader.TileMode.CLAMP)
        }
        place(bodyShader!!, inner)
        body.shader = bodyShader
        body.alpha = (alpha * if (style == 5) 0.93f else 1f).toInt()
        c.drawRoundRect(inner, rad, rad, body)
        if (style == 3) {
            ring.set(r)
            ring.inset(edge / 2, edge / 2)
            glow.strokeWidth = edge + 1f // a pixel under the body's edge: no seam
            glow.shader = bodyShader
            glow.alpha = (alpha * THIN).toInt()
            c.drawRoundRect(ring, radius - edge / 2, radius - edge / 2, glow)
        }
        // Rounder: lighter towards the top, deeper towards the bottom.
        place(roundShader, inner)
        body.shader = roundShader
        body.alpha = alpha
        c.drawRoundRect(inner, rad, rad, body)
        if (style == 4) {
            // A soft gloss on the upper half, ending in a line as a reflection does.
            c.save()
            c.clipRect(inner.left, inner.top, inner.right, inner.top + inner.height() * 0.5f)
            place(glossShader, inner)
            body.shader = glossShader
            c.drawRoundRect(inner, rad, rad, body)
            c.restore()
        }
        // Light inside the rim where the rim is lit, shade inside the far side: dp-wide rings,
        // each fainter than the one outside it.
        for (i in 0 until GLOW_RINGS) {
            val inset = (i + 0.5f) * density
            ring.set(inner)
            ring.inset(inset, inset)
            if (ring.width() <= 0f || ring.height() <= 0f) break
            val ringRad = (rad - inset).coerceAtLeast(0f)
            val fade = (1f - i.toFloat() / GLOW_RINGS).let { it * it }
            glow.strokeWidth = density
            place(shadeShader, r)
            glow.shader = shadeShader
            glow.alpha = (255 * SHADE * fade * k).toInt()
            c.drawRoundRect(ring, ringRad, ringRad, glow)
            val light = rimShader()
            place(light, r)
            glow.shader = light
            glow.alpha = (255 * GLOW * fade * k).toInt()
            c.drawRoundRect(ring, ringRad, ringRad, glow)
        }
    }

    companion object {
        /** A hair under a dp: the line reads finer, and still covers two pixels on a 3× screen. */
        const val RIM_DP = 0.85f
        /** The sheen's colour: white with a breath of the accent's blue. */
        const val RIM_LIGHT = 0xFFEAF6FF.toInt()
        private const val STOPS = 17
        /** A lit shape's inner light and shade: rings a dp wide, and how strong the outermost is. */
        private const val GLOW_RINGS = 5
        private const val GLOW = 0.42f
        private const val SHADE = 0.34f
        /** How much of the tint is left in its last dp before the rim. */
        private const val THIN = 0.55f

        fun blend(a: Int, b: Int, t: Float) = Color.rgb(
            (Color.red(a) + (Color.red(b) - Color.red(a)) * t).toInt(),
            (Color.green(a) + (Color.green(b) - Color.green(a)) * t).toInt(),
            (Color.blue(a) + (Color.blue(b) - Color.blue(a)) * t).toInt())
    }
}

/**
 * A glass capsule's view layer. The glass itself (the image behind, bent at the rim, with its
 * rim's inner glow and the scene's colour on it) is drawn by GL underneath
 * ([com.authrec.gl.GlassBackdrop]); this adds only a light tint, so the shape reads on the black
 * margins and white labels over bright scenes, and the fine rim ([GlassSheen]). [accent] fills it
 * with the accent colour (a switch that is on), fading in and out; pressed brightens it and its
 * rim. The owner found the earlier body gradient and big top gloss too strong to pass for glass.
 */
internal class GlassDrawable(
    /** Corner radius in px (also what the backdrop glass behind it uses). */
    val radius: Float,
    initialAccent: Int? = null,
    /** Darker tint for panels that sit over the image and hold small text. */
    private val solid: Boolean = false,
) : Drawable() {
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val sheen = GlassSheen()
    private val r = RectF()
    private var pressed = false
    private var enabled = true
    /** Tint under the label when there is no accent (null = the default for [solid]). */
    var baseColor: Int? = null

    var accent: Int? = initialAccent
        set(v) {
            if (v == field) return
            field = v
            if (v != null) shownAccent = v
            fadeAccent(if (v != null) 1f else 0f)
        }
    private var shownAccent = initialAccent ?: Glass.ACCENT_DEEP
    private var accentLevel = if (initialAccent != null) 1f else 0f
    private var accentAnim: ValueAnimator? = null

    /** Inside a [SelectionLayout] that marks this one: its sliding pill shows instead of a fill. */
    var clear = false
        set(v) {
            if (v != field) { field = v; invalidateSelf() }
        }

    private fun fadeAccent(to: Float) {
        accentAnim?.cancel()
        if (callback == null) {
            accentLevel = to
            return
        }
        accentAnim = ValueAnimator.ofFloat(accentLevel, to).apply {
            duration = 160
            addUpdateListener { accentLevel = it.animatedValue as Float; invalidateSelf() }
            start()
        }
    }

    override fun draw(c: Canvas) {
        val b = bounds
        if (b.isEmpty) return
        val stroke = sheen.width
        r.set(b.left + stroke / 2, b.top + stroke / 2, b.right - stroke / 2, b.bottom - stroke / 2)
        val rad = radius.coerceAtMost(minOf(r.height(), r.width()) / 2)
        val a = if (enabled) 1f else 0.45f

        if (!clear) {
            // A light dark wash with a little white in it: visible on black, gentle on the image.
            fill.shader = null
            fill.color = baseColor ?: if (solid) 0x66101418 else 0x1F101418
            fill.alpha = (fill.alpha * a).toInt()
            c.drawRoundRect(r, rad, rad, fill)
            fill.color = Color.argb((0x14 * a).toInt(), 255, 255, 255)
            c.drawRoundRect(r, rad, rad, fill)
            if (accentLevel > 0f) sheen.drawLit(c, r, rad, shownAccent, (0xE6 * accentLevel * a).toInt())
        }
        if (pressed) {
            fill.color = Color.argb(0x22, 255, 255, 255)
            c.drawRoundRect(r, rad, rad, fill)
        }

        // A lit chip's rim a little stronger: against the tint it would read fainter than on clear glass.
        sheen.drawRim(c, r, rad, a * (if (pressed) 1.35f else 1f) * (1f + 0.3f * accentLevel))
    }

    override fun isStateful() = true

    override fun onStateChange(state: IntArray): Boolean {
        val p = android.R.attr.state_pressed in state
        val e = android.R.attr.state_enabled in state
        if (p == pressed && e == enabled) return false
        pressed = p
        enabled = e
        invalidateSelf()
        return true
    }

    override fun setAlpha(alpha: Int) = Unit
    override fun setColorFilter(colorFilter: ColorFilter?) = Unit
    @Deprecated("Deprecated in Java")
    override fun getOpacity() = PixelFormat.TRANSLUCENT
}

/**
 * A LinearLayout whose chosen glass button (a child, or a button in a nested row) is marked by an
 * accent pill that slides behind the buttons from the previous choice to the new one, and fades
 * in or out when there's no choice (the lens chips while the front camera is on).
 */
internal class SelectionLayout(context: Context) : LinearLayout(context) {
    private val sheen = GlassSheen()
    private var chosen: View? = null
    private val cur = RectF()
    private val from = RectF()
    private val to = RectF()
    private val tmp = android.graphics.Rect()
    private var curRadius = 0f
    private var fromRadius = 0f
    private var toRadius = 0f
    /** The pill's opacity (0..1). */
    private var shown = 0f
    private var slide: ValueAnimator? = null
    private var fade: ValueAnimator? = null
    var color = Glass.ACCENT_DEEP
    /** The pill is [partWay] from the first to the second ([between]); null: on [chosen]. */
    private var part: Pair<View, View>? = null
    private var partWay = 0f

    init {
        setWillNotDraw(false)
    }

    /** Puts the pill [f] of the way from [a] to [b] (their pages are being dragged). */
    fun between(a: View, b: View, f: Float) {
        slide?.cancel()
        if (part?.first !== a || part?.second !== b) part = a to b
        partWay = f
        chosen = if (f < 0.5f) a else b
        snap()
        fadeTo(1f)
        invalidate()
    }

    fun select(view: View?) {
        if (view === chosen && part == null) return
        part = null
        val previous = chosen
        (previous?.background as? GlassDrawable)?.clear = false
        chosen = view
        (view?.background as? GlassDrawable)?.clear = true
        when {
            view == null -> fadeTo(0f)
            previous == null || cur.isEmpty || !isLaidOut || !view.isLaidOut || !isMine(view) -> {
                // Nothing to slide from: appear where it belongs.
                slide?.cancel()
                snap()
                fadeTo(1f)
            }
            else -> {
                from.set(cur)
                fromRadius = curRadius
                rectOf(view, to)
                toRadius = radiusOf(view)
                slide?.cancel()
                slide = ValueAnimator.ofFloat(0f, 1f).apply {
                    duration = 280
                    interpolator = android.view.animation.DecelerateInterpolator(1.6f)
                    addUpdateListener {
                        val f = it.animatedValue as Float
                        cur.set(from.left + (to.left - from.left) * f, from.top + (to.top - from.top) * f,
                            from.right + (to.right - from.right) * f, from.bottom + (to.bottom - from.bottom) * f)
                        curRadius = fromRadius + (toRadius - fromRadius) * f
                        invalidate()
                    }
                    start()
                }
                fadeTo(1f)
            }
        }
    }

    /** Forgets the choice without animating (its views are about to be replaced). */
    fun reset() {
        slide?.cancel()
        fade?.cancel()
        (chosen?.background as? GlassDrawable)?.clear = false
        chosen = null
        part = null
        shown = 0f
        cur.setEmpty()
        invalidate()
    }

    private fun fadeTo(target: Float) {
        if (shown == target && fade?.isRunning != true) return
        fade?.cancel()
        fade = ValueAnimator.ofFloat(shown, target).apply {
            duration = 160
            addUpdateListener { shown = it.animatedValue as Float; invalidate() }
            start()
        }
    }

    private fun isMine(v: View): Boolean {
        var p = v.parent
        while (p != null) {
            if (p === this) return true
            p = p.parent
        }
        return false
    }

    private fun rectOf(v: View, out: RectF) {
        tmp.set(0, 0, v.width, v.height)
        offsetDescendantRectToMyCoords(v, tmp)
        out.set(tmp)
        val inset = sheen.width / 2
        out.inset(inset, inset)
    }

    private fun radiusOf(v: View): Float {
        val r = (v.background as? GlassDrawable)?.radius ?: (minOf(v.width, v.height) / 2f)
        return r.coerceAtMost(minOf(v.width, v.height) / 2f)
    }

    private fun snap() {
        val v = chosen ?: return
        if (!isMine(v) || !v.isLaidOut) return
        rectOf(v, cur)
        curRadius = radiusOf(v)
        val (a, b) = part ?: return
        if (!isMine(a) || !isMine(b) || !a.isLaidOut || !b.isLaidOut) return
        rectOf(a, cur)
        rectOf(b, to)
        fun mix(x: Float, y: Float) = x + (y - x) * partWay
        cur.set(mix(cur.left, to.left), mix(cur.top, to.top), mix(cur.right, to.right), mix(cur.bottom, to.bottom))
        curRadius = mix(radiusOf(a), radiusOf(b))
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        super.onLayout(changed, l, t, r, b)
        if (slide?.isRunning != true) snap()
    }

    override fun dispatchDraw(canvas: Canvas) {
        val v = chosen
        if (shown > 0f && !cur.isEmpty) {
            // The colour's own alpha counts (the tabs' light pill is a translucent white).
            sheen.drawLit(canvas, cur, curRadius, color, (Color.alpha(color) * 0.9f * shown * (if (v == null || v.isEnabled) 1f else 0.45f)).toInt())
        }
        super.dispatchDraw(canvas)
    }
}

/**
 * A sheet's scrolling rows, dissolving towards its top and bottom while there is more that way
 * (owner, 2026-12-21: "the elements can be 'cut' off", of a half row under the Looks sheet's
 * tabs). Android's own fading edge fades in a straight line, which leaves a row half way into it
 * at half strength: plainly there, plainly cut. This one eases in ([FADE_POWER]): a row is all
 * but gone over the outer half and whole where the fade ends. The glass behind the rows fades the
 * same way (`GlassUi.collectGlass`).
 */
internal class FadingScroll(context: Context) : android.widget.ScrollView(context) {
    /**
     * How far each fade reaches in at its fullest. The bottom's is as long as the sheet's corner
     * is round (rows poked past the corners under a shorter one). The top's, under the sheet's
     * header, is shorter than a row is tall: with one row whole under it, what shows of the row
     * above is its last few dp, where the fade has all but taken it.
     */
    var fade = (28 * context.resources.displayMetrics.density).toInt()
    var fadeAbove = (12 * context.resources.displayMetrics.density).toInt()
    private val paint = Paint().apply { xfermode = android.graphics.PorterDuffXfermode(android.graphics.PorterDuff.Mode.DST_IN) }
    private val topShade = Matrix()

    init {
        // One gradient a pixel tall, stretched to each fade's length: transparent at the edge.
        val steps = 9
        paint.shader = LinearGradient(0f, 0f, 0f, 1f,
            IntArray(steps) { Color.argb((255 * Math.pow(it / (steps - 1.0), FADE_POWER.toDouble())).toInt(), 0, 0, 0) },
            FloatArray(steps) { it / (steps - 1f) }, Shader.TileMode.CLAMP)
    }

    /** As far as it's scrolled from that end, up to [fade]: nothing fades at the list's own start and end. */
    val fadeTop: Int get() = scrollY.coerceIn(0, fadeAbove.coerceAtMost(height / 2))
    val fadeBottom: Int
        get() = ((getChildAt(0)?.bottom ?: 0) - scrollY - (height - paddingBottom)).coerceIn(0, fade.coerceAtMost(height / 2))

    override fun dispatchDraw(canvas: Canvas) {
        val top = fadeTop
        val bottom = fadeBottom
        if (top == 0 && bottom == 0) return super.dispatchDraw(canvas)
        // (The canvas is in the rows' coordinates: what shows starts at scrollY.)
        val y0 = scrollY.toFloat()
        val y1 = y0 + height
        val layer = canvas.saveLayer(0f, y0, width.toFloat(), y1, null)
        super.dispatchDraw(canvas)
        if (top > 0) {
            topShade.setScale(1f, top.toFloat())
            topShade.postTranslate(0f, y0)
            paint.shader.setLocalMatrix(topShade)
            canvas.drawRect(0f, y0, width.toFloat(), y0 + top, paint)
        }
        if (bottom > 0) {
            topShade.setScale(1f, -bottom.toFloat())
            topShade.postTranslate(0f, y1)
            paint.shader.setLocalMatrix(topShade)
            canvas.drawRect(0f, y1 - bottom, width.toFloat(), y1, paint)
        }
        canvas.restoreToCount(layer)
    }

    companion object {
        /** Strength = (share of the way in) to this power. */
        const val FADE_POWER = 3f
    }
}

/**
 * The pages of a tabbed sheet, one showing. A change of page cross-fades with a short slide in
 * the direction of travel, and the pager's height goes from the old page's to the new one's with
 * it (the sheet around it wraps it, so the sheet, and the frosted glass behind, follow). The pill
 * slide's time and curve ([SelectionLayout]). Nothing runs once the change is done.
 */
internal class SheetPager(context: Context) : android.widget.FrameLayout(context) {
    private var current: View? = null
    private var leaving: View? = null
    private var fromHeight = 0
    private var targetHeight = 0
    /** How far the change has come (1 = at rest). */
    private var f = 1f
    private var dir = 0
    private var anim: ValueAnimator? = null
    private val shift = dp(26).toFloat()

    /** [direction]: +1 = the new page comes in from the right, -1 from the left, 0 = fades in place. */
    fun show(page: View, direction: Int, animate: Boolean) {
        if (page === current) return
        anim?.cancel()
        settle()
        val old = current
        current = page
        page.visibility = View.VISIBLE
        if (!animate || old == null || !isLaidOut || height == 0) {
            old?.visibility = View.GONE
            requestLayout()
            return
        }
        leaving = old
        fromHeight = height
        dir = direction
        step(0f)
        anim = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 280
            interpolator = android.view.animation.DecelerateInterpolator(1.6f)
            addUpdateListener { step(it.animatedValue as Float) }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: android.animation.Animator) = settle()
            })
            start()
        }
    }

    private fun step(v: Float) {
        f = v
        // The old page is gone before the new one is half in: two texts never read at once.
        leaving?.let {
            it.alpha = (1f - v * 2.5f).coerceAtLeast(0f)
            it.translationX = -dir * shift * v
        }
        current?.let {
            it.alpha = ((v - 0.4f) / 0.6f).coerceIn(0f, 1f)
            it.translationX = dir * shift * (1f - v)
        }
        if (fromHeight != targetHeight) requestLayout()
    }

    private fun settle() {
        leaving?.let {
            it.visibility = View.GONE
            it.alpha = 1f
            it.translationX = 0f
        }
        leaving = null
        current?.let {
            it.alpha = 1f
            it.translationX = 0f
        }
        if (f != 1f) {
            f = 1f
            requestLayout()
        }
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        super.onMeasure(widthMeasureSpec, heightMeasureSpec)
        // A sheet of a fixed height (the Looks sheet): the pages fill it.
        if (MeasureSpec.getMode(heightMeasureSpec) == MeasureSpec.EXACTLY) return
        val page = current ?: return
        targetHeight = page.measuredHeight
        setMeasuredDimension(measuredWidth, if (f < 1f) (fromHeight + (targetHeight - fromHeight) * f + 0.5f).toInt() else targetHeight)
    }
}

/**
 * Builds controls in one of the two styles, so panels shared by both layouts (priority limits,
 * focus bar, sliders) look right in either.
 */
internal class UiKit(val context: Context, val glass: Boolean) {

    /** A tappable control: a glass capsule, or the classic compact system button. */
    fun button(text: String, onClick: () -> Unit): Button = Button(context).apply {
        this.text = text
        isAllCaps = false
        minWidth = 0
        minimumWidth = 0
        // Compact: the default 48 dp minimum height makes the side columns collide on landscape phones.
        minHeight = 0
        minimumHeight = 0
        setOnClickListener { onClick() }
        if (glass) {
            textSize = 13f
            setTextColor(Glass.TEXT)
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            setShadowLayer(3f, 0f, 1f, 0x80000000.toInt())
            background = GlassDrawable(context.dp(19).toFloat())
            stateListAnimator = null
            setPadding(context.dp(14), context.dp(9), context.dp(14), context.dp(9))
            pressAnimation(this)
        } else {
            textSize = 12f
            setPadding(28, 28, 28, 28)
        }
    }

    /** Marks a glass button as on (accent fill) or off. No-op in the classic style. */
    fun setOn(view: View, on: Boolean, color: Int = Glass.ACCENT_DEEP) {
        val bg = view.background as? GlassDrawable ?: return
        val want = if (on) color else null
        if (bg.accent != want) {
            bg.accent = want
            bg.invalidateSelf()
        }
    }

    fun label(text: String = "", size: Float = 12f, dim: Boolean = false) = TextView(context).apply {
        this.text = text
        textSize = size
        setTextColor(if (dim) Glass.TEXT_DIM else Glass.TEXT)
        if (glass) setShadowLayer(3f, 0f, 1f, 0x80000000.toInt())
    }

    /** A panel holding rows of controls over the image. */
    fun panel(): LinearLayout = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        if (glass) {
            background = GlassDrawable(context.dp(22).toFloat(), solid = true)
            setPadding(context.dp(16), context.dp(12), context.dp(16), context.dp(12))
        } else {
            setBackgroundColor(0xB0000000.toInt())
            setPadding(32, 16, 32, 16)
        }
    }

    /** A slider; with a [neutral] value (where it rests, ≥ 0) a [DialBar], else a plain SeekBar (the focus bar). */
    fun seekBar(max: Int, initial: Int, neutral: Int = -1): SeekBar = (if (neutral >= 0) DialBar(context, neutral) else SeekBar(context)).apply {
        this.max = max
        progress = initial
        if (neutral >= 0) {
            // A thicker track (more padding made Photo mode's eight rows taller than the screen).
            minHeight = context.dp(4)
            maxHeight = context.dp(4)
            setPadding(context.dp(14), context.dp(2), context.dp(14), context.dp(2))
        }
        if (glass) {
            progressTintList = ColorStateList.valueOf(Glass.ACCENT)
            thumbTintList = ColorStateList.valueOf(Color.WHITE)
            progressBackgroundTintList = ColorStateList.valueOf(0x60FFFFFF)
        }
    }

    /**
     * A row of mutually exclusive options (glass: one capsule per option, the chosen one lit).
     * Returns the row and a function that marks option [i] as chosen.
     */
    fun segmented(options: List<String>, onPick: (Int) -> Unit): Pair<LinearLayout, (Int) -> Unit> {
        val row = SelectionLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val buttons = options.mapIndexed { i, o ->
            button(o) { onPick(i) }.apply {
                if (glass) setPadding(context.dp(11), context.dp(6), context.dp(11), context.dp(6))
                textSize = if (glass) 12f else 11f
            }.also { row.addView(it, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { marginEnd = context.dp(6) }) }
        }
        val mark: (Int) -> Unit = { chosen ->
            if (glass) row.select(buttons.getOrNull(chosen))
            else buttons.forEachIndexed { i, b -> b.setTextColor(if (i == chosen) Glass.ACCENT else Color.WHITE) }
        }
        return row to mark
    }

    /**
     * The same choice as [segmented] drawn as one shape: a dark track holding the options as plain
     * text, the chosen one on a pill that slides ([SelectionLayout]). For rows on a glass panel,
     * where a capsule with a rim per option made a sheet of forty outlines (owner, 2026-12-19:
     * "so cluttered"). [tabs]: larger, with a light pill (where it navigates rather than sets).
     */
    fun track(options: List<String>, tabs: Boolean = false, onPick: (Int) -> Unit): Pair<SelectionLayout, (Int) -> Unit> {
        val row = SelectionLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            if (tabs) color = Glass.TAB_PILL
            background = GradientDrawable().apply {
                setColor(Glass.TRACK)
                cornerRadius = context.dp(40).toFloat()
            }
            val pad = context.dp(3)
            setPadding(pad, pad, pad, pad)
        }
        val cells = options.mapIndexed { i, o ->
            TextView(context).apply {
                text = o
                textSize = if (tabs) 13f else 12f
                setTextColor(Glass.TEXT_DIM)
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                gravity = Gravity.CENTER
                // Not isSingleLine: a centred single-line TextView scrolls itself half a million
                // pixels sideways, and the pill, placed from the cell's rectangle, slid off after it.
                maxLines = 1
                setPadding(context.dp(if (tabs) 16 else 11), context.dp(if (tabs) 7 else 6), context.dp(if (tabs) 16 else 11), context.dp(if (tabs) 7 else 6))
                setOnClickListener { onPick(i) }
                pressAnimation(this)
            }.also { row.addView(it, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT)) }
        }
        val mark: (Int) -> Unit = { chosen ->
            row.select(cells.getOrNull(chosen))
            cells.forEachIndexed { i, c -> c.setTextColor(if (i == chosen) Glass.TEXT else Glass.TEXT_DIM) }
        }
        return row to mark
    }

    /**
     * A [track] whose pages are dragged by the finger: the pill and the words' brightness at [at]
     * (0: the first cell, 0.5: halfway to the second).
     */
    fun slideTrack(track: SelectionLayout, at: Float) {
        val p = at.coerceIn(0f, track.childCount - 1f)
        val i = p.toInt().coerceAtMost(track.childCount - 2)
        if (i < 0) return
        track.between(track.getChildAt(i), track.getChildAt(i + 1), p - i)
        for (k in 0 until track.childCount) {
            val near = (1f - kotlin.math.abs(k - p)).coerceIn(0f, 1f)
            (track.getChildAt(k) as? TextView)?.setTextColor(android.animation.ArgbEvaluator().evaluate(near, Glass.TEXT_DIM, Glass.TEXT) as Int)
        }
    }

    /** A list row that does or opens something: its name, a chevron, a highlight while pressed. */
    fun action(text: String, onClick: () -> Unit): LinearLayout = LinearLayout(context).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        minimumHeight = context.dp(36)
        setPadding(context.dp(10), 0, context.dp(10), 0)
        background = android.graphics.drawable.StateListDrawable().apply {
            setEnterFadeDuration(70)
            setExitFadeDuration(140)
            addState(intArrayOf(android.R.attr.state_pressed), GradientDrawable().apply {
                setColor(Glass.PRESSED)
                cornerRadius = context.dp(12).toFloat()
            })
            addState(intArrayOf(), android.graphics.drawable.ColorDrawable(Color.TRANSPARENT))
        }
        addView(label(text, 13f), LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        addView(label("›", 17f, dim = true))
        setOnClickListener { onClick() }
    }

    /**
     * Glass panels appear with a short fade and, with [grow], grow a little (a dialog, which is
     * all views); hiding is immediate (state reads visibility). A panel over the camera's image
     * only fades: its glass is drawn with the image, a camera frame at a time (30 a second, 12 in
     * the dark), so while the views grew at the screen's rate the frost stayed a step smaller
     * behind them. Along the edge that moved most a strip of the bare image showed between rim
     * and frost, and every rim was double (owner, 2026-12-21: "the elements can be 'cut' off …
     * only when opening, it fixes it quickly by 'itself'").
     */
    fun reveal(panel: View, grow: Boolean = true) {
        if (!glass) return
        panel.animate().cancel()
        panel.alpha = 0f
        panel.scaleX = if (grow) 0.96f else 1f
        panel.scaleY = if (grow) 0.96f else 1f
        panel.animate().alpha(1f).scaleX(1f).scaleY(1f).setDuration(170)
            .setInterpolator(android.view.animation.DecelerateInterpolator()).start()
    }

    companion object {
        /** Glass controls give a little when pressed. */
        fun pressAnimation(v: View) {
            v.setOnTouchListener { view, e ->
                when (e.actionMasked) {
                    MotionEvent.ACTION_DOWN -> view.animate().scaleX(0.94f).scaleY(0.94f).setDuration(70).start()
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> view.animate().scaleX(1f).scaleY(1f).setDuration(140).start()
                }
                false
            }
        }

        /** A plain rounded outline (focus square and the like). */
        fun outline(color: Int, width: Int, radius: Float = 0f) = GradientDrawable().apply {
            setStroke(width, color)
            cornerRadius = radius
        }
    }
}

/**
 * The REC dot breathing: [view]'s alpha between 1 and 0.35, 0.7 s each way, until [cancel]. In steps, not
 * with an animator: that draws at the display's rate, and this one dot kept the window, the glass's shapes
 * and the compositor at 60 frames a second for as long as a clip ran, beside the camera's 30.
 */
internal class Pulse(private val view: View) : Runnable {
    private val from = android.os.SystemClock.uptimeMillis()

    init { if (ValueAnimator.areAnimatorsEnabled()) run() }

    override fun run() {
        val turns = (android.os.SystemClock.uptimeMillis() - from) / 1400.0
        view.alpha = (1 - 0.325 * (1 - Math.cos(2 * Math.PI * turns))).toFloat()
        view.postDelayed(this, stepMs)
    }

    fun cancel() { view.removeCallbacks(this) }

    companion object {
        /** Debug (adb pulsems): the time between steps. */
        @Volatile var stepMs = 83L
    }
}

/**
 * The Adjust sliders (owner: "could be a little easier to use"): dragging moves the value from
 * where it was, wherever the finger lands (a touch no longer jumps it there), with a soft stop
 * at [neutral] (a tick as it catches) and a double-tap back to it. Changes from these gestures
 * reach the listener as the user's.
 */
internal class DialBar(context: Context, private val neutral: Int) : SeekBar(context) {
    private var listener: OnSeekBarChangeListener? = null
    private var byGesture = false
    private var downX = 0f
    private var downProgress = 0
    private var dragging = false
    private var lastTap = 0L
    private val slop = android.view.ViewConfiguration.get(context).scaledTouchSlop

    override fun setOnSeekBarChangeListener(l: OnSeekBarChangeListener?) {
        listener = l
        super.setOnSeekBarChangeListener(object : OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar, p: Int, fromUser: Boolean) { l?.onProgressChanged(sb, p, fromUser || byGesture) }
            override fun onStartTrackingTouch(sb: SeekBar) { l?.onStartTrackingTouch(sb) }
            override fun onStopTrackingTouch(sb: SeekBar) { l?.onStopTrackingTouch(sb) }
        })
    }

    private fun setByGesture(p: Int) {
        if (p == progress) return
        byGesture = true
        progress = p
        byGesture = false
    }

    @android.annotation.SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (!isEnabled) return false
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = e.x
                downProgress = progress
                dragging = false
                parent?.requestDisallowInterceptTouchEvent(true)
                isPressed = true
                listener?.onStartTrackingTouch(this)
            }
            MotionEvent.ACTION_MOVE -> {
                val dx = e.x - downX
                if (!dragging && kotlin.math.abs(dx) > slop) dragging = true
                if (dragging) {
                    val track = (width - paddingLeft - paddingRight).coerceAtLeast(1)
                    var p = (downProgress + dx / track * max).toInt().coerceIn(0, max)
                    if (neutral >= 0 && kotlin.math.abs(p - neutral) <= max / 40) {
                        if (progress != neutral) performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        p = neutral
                    }
                    setByGesture(p)
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                isPressed = false
                if (!dragging && e.actionMasked == MotionEvent.ACTION_UP) {
                    val now = e.eventTime
                    if (neutral >= 0 && now - lastTap < android.view.ViewConfiguration.getDoubleTapTimeout()) {
                        setByGesture(neutral)
                        lastTap = 0L
                    } else lastTap = now
                }
                listener?.onStopTrackingTouch(this)
            }
        }
        return true
    }
}

/**
 * A part of a panel that opens and closes by growing from nothing to its content's height
 * (the Exposure panel's limits). The panel is laid out again each frame, so its frosted
 * rectangle follows, as with [SheetPager]. In a panel anchored by its bottom edge that edge
 * stays put and the panel grows upwards.
 */
internal class Reveal(context: Context, private val content: View) : android.widget.FrameLayout(context) {
    private var f = 0f
    private var anim: ValueAnimator? = null
    var open = false
        private set

    init {
        addView(content, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT, Gravity.BOTTOM))
        content.visibility = View.INVISIBLE
    }

    fun set(open: Boolean, animate: Boolean) {
        if (open == this.open) return
        this.open = open
        anim?.cancel()
        val to = if (open) 1f else 0f
        if (!animate || !isAttachedToWindow) return step(to)
        anim = ValueAnimator.ofFloat(f, to).apply {
            duration = 260
            interpolator = android.view.animation.DecelerateInterpolator(1.6f)
            addUpdateListener { step(it.animatedValue as Float) }
            start()
        }
    }

    private fun step(v: Float) {
        f = v
        // Closed it keeps its place at no height (not GONE): its width still counts, so the
        // panel is as wide open as closed.
        content.visibility = if (v == 0f) View.INVISIBLE else View.VISIBLE
        // The rows show once there is room for most of them.
        content.alpha = ((v - 0.35f) / 0.65f).coerceIn(0f, 1f)
        requestLayout()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        super.onMeasure(widthMeasureSpec, MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED))
        setMeasuredDimension(measuredWidth, (content.measuredHeight * f + 0.5f).toInt())
    }
}

/**
 * A range on a row of stops, set by dragging its two ends (the Priority limits: one thumb's
 * drag each, where the steppers took a tap per stop on one of eight buttons).
 */
internal class RangeBar(context: Context, private val onChange: (lo: Int, hi: Int) -> Unit) : View(context) {
    private var count = 2
    var lo = 0
        private set
    var hi = 1
        private set
    /** The end being dragged: 0 = low, 1 = high, -1 = none, 2 = not known yet (both on one stop). */
    private var held = -1
    val dragging get() = held >= 0
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val r = Glass.dp(context, 11f)
    private val line = Glass.dp(context, 4f)

    fun set(count: Int, lo: Int, hi: Int) {
        this.count = count.coerceAtLeast(2)
        this.lo = lo.coerceIn(0, this.count - 1)
        this.hi = hi.coerceIn(this.lo, this.count - 1)
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) = setMeasuredDimension(
        getDefaultSize(Glass.dp(context, 260f).toInt(), widthMeasureSpec), resolveSize(Glass.dp(context, 40f).toInt(), heightMeasureSpec))

    private fun x(i: Int) = r + (width - 2 * r) * i / (count - 1)

    override fun onDraw(canvas: Canvas) {
        val y = height / 2f
        paint.style = Paint.Style.FILL
        paint.clearShadowLayer()
        paint.color = 0x38FFFFFF
        canvas.drawRoundRect(r, y - line / 2, width - r, y + line / 2, line / 2, line / 2, paint)
        if (count <= 24) for (i in 0 until count) canvas.drawCircle(x(i), y, line * 0.3f, paint)
        paint.color = Glass.ACCENT_DEEP
        canvas.drawRoundRect(x(lo), y - line / 2, x(hi), y + line / 2, line / 2, line / 2, paint)
        paint.color = Glass.TEXT
        paint.setShadowLayer(Glass.dp(context, 3f), 0f, Glass.dp(context, 1f), 0x66000000)
        canvas.drawCircle(x(lo), y, r, paint)
        canvas.drawCircle(x(hi), y, r, paint)
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (!isEnabled) return false
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                held = when {
                    lo == hi -> 2
                    kotlin.math.abs(e.x - x(lo)) <= kotlin.math.abs(e.x - x(hi)) -> 0
                    else -> 1
                }
                if (held != 2) move(e.x)
            }
            MotionEvent.ACTION_MOVE -> {
                if (held == 2 && kotlin.math.abs(e.x - x(lo)) > r / 2) held = if (e.x < x(lo)) 0 else 1
                if (held == 0 || held == 1) move(e.x)
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> held = -1
        }
        return true
    }

    private fun move(px: Float) {
        val i = ((px - r) / (width - 2 * r) * (count - 1)).let { Math.round(it) }.coerceIn(0, count - 1)
        val newLo = if (held == 0) minOf(i, hi) else lo
        val newHi = if (held == 1) maxOf(i, lo) else hi
        if (newLo == lo && newHi == hi) return
        lo = newLo
        hi = newHi
        performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        invalidate()
        onChange(lo, hi)
    }
}
