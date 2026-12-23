package com.authrec.ui

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Insets
import android.os.SystemClock
import android.view.Choreographer
import android.view.MotionEvent
import android.view.VelocityTracker
import android.view.View
import android.view.ViewConfiguration
import android.widget.LinearLayout
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.roundToInt
import kotlin.math.sign

/**
 * A screen whose [pages] stand side by side and turn with the finger (the gallery's Videos and
 * Pictures; owner, 2026-12-21: "make sure it is a smooth transition not just snap switch"). A
 * sideways drag anywhere on it moves them; let go, they go on at the finger's speed to the page
 * the flick points at, or the nearer one. [goTo] (a tapped tab) uses the same slide. Past the
 * outer pages it gives a little and comes back.
 *
 * The pages lie over each other in the layout and are moved apart by translation only, so nothing
 * is laid out or drawn anew while they slide. The ones out of sight are drawn once shortly after
 * the screen has opened ([READY_MS]): the first drag finds them ready, and opening doesn't wait.
 */
internal class PageSlider(context: Context) : LinearLayout(context) {
    /** Left to right, all in one parent inside this view, which they fill. */
    var pages: List<View> = emptyList()
    /** Every step of a slide: where the screen is (0: on the first page, 0.5: halfway to the second). */
    var onMove: (Float) -> Unit = {}
    /** Another page was chosen; it's on its way in. */
    var onPage: (Int) -> Unit = {}
    /** The slide is over. */
    var onRest: () -> Unit = {}
    /** What a finger on the left margin takes hold of ([DateRail]). */
    interface Grip {
        /** Whether there is anything to run through; whether [y] (its own) is on the pill. */
        fun canHold(): Boolean
        fun onPill(y: Float): Boolean
        fun hold(y: Float)
        fun drag(y: Float)
        fun letGo()
    }
    /** The grip of the page shown. */
    var grip: () -> Grip? = { null }
    private var gripped: Grip? = null
    private var mayGrip: Grip? = null
    private val pagesTop get() = (pages.firstOrNull()?.parent as? View)?.top ?: 0

    /**
     * Pushed on to the right from the first page the whole screen goes: [onLeaveBy] with how far (px), [onLeave] once it's
     * out. Null: the first page gives a little and comes back.
     */
    var onLeave: (() -> Unit)? = null
    var onLeaveBy: (Float) -> Unit = {}
    /** A finger seems about to do that (true), or did something else (false). */
    var onLeaveSoon: (Boolean) -> Unit = {}
    private var soon = false
    private var leaving = false
    /** How far the screen has gone with the finger, and so this view's coordinates with it. */
    private var gone = 0f

    /** The strips at the sides where Android's back gesture starts: a touch there is left alone. */
    var edges: Insets = Insets.NONE

    /** The page shown, or on its way in. */
    var page = 0
        private set
    private var at = 0f

    private val slop = ViewConfiguration.get(context).scaledTouchSlop
    private val maxSpeed = ViewConfiguration.get(context).scaledMaximumFlingVelocity.toFloat()
    private val tracker = VelocityTracker.obtain()
    private var pointer = 0
    private var downX = 0f
    private var downY = 0f
    /** This touch may still become a drag (it hasn't gone up or down, or got a second finger). */
    private var open = false
    private var dragging = false
    /** Where the finger took hold: its x, and the place then (past the ends: as if it didn't resist). */
    private var grabX = 0f
    private var grabAt = 0f

    // The slide after letting go: a spring that never swings past its page. Distance left after
    // t s: (a + b·t)·e^(-w·t).
    private var sliding = false
    private var a = 0f
    private var b = 0f
    private var w = STIFFNESS
    private var startMs = 0L

    private var drawnOnce = false

    /** To page [i], sliding there or at once. */
    fun goTo(i: Int, animate: Boolean) {
        if (i !in pages.indices || dragging) return
        if (animate && width > 0) return slideTo(i, speed(), SystemClock.uptimeMillis())
        choose(i)
        rest()
    }

    // ---- The finger ----

    override fun onInterceptTouchEvent(e: MotionEvent): Boolean {
        follow(e)
        return dragging || gripped != null || leaving
    }

    @android.annotation.SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        // (A touch's first event has been through onInterceptTouchEvent.)
        if (e.actionMasked != MotionEvent.ACTION_DOWN) follow(e)
        return true
    }

    private fun follow(e: MotionEvent) {
        if (leaving || grips(e)) return
        if (gone == 0f) return track(e)
        val still = MotionEvent.obtain(e).apply { offsetLocation(gone, 0f) }
        track(still)
        still.recycle()
    }

    /** A finger on the margin that goes up or down, or lies on the pill: the list's, not the pages'. */
    private fun grips(e: MotionEvent): Boolean {
        val y = e.y - pagesTop
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                gripped = null
                mayGrip = null
                val g = grip()
                // (On the pill itself a thumb may be well beside it.)
                val pill = g != null && g.onPill(y) && e.x < paddingLeft + dp(20)
                if (g != null && !sliding && (pill || e.x < paddingLeft + dp(6)) && y >= 0 && g.canHold()) {
                    downX = e.x
                    downY = e.y
                    mayGrip = g
                    if (pill) take(g, y)
                }
            }
            MotionEvent.ACTION_MOVE -> {
                val g = mayGrip
                if (gripped == null && g != null) {
                    if (abs(e.y - downY) > slop && abs(e.y - downY) > abs(e.x - downX)) take(g, y)
                    else if (abs(e.x - downX) > slop) mayGrip = null
                } else gripped?.drag(y)
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                val had = gripped != null
                gripped?.letGo()
                gripped = null
                mayGrip = null
                return had
            }
        }
        return gripped != null
    }

    private fun take(g: Grip, y: Float) {
        gripped = g
        open = false
        parent?.requestDisallowInterceptTouchEvent(true)
        g.hold(y)
    }

    private fun track(e: MotionEvent) {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                tracker.clear()
                tracker.addMovement(e)
                pointer = e.getPointerId(0)
                downX = e.x
                downY = e.y
                dragging = false
                open = pages.size > 1 && (onLeave != null || e.x >= edges.left) && e.x < width - edges.right
                // Caught on its way: it stops under the finger, and nothing on it is tapped. (Nearly
                // there it is let go on, or a quick tap after a swipe would do nothing; the tabs
                // above always take a tap.)
                if (open && sliding && e.y >= pagesTop && abs(at - page) * width > dp(12)) grab(e.x)
            }
            // Two fingers are a pinch, unless the page already moves.
            MotionEvent.ACTION_POINTER_DOWN -> if (!dragging) open = false
            MotionEvent.ACTION_MOVE -> {
                tracker.addMovement(e)
                val i = e.findPointerIndex(pointer)
                if (i < 0) return
                val x = e.getX(i)
                if (!dragging && open && !soon && onLeave != null && page == 0 && !sliding && x - downX > slop * 0.3f && abs(e.getY(i) - downY) < (x - downX) * SLANT) {
                    soon = true
                    onLeaveSoon(true)
                }
                if (!dragging && open) {
                    val dx = abs(x - downX)
                    val dy = abs(e.getY(i) - downY)
                    // Clearly sideways: the page. Else, as soon as it has gone up or down that far,
                    // the list's for the rest of the touch.
                    if (dx > slop && dy < dx * SLANT) grab(downX + sign(x - downX) * slop) else if (dy > slop) open = false
                }
                if (dragging) dragTo(x)
            }
            MotionEvent.ACTION_POINTER_UP -> if (dragging && e.getPointerId(e.actionIndex) == pointer) {
                // The other finger goes on from here.
                val other = if (e.actionIndex == 0) 1 else 0
                pointer = e.getPointerId(other)
                grab(e.getX(other))
            }
            MotionEvent.ACTION_UP -> if (!dragging) notSoon() else {
                soon = false
                tracker.addMovement(e)
                dragTo(e.x)
                tracker.computeCurrentVelocity(1000, maxSpeed)
                letGo(-tracker.getXVelocity(pointer), e.eventTime)
            }
            // Taken away (Android's own gesture): back to where it was.
            MotionEvent.ACTION_CANCEL -> if (!dragging) notSoon() else {
                soon = false
                dragging = false
                slideTo(page, 0f, SystemClock.uptimeMillis())
            }
        }
    }

    private fun notSoon() {
        if (soon) onLeaveSoon(false)
        soon = false
    }

    private fun grab(x: Float) {
        dragging = true
        sliding = false
        grabX = x
        grabAt = unresisted(at)
        parent?.requestDisallowInterceptTouchEvent(true)
    }

    private fun dragTo(x: Float) = place(resisted(grabAt + (grabX - x) / width.coerceAtLeast(1)))

    /** [v] in px a second, positive towards the next page. */
    private fun letGo(v: Float, timeMs: Long) {
        dragging = false
        if (onLeave != null && at < 0f) {
            if (v < -dp(FLICK_DP) || v < dp(FLICK_DP) && at < -1 / 3f) leave(-v) else slideTo(0, 0f, SystemClock.uptimeMillis())
            return
        }
        val to = when {
            abs(v) < dp(FLICK_DP) -> at.roundToInt()
            v > 0 -> floor(at).toInt() + 1
            else -> ceil(at).toInt() - 1
        }.coerceIn(pages.indices)
        // Past the ends the page moves slower than the finger.
        val over = overshoot(unresisted(at))
        val give = if (over > 0f) (GIVE / (over * GIVE / REACH + 1f).let { it * it }) else 1f
        slideTo(to, v * give / width.coerceAtLeast(1), timeMs)
    }

    private fun leave(v: Float) {
        leaving = true
        sliding = false
        ValueAnimator.ofFloat(at, -1f).apply {
            duration = SwipeBack.leaveMs((1f + at) * width, v)
            interpolator = android.view.animation.DecelerateInterpolator(1.3f)
            addUpdateListener { place(it.animatedValue as Float) }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: android.animation.Animator) { onLeave?.invoke() }
            })
            start()
        }
    }

    // ---- The ends: they give way ever less, up to REACH of the width ----

    private fun overshoot(p: Float) = maxOf(-p, p - pages.lastIndex, 0f)

    private fun resisted(p: Float): Float {
        val over = overshoot(p)
        if (over <= 0f || p < 0 && onLeave != null) return p
        val soft = REACH * (1f - 1f / (over * GIVE / REACH + 1f))
        return if (p < 0) -soft else pages.lastIndex + soft
    }

    private fun unresisted(p: Float): Float {
        val soft = overshoot(p).coerceAtMost(REACH * 0.98f)
        if (soft <= 0f || p < 0 && onLeave != null) return p
        val over = soft / (REACH - soft) * REACH / GIVE
        return if (p < 0) -over else pages.lastIndex + over
    }

    // ---- The slide ----

    /** To page [i], starting at [v] pages a second, the speed it had at [timeMs] (uptime). */
    private fun slideTo(i: Int, v: Float, timeMs: Long) {
        val from = at - i
        choose(i)
        if (!ValueAnimator.areAnimatorsEnabled() || (from == 0f && v == 0f)) return rest()
        a = from
        w = STIFFNESS
        var v0 = v
        if (from * v < 0f) {
            // Towards the page: a fast flick makes a stiffer spring, so it arrives at the finger's
            // speed without swinging past.
            w = (abs(v) / abs(from)).coerceIn(STIFFNESS, STIFFEST)
            v0 = v.coerceIn(-w * abs(from), w * abs(from))
        } else if ((at <= 0f && v < 0f) || (at >= pages.lastIndex && v > 0f)) {
            v0 = v.coerceIn(-OUTWARD, OUTWARD)
        }
        b = v0 + w * a
        startMs = timeMs
        if (!sliding) {
            sliding = true
            Choreographer.getInstance().removeFrameCallback(frame)
            Choreographer.getInstance().postFrameCallback(frame)
        }
    }

    /** The slide's speed now, in pages a second. */
    private fun speed(): Float {
        if (!sliding) return 0f
        val t = (SystemClock.uptimeMillis() - startMs).coerceAtLeast(0L) / 1000f
        return (b - w * (a + b * t)) * exp(-w * t)
    }

    /**
     * Timed from the moment the finger left, not from the first frame after it (which would stand
     * still for that one frame).
     */
    private val frame = object : Choreographer.FrameCallback {
        override fun doFrame(frameTimeNanos: Long) {
            if (!sliding) return
            val t = (frameTimeNanos / 1_000_000 - startMs).coerceAtLeast(0L) / 1000f
            val left = (a + b * t) * exp(-w * t)
            if (t > 0.05f && abs(left) * width < 0.5f && abs((b - w * (a + b * t)) * exp(-w * t)) * width < 60f) return rest()
            place(page + left)
            Choreographer.getInstance().postFrameCallback(this)
        }
    }

    private fun choose(i: Int) {
        if (i == page) return
        page = i
        onPage(i)
    }

    private fun rest() {
        sliding = false
        place(page.toFloat())
        onRest()
    }

    private fun place(p: Float) {
        at = p
        if (onLeave != null) {
            val by = (-p).coerceAtLeast(0f) * width
            if (by != gone) {
                gone = by
                onLeaveBy(by)
            }
        }
        val p = if (onLeave != null) p.coerceAtLeast(0f) else p
        pages.forEachIndexed { i, v ->
            v.translationX = ((i - p) * width).roundToInt().toFloat()
            if (v.visibility != VISIBLE && (abs(i - p) < 1f || drawnOnce)) v.visibility = VISIBLE
        }
        onMove(p)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        place(at)
    }

    override fun dispatchDraw(canvas: android.graphics.Canvas) {
        super.dispatchDraw(canvas)
        if (drawnOnce) return
        drawnOnce = true
        postDelayed({ pages.forEach { it.visibility = VISIBLE } }, READY_MS)
    }

    override fun onDetachedFromWindow() {
        sliding = false
        Choreographer.getInstance().removeFrameCallback(frame)
        super.onDetachedFromWindow()
    }

    private companion object {
        /** How long after the first frame the pages out of sight are drawn. */
        const val READY_MS = 250L
        /** Sideways enough to turn the page: up to 35° off the horizontal. */
        const val SLANT = 0.7f
        /** Slower than this (dp a second) isn't a flick: the nearer page wins. */
        const val FLICK_DP = 300
        /** The spring: about 0.35 s from one page to the next. */
        const val STIFFNESS = 18f
        const val STIFFEST = 40f
        /** At the ends: the share of the finger's way it follows at first, and the furthest it goes (of the width). */
        const val GIVE = 0.45f
        const val REACH = 0.22f
        /** The most speed a flick against an end keeps (pages a second). */
        const val OUTWARD = 1.2f
    }
}
