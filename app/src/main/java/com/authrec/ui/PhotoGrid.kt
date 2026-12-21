package com.authrec.ui

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Color
import android.graphics.RectF
import android.graphics.drawable.ColorDrawable
import android.view.MotionEvent
import android.view.View
import android.view.ViewTreeObserver
import android.view.animation.DecelerateInterpolator
import android.widget.AbsListView
import android.widget.FrameLayout
import android.widget.GridView
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.roundToInt

/**
 * The gallery's grid of square cells, which a pinch zooms: out to many small pictures, in to a few
 * large ones (owner, 2026-12-21: "zoom out (pinch)… to see more of the gallery"). The grid follows
 * the fingers; when the cells reach the next size the columns change around the picture between
 * the fingers and the others glide from where they were to their new places. The pinch is read
 * here, outside the grid, which is scaled meanwhile (its own touch coordinates move with it).
 */
internal class PhotoGrid(context: Context) : FrameLayout(context) {
    /** The size chosen, an index into [STEPS]; kept by the caller ([onZoom]). */
    var zoom = DEFAULT_ZOOM
        set(v) {
            field = v.coerceIn(STEPS.indices)
            requestLayout()
        }
    var onZoom: (Int) -> Unit = {}

    val grid: GridView = object : GridView(context) {
        // Fades out under the header, runs off the screen's foot.
        override fun getBottomFadingEdgeStrength() = 0f
    }.apply {
        stretchMode = GridView.STRETCH_COLUMN_WIDTH
        selector = ColorDrawable(Color.TRANSPARENT)
        isVerticalFadingEdgeEnabled = true
        setFadingEdgeLength(dp(24))
        isVerticalScrollBarEnabled = false
        clipToPadding = false
        setPadding(0, 0, 0, dp(16))
    }

    private var inner = 0
    private var want = 0f
    private var anchor = 0
    private var pinching = false
    /** The fingers' distance at the last move (0: measure anew). */
    private var span = 0f
    private var settle: ValueAnimator? = null
    private var pendingMove: ViewTreeObserver.OnPreDrawListener? = null

    /** A cell's side in px as the grid is laid out now. */
    val cellPx: Int get() = cell(zoom)
    /** The cells' corners: rounder while they're large. */
    val cornerPx: Float get() = dp(if (cellPx >= dp(100)) 10 else if (cellPx >= dp(60)) 7 else 4).toFloat()

    init {
        addView(grid, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
    }

    /** About [BASE_DP] a cell at the usual size, never under three abreast there. */
    private fun columns(z: Int): Int {
        val base = ((inner + dp(6)) / dp(BASE_DP + 6)).coerceAtLeast(3)
        return (base * STEPS[z]).roundToInt().coerceAtLeast(2)
    }

    private fun gap(z: Int): Int {
        val rough = inner / columns(z).coerceAtLeast(1)
        return dp(if (rough >= dp(100)) 6 else if (rough >= dp(60)) 4 else 2)
    }

    private fun cell(z: Int): Int = ((inner - (columns(z) - 1) * gap(z)) / columns(z)).coerceAtLeast(1)

    private fun applyColumns() {
        val g = gap(zoom)
        if (grid.numColumns != columns(zoom)) grid.numColumns = columns(zoom)
        grid.horizontalSpacing = g
        grid.verticalSpacing = g
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        inner = MeasureSpec.getSize(widthMeasureSpec)
        applyColumns()
        super.onMeasure(widthMeasureSpec, heightMeasureSpec)
    }

    /**
     * Two fingers down are a pinch until all are up. Read straight from the fingers' distance:
     * Android's ScaleGestureDetector stops once they are 27 mm apart, and closing them is how one
     * zooms out here (a single pinch went one or two sizes and no further).
     */
    override fun dispatchTouchEvent(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> pinching = false
            MotionEvent.ACTION_POINTER_DOWN -> if (grid.childCount > 0) {
                if (!pinching) {
                    // The grid's own scroll or press ends here; it hears nothing more of this touch.
                    val cancel = MotionEvent.obtain(e).apply { action = MotionEvent.ACTION_CANCEL }
                    super.dispatchTouchEvent(cancel)
                    cancel.recycle()
                    pinching = true
                    begin((e.getX(0) + e.getX(1)) / 2, (e.getY(0) + e.getY(1)) / 2)
                }
                span = spanOf(e)
            }
            MotionEvent.ACTION_MOVE -> if (pinching && e.pointerCount >= 2) {
                val now = spanOf(e)
                if (span > 0f) pinch(now / span)
                span = now
            }
            // Which finger left decides which two are measured: start again from the next move.
            MotionEvent.ACTION_POINTER_UP -> if (pinching) {
                span = 0f
                if (e.pointerCount == 2) end()
            }
            MotionEvent.ACTION_CANCEL -> if (pinching) end()
        }
        return if (pinching) true else super.dispatchTouchEvent(e)
    }

    /** The distance of the first two fingers, never so small that a tremble doubles it. */
    private fun spanOf(e: MotionEvent) = hypot(e.getX(0) - e.getX(1), e.getY(0) - e.getY(1)).coerceAtLeast(dp(32).toFloat())

    private fun begin(x: Float, y: Float) {
        settle?.cancel()
        want = cellPx * grid.scaleX
        anchor = itemAt(x, y)
        grid.pivotX = x
        grid.pivotY = y
    }

    private fun pinch(factor: Float) {
        want = (want * factor).coerceIn(cell(STEPS.lastIndex) * 0.9f, cell(0) * 1.1f)
        val z = STEPS.indices.minBy { abs(ln(want / cell(it))) }
        if (columns(z) != columns(zoom)) change(z) else setGridScale(want / cellPx)
    }

    private fun end() {
        settle?.cancel()
        settle = ValueAnimator.ofFloat(grid.scaleX, 1f).apply {
            duration = 200
            interpolator = DecelerateInterpolator(1.6f)
            addUpdateListener { setGridScale(it.animatedValue as Float) }
            start()
        }
    }

    private fun setGridScale(s: Float) {
        grid.scaleX = s
        grid.scaleY = s
    }

    /** The picture at a point of this view, or the nearest one. */
    private fun itemAt(x: Float, y: Float): Int {
        val i = (0 until grid.childCount).minBy { i ->
            val c = grid.getChildAt(i)
            val dx = c.left + c.width / 2f - x
            val dy = c.top + c.height / 2f - y
            dx * dx + dy * dy
        }
        return grid.firstVisiblePosition + i
    }

    /** To the cells of size [z], the pictures gliding from where they show now. */
    private fun change(z: Int) {
        val px = grid.pivotX
        val py = grid.pivotY
        val s0 = grid.scaleX
        val before = HashMap<Int, RectF>()
        for (i in 0 until grid.childCount) {
            val c = grid.getChildAt(i)
            val l = px + (c.x - px) * s0
            val t = py + (c.y - py) * s0
            before[grid.firstVisiblePosition + i] = RectF(l, t, l + c.width * c.scaleX * s0, t + c.height * c.scaleY * s0)
        }
        zoom = z
        applyColumns()
        val s1 = want / cellPx
        setGridScale(s1)
        onZoom(z)
        placeAt(anchor, (py - cellPx / 2f).toInt()) {
            for (i in 0 until grid.childCount) {
                val c = grid.getChildAt(i)
                val from = before[grid.firstVisiblePosition + i]
                c.pivotX = 0f
                c.pivotY = 0f
                if (from != null && c.width > 0) {
                    c.translationX = px + (from.left - px) / s1 - c.left
                    c.translationY = py + (from.top - py) / s1 - c.top
                    c.scaleX = from.width() / s1 / c.width
                    c.scaleY = c.scaleX
                } else {
                    c.alpha = 0f
                }
                c.animate().translationX(0f).translationY(0f).scaleX(1f).scaleY(1f).alpha(1f)
                    .setDuration(MOVE_MS).setInterpolator(DecelerateInterpolator(1.6f)).start()
            }
        }
    }

    /**
     * Lays the grid out with picture [i]'s row at [top], as near as the list's ends allow, then
     * runs [then], all before the next frame is drawn. In two steps: setSelection brings the row
     * into view and the list is scrolled the rest once laid out. (setSelectionFromTop is ignored
     * by a GridView in touch mode, and new columns make it drop its rows and its position.)
     */
    private fun placeAt(i: Int, top: Int, then: () -> Unit = {}) {
        grid.setSelection(i)
        pendingMove?.let { grid.viewTreeObserver.removeOnPreDrawListener(it) }
        pendingMove = object : ViewTreeObserver.OnPreDrawListener {
            override fun onPreDraw(): Boolean {
                grid.viewTreeObserver.removeOnPreDrawListener(this)
                pendingMove = null
                val first = grid.getChildAt(0) ?: return true
                val n = grid.numColumns.coerceAtLeast(1)
                val now = first.top + (i / n - grid.firstVisiblePosition / n) * (first.height + grid.verticalSpacing)
                if (now != top) grid.scrollListBy(now - top)
                then()
                return true
            }
        }
        grid.viewTreeObserver.addOnPreDrawListener(pendingMove)
    }

    /** Scrolls to picture [i] if it isn't in view (back from the viewer, which was swiped on). */
    fun reveal(i: Int) {
        if (i !in 0 until grid.count) return
        if (i < grid.firstVisiblePosition || i > grid.lastVisiblePosition) placeAt(i, (height - cellPx) / 2)
    }

    companion object {
        /** Columns against the usual number, from the largest pictures to the smallest. */
        private val STEPS = floatArrayOf(0.5f, 0.75f, 1f, 1.35f, 1.8f, 2.4f, 3.2f)
        const val DEFAULT_ZOOM = 2
        private const val BASE_DP = 116
        private const val MOVE_MS = 200L

        /** A recycled cell without what a move left on it (call when binding). */
        fun still(cell: View) {
            cell.animate().cancel()
            cell.translationX = 0f
            cell.translationY = 0f
            cell.scaleX = 1f
            cell.scaleY = 1f
            cell.alpha = 1f
        }

        /** A square cell for the grid's adapter. */
        class Cell(context: Context) : FrameLayout(context) {
            init {
                layoutParams = AbsListView.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
            }

            override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) = super.onMeasure(widthMeasureSpec, widthMeasureSpec)
        }
    }
}
