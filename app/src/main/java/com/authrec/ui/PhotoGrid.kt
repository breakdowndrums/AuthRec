package com.authrec.ui

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.ViewTreeObserver
import android.view.animation.DecelerateInterpolator
import android.widget.BaseAdapter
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
 *
 * Smaller than the usual size the photos are grouped by date (owner: "grouped in some dates, but
 * only when you zoom out a bit"): each date starts a new row, by day, or by month or year where
 * days would leave the rows too empty or the cells are too small to name them. The dates themselves stand in the margin ([DateRail]).
 */
internal class PhotoGrid(context: Context) : FrameLayout(context) {
    /** The size chosen, an index into [STEPS]; kept by the caller ([onZoom]). */
    var zoom = DEFAULT_ZOOM
        set(v) {
            field = v.coerceIn(STEPS.indices)
            requestLayout()
        }
    var onZoom: (Int) -> Unit = {}
    /** Fills a cell with photo i. */
    var bind: (PhotoCell, Int) -> Unit = { _, _ -> }
    /** Photo i was tapped. */
    var onOpen: (Int) -> Unit = {}
    /** The dates beside the grid. */
    var rail: DateRail? = null

    /** The photos' days ([DateRail.dayOf]), newest first. */
    private var days = IntArray(0)
    /** The photo at each place of the grid; -1: left empty, so the next date starts a new row. */
    private var places = IntArray(0)
    private var placeOf = IntArray(0)
    /** For each row whether a date ends with it (a wider gap follows). */
    private var lastRow = BooleanArray(0)
    private var arranged = false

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
    private var gliding: ValueAnimator? = null
    private var pendingMove: ViewTreeObserver.OnPreDrawListener? = null

    /** A cell's side in px as the grid is laid out now. */
    val cellPx: Int get() = cell(zoom)
    /** The cells' corners: rounder while they're large. */
    val cornerPx: Float get() = dp(if (cellPx >= dp(100)) 10 else if (cellPx >= dp(60)) 7 else 4).toFloat()

    private val adapter = object : BaseAdapter() {
        override fun getCount() = places.size
        override fun getItem(position: Int) = places[position]
        override fun getItemId(position: Int) = position.toLong()
        override fun areAllItemsEnabled() = false
        override fun isEnabled(position: Int) = places.getOrElse(position) { -1 } >= 0

        override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
            val cell = convertView as? PhotoCell ?: PhotoCell(context)
            still(cell)
            val i = places[position]
            cell.foot = if (lastRow.getOrElse(position / grid.numColumns.coerceAtLeast(1)) { false }) dp(GROUP_GAP_DP) else 0
            cell.vacant = i < 0
            // Measured anew: a GridView keeps a used cell's size, which was another before a pinch.
            cell.forceLayout()
            if (i >= 0) bind(cell, i)
            return cell
        }
    }

    init {
        grid.adapter = adapter
        grid.setOnItemClickListener { _, _, position, _ -> places.getOrElse(position) { -1 }.takeIf { it >= 0 }?.let { onOpen(it) } }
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
        val n = columns(zoom)
        if (grid.numColumns != n || !arranged) {
            arrange(n)
            // In this order: new columns drop the grid's rows and with them the place it would
            // keep after a change of data (which would win over placeAt's).
            adapter.notifyDataSetChanged()
            if (grid.numColumns != n) grid.numColumns = n
        }
        grid.horizontalSpacing = g
        grid.verticalSpacing = g
    }

    /** Which photo goes where in [n] columns: one after the other, or each date from a new row. */
    private fun arrange(n: Int) {
        arranged = true
        val plain = (days.size + n - 1) / n
        fun rows(level: DateRail.Level): Int {
            var rows = 0
            var i = 0
            while (i < days.size) {
                val k = DateRail.key(days[i], level)
                var j = i
                while (j < days.size && DateRail.key(days[j], level) == k) j++
                rows += (j - i + n - 1) / n
                i = j
            }
            return rows
        }
        val level: DateRail.Level
        if (zoom > DEFAULT_ZOOM) {
            // By day only while "21 Nov" fits beside a single row.
            level = DateRail.Level.entries.firstOrNull { (it != DateRail.Level.DAY || cellPx >= dp(DAY_CELL_DP)) && rows(it) <= plain * FULLNESS + 1 }
                ?: DateRail.Level.YEAR
            val at = ArrayList<Int>(days.size * 2)
            val ends = ArrayList<Boolean>()
            for (i in days.indices) {
                if (i > 0 && DateRail.key(days[i], level) != DateRail.key(days[i - 1], level)) {
                    while (at.size % n != 0) at.add(-1)
                    while (ends.size < at.size / n) ends.add(false)
                    ends[ends.lastIndex] = true
                }
                at.add(i)
            }
            places = at.toIntArray()
            lastRow = ends.toBooleanArray()
        } else {
            // A row may hold several days here, so its date is about right; by month (or year)
            // where days change faster than rows.
            level = DateRail.Level.entries.firstOrNull { l -> days.map { DateRail.key(it, l) }.distinct().size <= plain * ROUGHLY } ?: DateRail.Level.YEAR
            places = IntArray(days.size) { it }
            lastRow = BooleanArray(0)
        }
        placeOf = IntArray(days.size)
        places.forEachIndexed { at, i -> if (i >= 0) placeOf[i] = at }
        rail?.set(IntArray((places.size + n - 1) / n) { days[places[it * n]] }, n, level)
    }

    /** The photos anew ([days]: each one's, newest first), or the same ones with changed details. */
    fun setPhotos(days: IntArray) {
        this.days = days
        arranged = false
        if (inner > 0) applyColumns()
    }

    /** Binds the cells in view again. */
    fun refresh() = adapter.notifyDataSetChanged()

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val before = inner
        inner = MeasureSpec.getSize(widthMeasureSpec)
        // Turned: the photo at the top stays there (new columns start the grid at its top).
        val top = if (before > 0 && before != inner && grid.firstVisiblePosition > 0) photoAt(grid.firstVisiblePosition) else -1
        applyColumns()
        if (top >= 0) placeAt(top, 0)
        super.onMeasure(widthMeasureSpec, heightMeasureSpec)
    }

    private fun photoAt(place: Int) = places.getOrElse(place) { -1 }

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
        rail?.quiet(true)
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
        rail?.quiet(false)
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
        val i = (0 until grid.childCount).filter { photoAt(grid.firstVisiblePosition + it) >= 0 }.minByOrNull { i ->
            val c = grid.getChildAt(i)
            val dx = c.left + c.width / 2f - x
            val dy = c.top + c.width / 2f - y
            dx * dx + dy * dy
        } ?: return 0
        return photoAt(grid.firstVisiblePosition + i)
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
            val photo = photoAt(grid.firstVisiblePosition + i)
            if (photo >= 0) before[photo] = RectF(l, t, l + c.width * c.scaleX * s0, t + c.width * c.scaleY * s0)
        }
        gliding?.cancel()
        zoom = z
        applyColumns()
        val s1 = want / cellPx
        setGridScale(s1)
        onZoom(z)
        placeAt(anchor, (py - cellPx / 2f).toInt()) {
            glide(List(grid.childCount) { i ->
                val c = grid.getChildAt(i)
                val from = before[photoAt(grid.firstVisiblePosition + i)]
                c.pivotX = 0f
                c.pivotY = 0f
                if (from == null || c.width == 0) Move(c, 0f, 0f, 1f, 0f)
                else Move(c, px + (from.left - px) / s1 - c.left, py + (from.top - py) / s1 - c.top, from.width() / s1 / c.width, 1f)
            })
        }
    }

    /** Where a cell starts from: offset, scale, opacity (new in view: fades in). */
    private class Move(val cell: View, val x: Float, val y: Float, val scale: Float, val alpha: Float)

    /** All the cells to their places with one animator (one each is hundreds, zoomed far out). */
    private fun glide(moves: List<Move>) {
        gliding?.cancel()
        fun step(f: Float) = moves.forEach { m ->
            m.cell.translationX = m.x * (1f - f)
            m.cell.translationY = m.y * (1f - f)
            m.cell.scaleX = m.scale + (1f - m.scale) * f
            m.cell.scaleY = m.cell.scaleX
            m.cell.alpha = m.alpha + (1f - m.alpha) * f
        }
        step(0f)
        gliding = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = MOVE_MS
            interpolator = DecelerateInterpolator(1.6f)
            addUpdateListener { step(it.animatedValue as Float) }
            start()
        }
    }

    /**
     * Lays the grid out with photo [i]'s row at [top], as near as the list's ends allow, then
     * runs [then], all before the next frame is drawn. In two steps: setSelection brings the row
     * into view and the list is scrolled the rest once laid out. (setSelectionFromTop is ignored
     * by a GridView in touch mode, and new columns make it drop its rows and its position.)
     */
    private fun placeAt(i: Int, top: Int, then: () -> Unit = {}) {
        val at = placeOf.getOrElse(i) { return }
        grid.setSelection(at)
        pendingMove?.let { grid.viewTreeObserver.removeOnPreDrawListener(it) }
        pendingMove = object : ViewTreeObserver.OnPreDrawListener {
            override fun onPreDraw(): Boolean {
                grid.viewTreeObserver.removeOnPreDrawListener(this)
                pendingMove = null
                val first = grid.getChildAt(0) ?: return true
                val n = grid.numColumns.coerceAtLeast(1)
                val now = grid.getChildAt(at - grid.firstVisiblePosition)?.top
                    ?: (first.top + (at / n - grid.firstVisiblePosition / n) * (first.height + grid.verticalSpacing))
                if (now != top) grid.scrollListBy(now - top)
                then()
                return true
            }
        }
        grid.viewTreeObserver.addOnPreDrawListener(pendingMove)
    }

    /** Scrolls to picture [i] if it isn't in view (back from the viewer, which was swiped on). */
    fun reveal(i: Int) {
        val at = placeOf.getOrElse(i) { return }
        if (at < grid.firstVisiblePosition || at > grid.lastVisiblePosition) placeAt(i, (height - cellPx) / 2)
    }

    companion object {
        /** Columns against the usual number, from the largest pictures to the smallest. */
        private val STEPS = floatArrayOf(0.5f, 0.75f, 1f, 1.35f, 1.8f, 2.4f, 3.2f)
        const val DEFAULT_ZOOM = 2
        private const val BASE_DP = 116
        private const val MOVE_MS = 200L
        /** The extra gap after a date, zoomed out. */
        private const val GROUP_GAP_DP = 10
        /** Grouped by date the grid may be this many times as long as without, else a coarser date is used. */
        private const val FULLNESS = 2f
        private const val DAY_CELL_DP = 42
        /** Not grouped: up to this many dates to a row are still named by the row's first photo. */
        private const val ROUGHLY = 1.5f

        /** A recycled cell without what a move left on it. */
        private fun still(cell: View) {
            cell.translationX = 0f
            cell.translationY = 0f
            cell.scaleX = 1f
            cell.scaleY = 1f
            cell.alpha = 1f
        }
    }
}

/**
 * One photo in the [PhotoGrid]: its thumbnail cropped to a rounded square, with a RAW mark. One
 * plain view that draws all of it: zoomed out there are some 250 on screen, made anew at every
 * change of columns (GridView drops its rows then), and four nested views each took 350 ms on
 * the Xiaomi 14.
 */
internal class PhotoCell(context: Context) : View(context) {
    private val photo = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val place = Matrix()
    private var shader: BitmapShader? = null
    private var appear: ValueAnimator? = null
    private var shown = 1f
    private var press: ValueAnimator? = null
    private var small = 1f

    /** What it shows or waits for (the caller's; a load that finishes late looks here). */
    var key: Any? = null
    var raw = false
    var corner = 0f
    /** Holds no photo (the rest of a date's last row): draws nothing. */
    var vacant = false
        set(v) {
            if (field == v) return
            field = v
            importantForAccessibility = if (v) IMPORTANT_FOR_ACCESSIBILITY_NO else IMPORTANT_FOR_ACCESSIBILITY_AUTO
            if (v) {
                key = null
                contentDescription = null
                set(null)
            }
            invalidate()
        }
    /** Room under the picture, in px (after a date's last row); set before it's measured. */
    var foot = 0

    var bitmap: Bitmap? = null
        private set

    /** Shows [b] (null: an empty tile); [fade]: it was loaded just now. */
    fun set(b: Bitmap?, fade: Boolean = false) {
        appear?.cancel()
        shown = 1f
        if (b !== bitmap) {
            bitmap = b
            shader = b?.let { BitmapShader(it, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP) }
        }
        if (fade) appear = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 120
            addUpdateListener { shown = it.animatedValue as Float; invalidate() }
            start()
        }
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        setMeasuredDimension(w, w + foot)
    }

    /** Gives a little when pressed, as the other controls do. */
    override fun drawableStateChanged() {
        super.drawableStateChanged()
        val to = if (isPressed) 0.94f else 1f
        if (small == to && press?.isRunning != true) return
        press?.cancel()
        press = ValueAnimator.ofFloat(small, to).apply {
            duration = if (to < 1f) 70 else 140
            addUpdateListener { small = it.animatedValue as Float; invalidate() }
            start()
        }
    }

    override fun onDraw(canvas: Canvas) {
        if (vacant) return
        val w = width.toFloat()
        val h = w
        if (small != 1f) canvas.scale(small, small, w / 2, h / 2)
        val b = bitmap
        val s = shader
        if (b == null || s == null || shown < 1f) canvas.drawRoundRect(0f, 0f, w, h, corner, corner, EMPTY)
        if (b != null && s != null) {
            val k = maxOf(w / b.width, h / b.height)
            place.setScale(k, k)
            place.postTranslate((w - b.width * k) / 2, (h - b.height * k) / 2)
            s.setLocalMatrix(place)
            photo.shader = s
            photo.alpha = (255 * shown).toInt()
            canvas.drawRoundRect(0f, 0f, w, h, corner, corner, photo)
        }
        // Zoomed far out the mark would cover the picture.
        if (raw && width >= dp(64)) drawRaw(canvas, h)
    }

    /** RAW in small capitals on a dark pill, at the foot (the viewer's mark looks the same). */
    private fun drawRaw(canvas: Canvas, h: Float) {
        MARK.textSize = 9.5f * resources.displayMetrics.scaledDensity
        val m = dp(6).toFloat()
        val tw = MARK.measureText("RAW")
        val th = dp(16).toFloat()
        val top = h - m - th
        val right = m + tw + dp(10)
        canvas.drawRoundRect(m, top, right, h - m, dp(5).toFloat(), dp(5).toFloat(), PILL)
        RIM.strokeWidth = dp(1).toFloat()
        canvas.drawRoundRect(m, top, right, h - m, dp(5).toFloat(), dp(5).toFloat(), RIM)
        canvas.drawText("RAW", m + dp(5), top + th / 2 - (MARK.ascent() + MARK.descent()) / 2, MARK)
    }

    private companion object {
        val EMPTY = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF1A1D22.toInt() }
        val PILL = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x99000000.toInt() }
        val RIM = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x59FFFFFF; style = Paint.Style.STROKE }
        val MARK = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Glass.TEXT
            typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
            letterSpacing = 0.08f
        }
    }
}
