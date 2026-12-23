package com.authrec.ui

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.view.View
import android.widget.AbsListView
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlin.math.abs

/**
 * The dates of a list or grid, written up its left margin (owner, 2026-12-21: "text vertically
 * written on the left for date hints… on the black part"): each day, month or year ([Level])
 * beside its first row, staying in view while its rows scroll past. While the list is scrolled, a
 * pill beside them says the very day of the row it stands at; it goes down the margin as far as
 * one has come through the list.
 *
 * A finger on the margin takes hold of the pill and runs through the whole list with it (fork, 2026-12-22). The margin
 * lies outside its page, so [PageSlider] hands the touches on ([PageSlider.Grip]).
 *
 * It lies left of [list] (same height) and is the list's scroll listener.
 */
internal class DateRail(context: Context, private val list: AbsListView) : View(context), PageSlider.Grip {
    /** Held: the date it stands at and how far down (this view's px); null: let go. */
    var onHeld: (String?, Float) -> Unit = { _, _ -> }
    /** The finger's place on the pill, from its top; NaN: not held. */
    private var grip = Float.NaN
    private var heldY = 0f
    private var heldName = ""
    private val held get() = !grip.isNaN()

    override fun onPill(y: Float) = shown > 0.3f && y > pill.top - dp(16) && y < pill.bottom + dp(16)
    override fun canHold() = days.isNotEmpty() && (list.canScrollVertically(1) || list.canScrollVertically(-1))

    override fun hold(y: Float) {
        removeCallbacks(hide)
        list.smoothScrollBy(0, 0) // a fling on its way ends here
        fadeTo(1f)
        placePill(list.firstVisiblePosition / columns, (list.lastVisiblePosition / columns).coerceAtMost(days.lastIndex))
        // Taken where it is, or it comes to the finger.
        grip = if (y > pill.top && y < pill.bottom) y - pill.top else pillLength / 2
        heldName = ""
        performHapticFeedback(android.view.HapticFeedbackConstants.CLOCK_TICK)
        drag(y)
    }

    override fun drag(y: Float) {
        if (!held) return
        heldY = y
        val room = (height - pillLength - dp(8)).coerceAtLeast(1f)
        scrollTo(((y - grip) / room).coerceIn(0f, 1f))
        invalidate()
        // The rows are only there after the next layout.
        post { if (held) sayDate() }
    }

    override fun letGo() {
        if (!held) return
        grip = Float.NaN
        onHeld(null, 0f)
        invalidate()
        removeCallbacks(hide)
        postDelayed(hide, LINGER_MS)
    }

    private fun sayDate() {
        val first = list.firstVisiblePosition / columns
        val last = (list.lastVisiblePosition / columns).coerceAtMost(days.lastIndex)
        if (first > last) return
        val name = placePill(first, last) ?: return
        if (name != heldName) {
            if (heldName.isNotEmpty()) performHapticFeedback(android.view.HapticFeedbackConstants.CLOCK_TICK)
            heldName = name
        }
        onHeld(name, pill.centerY())
    }

    /** The list to [p] of its way (0 its top, 1 its foot). */
    private fun scrollTo(p: Float) {
        val count = list.count
        if (list.childCount == 0 || count == 0) return
        if (p <= 0f) return list.setSelection(0)
        val (above, seen, high) = where()
        val goal = p * (days.size - seen).coerceAtLeast(0f)
        val by = goal - above
        // Near by it's scrolled, so it moves by pixels; further on it's set to the row.
        if (abs(by) < 2.5f * seen.coerceAtLeast(1f)) list.scrollListBy((by * high).toInt())
        else list.setSelection((if (p >= 1f) count - 1 else goal.toInt() * columns).coerceIn(0, count - 1))
    }

    /** Rows gone by above, rows in view, and a row's height with its gap. */
    private fun where(): Triple<Float, Float, Float> {
        val first = list.firstVisiblePosition / columns
        val last = (list.lastVisiblePosition / columns).coerceAtMost(days.lastIndex)
        var above = first.toFloat()
        var seen = 0f
        var high = 0f
        var rows = 0
        for (r in first..last) {
            val c = child(r) ?: break
            val h = c.height.coerceAtLeast(1).toFloat()
            above += (-c.top / h).coerceIn(0f, 1f)
            seen += (minOf(c.bottom, height) - maxOf(c.top, 0)).coerceAtLeast(0) / h
            high += h
            rows++
        }
        val step = child(first + 1)?.let { b -> child(first)?.let { a -> (b.top - a.top).toFloat() } }
        return Triple(above, seen, step ?: if (rows > 0) high / rows else 1f)
    }

    /** What the hints name. */
    enum class Level { DAY, MONTH, YEAR }

    private var days = IntArray(0)
    private var level = Level.DAY
    private var columns = 1
    /** Each row's stretch of the same date: its first and last row. */
    private var from = IntArray(0)
    private var to = IntArray(0)
    private val names = HashMap<Int, List<String>>()
    private val exact = HashMap<Int, String>()
    private var today = LocalDate.now()

    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply { typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL) }
    private val line = Paint(Paint.ANTI_ALIAS_FLAG)
    private val sheen = GlassSheen()
    private val pill = RectF()
    private var pillLength = 0f
    /** The pill's opacity. */
    private var shown = 0f
    private var fade: ValueAnimator? = null
    private val hide = Runnable { fadeTo(0f) }

    init {
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO // the rows say their own dates
        list.setOnScrollListener(object : AbsListView.OnScrollListener {
            override fun onScrollStateChanged(view: AbsListView, state: Int) {
                removeCallbacks(hide)
                if (held) return
                if (state == AbsListView.OnScrollListener.SCROLL_STATE_IDLE) postDelayed(hide, LINGER_MS) else fadeTo(1f)
            }

            override fun onScroll(view: AbsListView, first: Int, visible: Int, total: Int) = invalidate()
        })
    }

    /** The day ([dayOf]) of each row's first item, newest first, [columns] items to a row; the hints name each [level]. */
    fun set(days: IntArray, columns: Int, level: Level) {
        this.days = days
        this.columns = columns.coerceAtLeast(1)
        this.level = level
        today = LocalDate.now()
        names.clear()
        exact.clear()
        pillLength = 0f
        val keys = IntArray(days.size) { key(days[it], level) }
        from = IntArray(days.size)
        to = IntArray(days.size)
        for (r in days.indices) from[r] = if (r > 0 && keys[r] == keys[r - 1]) from[r - 1] else r
        for (r in days.indices.reversed()) to[r] = if (r < days.lastIndex && keys[r] == keys[r + 1]) to[r + 1] else r
        invalidate()
    }

    /** Out of the way while the grid is pinched. */
    fun quiet(on: Boolean) {
        animate().alpha(if (on) 0f else 1f).setDuration(if (on) 90 else 220).start()
    }

    private fun fadeTo(target: Float) {
        fade?.cancel()
        if (shown == target) return
        fade = ValueAnimator.ofFloat(shown, target).apply {
            duration = if (target > shown) 120 else 260
            addUpdateListener { shown = it.animatedValue as Float; invalidate() }
            start()
        }
    }

    // ---- The words ----

    /** What a stretch may be called, the fullest first; the first that fits is written. */
    private fun namesOf(day: Int): List<String> = names.getOrPut(key(day, level)) {
        val d = LocalDate.ofEpochDay(day.toLong())
        when (level) {
            Level.YEAR -> listOf(d.year.toString())
            Level.MONTH -> listOf(d.format(MONTH_YEAR), d.format(MONTH))
            Level.DAY -> listOfNotNull(near(d), if (d.year != today.year) d.format(DAY_YEAR) else null, d.format(DAY), d.dayOfMonth.toString())
        }
    }

    private fun exactOf(day: Int): String = exact.getOrPut(day) {
        val d = LocalDate.ofEpochDay(day.toLong())
        near(d) ?: d.format(if (d.year != today.year) WEEKDAY_YEAR else WEEKDAY)
    }

    private fun near(d: LocalDate) = when (d) {
        today -> "Today"
        today.minusDays(1) -> "Yesterday"
        else -> null
    }

    // ---- Drawing ----

    /** A row's top and foot as the list shows it now, without the gap under a group. */
    private fun child(row: Int): View? = list.getChildAt(row * columns - list.firstVisiblePosition)
    private fun footOf(c: View) = c.top + ((c as? PhotoCell)?.width ?: c.height)

    override fun onDraw(canvas: Canvas) {
        if (days.isEmpty() || list.childCount == 0) return
        val first = list.firstVisiblePosition / columns
        val last = (list.lastVisiblePosition / columns).coerceAtMost(days.lastIndex)
        if (first > last) return
        val pillAt = if (shown > 0f) placePill(first, last) else null
        hints(canvas, first, last)
        if (pillAt != null) {
            val tone = if (held) Glass.ACCENT else Glass.TAB_PILL
            sheen.drawLit(canvas, pill, pill.width() / 2, tone, (Color.alpha(tone) * shown).toInt())
            text.textSize = sp(PILL_SP)
            write(canvas, pillAt, pill.centerY() + text.measureText(pillAt) / 2, shown)
        }
    }

    private fun hints(canvas: Canvas, first: Int, last: Int) {
        text.textSize = sp(HINT_SP)
        var r = first
        while (r <= last) {
            val end = to[r].coerceAtMost(last)
            val c = child(r)
            val e = child(end)
            if (c == null || e == null) return
            val foot = footOf(e).toFloat()
            val all = (to[r] - from[r] + 1) * (footOf(c) - c.top).toFloat()
            val name = namesOf(days[r]).firstOrNull { text.measureText(it) <= all }
            if (name != null) {
                val l = text.measureText(name)
                // At its first row, or at the top while that is above; pushed out by the next date.
                val top = maxOf(c.top.toFloat(), 0f).coerceAtMost(foot - l)
                val seen = (1f + top / l).coerceIn(0f, 1f) * clearOfPill(top, top + l)
                if (seen > 0f) write(canvas, name, top + l, HINT_ALPHA * seen)
                // How far down it goes.
                val x = width / 2f
                val a = top + l + dp(7)
                if (foot - a > dp(10)) {
                    line.color = Color.WHITE
                    line.alpha = (255 * LINE_ALPHA).toInt()
                    line.strokeWidth = dp(1).toFloat()
                    if (shown <= 0f) canvas.drawLine(x, a, x, foot, line) else {
                        // Not through the pill.
                        val m = dp(5) * shown
                        if (pill.top - m > a) canvas.drawLine(x, a, x, minOf(foot, pill.top - m), line)
                        if (pill.bottom + m < foot) canvas.drawLine(x, maxOf(a, pill.bottom + m), x, foot, line)
                    }
                }
            }
            r = end + 1
        }
    }

    /** 1 = no nearer to the pill than a few dp; fading as it comes. */
    private fun clearOfPill(top: Float, bottom: Float): Float {
        if (shown <= 0f) return 1f
        val apart = maxOf(top - pill.bottom, pill.top - bottom)
        return 1f - shown * (1f - (apart / dp(14)).coerceIn(0f, 1f))
    }

    /** Sets [pill] as far down as the list is scrolled; the day of the row beside it (null: nothing to scroll). */
    private fun placePill(first: Int, last: Int): String? {
        if (!list.canScrollVertically(1) && !list.canScrollVertically(-1)) return null
        if (pillLength == 0f) {
            text.textSize = sp(PILL_SP)
            pillLength = days.distinct().maxOf { text.measureText(exactOf(it)) } + dp(20)
        }
        // Rows gone by, against all but the ones in view: 0 at the top, 1 at the foot.
        val (above, seen) = where()
        val rest = days.size - seen
        val p = if (rest > 0f) (above / rest).coerceIn(0f, 1f) else 0f
        val w = if (held) width.toFloat() else minOf(width.toFloat(), dp(18).toFloat())
        val room = (height - pillLength - dp(8)).coerceAtLeast(0f)
        // Under the finger while it's held: rows of several heights would let it run ahead or behind.
        val top = if (held) (heldY - grip).coerceIn(0f, room) else p * room
        pill.set((width - w) / 2, top, (width + w) / 2, top + pillLength)
        val beside = (first..last).firstOrNull { r -> (child(r)?.bottom ?: 0) >= pill.centerY() } ?: last
        return exactOf(days[beside])
    }

    /** [s] reading upwards, its first letter at [bottom]. */
    private fun write(canvas: Canvas, s: String, bottom: Float, alpha: Float) {
        text.color = Glass.TEXT
        text.alpha = (255 * alpha).toInt()
        canvas.save()
        canvas.translate(width / 2f, bottom)
        canvas.rotate(-90f)
        canvas.drawText(s, 0f, -(text.ascent() + text.descent()) / 2, text)
        canvas.restore()
    }

    private fun sp(v: Float) = v * resources.displayMetrics.scaledDensity

    companion object {
        /** The rail's width. */
        const val WIDTH_DP = 20
        private const val HINT_SP = 11f
        private const val PILL_SP = 11.5f
        private const val HINT_ALPHA = 0.62f
        private const val LINE_ALPHA = 0.14f
        /** The pill stays this long after the list has come to rest. */
        private const val LINGER_MS = 700L
        // (As the rows' details write dates: 21 Dec.)
        private val DAY = DateTimeFormatter.ofPattern("d MMM", Locale.getDefault())
        private val DAY_YEAR = DateTimeFormatter.ofPattern("d MMM yyyy", Locale.getDefault())
        private val WEEKDAY = DateTimeFormatter.ofPattern("EEE d MMM", Locale.getDefault())
        private val WEEKDAY_YEAR = DateTimeFormatter.ofPattern("EEE d MMM yyyy", Locale.getDefault())
        private val MONTH = DateTimeFormatter.ofPattern("MMM", Locale.getDefault())
        private val MONTH_YEAR = DateTimeFormatter.ofPattern("MMM yyyy", Locale.getDefault())

        /** The day (since 1970, here) of a time in seconds. */
        fun dayOf(seconds: Long, zone: ZoneId = ZoneId.systemDefault()): Int =
            Instant.ofEpochSecond(seconds).atZone(zone).toLocalDate().toEpochDay().toInt()

        /** The same number for days of the same [level]. */
        fun key(day: Int, level: Level): Int = when (level) {
            Level.DAY -> day
            Level.MONTH -> LocalDate.ofEpochDay(day.toLong()).let { it.year * 12 + it.monthValue }
            Level.YEAR -> LocalDate.ofEpochDay(day.toLong()).year
        }
    }
}
