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

/**
 * The dates of a list or grid, written up its left margin (owner, 2026-12-21: "text vertically
 * written on the left for date hints… on the black part"): each day, month or year ([Level])
 * beside its first row, staying in view while its rows scroll past. While the list is scrolled, a
 * pill beside them says the very day of the row it stands at; it goes down the margin as far as
 * one has come through the list.
 *
 * It lies left of [list] (same height), takes no touches, and is the list's scroll listener.
 */
internal class DateRail(context: Context, private val list: AbsListView) : View(context) {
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
            sheen.drawLit(canvas, pill, pill.width() / 2, Glass.TAB_PILL, (Color.alpha(Glass.TAB_PILL) * shown).toInt())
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
        var above = first.toFloat()
        var seen = 0f
        for (r in first..last) {
            val c = child(r) ?: break
            val h = c.height.coerceAtLeast(1).toFloat()
            above += (-c.top / h).coerceIn(0f, 1f)
            seen += (minOf(c.bottom, height) - maxOf(c.top, 0)).coerceAtLeast(0) / h
        }
        val rest = days.size - seen
        val p = if (rest > 0f) (above / rest).coerceIn(0f, 1f) else 0f
        val w = minOf(width.toFloat(), dp(18).toFloat())
        val room = (height - pillLength - dp(8)).coerceAtLeast(0f)
        pill.set((width - w) / 2, p * room, (width + w) / 2, p * room + pillLength)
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
