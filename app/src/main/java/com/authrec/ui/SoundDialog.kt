package com.authrec.ui

import android.app.Activity
import android.app.Dialog
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Shader
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.StateListDrawable
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import com.authrec.record.Sound
import com.authrec.record.SoundChoice
import com.authrec.record.SoundMonitor
import kotlin.concurrent.thread

/**
 * Which microphone and which of the phone's audio sources a clip's sound comes from (fork, 2026-12-23): every source is tried as this opens and says what it gave; microphones
 * come and go as they're plugged in; the level shown is that of the choice as it would be recorded.
 */
internal object SoundDialog {
    fun show(activity: Activity, kit: UiKit, turn: Int, current: () -> SoundChoice, pick: (SoundChoice) -> Unit): Dialog {
        val main = Handler(Looper.getMainLooper())
        var open = true
        var scanning = false
        var scanned: String? = "" // the microphone the results are of ("": none yet)
        val found = HashMap<Int, Sound.Found>()
        val meter = SoundMeter(activity)
        val from = kit.label("", 11f, dim = true)
        val monitor = SoundMonitor(activity) { l, r, name ->
            meter.set(l, r)
            from.text = "Listening to: $name"
        }
        val mics = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
        val sources = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }

        val timing = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
        var timed: List<String>? = null // the microphones [timing] has sliders for

        fun heading(t: String) = kit.label(t, 12f, dim = true).apply {
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            setPadding(activity.dp(10), activity.dp(14), 0, activity.dp(4))
        }
        fun option(name: String, about: String, chosen: Boolean, usable: Boolean, onClick: () -> Unit) = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(activity.dp(10), activity.dp(7), activity.dp(10), activity.dp(7))
            background = StateListDrawable().apply {
                addState(intArrayOf(android.R.attr.state_pressed), GradientDrawable().apply { setColor(Glass.PRESSED); cornerRadius = activity.dp(12).toFloat() })
                addState(intArrayOf(), if (chosen) GradientDrawable().apply { setColor(Glass.TRACK); cornerRadius = activity.dp(12).toFloat() } else ColorDrawable(Color.TRANSPARENT))
            }
            addView(LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                addView(kit.label(name, 14f).apply { if (chosen) setTextColor(Glass.ACCENT) })
                if (about.isNotEmpty()) addView(kit.label(about, 11f, dim = true))
            }, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            addView(kit.label(if (chosen) "✓" else "", 16f).apply { setTextColor(Glass.ACCENT) }, LinearLayout.LayoutParams(activity.dp(24), WRAP_CONTENT))
            alpha = if (usable) 1f else 0.4f
            isEnabled = usable
            contentDescription = "$name. $about" + if (chosen) ". Chosen" else ""
            setOnClickListener { onClick() }
        }

        /** An external microphone's own delay: a slider, and a millisecond at a time. */
        fun delayRow(d: AudioDeviceInfo) = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(activity.dp(10), activity.dp(3), activity.dp(4), activity.dp(3))
            val value = kit.label("", 13f)
            val bar = kit.seekBar(Sound.MOST_LATER + Sound.MOST_EARLIER, 0, neutral = Sound.MOST_LATER)
            fun show() {
                val ms = current().earlierBy(d)
                value.text = "${Sound.nameOf(d)}:  " + if (ms > 0) "$ms ms earlier" else if (ms < 0) "${-ms} ms later" else "0 ms"
                if (bar.progress != ms + Sound.MOST_LATER) bar.progress = ms + Sound.MOST_LATER
            }
            fun set(ms: Int) {
                pick(current().let { it.copy(earlier = it.earlier + (Sound.keyOf(d) to ms.coerceIn(-Sound.MOST_LATER, Sound.MOST_EARLIER))) })
                show()
            }
            bar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar, p: Int, fromUser: Boolean) { if (fromUser) set(p - Sound.MOST_LATER) }
                override fun onStartTrackingTouch(sb: SeekBar) = Unit
                override fun onStopTrackingTouch(sb: SeekBar) = Unit
            })
            addView(value)
            addView(LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                addView(kit.button("−") { set(current().earlierBy(d) - 1) }.apply { contentDescription = "One millisecond later" })
                addView(bar, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
                addView(kit.button("+") { set(current().earlierBy(d) + 1) }.apply { contentDescription = "One millisecond earlier" })
            }, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = activity.dp(4) })
            show()
        }

        lateinit var refresh: () -> Unit
        fun choose(c: SoundChoice) {
            val other = c.device != current().device
            pick(c)
            refresh()
            if (!scanning && !other) monitor.start(c)
        }
        fun scan() {
            if (scanning || !open) return
            scanning = true
            val device = current().device
            found.clear()
            refresh()
            from.text = "Trying the sources…"
            meter.set(-96f, -96f)
            thread(name = "sound scan") {
                monitor.stopNow()
                Sound.scan(activity, device, { open }) { f -> main.post { if (open) { found[f.source.id] = f; refresh() } } }
                main.post {
                    scanning = false
                    scanned = device
                    if (!open) return@post
                    refresh()
                    if (current().device != device) scan() else monitor.start(current())
                }
            }
        }
        refresh = {
            val c = current()
            val inputs = Sound.inputs(activity)
            mics.removeAllViews()
            mics.addView(option("Automatic", "Android chooses", c.device == null, true) { choose(current().copy(device = null)) })
            for (d in inputs) {
                val key = Sound.keyOf(d)
                mics.addView(option(Sound.nameOf(d), Sound.aboutOf(d), key == c.device, true) { choose(current().copy(device = key)) })
            }
            if (c.device != null && inputs.none { Sound.keyOf(it) == c.device }) {
                mics.addView(option(Sound.nameOfKey(c.device), "Not connected: Automatic until it's back", true, true) { })
            }
            // (Only made anew for other microphones: one may be under a finger.)
            val late = inputs.filter { Sound.external(it) && (c.device == null || c.device == Sound.keyOf(it)) }
            if (late.map { Sound.keyOf(it) } != timed) {
                timed = late.map { Sound.keyOf(it) }
                timing.removeAllViews()
                if (late.isNotEmpty()) {
                    timing.addView(heading("DELAY OF THE MICROPHONE"))
                    late.forEach { timing.addView(delayRow(it)) }
                    timing.addView(kit.label("If the sound comes after the picture, move it earlier. To check: film a clap. Kept for each microphone.", 11f, dim = true)
                        .apply { setPadding(activity.dp(10), activity.dp(4), 0, activity.dp(4)) })
                }
            }
            sources.removeAllViews()
            for (s in Sound.SOURCES) {
                val f = found[s.id]
                val got = when {
                    f == null -> if (scanning) "\nWaiting…" else ""
                    !f.works -> "\nNot on this phone, or not with this microphone"
                    else -> "\n" + listOfNotNull(if (f.stereo) "Stereo" else "Mono", f.level?.let { "%.0f dB in this room".format(it) } ?: "Silent",
                        f.effects.takeIf { it.isNotEmpty() }?.joinToString(", ")).joinToString(" · ")
                }
                sources.addView(option(s.name, s.about + got, s.id == c.source, f == null || f.works) { choose(current().copy(source = s.id)) })
            }
            // Another microphone: what the sources give is another matter.
            if (open && !scanning && scanned != c.device) scan()
        }

        fun <T> setting(label: String, options: List<Pair<String, T>>, now: () -> T, set: (T) -> Unit): View {
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(activity.dp(10), activity.dp(3), activity.dp(4), activity.dp(3))
            }
            lateinit var mark: (Int) -> Unit
            val (track, m) = kit.track(options.map { it.first }) { i -> set(options[i].second); mark(i) }
            mark = m
            row.addView(kit.label(label, 13f), LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            row.addView(track)
            m(options.indexOfFirst { it.second == now() })
            return row
        }

        val content = ScrollView(activity).apply {
            addView(LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(activity.dp(14), activity.dp(18), activity.dp(14), activity.dp(4))
                addView(kit.label("Microphone", 18f).apply {
                    typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                    setPadding(activity.dp(10), 0, 0, activity.dp(10))
                })
                addView(meter, LinearLayout.LayoutParams(MATCH_PARENT, activity.dp(22)).apply { marginStart = activity.dp(10); marginEnd = activity.dp(10) })
                addView(from.apply { setPadding(activity.dp(10), activity.dp(4), 0, 0) })
                addView(heading("CONNECTED"))
                addView(mics)
                addView(timing)
                addView(heading("PROCESSING BY THE PHONE"))
                addView(sources)
                addView(heading("IN THE APP"))
                addView(setting("Level", listOf("−6 dB" to -6, "0" to 0, "+6" to 6, "+12" to 12), { current().gainDb }) { choose(current().copy(gainDb = it)) })
                addView(setting("Low cut", listOf("Off" to 0, "80 Hz" to 80, "150 Hz" to 150), { current().lowCutHz }) { choose(current().copy(lowCutHz = it)) })
                addView(setting("Channels", listOf("Stereo" to false, "Mono" to true), { current().mono }) { choose(current().copy(mono = it)) })
                addView(kit.label("Low cut takes out wind and handling rumble.", 11f, dim = true).apply { setPadding(activity.dp(10), activity.dp(4), 0, activity.dp(4)) })
            })
        }
        val manager = activity.getSystemService(AudioManager::class.java)
        val plugged = object : AudioDeviceCallback() {
            override fun onAudioDevicesAdded(added: Array<out AudioDeviceInfo>) = change(added)
            override fun onAudioDevicesRemoved(removed: Array<out AudioDeviceInfo>) = change(removed)
            private var first = true
            private fun change(which: Array<out AudioDeviceInfo>) {
                // (Called at once with all there are.)
                if (first) { first = false; return }
                if (!open || which.none { it.isSource }) return
                refresh()
                // The chosen one came or went: listen to what counts now.
                if (!scanning && which.any { Sound.keyOf(it) == current().device }) { scanned = ""; refresh() }
            }
        }
        val dialog = GlassDialog.show(activity, kit, content, listOf(
            GlassDialog.Action("Done", main = true)), turn)
        manager.registerAudioDeviceCallback(plugged, main)
        dialog.setOnDismissListener {
            open = false
            manager.unregisterAudioDeviceCallback(plugged)
            monitor.stop()
        }
        refresh()
        return dialog
    }
}

/** Two bars, left and right: −60 dB to full, with the loudest of the last moment. */
internal class SoundMeter(context: Context) : View(context) {
    private val now = floatArrayOf(-96f, -96f)
    private val held = floatArrayOf(-96f, -96f)
    private val back = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Glass.TRACK }
    private val bar = Paint(Paint.ANTI_ALIAS_FLAG)
    private val mark = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }

    fun set(l: Float, r: Float) {
        for ((i, v) in floatArrayOf(l, r).withIndex()) {
            now[i] = maxOf(v, now[i] - 3f)
            held[i] = maxOf(v, held[i] - 0.8f)
        }
        invalidate()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        bar.shader = LinearGradient(0f, 0f, w.toFloat(), 0f, intArrayOf(0xFF3DDC84.toInt(), 0xFF3DDC84.toInt(), 0xFFFFB300.toInt(), 0xFFFF453A.toInt()),
            floatArrayOf(0f, 0.75f, 0.9f, 1f), Shader.TileMode.CLAMP)
    }

    override fun onDraw(c: Canvas) {
        val gap = height * 0.18f
        val h = (height - gap) / 2
        for (i in 0..1) {
            val y = i * (h + gap)
            c.drawRoundRect(0f, y, width.toFloat(), y + h, h / 2, h / 2, back)
            val x = share(now[i]) * width
            if (x > h) c.drawRoundRect(0f, y, x, y + h, h / 2, h / 2, bar)
            val m = share(held[i]) * width
            if (m > h) c.drawRect(m - 3f, y, m, y + h, mark)
        }
    }
    private fun share(db: Float) = ((db + 60f) / 60f).coerceIn(0f, 1f)
}
