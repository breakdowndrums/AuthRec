package com.authrec.record

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.Handler
import android.os.Looper
import com.authrec.EventLog
import kotlin.concurrent.thread
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/** Where a clip's sound comes from and what is done to it (Settings → Video → Microphone). */
data class SoundChoice(
    /** MediaRecorder.AudioSource.*: what the phone does to it before the app gets it. */
    val source: Int = MediaRecorder.AudioSource.CAMCORDER,
    /** [Sound.keyOf] the microphone; null: Android's choice. */
    val device: String? = null,
    val gainDb: Int = 0,
    /** Everything below is taken out (wind, handling, rumble); 0: nothing. */
    val lowCutHz: Int = 0,
    val mono: Boolean = false,
    /** How much too late an external microphone's sound comes, ms, by [Sound.keyOf]; it is recorded that much earlier ([earlierBy]). */
    val earlier: Map<String, Int> = emptyMap(),
) {
    /** 0 for the phone's own microphones: Android knows when they heard what they heard. */
    fun earlierBy(d: AudioDeviceInfo?): Int = if (d == null || !Sound.external(d)) 0
        // (A RØDE Wireless PRO on the X14: about 15 ms, 2026-12-23.)
        else earlier[Sound.keyOf(d)] ?: if (d.productName?.contains("Wireless PRO", ignoreCase = true) == true) 15 else 0
}

/** The phone's audio sources and microphones, plugged in and wireless ones too. */
internal object Sound {
    const val RATE = 48_000

    class Source(val id: Int, val name: String, val about: String)
    val SOURCES = listOf(
        Source(MediaRecorder.AudioSource.CAMCORDER, "Camcorder", "Tuned by the phone's maker for video"),
        Source(MediaRecorder.AudioSource.UNPROCESSED, "Unprocessed", "The microphones as they are: no noise reduction, no automatic level"),
        Source(MediaRecorder.AudioSource.VOICE_RECOGNITION, "Lightly processed", "Even level, made for speech recognition"),
        Source(MediaRecorder.AudioSource.MIC, "Standard", "The phone's usual processing"),
        Source(MediaRecorder.AudioSource.VOICE_PERFORMANCE, "Live performance", "For singing and instruments, with little delay"),
        Source(MediaRecorder.AudioSource.VOICE_COMMUNICATION, "Voice call", "Strong noise and echo reduction: speech only"),
    )
    fun nameOf(source: Int) = SOURCES.firstOrNull { it.id == source }?.name ?: "Source $source"

    private val WIRELESS = setOf(AudioDeviceInfo.TYPE_BLUETOOTH_SCO, AudioDeviceInfo.TYPE_BLE_HEADSET)
    private val INPUTS = WIRELESS + setOf(AudioDeviceInfo.TYPE_BUILTIN_MIC, AudioDeviceInfo.TYPE_WIRED_HEADSET, AudioDeviceInfo.TYPE_USB_DEVICE,
        AudioDeviceInfo.TYPE_USB_HEADSET, AudioDeviceInfo.TYPE_USB_ACCESSORY, AudioDeviceInfo.TYPE_LINE_ANALOG, AudioDeviceInfo.TYPE_LINE_DIGITAL,
        AudioDeviceInfo.TYPE_AUX_LINE, AudioDeviceInfo.TYPE_DOCK, AudioDeviceInfo.TYPE_HDMI)

    private fun manager(context: Context) = context.applicationContext.getSystemService(AudioManager::class.java)

    /** The microphones there are now, the phone's own first. */
    fun inputs(context: Context): List<AudioDeviceInfo> = manager(context).getDevices(AudioManager.GET_DEVICES_INPUTS)
        .filter { it.type in INPUTS }.distinctBy { keyOf(it) }.sortedBy { if (it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC) 0 else 1 }

    /** The same for the same microphone the next time it's plugged in (its id isn't). */
    fun keyOf(d: AudioDeviceInfo) = "${d.type}|${if (d.type == AudioDeviceInfo.TYPE_BUILTIN_MIC) "" else d.productName}|${if (d.type in WIRELESS || d.type == AudioDeviceInfo.TYPE_BUILTIN_MIC) d.address else ""}"
    fun external(d: AudioDeviceInfo) = d.type != AudioDeviceInfo.TYPE_BUILTIN_MIC
    /** [SoundChoice.earlier]'s limits: Bluetooth can take a quarter of a second. */
    const val MOST_LATER = 50
    const val MOST_EARLIER = 250
    /** What [key]'s microphone was called, for when it isn't there. */
    fun nameOfKey(key: String) = key.split("|").getOrNull(1)?.ifEmpty { null } ?: "Phone"

    fun nameOf(d: AudioDeviceInfo): String {
        val name = d.productName?.toString().orEmpty()
        return when (d.type) {
            AudioDeviceInfo.TYPE_BUILTIN_MIC -> when (d.address.lowercase()) {
                "", "bottom" -> "Phone"
                "back" -> "Phone, back"
                else -> "Phone, ${d.address}"
            }
            AudioDeviceInfo.TYPE_WIRED_HEADSET -> "Headset (cable)"
            in WIRELESS -> name.ifEmpty { "Bluetooth" }
            else -> name.ifEmpty { "USB" }
        }
    }
    fun aboutOf(d: AudioDeviceInfo): String {
        val kind = when (d.type) {
            AudioDeviceInfo.TYPE_BUILTIN_MIC -> "Built in"
            AudioDeviceInfo.TYPE_WIRED_HEADSET -> "Headset socket"
            AudioDeviceInfo.TYPE_BLUETOOTH_SCO -> "Bluetooth, telephone quality"
            AudioDeviceInfo.TYPE_BLE_HEADSET -> "Bluetooth LE"
            AudioDeviceInfo.TYPE_USB_DEVICE, AudioDeviceInfo.TYPE_USB_HEADSET, AudioDeviceInfo.TYPE_USB_ACCESSORY -> "USB"
            else -> "Line in"
        }
        val rate = d.sampleRates.maxOrNull()?.let { ", up to %.0f kHz".format(it / 1000f) } ?: ""
        val ch = d.channelCounts.maxOrNull()?.let { if (it == 1) ", mono" else if (it == 2) ", stereo" else ", $it channels" } ?: ""
        return kind + ch + rate
    }

    /** An opened microphone: 16 bit at [RATE]. */
    class Open(val record: AudioRecord, val channels: Int, private val context: Context, private val wireless: Boolean) {
        fun release() {
            runCatching { record.stop() }
            record.release()
            if (wireless) runCatching { manager(context).clearCommunicationDevice() }
        }
        /** What it really records from (known once it runs). */
        fun from(): String = record.routedDevice?.let { nameOf(it) } ?: "?"
    }

    /** Opens what [c] says; throws where this phone hasn't got it. Needs RECORD_AUDIO. */
    @SuppressLint("MissingPermission")
    fun open(context: Context, c: SoundChoice): Open {
        val device = c.device?.let { key -> inputs(context).firstOrNull { keyOf(it) == key } }
        var why: Throwable? = null
        for (channels in listOf(2, 1)) {
            val mask = if (channels == 2) AudioFormat.CHANNEL_IN_STEREO else AudioFormat.CHANNEL_IN_MONO
            val least = AudioRecord.getMinBufferSize(RATE, mask, AudioFormat.ENCODING_PCM_16BIT)
            if (least <= 0) continue
            try {
                val r = AudioRecord.Builder().setAudioSource(c.source)
                    .setAudioFormat(AudioFormat.Builder().setSampleRate(RATE).setChannelMask(mask).setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
                    .setBufferSizeInBytes(least * 4).build()
                if (r.state != AudioRecord.STATE_INITIALIZED) { r.release(); continue }
                var wireless = false
                if (device != null) {
                    r.preferredDevice = device
                    // A Bluetooth microphone is only on while its call channel is.
                    if (device.type in WIRELESS) manager(context).let { m ->
                        wireless = m.availableCommunicationDevices.firstOrNull { it.type == device.type }?.let { m.setCommunicationDevice(it) } == true
                    }
                }
                return Open(r, channels, context, wireless)
            } catch (e: Exception) { why = e }
        }
        throw IllegalStateException("${nameOf(c.source)} doesn't open${why?.message?.let { ": $it" } ?: ""}")
    }

    /** [c] as it's to be used now: what is chosen but not there falls back, so a clip never lacks its sound. */
    fun openOrUsual(context: Context, c: SoundChoice): Open = runCatching { open(context, c) }.getOrElse {
        EventLog.log("Sound: ${it.message}; the camcorder source instead")
        open(context, SoundChoice())
    }

    // ---- The scan ----

    /** What a source gave in half a second. [level]: dBFS, null: nothing at all. */
    class Found(val source: Source, val works: Boolean, val why: String, val level: Float?, val stereo: Boolean, val effects: List<String>)

    /** Tries every source with [device]'s microphone, one after the other; blocks (about half a second each). [keepOn]: false ends it early. */
    fun scan(context: Context, device: String?, keepOn: () -> Boolean, onEach: (Found) -> Unit) {
        val plain = manager(context).getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED)?.toBoolean() == true
        EventLog.log("Sound scan with ${device?.let { nameOfKey(it) } ?: "Android's choice"}; microphones: " +
            inputs(context).joinToString("; ") { "${nameOf(it)} (${aboutOf(it)}, address '${it.address}')" } + "; unprocessed sound " + if (plain) "supported" else "not promised")
        for (s in SOURCES) {
            if (!keepOn()) return
            val f = runCatching { listen(context, s, device) }.getOrElse { Found(s, false, it.message ?: "doesn't open", null, false, emptyList()) }
            EventLog.log("Sound scan: ${s.name}: " + if (f.works) "${f.level?.let { "%.0f dB".format(it) } ?: "silence"}, ${if (f.stereo) "two" else "one"} channel(s), " +
                "effects ${f.effects.joinToString("/").ifEmpty { "none reported" }}, ${f.why}" else f.why)
            onEach(f)
        }
    }

    private fun listen(context: Context, s: Source, device: String?): Found {
        val o = open(context, SoundChoice(s.id, device))
        try {
            o.record.startRecording()
            check(o.record.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "doesn't start" }
            val buf = ShortArray(RATE / 20 * o.channels)
            var sum = 0.0
            var apart = 0.0
            var n = 0L
            for (k in 0 until 10) {
                val got = o.record.read(buf, 0, buf.size)
                check(got >= 0) { "doesn't deliver ($got)" }
                if (k < 4) continue // settling
                var i = 0
                while (i + o.channels <= got) {
                    val l = buf[i].toDouble()
                    val r = buf[i + o.channels - 1].toDouble()
                    sum += (l * l + r * r) / 2
                    apart += (l - r) * (l - r)
                    n++
                    i += o.channels
                }
            }
            val rms = if (n > 0) sqrt(sum / n) else 0.0
            val effects = runCatching { o.record.activeRecordingConfiguration?.effects?.map { it.name } }.getOrNull().orEmpty()
            val mics = runCatching { o.record.activeMicrophones.joinToString("+") { it.description } }.getOrDefault("")
            return Found(s, true, "from ${o.from()}, microphones ${mics.ifEmpty { "not named" }}", if (rms < 0.5) null else (20 * log10(rms / 32768)).toFloat(),
                o.channels == 2 && n > 0 && sqrt(apart / n) > rms * 0.02, effects)
        } finally { o.release() }
    }
}

/** Level, low cut and mono on 16-bit sound, in place. With none of them it isn't touched. */
internal class SoundShape(private val c: SoundChoice, private val channels: Int) {
    private val gain = 10.0.pow(c.gainDb / 20.0)
    val idle = c.gainDb == 0 && c.lowCutHz == 0 && !(c.mono && channels == 2)
    // A second-order high-pass (12 dB an octave).
    private val b0: Double
    private val b1: Double
    private val a1: Double
    private val a2: Double
    private val x1 = DoubleArray(2)
    private val x2 = DoubleArray(2)
    private val y1 = DoubleArray(2)
    private val y2 = DoubleArray(2)

    init {
        val w = 2 * PI * c.lowCutHz.coerceAtLeast(1) / Sound.RATE
        val alpha = sin(w) / sqrt(2.0)
        val a0 = 1 + alpha
        b0 = (1 + cos(w)) / 2 / a0
        b1 = -(1 + cos(w)) / a0
        a1 = -2 * cos(w) / a0
        a2 = (1 - alpha) / a0
    }

    private fun one(v: Double, ch: Int): Double {
        var x = v
        if (c.lowCutHz > 0) {
            val y = b0 * x + b1 * x1[ch] + b0 * x2[ch] - a1 * y1[ch] - a2 * y2[ch]
            x2[ch] = x1[ch]; x1[ch] = x
            y2[ch] = y1[ch]; y1[ch] = y
            x = y
        }
        x *= gain
        // Raised, loud peaks bend instead of clipping.
        val m = abs(x)
        return if (c.gainDb > 0 && m > KNEE) (KNEE + (1 - KNEE) * tanh((m - KNEE) / (1 - KNEE))) * (if (x < 0) -1 else 1) else x
    }

    /** [n] bytes, little-endian. */
    fun apply(d: ByteArray, n: Int) {
        if (idle) return
        val frame = 2 * channels
        var i = 0
        while (i + frame <= n) {
            fun at(k: Int) = ((d[i + 2 * k].toInt() and 255) or (d[i + 2 * k + 1].toInt() shl 8)) / 32768.0
            var l = at(0)
            var r = if (channels == 2) at(1) else l
            if (c.mono && channels == 2) { l = (l + r) / 2; r = l }
            for (k in 0 until channels) {
                val v = Math.round(one(if (k == 0) l else r, k) * 32768).toInt().coerceIn(-32768, 32767)
                d[i + 2 * k] = v.toByte()
                d[i + 2 * k + 1] = (v shr 8).toByte()
            }
            i += frame
        }
    }

    private companion object { const val KNEE = 0.8 }
}

/** The level of a [SoundChoice] while it's being chosen: [onLevel] on the main thread, some 20 times a second, dBFS peaks left and right, and what it records from. */
internal class SoundMonitor(private val context: Context, private val onLevel: (Float, Float, String) -> Unit) {
    private val main = Handler(Looper.getMainLooper())
    @Volatile private var run = 0
    private var last: Thread? = null

    fun start(c: SoundChoice) {
        val mine = ++run
        val before = last
        last = thread(name = "sound level") {
            before?.join(1500)
            if (run != mine) return@thread
            runCatching {
                val o = Sound.openOrUsual(context, c)
                try {
                    val shape = SoundShape(c, o.channels)
                    o.record.startRecording()
                    val buf = ByteArray(Sound.RATE / 20 * 2 * o.channels)
                    while (run == mine) {
                        val n = o.record.read(buf, 0, buf.size)
                        if (n <= 0) { Thread.sleep(20); continue }
                        shape.apply(buf, n)
                        val peak = IntArray(2)
                        var i = 0
                        while (i + 2 * o.channels <= n) {
                            for (k in 0 until o.channels) peak[k] = maxOf(peak[k], abs((buf[i + 2 * k].toInt() and 255) or (buf[i + 2 * k + 1].toInt() shl 8)))
                            i += 2 * o.channels
                        }
                        if (o.channels == 1) peak[1] = peak[0]
                        fun db(v: Int) = if (v < 1) -96f else (20 * log10(v / 32768.0)).toFloat()
                        val from = o.from()
                        main.post { if (run == mine) onLevel(db(peak[0]), db(peak[1]), from) }
                    }
                } finally { o.release() }
            }.onFailure { EventLog.log("The sound level can't be shown", it) }
        }
    }

    fun stop() { run++ }
    /** Stops, and waits until the microphone is free. */
    fun stopNow() { run++; last?.join(800) }
}
