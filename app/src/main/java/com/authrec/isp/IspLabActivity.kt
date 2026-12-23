package com.authrec.isp

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.os.BatteryManager
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.TextView
import com.authrec.EventLog
import com.authrec.camera.Lens
import com.authrec.color.CubeLut
import com.authrec.color.LogProfile
import com.authrec.color.Look
import com.authrec.color.Looks
import com.authrec.record.RecordConfig
import com.authrec.record.Recorder
import com.authrec.record.VideoCodec
import org.json.JSONArray
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * The ISP source, as a prototype behind adb (feedback item 110): the camera's own 10-bit HLG
 * video stream with the app's log and look on top, instead of developing RAW on the GPU. Its own
 * screen so nothing of the RAW path changes: a viewfinder, recording through the app's Recorder
 * into Movies/AuthRec, and probe runs that save what the ISP delivers under each setting.
 *
 * It reads the app's settings (log profile, look, strength, eDR, bitrate, audio) and writes none.
 *
 * adb shell am start -n com.authrec/.isp.IspLabActivity [extras], all optional:
 *   lens = "0" | "3" | "4" | "5/4" | "5" (open id, or open/physical; default 0), zoom = ratio
 *     (`--ef`; default: the lens scan's for that route, else 1),
 *   size = "3840x2160" (default: the largest 16:9 up to 4096 wide), fps = 24|25|30 (`--ei`),
 *   nr / edge / tonemap / stab = Camera2 mode numbers (`--ei`; unset = the record template's),
 *   hlg = false (`--ez`: the 8-bit stream), ev = AE compensation steps (`--ei`),
 *   gain = stops on the HLG → log scale (`--ef`), profile = APPLE_LOG | SLOG3 | LOGC3,
 *   view = a look's label as the app lists it, or "Log"; look = false (`--ez`: viewfinder shows the log),
 *   y2y = false (`--ez`: the driver's Y'CbCr → RGB instead of ours), range = full | limited,
 *   cmd = rec (with secs = clip length, `--ei`, default 10; bake = true `--ez` records the look;
 *     bitrate = Mbps `--ei`; codec = HEVC_10 | HEVC_8 | AVC_8; curve = gamma `--ef` with tonemap 0; audio = false `--ez`) |
 *     probe (with set = sizes | modes | natural | one; cx, cy = where the saved crop sits, 0..1 `--ef`; crop = its side,
 *     count = frames, thumb = the whole frame's width, all `--ei`),
 *   vendor = "tag.name=i:4;other.tag=b:0" (vendor tags, IspModes.vendor), aberration (`--ei`), aelock / awblock (`--ez`).
 * Every `am start` pauses and resumes the activity (the camera reopens), so a recording is timed
 * by `secs`, not stopped by a second command. Results: logcat tag AuthRec, lines "ISPLAB …".
 */
class IspLabActivity : Activity() {

    private val main = Handler(Looper.getMainLooper())
    private val cameraThread = HandlerThread("isp-camera").apply { start() }
    private val cameraHandler = Handler(cameraThread.looper)
    private val prefs by lazy { getSharedPreferences("authrec", MODE_PRIVATE) }

    private lateinit var info: TextView
    private var holder: Triple<SurfaceHolder, Int, Int>? = null
    private var camera: IspCamera? = null
    private var renderer: IspRenderer? = null
    private var resumed = false

    // What the intent asked for.
    private var lensSpec = "0"
    private var zoomAsked = Float.NaN
    private var sizeAsked: Size? = null
    private var modes = IspModes()
    private var gainEv = 0f
    private var profile = LogProfile.SLOG3
    private var viewLabel: String? = null
    private var showLook = true
    private var wantY2y = true
    private var fullRange: Boolean? = null
    private var command: String? = null
    private var recSecs = 10
    private var recBake = false
    private var recBitrate = 0
    private var recCodec = VideoCodec.HEVC_10
    private var recAudio: Boolean? = null
    private var probeSet = "one"
    private var cropX = 0.5f
    private var cropY = 0.5f
    private var cropSize = 512
    private var grabCount = 8
    private var thumbWidth = 960

    private var recorder: Recorder? = null
    private var recStartMs = 0L
    private var lastStats: IspRenderer.Stats? = null
    private var status = ""

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        EventLog.init(this) // this screen is usually the first one its process starts (adb)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val surfaceView = SurfaceView(this)
        surfaceView.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(h: SurfaceHolder) = Unit
            override fun surfaceChanged(h: SurfaceHolder, format: Int, width: Int, height: Int) {
                holder = Triple(h, width, height)
                attach()
            }

            override fun surfaceDestroyed(h: SurfaceHolder) {
                holder = null
                renderer?.detachSurface()
            }
        })
        info = TextView(this).apply {
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setTextColor(Color.WHITE)
            setShadowLayer(4f, 0f, 0f, Color.BLACK)
            setPadding(24, 16, 24, 16)
        }
        setContentView(FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            addView(surfaceView, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            addView(info, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.START))
        })
        readIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        readIntent(intent)
    }

    private fun readIntent(intent: Intent?) {
        val x = intent?.extras ?: Bundle()
        lensSpec = x.getString("lens") ?: "0"
        zoomAsked = if (x.containsKey("zoom")) x.getFloat("zoom") else Float.NaN
        sizeAsked = x.getString("size")?.split("x")?.takeIf { it.size == 2 }?.let { Size(it[0].toInt(), it[1].toInt()) }
        fun mode(key: String) = if (x.containsKey(key)) x.getInt(key) else null
        modes = IspModes(fps = x.getInt("fps", prefs.getInt("fps", 30)), noiseReduction = mode("nr"), edge = mode("edge"),
            tonemap = mode("tonemap"), stabilization = mode("stab"), evSteps = x.getInt("ev", 0), hlg = x.getBoolean("hlg", true), curveGamma = x.getFloat("curve", 1f),
            aberration = mode("aberration"), aeLock = x.getBoolean("aelock", false), awbLock = x.getBoolean("awblock", false),
            vendor = x.getString("vendor")?.split(';')?.filter { '=' in it }?.associate { it.substringBefore('=').trim() to it.substringAfter('=').trim() } ?: emptyMap())
        cropX = x.getFloat("cx", 0.5f)
        cropY = x.getFloat("cy", 0.5f)
        cropSize = x.getInt("crop", 512)
        grabCount = x.getInt("count", 8)
        thumbWidth = x.getInt("thumb", 960)
        gainEv = x.getFloat("gain", 0f)
        profile = runCatching { LogProfile.valueOf(x.getString("profile") ?: prefs.getString("profile", null) ?: "SLOG3") }.getOrDefault(LogProfile.SLOG3)
        viewLabel = x.getString("view") ?: prefs.getString("view", null)
        showLook = x.getBoolean("look", true)
        wantY2y = x.getBoolean("y2y", true)
        fullRange = when (x.getString("range")) { "full" -> true; "limited" -> false; else -> null }
        command = x.getString("cmd")
        recSecs = x.getInt("secs", 10)
        recBake = x.getBoolean("bake", false)
        recBitrate = x.getInt("bitrate", 0)
        recCodec = x.getString("codec")?.let { c -> VideoCodec.entries.firstOrNull { it.name == c } } ?: VideoCodec.HEVC_10
        recAudio = if (x.containsKey("audio")) x.getBoolean("audio") else null
        probeSet = x.getString("set") ?: "one"
    }

    override fun onResume() {
        super.onResume()
        resumed = true
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            say("no camera permission (open AuthRec once first)")
            return
        }
        when (command) {
            "probe" -> startProbe()
            else -> {
                start(lensSpec, sizeAsked, modes)
                if (command == "rec") main.postDelayed(recWhenStreaming, 300)
            }
        }
        command = null // a rotation or a return to the screen doesn't run it again
        main.postDelayed(tick, 1000)
    }

    override fun onPause() {
        resumed = false
        main.removeCallbacksAndMessages(null)
        probeQueue.clear()
        stopRecording("the screen was left")
        teardown()
        super.onPause()
    }

    override fun onDestroy() {
        cameraThread.quitSafely()
        super.onDestroy()
    }

    private fun say(msg: String) {
        Log.i(TAG, "ISPLAB $msg")
        status = msg
        showInfo()
    }

    // ---- Camera + renderer ----

    private class Route(val openId: String, val physicalId: String?, val zoom: Float)

    /** "5/4" → open 5, physical 4, at the zoom the lens scan found for that route (2.6 on the X14). */
    private fun route(spec: String): Route {
        val parts = spec.split("/")
        val scanned = runCatching {
            val arr = JSONArray(getSharedPreferences("lenses", MODE_PRIVATE).getString("lenses", "[]"))
            List(arr.length()) { Lens.fromJson(arr.getJSONObject(it)) }
        }.getOrDefault(emptyList())
        val zoom = if (!zoomAsked.isNaN()) zoomAsked else scanned.firstOrNull { it.key == spec }?.zoomRatio ?: 1f
        return Route(parts[0], parts.getOrNull(1), zoom)
    }

    private fun defaultSize(cam: IspCamera): Size {
        val sizes = cam.characteristics.get(android.hardware.camera2.CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?.getOutputSizes(android.graphics.SurfaceTexture::class.java).orEmpty()
        return sizes.filter { it.width <= 4096 && it.width * 9 == it.height * 16 }.maxByOrNull { it.width } ?: Size(3840, 2160)
    }

    private var streamSize = Size(0, 0)
    private var streamLabel = ""

    private fun start(spec: String, size: Size?, m: IspModes, onFailure: (String) -> Unit = { say("camera failed: $it") }) {
        teardown()
        val r = route(spec)
        val probeCam = try {
            IspCamera(this, cameraHandler, r.openId, r.physicalId, r.zoom, Size(0, 0)) {}
        } catch (e: Exception) {
            onFailure("no characteristics for ${r.physicalId ?: r.openId}: ${e.message}")
            return
        }
        streamSize = size ?: defaultSize(probeCam)
        lateinit var cam: IspCamera
        cam = IspCamera(this, cameraHandler, r.openId, r.physicalId, r.zoom, streamSize) { reason ->
            main.post { if (camera === cam) onFailure(reason) }
        }
        val ren = IspRenderer(streamSize.width, streamSize.height, cam.timestampsAreBoottime, wantY2y, tenBit = recCodec.tenBit) { stats ->
            main.post {
                lastStats = stats
                showInfo()
                if (recorder != null && ++statsLogged % 10 == 0) Log.i(TAG, "ISPLAB stats ${info.text.lines().getOrNull(1)}")
            }
        }
        ren.profile = profile
        ren.gainEv = gainEv
        ren.showLook = showLook
        ren.fullRange = fullRange
        ren.mirror = false
        applyLook(ren)
        camera = cam
        renderer = ren
        streamLabel = "lens $spec${if (r.zoom != 1f) " @%.1fx".format(r.zoom) else ""} ${streamSize.width}×${streamSize.height} " +
            "${if (m.hlg) "HLG10" else "8-bit"} ${m.fps} fps" + (if (cam.listsHlg10) "" else " (HLG10 not listed)")
        attach()
        val target = runCatching { ren.cameraSurface }.getOrElse {
            onFailure(it.message ?: "no GL")
            return
        }
        cam.open(target, m)
        say("opening $streamLabel")
    }

    private fun attach() {
        val (h, w, hh) = holder ?: return
        val cam = camera ?: return
        val displayDeg = display.rotation * 90
        val turns = if (cam.front) ((cam.sensorOrientation + displayDeg) % 360) / 90 else ((cam.sensorOrientation - displayDeg + 360) % 360) / 90
        renderer?.attachSurface(h.surface, w, hh, turns)
    }

    private fun teardown() {
        camera?.close()
        renderer?.release()
        camera = null
        renderer = null
        lastStats = null
    }

    /** The look the app has selected (or [viewLabel]), as the view of our log. */
    private fun applyLook(r: IspRenderer) {
        val label = viewLabel
        val dir = File(getExternalFilesDir(null), "luts")
        val files = dir.listFiles().orEmpty()
        var input: LogProfile? = null
        val lut: CubeLut? = runCatching {
            when {
                label == null || label == "Log" -> null
                label.startsWith("LUT ") -> files.firstOrNull { it.extension.equals("cube", true) && it.nameWithoutExtension == label.removePrefix("LUT ") }?.let { f ->
                    input = prefs.getString("lutInput:${f.name}", null)?.let { runCatching { LogProfile.valueOf(it) }.getOrNull() }
                        ?: guessInput(f.name)
                    CubeLut.parse(f)
                }
                label.startsWith("★ ") -> files.filter { it.name.endsWith(Look.SUFFIX) }.mapNotNull { runCatching { Look.load(it) }.getOrNull() }
                    .firstOrNull { it.name == label.removePrefix("★ ") }?.toLut(profile)
                else -> Looks.presets.firstOrNull { it.name == label }?.toLut(profile)
            }
        }.onFailure { Log.w(TAG, "ISPLAB look not loaded", it) }.getOrNull()
        r.lutInput = input
        r.setLut(lut)
        r.lutStrength = prefs.getInt("lutStrength", 100) / 100f
        r.saturation = prefs.getInt("saturation", 100) / 100f
        r.vibrance = prefs.getInt("vibrance", 0) / 100f
        val edr = prefs.getBoolean("edrOn", false)
        r.toneHighlights = if (edr) prefs.getInt("edrHi", -75) / 100f else 0f
        r.toneShadows = if (edr) prefs.getInt("edrLo", 30) / 100f else 0f
        lookLabel = if (lut == null) "Log" else label ?: "Log"
    }

    private var lookLabel = "Log"
    private var statsLogged = 0

    /** As CameraActivity.lutInputOf guesses from a LUT's file name. */
    private fun guessInput(fileName: String): LogProfile? {
        val name = fileName.lowercase().replace(Regex("[^a-z0-9]"), "")
        return when {
            "slog" in name || "sgamut3" in name || name.startsWith("tealmaxx") -> LogProfile.SLOG3
            "logc" in name || "alexa" in name || "arri" in name || "awg" in name -> LogProfile.LOGC3
            "applelog" in name -> LogProfile.APPLE_LOG
            else -> null
        }
    }

    private fun batteryC(): Float =
        (registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10f

    private val tick: Runnable = object : Runnable {
        override fun run() {
            if (!resumed) return
            // As the app does: HyperOS force-stops apps at 48 °C battery, so a clip ends before that.
            if (recorder != null && batteryC() >= 47f) stopRecording("phone too hot (%.1f °C)".format(batteryC()))
            showInfo()
            main.postDelayed(this, 1000)
        }
    }

    private fun showInfo() {
        val s = lastStats
        val rec = if (recorder != null) "  ● REC ${(SystemClock.elapsedRealtime() - recStartMs) / 1000} s" else ""
        info.text = "ISP source (prototype)  $streamLabel\n" +
            (s?.let { "%.1f fps, view %.1f fps, GL thread %.1f ms a frame (latch %.1f, encoder %.1f, view %.1f), %s, %s".format(it.fps, it.viewFps, it.glMs,
                it.latchMs, it.encodeMs, it.viewMs, IspRenderer.dataSpaceName(it.dataSpace), if (it.y2y) "own Y'CbCr matrix" else "driver's RGB") } ?: "no frames yet") +
            "\n${profile.label}, look $lookLabel, gain %+.2f EV, battery %.1f °C$rec\n$status".format(gainEv, batteryC())
    }

    // ---- Recording ----

    private val recWhenStreaming: Runnable = object : Runnable {
        private var waited = 0
        override fun run() {
            val r = renderer ?: return
            if (r.frames < 45) {
                if (++waited > 40) return say("recording not started: no frames")
                main.postDelayed(this, 250)
                return
            }
            waited = 0
            startRecording()
        }
    }

    private fun startRecording() {
        val cam = camera ?: return
        val r = renderer ?: return
        if (recorder != null) return
        if (batteryC() >= 47f) return say("too hot to record")
        val audio = (recAudio ?: prefs.getBoolean("audio", true)) && checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        val bitrate = if (recBitrate > 0) recBitrate else prefs.getInt("bitrate", 100)
        val config = RecordConfig(recCodec, bitrate, modes.fps, audio, cam.timestampsAreBoottime, 0)
        val rec = try {
            Recorder(this, config, streamSize.width, streamSize.height)
        } catch (e: Exception) {
            return say("can't record: ${e.message}")
        }
        rec.onFailed = { err -> main.post { if (recorder === rec) stopRecording("the encoder failed ($err)") } }
        recorder = rec
        recStartMs = SystemClock.elapsedRealtime()
        EventLog.log("ISP source: recording ${streamSize.width}x${streamSize.height} ${recCodec.name} $bitrate Mbps ${modes.fps} fps on $streamLabel, " +
            "${profile.name}, ${if (recBake) "look baked ($lookLabel)" else "log"}, gain %+.2f EV, $modes, battery %.1f °C".format(gainEv, batteryC()))
        r.startRecording(rec, modes.fps, recBake) { err -> main.post { stopRecording("encoder surface failed: $err") } }
        // The same one-second pre-roll as the RAW path: the encoder's buffers and clocks settle before the clip.
        main.postDelayed({
            if (recorder === rec) {
                r.commitRecording()
                recStartMs = SystemClock.elapsedRealtime()
                main.postDelayed({ if (recorder === rec) stopRecording(null) }, recSecs * 1000L)
            }
        }, 1000)
        say("recording $recSecs s")
    }

    private fun stopRecording(why: String?) {
        val rec = recorder ?: return
        val r = renderer ?: return
        val secs = (SystemClock.elapsedRealtime() - recStartMs) / 1000.0
        recorder = null
        r.stopRecording { timing ->
            timing?.let { EventLog.log(it) }
            rec.stop { result ->
                val msg = (why?.let { "stopped: $it. " } ?: "") + "saved ${result.frames} frames, ${result.bytes / 1_000_000} MB, " +
                    "≈%.0f Mbps".format(result.bytes * 8 / secs / 1e6) + (if (result.audio) " + audio" else "") +
                    (result.error?.let { " — $it" } ?: "") + " → ${result.uri}; $timing; battery %.1f °C".format(batteryC())
                EventLog.log("ISP source: $msg")
                main.post { say("REC $msg") }
            }
        }
    }

    // ---- Probe: what the ISP delivers under each setting ----

    private class Variant(val name: String, val lens: String, val size: Size?, val modes: IspModes)

    private val probeQueue = ArrayDeque<Variant>()
    private var probeDir: File? = null
    private val report = StringBuilder()

    private fun startProbe() {
        val base = modes
        val size = sizeAsked
        probeQueue.clear()
        when (probeSet) {
            // Which sizes and rates a lens really delivers in HLG10 (60 isn't listed for any; asked anyway).
            "sizes" -> {
                val wide = if (lensSpec.substringAfterLast("/") in setOf("3", "4")) 4080 else 4096
                for (s in listOf(Size(wide, 3072), Size(wide, if (wide == 4096) 2304 else 2296), Size(3840, 2160), Size(1920, 1080))) {
                    probeQueue += Variant("${s.width}x${s.height}@30", lensSpec, s, base.copy(fps = 30))
                }
                probeQueue += Variant("3840x2160@24", lensSpec, Size(3840, 2160), base.copy(fps = 24))
                probeQueue += Variant("3840x2160@60", lensSpec, Size(3840, 2160), base.copy(fps = 60))
                probeQueue += Variant("1920x1080@60", lensSpec, Size(1920, 1080), base.copy(fps = 60))
            }
            // What the HAL honours of the processing controls, one at a time against the template's defaults.
            "modes" -> {
                fun v(name: String, m: IspModes) { probeQueue += Variant(name, lensSpec, size, m) }
                v("base", base)
                v("nr-off", base.copy(noiseReduction = CaptureRequest.NOISE_REDUCTION_MODE_OFF))
                v("nr-minimal", base.copy(noiseReduction = CaptureRequest.NOISE_REDUCTION_MODE_MINIMAL))
                v("nr-fast", base.copy(noiseReduction = CaptureRequest.NOISE_REDUCTION_MODE_FAST))
                v("nr-hq", base.copy(noiseReduction = CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY))
                v("edge-off", base.copy(edge = CaptureRequest.EDGE_MODE_OFF))
                v("edge-fast", base.copy(edge = CaptureRequest.EDGE_MODE_FAST))
                v("edge-hq", base.copy(edge = CaptureRequest.EDGE_MODE_HIGH_QUALITY))
                v("tonemap-linear", base.copy(tonemap = CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE))
                v("tonemap-fast", base.copy(tonemap = CaptureRequest.TONEMAP_MODE_FAST))
                v("tonemap-hq", base.copy(tonemap = CaptureRequest.TONEMAP_MODE_HIGH_QUALITY))
                v("stab-off", base.copy(stabilization = CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF))
                v("stab-on", base.copy(stabilization = CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON))
                v("stab-preview", base.copy(stabilization = CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION))
                v("all-off", base.copy(noiseReduction = CaptureRequest.NOISE_REDUCTION_MODE_OFF, edge = CaptureRequest.EDGE_MODE_OFF,
                    tonemap = CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE, stabilization = CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF))
                v("sdr-8bit", base.copy(hlg = false))
                v("base-again", base)
            }
            // How far the ISP's own look can be turned down (owner: "super saturated and sharpened"): sharpening and
            // noise reduction by the standard keys, then the Qualcomm and Xiaomi tags the HAL knows (dumpsys media.camera).
            "natural" -> {
                fun v(name: String, m: IspModes) { probeQueue += Variant(name, lensSpec, size, m) }
                fun tag(name: String, tagName: String, spec: String) = v(name, base.copy(vendor = base.vendor + (tagName to spec)))
                val q = "org.codeaurora.qcamera3"
                v("base", base)
                v("edge-off", base.copy(edge = CaptureRequest.EDGE_MODE_OFF))
                v("edge-fast", base.copy(edge = CaptureRequest.EDGE_MODE_FAST))
                v("edge-hq", base.copy(edge = CaptureRequest.EDGE_MODE_HIGH_QUALITY))
                v("nr-off", base.copy(noiseReduction = CaptureRequest.NOISE_REDUCTION_MODE_OFF))
                v("nr-minimal", base.copy(noiseReduction = CaptureRequest.NOISE_REDUCTION_MODE_MINIMAL))
                v("nr-fast", base.copy(noiseReduction = CaptureRequest.NOISE_REDUCTION_MODE_FAST))
                v("nr-hq", base.copy(noiseReduction = CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY))
                for ((n, nr) in listOf("off" to CaptureRequest.NOISE_REDUCTION_MODE_OFF, "minimal" to CaptureRequest.NOISE_REDUCTION_MODE_MINIMAL,
                    "fast" to CaptureRequest.NOISE_REDUCTION_MODE_FAST, "hq" to CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY)) {
                    v("edge-off+nr-$n", base.copy(edge = CaptureRequest.EDGE_MODE_OFF, noiseReduction = nr))
                }
                for (s in listOf(0, 1, 2, 4, 6)) tag("sharp-$s", "$q.sharpness.strength", "i:$s")
                tag("misharp-0", "com.xiaomi.sharpness.strength", "i:0")
                for (s in listOf(0, 3, 4, 5, 7, 10)) tag("sat-$s", "$q.saturation.use_saturation", "i:$s")
                for (s in listOf(1, 3, 5, 8)) tag("contrast-$s", "$q.contrast.level", "i:$s")
                tag("colorenh-0", "xiaomi.colorenhancement.enabled", "b:0")
                tag("colorenh-1", "xiaomi.colorenhancement.enabled", "b:1")
                tag("tdn-off", "$q.temporal_denoise.enable", "b:0")
                tag("adrc-off", "$q.adrc.disable", "b:1")
                tag("ltmdc-off", "org.quic.camera.ispcontrol.DisableBLTMDC", "b:1")
                tag("aiie-off", "xiaomi.aiie.videoEnable", "i:0")
                tag("asd-off", "xiaomi.ai.asd.enabled", "b:0")
                tag("depurple-off", "xiaomi.depurple.enabled", "b:0")
                tag("videofilter-off", "xiaomi.videofilter.enabled", "b:0")
                tag("milog", "xiaomi.pro.video.log.enabled", "b:1")
                tag("mimovie", "xiaomi.pro.video.movie.enabled", "b:1")
                tag("cinelook", "xiaomi.video.cinelook.enabled", "b:1")
                v("aberration-off", base.copy(aberration = CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_OFF))
                v("tonemap-linear", base.copy(tonemap = CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE))
                v("tonemap-fast", base.copy(tonemap = CaptureRequest.TONEMAP_MODE_FAST))
                v("sdr-8bit", base.copy(hlg = false))
                v("base-again", base)
            }
            else -> probeQueue += Variant("one", lensSpec, size, base)
        }
        probeDir = File(getExternalFilesDir(null), "isp/${probeSet}-${lensSpec.replace("/", "_")}").apply {
            deleteRecursively()
            mkdirs()
        }
        report.clear()
        nextVariant()
    }

    private fun line(text: String) {
        Log.i(TAG, "ISPLAB probe $text")
        report.append(text).append('\n')
        runCatching { File(probeDir, "report.txt").writeText(report.toString()) }
    }

    private fun nextVariant() {
        if (!resumed) return
        val v = probeQueue.removeFirstOrNull() ?: run {
            teardown()
            line("done → $probeDir")
            return say("probe done (battery %.1f °C)".format(batteryC()))
        }
        var failed = false
        start(v.lens, v.size, v.modes) { reason ->
            if (!failed) {
                failed = true
                line("${v.name} | $streamLabel | FAILED: $reason")
                main.postDelayed({ nextVariant() }, 1200)
            }
        }
        if (camera == null) { // no characteristics
            if (!failed) line("${v.name} | FAILED: no such camera")
            return
        }
        val opened = SystemClock.elapsedRealtime()
        main.postDelayed(object : Runnable {
            override fun run() {
                if (failed || !resumed) return
                val r = renderer ?: return
                val cam = camera ?: return
                val waited = SystemClock.elapsedRealtime() - opened
                val settled = cam.latestResult?.get(CaptureResult.CONTROL_AE_STATE) == CaptureResult.CONTROL_AE_STATE_CONVERGED
                when {
                    r.frames >= 75 && (settled || waited > 6000) -> grab(v, r, cam)
                    r.frames == 0L && waited > 7000 -> {
                        failed = true
                        line("${v.name} | $streamLabel | FAILED: no frames in 7 s (session ${cam.sessionState})")
                        nextVariant()
                    }
                    else -> main.postDelayed(this, 200)
                }
            }
        }, 500)
    }

    private fun grab(v: Variant, r: IspRenderer, cam: IspCamera) {
        val before = lastStats
        r.capture(IspRenderer.Capture(count = grabCount, crop = cropSize, thumbWidth = thumbWidth, centreX = cropX, centreY = cropY) { c ->
            val dir = probeDir ?: return@Capture
            val ts = c.timestamps
            // Sensor frame rate over the captured run (read-backs don't change when frames were taken).
            val fps = if (ts.size >= 2) (ts.size - 1) * 1e9 / (ts.last() - ts.first()) else 0.0
            runCatching {
                c.thumb?.let { b -> File(dir, "${v.name}.png").outputStream().use { b.compress(Bitmap.CompressFormat.PNG, 100, it) } }
                File(dir, "${v.name}.u16").outputStream().use { out ->
                    for (f in c.frames) {
                        val bytes = ByteBuffer.allocate(f.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                        bytes.asShortBuffer().put(f)
                        out.write(bytes.array())
                    }
                }
            }.onFailure { Log.w(TAG, "ISPLAB probe file", it) }
            main.post {
                line("${v.name} | $streamLabel | ${c.frames.size} frames at %.2f fps (shown %.1f) | %s | %s range, %s | %s%s".format(
                    fps, before?.fps ?: 0.0, IspRenderer.dataSpaceName(c.dataSpace), if (c.fullRange) "full" else "limited",
                    if (c.y2y) "codes" else "driver RGB", cam.describeResult(), c.error?.let { " | capture error: $it" } ?: "") +
                    cam.vendorRefused.entries.joinToString("") { " | REFUSED ${it.key}: ${it.value}" })
                main.postDelayed({ nextVariant() }, 300)
            }
        })
    }

    companion object {
        private const val TAG = "AuthRec"
    }
}
