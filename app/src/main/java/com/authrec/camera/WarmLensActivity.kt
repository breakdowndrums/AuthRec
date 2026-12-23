package com.authrec.camera

import android.annotation.SuppressLint
import android.app.Activity
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Typeface
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.DynamicRangeProfiles
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Range
import android.util.Size
import android.view.Surface
import android.view.WindowManager
import android.widget.ScrollView
import android.widget.TextView
import com.authrec.EventLog
import com.authrec.isp.IspCamera
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * adb only (tools/mac.sh lenstest): how can the next lens be kept warm while another one streams,
 * so that a zoom goes from one to the other without waiting for a camera to start? Tries on this
 * phone, for each pair of neighbouring back lenses:
 *  A. two cameras open, both streaming RAW;
 *  B. two cameras open, the second set up but not streaming until it is needed;
 *  C. one logical camera, one session with a RAW stream from each lens: both at once, then in turns;
 * and D. the zoom of a logical camera's own video stream through its lenses (the ISP source).
 * With --es test wide (tools/mac.sh widetest) instead: which settings make the 0.6x's processed video skip frames ([wideVideo]).
 * With --es test clip (tools/mac.sh cliptest): what makes the phone change its own video as a clip starts ([clipStart]).
 * Writes files/warmlens.txt line by line: a test that takes the app down still leaves the lines before it.
 */
class WarmLensActivity : Activity() {
    private lateinit var text: TextView
    private lateinit var report: File
    private val cm by lazy { getSystemService(CameraManager::class.java) }
    private val thread = HandlerThread("warm lens").apply { start() }
    private val handler = Handler(thread.looper)
    @Volatile private var leaving = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        text = TextView(this).apply {
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setTextColor(Color.WHITE)
            setPadding(24, 120, 24, 24)
        }
        setContentView(ScrollView(this).apply { setBackgroundColor(Color.BLACK); addView(text) })
        report = File(getExternalFilesDir(null), "warmlens.txt").apply { writeText("") }
        Thread({
            // The camera screen behind this one closes its camera first.
            SystemClock.sleep(1500)
            runCatching { when (intent.getStringExtra("test")) { "wide" -> wideVideo(); "clip" -> clipStart(); "remedy" -> clipRemedy(); else -> run() } }.onFailure { say("Test ended: $it") }
            say("DONE")
        }, "warm lens test").start()
    }

    override fun onStop() {
        super.onStop()
        leaving = true // an app in the background gets no camera
    }

    override fun onDestroy() {
        thread.quitSafely()
        super.onDestroy()
    }

    private fun say(line: String) {
        EventLog.log("Lens test: $line")
        runCatching { report.appendText(line + "\n") }
        runOnUiThread { text.append(line + "\n") }
    }

    // ---- What a stream delivers ----

    /** Counts a stream's frames and remembers when they came. */
    private class Counter {
        private val times = ArrayList<Long>()
        @Synchronized fun add() { times += SystemClock.elapsedRealtime() }
        @Synchronized fun since(t: Long) = times.count { it >= t }
        /** ms from [t] to the first frame after it; null: none came. */
        @Synchronized fun firstAfter(t: Long) = times.firstOrNull { it >= t }?.minus(t)
        @Synchronized fun longestGap(from: Long, to: Long) = (listOf(from) + times.filter { it in from..to } + to).zipWithNext { a, b -> b - a }.max()
        fun waitFirst(t: Long, ms: Long): Long? {
            val end = SystemClock.elapsedRealtime() + ms
            while (SystemClock.elapsedRealtime() < end) { firstAfter(t)?.let { return it }; SystemClock.sleep(3) }
            return null
        }
    }

    private fun counted(size: Size, format: Int, count: Counter?): ImageReader = ImageReader.newInstance(size.width, size.height, format, 4).apply {
        setOnImageAvailableListener({ r -> runCatching { r.acquireLatestImage()?.close() }; count?.add() }, handler)
    }

    private fun small(id: String) = cm.getCameraCharacteristics(id).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        ?.getOutputSizes(ImageFormat.YUV_420_888)?.filter { it.width >= 320 }?.minByOrNull { it.width * it.height } ?: Size(640, 480)

    // ---- An open camera, the blocking way ----

    private inner class Cam(val id: String) {
        var device: CameraDevice? = null
        var session: CameraCaptureSession? = null
        /** The camera went away by itself: why. */
        @Volatile var lost: String? = null
        @Volatile var active: String? = null
        private val closed = CountDownLatch(1)

        @SuppressLint("MissingPermission")
        fun open(): Long {
            if (leaving) error("the app went to the background")
            val t0 = SystemClock.elapsedRealtime()
            val done = CountDownLatch(1)
            cm.openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) { device = d; done.countDown() }
                override fun onDisconnected(d: CameraDevice) { lost = "disconnected"; d.close(); done.countDown() }
                override fun onError(d: CameraDevice, e: Int) { lost = if (e == ERROR_MAX_CAMERAS_IN_USE) "error MAX_CAMERAS_IN_USE" else if (e == ERROR_CAMERA_IN_USE) "error IN_USE" else "error $e"; d.close(); done.countDown() }
                override fun onClosed(d: CameraDevice) { closed.countDown() }
            }, handler)
            if (!done.await(5, TimeUnit.SECONDS)) error("camera $id didn't open in 5 s")
            lost?.let { error("camera $id: $it") }
            return SystemClock.elapsedRealtime() - t0
        }

        fun configure(outputs: List<OutputConfiguration>): Long {
            val t0 = SystemClock.elapsedRealtime()
            val done = CountDownLatch(1)
            var ok = false
            device!!.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, { handler.post(it) },
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) { session = s; ok = true; done.countDown() }
                    override fun onConfigureFailed(s: CameraCaptureSession) { done.countDown() }
                }))
            if (!done.await(5, TimeUnit.SECONDS)) error("session of camera $id didn't configure in 5 s")
            if (!ok) error("session of camera $id rejected")
            return SystemClock.elapsedRealtime() - t0
        }

        fun stream(targets: List<Surface>, zoom: Float = 1f) {
            val b = device!!.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
            targets.forEach { b.addTarget(it) }
            b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(30, 30))
            if (zoom != 1f) b.set(CaptureRequest.CONTROL_ZOOM_RATIO, zoom)
            session!!.setRepeatingRequest(b.build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                    active = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
                }
            }, handler)
        }

        fun close() {
            val d = device ?: return
            runCatching { session?.close() }
            runCatching { d.close() }
            closed.await(3, TimeUnit.SECONDS)
        }
    }

    /** Runs one test; whatever it does to the camera service, the next one starts with it back. */
    private fun test(name: String, block: (MutableList<Cam>, MutableList<ImageReader>) -> Unit) {
        if (leaving) return say("$name: skipped, the app went to the background")
        val cams = ArrayList<Cam>()
        val readers = ArrayList<ImageReader>()
        say("> $name")
        try {
            block(cams, readers)
        } catch (e: Exception) {
            say("  FAILED: ${e.message ?: e}")
        } finally {
            cams.reversed().forEach { runCatching { it.close() } }
            readers.forEach { runCatching { it.close() } }
        }
        SystemClock.sleep(700)
        val t0 = SystemClock.elapsedRealtime()
        while (runCatching { cm.cameraIdList.isEmpty() }.getOrDefault(true) && SystemClock.elapsedRealtime() - t0 < 12_000) SystemClock.sleep(200)
        val down = SystemClock.elapsedRealtime() - t0
        if (down > 400) { say("  (the camera service was gone for $down ms)"); SystemClock.sleep(2000) }
    }

    private fun fps(c: Counter, from: Long) = "%.0f fps".format(java.util.Locale.US, c.since(from) * 1000.0 / (SystemClock.elapsedRealtime() - from))

    // ---- The tests ----

    private fun run() {
        say("${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}, ${Build.VERSION.INCREMENTAL}")
        val lenses = LensProbe(this).cached() ?: return say("No lenses known yet: open AuthRec once first.")
        lenses.forEach { say("lens ${it.label}: ${it.key}, %.0f mm, zoom route %.2f".format(java.util.Locale.US, it.equivFocalMm, it.zoomRatio)) }
        say("may run together: " + runCatching { cm.concurrentCameraIds.joinToString { it.joinToString("+") }.ifEmpty { "none" } }.getOrElse { "$it" })
        val logical = logicalCameras()

        // One sensor each, by the id that opens it directly where there is one.
        val back = lenses.filter { !it.front }.sortedBy { it.equivFocalMm }.groupBy { "%.0f".format(it.equivFocalMm) }.values.map { same -> same.firstOrNull { it.physicalId == null } ?: same.first() }
        say("cameras in turn: " + back.joinToString { "${it.label} = ${it.sensorId}" })
        for ((a, b) in back.zipWithNext()) {
            twoCameras(a, b)
            for (l in logical) if (a.sensorId in l.physical + l.id && b.sensorId in l.physical + l.id) oneSession(l, a, b)
        }
        for (l in logical) if (l.hlg && Build.VERSION.SDK_INT >= 33) videoZoom(l)
    }

    /**
     * The X14's own video of the 0.6x comes as three frames and then two missing, over and over, in a dim room (30 ms
     * exposures, no capture failed; 2026-12-22): by day, and on the 1x, it runs at 30. Tries what might be behind it, a
     * setting at a time, and says how many frames a second each gives, by the camera's own times.
     */
    private fun wideVideo() {
        say("${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}, ${Build.VERSION.INCREMENTAL}")
        val lenses = LensProbe(this).cached() ?: return say("No lenses known yet: open AuthRec once first.")
        val wide = lenses.filter { !it.front }.minByOrNull { it.equivFocalMm } ?: return say("No back lens.")
        val logical = logicalCameras().filter { wide.sensorId in it.physical }.sortedByDescending { it.physical.size }
        val main = logical.firstOrNull() ?: return say("No camera zooms through to ${wide.label}.")
        val words = Regex("night|mfnr|nr|hdr|video|ldc|distort|eis|stab|enhance|fps|batch|bokeh|beauty|scene|ai", RegexOption.IGNORE_CASE)
        cm.getCameraCharacteristics(main.id).availableCaptureRequestKeys.map { it.name }.filter { !it.startsWith("android.") && words.containsMatchIn(it) }
            .chunked(4).forEach { say("  key " + it.joinToString("  ")) }
        val z = main.zoom.lower.coerceAtLeast(0.6f) + 0.02f

        class Way(val name: String, val template: Int = CameraDevice.TEMPLATE_RECORD, val fps: Range<Int> = Range(30, 30), val zoom: Float? = null, val set: CaptureRequest.Builder.() -> Unit = {})
        fun session(id: String, size: Size, hlg: Boolean, buffers: Int, ownZoom: Float, ways: List<Way>) =
            test("camera $id ${size.width}x${size.height} ${if (hlg) "HLG10" else "Rec.709"}, $buffers buffers") { cams, readers ->
                val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.PRIVATE, buffers, android.hardware.HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE)
                readers += reader
                reader.setOnImageAvailableListener({ r -> runCatching { r.acquireLatestImage()?.close() } }, handler)
                val cam = Cam(id).also { cams += it }
                cam.open()
                cam.configure(listOf(OutputConfiguration(reader.surface).apply { if (hlg && Build.VERSION.SDK_INT >= 33) dynamicRangeProfile = DynamicRangeProfiles.HLG10 }))
                for (w in ways) {
                    if (leaving || cam.lost != null) break
                    val times = java.util.Collections.synchronizedList(ArrayList<Long>())
                    @Suppress("CanBeVal") var last: TotalCaptureResult? = null
                    try {
                        val b = cam.device!!.createCaptureRequest(w.template)
                        b.addTarget(reader.surface)
                        b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, w.fps)
                        (w.zoom ?: ownZoom).let { if (it != 1f) b.set(CaptureRequest.CONTROL_ZOOM_RATIO, it) }
                        w.set(b)
                        cam.session!!.setRepeatingRequest(b.build(), object : CameraCaptureSession.CaptureCallback() {
                            override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                                result.get(CaptureResult.SENSOR_TIMESTAMP)?.let { times += it }
                                last = result
                            }
                        }, handler)
                    } catch (e: Exception) {
                        say("  ${w.name}: refused (${e.message})")
                        continue
                    }
                    SystemClock.sleep(1100)
                    times.clear()
                    SystemClock.sleep(1700)
                    val t = times.toList()
                    val rate = if (t.size > 1) (t.size - 1) * 1e9 / (t.last() - t.first()) else 0.0
                    val r = last
                    say("  ${w.name}: %.1f fps, 1/%d ISO %d, lens %s".format(java.util.Locale.US, rate, r?.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.takeIf { it > 0 }?.let { (1e9 / it).toInt() } ?: 0,
                        r?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0, r?.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID) ?: id) +
                        " (stab ${r?.get(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE)} NR ${r?.get(CaptureResult.NOISE_REDUCTION_MODE)} edge ${r?.get(CaptureResult.EDGE_MODE)} distortion ${r?.get(CaptureResult.DISTORTION_CORRECTION_MODE)} tonemap ${r?.get(CaptureResult.TONEMAP_MODE)})")
                }
            }
        fun manual(b: CaptureRequest.Builder, ns: Long, iso: Int) = b.run {
            set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            set(CaptureRequest.SENSOR_EXPOSURE_TIME, ns)
            set(CaptureRequest.SENSOR_SENSITIVITY, iso)
            set(CaptureRequest.SENSOR_FRAME_DURATION, 33_333_333L)
        }
        val plain = listOf(Way("as it comes"))
        val twoK = IspCamera.streamSize(this, main.id, true) ?: Size(1920, 1440)
        session(main.id, twoK, false, 4, z, listOf(
            Way("as it comes"),
            Way("stabilization off") { set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, 0) },
            Way("stabilization on") { set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, 1) },
            Way("noise reduction off") { set(CaptureRequest.NOISE_REDUCTION_MODE, 0) },
            Way("noise reduction fast") { set(CaptureRequest.NOISE_REDUCTION_MODE, 1) },
            Way("sharpening off") { set(CaptureRequest.EDGE_MODE, 0) },
            Way("distortion correction off") { set(CaptureRequest.DISTORTION_CORRECTION_MODE, 0) },
            Way("distortion correction fast") { set(CaptureRequest.DISTORTION_CORRECTION_MODE, 1) },
            Way("shading, hot pixels, aberration off") {
                set(CaptureRequest.SHADING_MODE, 0); set(CaptureRequest.HOT_PIXEL_MODE, 0); set(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE, 0)
            },
            Way("tone curve fast") { set(CaptureRequest.TONEMAP_MODE, 1) },
            Way("all of these off") {
                set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, 0); set(CaptureRequest.NOISE_REDUCTION_MODE, 0); set(CaptureRequest.EDGE_MODE, 0)
                set(CaptureRequest.DISTORTION_CORRECTION_MODE, 0); set(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE, 0)
            },
            Way("preview template", CameraDevice.TEMPLATE_PREVIEW),
            Way("preview intent") { set(CaptureRequest.CONTROL_CAPTURE_INTENT, CameraMetadata.CONTROL_CAPTURE_INTENT_PREVIEW) },
            Way("24 fps", fps = Range(24, 24)),
            Way("15-30 fps", fps = Range(15, 30)),
            Way("two stops darker") { set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, (-2f / (cm.getCameraCharacteristics(main.id).get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat() ?: 0.33f)).toInt()) },
            Way("by hand 1/50, ISO 3200") { manual(this, 20_000_000L, 3200) },
            Way("by hand 1/100, ISO 800") { manual(this, 10_000_000L, 800) },
            Way("by hand 1/33, ISO 800") { manual(this, 30_000_000L, 800) },
            Way("zoom 0.8", zoom = 0.8f),
            Way("zoom 1.3 (the 1x)", zoom = 1.3f),
            Way("as it comes, again"),
        ))
        session(main.id, twoK, false, 2, z, plain)
        session(main.id, twoK, false, 10, z, plain)
        if (main.hlg) session(main.id, twoK, true, 4, z, plain)
        for (size in listOf(Size(1280, 960), Size(1920, 1080), Size(3840, 2160), IspCamera.streamSize(this, main.id, false)))
            if (size != null) session(main.id, size, false, 4, z, plain)
        for (l in logical.drop(1)) session(l.id, twoK, false, 4, l.zoom.lower.coerceAtLeast(0.6f) + 0.02f, plain)
        session(wide.sensorId, twoK, false, 4, 1f, listOf(Way("the 0.6x by its own id"),
            Way("the same, preview template", CameraDevice.TEMPLATE_PREVIEW),
            Way("the same, noise reduction off") { set(CaptureRequest.NOISE_REDUCTION_MODE, 0) }))
    }

    /**
     * As a clip starts, the X14 changes its own video though nothing is asked of it: the 0.6x goes from full to limited
     * range, the 2.6x can lose most of its brightness (middle code 91, then 14; 2026-12-22). Tries what a clip brings with
     * it, one thing at a time (the microphone, an encoder, its frames), then a few ways to ask that might be spared it.
     */
    private fun clipStart() {
        say("${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}, ${Build.VERSION.INCREMENTAL}")
        val lenses = (LensProbe(this).cached() ?: return say("No lenses known yet: open AuthRec once first.")).filter { !it.front }.sortedBy { it.equivFocalMm }
        val wide = lenses.first()
        val long = lenses.last()
        val main = lenses.firstOrNull { it.label == "1x" }?.equivFocalMm ?: 23f
        val zooms = logicalCameras().filter { long.sensorId in it.physical }

        fun session(id: String, zoom: Float, what: String, modes: com.authrec.isp.IspModes, all: Boolean) {
            if (leaving) return say("$what: skipped, the app went to the background")
            say("> $what: camera $id at zoom %.2f".format(java.util.Locale.US, zoom))
            var failed: String? = null
            val size = IspCamera.streamSize(this, id, true) ?: return say("  no size")
            val cam = IspCamera(this, handler, id, null, zoom, size) { failed = it }
            val r = com.authrec.isp.IspRenderer(size.width, size.height, cam.timestampsAreBoottime, true, native = true, tenBit = false, shotOf = cam::shotOf) {}
            fun measure(name: String) {
                SystemClock.sleep(1500)
                val res = cam.latestResult
                val l = r.levels
                say("  %-34s middle %3.0f, darkest %3.0f, brightest %3.0f, %s; 1/%d ISO %d boost %s, lens %s%s".format(java.util.Locale.US, name, l?.get(3) ?: -1f, l?.get(0) ?: -1f, l?.get(6) ?: -1f,
                    if (r.fullNow) "full" else "limited", res?.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.takeIf { it > 0 }?.let { (1e9 / it).toInt() } ?: 0, res?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0,
                    res?.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST), res?.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID) ?: id, failed?.let { ", FAILED: $it" } ?: ""))
            }
            @SuppressLint("MissingPermission")
            fun mic(source: Int, name: String) = runCatching {
                val rate = 48000
                val fmt = android.media.AudioFormat.ENCODING_PCM_16BIT
                val ch = android.media.AudioFormat.CHANNEL_IN_MONO
                val a = android.media.AudioRecord(source, rate, ch, fmt, android.media.AudioRecord.getMinBufferSize(rate, ch, fmt) * 4)
                try { a.startRecording(); measure(name) } finally { runCatching { a.stop() }; a.release() }
            }.onFailure { say("  $name: $it") }
            fun clip(name: String, sound: Boolean, frames: Boolean) = runCatching {
                val rec = com.authrec.record.Recorder(this, com.authrec.record.RecordConfig(com.authrec.record.VideoCodec.AVC_8, 50, 30, sound, cam.timestampsAreBoottime), size.width, size.height)
                val done = CountDownLatch(1)
                try {
                    if (frames) r.startRecording(rec, 30, true) { say("  $name: $it") }
                    measure(name)
                } finally {
                    if (frames) { val out = CountDownLatch(1); r.stopRecording { out.countDown() }; out.await(3, TimeUnit.SECONDS) }
                    rec.stop { runCatching { contentResolver.delete(it.uri, null, null) }; done.countDown() } // the test's own, empty
                    done.await(6, TimeUnit.SECONDS)
                }
            }.onFailure { say("  $name: $it") }
            try {
                cam.open(r.cameraSurface, modes)
                SystemClock.sleep(1500)
                measure("nothing else")
                if (all) {
                    mic(android.media.MediaRecorder.AudioSource.CAMCORDER, "microphone (as for video)")
                    mic(android.media.MediaRecorder.AudioSource.MIC, "microphone (plain)")
                    measure("nothing else, again")
                    clip("encoder, no frames", sound = false, frames = false)
                    clip("encoder with frames, no sound", sound = false, frames = true)
                    measure("nothing else, again")
                }
                clip("a clip as the app makes it", sound = true, frames = true)
                measure("after it")
            } catch (e: Exception) {
                say("  FAILED: ${e.message ?: e}")
            } finally {
                cam.close()
                SystemClock.sleep(300)
                r.release()
            }
            SystemClock.sleep(900)
        }
        val plain = com.authrec.isp.IspModes(hlg = false)
        val preview = plain.copy(template = CameraDevice.TEMPLATE_PREVIEW)
        val intent = plain.copy(intent = CameraMetadata.CONTROL_CAPTURE_INTENT_PREVIEW)
        val eight = zooms.sortedByDescending { it.id }
        for (l in eight.take(1)) {
            val z = long.equivFocalMm / main
            session(l.id, z, "2.6x", plain, all = true)
            session(l.id, wide.equivFocalMm / main, "0.6x", plain, all = true)
            session(l.id, z, "2.6x, preview template", preview, all = false)
            session(l.id, z, "2.6x, preview intent", intent, all = false)
            session(l.id, z, "2.6x, stabilization off", plain.copy(stabilization = 0, ois = 0), all = false)
            session(l.id, z, "2.6x, HLG", plain.copy(hlg = true), all = false)
            session(l.id, 3.3f, "2.6x, further in", plain, all = false)
            session(l.id, wide.equivFocalMm / main, "0.6x, preview template", preview, all = false)
        }
        for (l in eight.drop(1)) session(l.id, long.equivFocalMm / main, "2.6x through the other camera", plain, all = false)
        session(long.sensorId, 1f, "2.6x by its own id", plain, all = false)
        session(wide.sensorId, 1f, "0.6x by its own id", plain, all = false)
    }

    /**
     * An encoder that is given frames makes the X14 meter its 2.6x another way: 1/100 s at the most and the ISP's gain
     * gone, 3.6 stops darker in a dim room (cliptest, 2026-12-22). Which settings hold all the same?
     */
    private fun clipRemedy() {
        say("${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}, ${Build.VERSION.INCREMENTAL}")
        val long = (LensProbe(this).cached() ?: return say("No lenses known yet: open AuthRec once first.")).filter { !it.front }.maxByOrNull { it.equivFocalMm }!!
        val zooms = logicalCameras().filter { long.sensorId in it.physical }.maxByOrNull { it.id } ?: return say("no camera for it")
        for (id in listOf(zooms.id, long.sensorId)) {
            val c = cm.getCameraCharacteristics(id)
            say("camera $id: ISO ${c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)}, gain on top ${c.get(CameraCharacteristics.CONTROL_POST_RAW_SENSITIVITY_BOOST_RANGE)}, " +
                "shutter ${c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)}, EV ${c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)}")
        }
        val native = com.authrec.isp.IspModes(hlg = false)
        val avc = com.authrec.record.VideoCodec.AVC_8

        fun session(what: String, hlg: Boolean, ways: List<Triple<String, com.authrec.isp.IspModes, com.authrec.record.VideoCodec>>) {
            if (leaving) return say("$what: skipped, the app went to the background")
            say("> $what")
            var failed: String? = null
            val size = IspCamera.streamSize(this, zooms.id, true) ?: return say("  no size")
            val cam = IspCamera(this, handler, zooms.id, null, 3.3f, size) { failed = it }
            val r = com.authrec.isp.IspRenderer(size.width, size.height, cam.timestampsAreBoottime, true, native = true, tenBit = false, shotOf = cam::shotOf) {}
            fun state(): String {
                val res = cam.latestResult
                val l = r.levels
                return "middle %3.0f brightest %3.0f, 1/%d ISO %d gain %s".format(java.util.Locale.US, l?.get(3) ?: -1f, l?.get(6) ?: -1f,
                    res?.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.takeIf { it > 0 }?.let { (1e9 / it).toInt() } ?: 0, res?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0,
                    res?.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST)) + (failed?.let { ", FAILED: $it" } ?: "")
            }
            try {
                val plain = native.copy(hlg = hlg)
                cam.open(r.cameraSurface, plain)
                SystemClock.sleep(2500)
                for ((name, modes, codec) in ways) {
                    if (leaving) break
                    cam.update(plain)
                    SystemClock.sleep(1500)
                    val idle = state()
                    // Lock and settings before the clip, as the app would.
                    cam.update(modes.copy(hlg = hlg))
                    SystemClock.sleep(700)
                    val set = state()
                    runCatching {
                        val rec = com.authrec.record.Recorder(this, com.authrec.record.RecordConfig(codec, 50, 30, false, cam.timestampsAreBoottime), size.width, size.height)
                        val done = CountDownLatch(1)
                        try {
                            r.startRecording(rec, 30, true) { say("  $name: $it") }
                            SystemClock.sleep(1800)
                            say("  $name")
                            say("     before  $idle")
                            say("     set     $set")
                            say("     clip    ${state()}")
                        } finally {
                            val out = CountDownLatch(1)
                            r.stopRecording { out.countDown() }
                            out.await(3, TimeUnit.SECONDS)
                            rec.stop { runCatching { contentResolver.delete(it.uri, null, null) }; done.countDown() }
                            done.await(6, TimeUnit.SECONDS)
                        }
                    }.onFailure { say("  $name: $it") }
                }
            } finally {
                cam.close()
                SystemClock.sleep(300)
                r.release()
            }
            SystemClock.sleep(900)
        }
        session("2.6x, native", false, listOf(
            Triple("as it comes", native, avc),
            Triple("exposure locked", native.copy(aeLock = true), avc),
            Triple("by hand 1/33, ISO 3200, gain 400", native.copy(byHand = Triple(30_000_000L, 3200, 400)), avc),
            Triple("by hand 1/33, ISO 3200, gain not named", native.copy(byHand = Triple(30_000_000L, 3200, null)), avc),
            Triple("by hand 1/33, ISO 800, gain 100", native.copy(byHand = Triple(30_000_000L, 800, 100)), avc),
            Triple("15-30 fps", native.copy(fpsRange = Range(15, 30)), avc),
            Triple("preview template", native.copy(template = CameraDevice.TEMPLATE_PREVIEW), avc),
            Triple("EV up all the way", native.copy(evSteps = cm.getCameraCharacteristics(zooms.id).get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)?.upper ?: 0), avc),
            Triple("stabilization of the phone's own", native.copy(stabilization = 1), avc),
            Triple("HEVC", native, com.authrec.record.VideoCodec.HEVC_8),
        ))
        session("2.6x, 10-bit HLG", true, listOf(Triple("as it comes", native, avc), Triple("exposure locked", native.copy(aeLock = true), avc),
            Triple("by hand 1/33, ISO 3200, gain 400", native.copy(byHand = Triple(30_000_000L, 3200, 400)), avc)))
    }

    private class Logical(val id: String, val physical: Set<String>, val zoom: Range<Float>, val hlg: Boolean)

    private fun logicalCameras(): List<Logical> = (cm.cameraIdList.toList() + (0..20).map { "$it" }).distinct().mapNotNull { id ->
        val c = runCatching { cm.getCameraCharacteristics(id) }.getOrNull() ?: return@mapNotNull null
        val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: return@mapNotNull null
        val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.joinToString("/")
        val isLogical = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA in caps
        val zoom = c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)
        val hlg = IspCamera.offersHlg10(this, id)
        say("camera $id${if (id in cm.cameraIdList) "" else " (hidden)"}: facing ${c.get(CameraCharacteristics.LENS_FACING)}, focal $focal, " +
            "zoom $zoom, RAW ${CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_RAW in caps}, HLG10 $hlg" + if (isLogical) ", stands for ${c.physicalCameraIds}" else "")
        if (!isLogical || zoom == null || c.get(CameraCharacteristics.LENS_FACING) != CameraMetadata.LENS_FACING_BACK || c.physicalCameraIds.size < 2) null
        else Logical(id, c.physicalCameraIds, zoom, hlg)
    }

    private fun rawSize(id: String) = LensProbe.rawSize(cm.getCameraCharacteristics(id)) ?: error("camera $id has no RAW")

    private fun twoCameras(a: Lens, b: Lens) {
        test("A. ${a.label} + ${b.label}: two cameras, both streaming RAW") { cams, readers ->
            val counts = listOf(Counter(), Counter())
            listOf(a, b).forEachIndexed { i, l ->
                val cam = Cam(l.sensorId).also { cams += it }
                val raw = counted(rawSize(l.sensorId), ImageFormat.RAW_SENSOR, counts[i]).also { readers += it }
                val yuv = counted(small(l.sensorId), ImageFormat.YUV_420_888, null).also { readers += it }
                val opened = cam.open()
                val configured = cam.configure(listOf(OutputConfiguration(raw.surface), OutputConfiguration(yuv.surface)))
                val t = SystemClock.elapsedRealtime()
                cam.stream(listOf(raw.surface, yuv.surface))
                say("  ${l.label}: opened $opened ms, session $configured ms, first frame ${counts[i].waitFirst(t, 3000) ?: "none in 3000"} ms")
            }
            val t = SystemClock.elapsedRealtime()
            SystemClock.sleep(2000)
            say("  together: ${a.label} ${fps(counts[0], t)}${cams[0].lost?.let { " ($it)" } ?: ""}, ${b.label} ${fps(counts[1], t)}${cams[1].lost?.let { " ($it)" } ?: ""}")
        }
        test("B. ${a.label} → ${b.label}: the second camera open and set up, but idle") { cams, readers ->
            val counts = listOf(Counter(), Counter())
            val targets = listOf(a, b).mapIndexed { i, l ->
                val cam = Cam(l.sensorId).also { cams += it }
                val raw = counted(rawSize(l.sensorId), ImageFormat.RAW_SENSOR, counts[i]).also { readers += it }
                val yuv = counted(small(l.sensorId), ImageFormat.YUV_420_888, null).also { readers += it }
                val ms = cam.open() + cam.configure(listOf(OutputConfiguration(raw.surface), OutputConfiguration(yuv.surface)))
                if (i == 0) { cam.stream(listOf(raw.surface, yuv.surface)); counts[0].waitFirst(0, 3000) ?: error("${l.label} gave no frame") }
                say("  ${l.label}: ready after $ms ms")
                listOf(raw.surface, yuv.surface)
            }
            var t = SystemClock.elapsedRealtime()
            SystemClock.sleep(1000)
            say("  ${a.label} beside the idle one: ${fps(counts[0], t)}${cams[0].lost?.let { " ($it)" } ?: ""}")
            // Over and back, three times.
            repeat(3) { k ->
                for (to in listOf(1, 0)) {
                    t = SystemClock.elapsedRealtime()
                    cams[1 - to].session!!.stopRepeating()
                    cams[to].stream(targets[to])
                    val ms = counts[to].waitFirst(t + 5, 2500)
                    SystemClock.sleep(600)
                    say("  change ${k + 1} to ${(if (to == 1) b else a).label}: first frame ${ms ?: "none in 2500"} ms, then ${fps(counts[to], t)}")
                }
            }
        }
    }

    private fun oneSession(l: Logical, a: Lens, b: Lens) {
        fun raw(lens: Lens, r: ImageReader) = OutputConfiguration(r.surface).apply { if (lens.sensorId != l.id) setPhysicalCameraId(lens.sensorId) }
        test("C. ${a.label} + ${b.label} inside logical camera ${l.id}: a RAW stream from each") { cams, readers ->
            val counts = listOf(Counter(), Counter())
            val cam = Cam(l.id).also { cams += it }
            val raws = listOf(a, b).mapIndexed { i, x -> counted(rawSize(x.sensorId), ImageFormat.RAW_SENSOR, counts[i]).also { readers += it } }
            val yuv = counted(small(l.id), ImageFormat.YUV_420_888, null).also { readers += it }
            val opened = cam.open()
            say("  opened $opened ms, session ${cam.configure(listOf(raw(a, raws[0]), raw(b, raws[1]), OutputConfiguration(yuv.surface)))} ms")
            var t = SystemClock.elapsedRealtime()
            cam.stream(listOf(raws[0].surface, raws[1].surface, yuv.surface))
            val first = counts.map { it.waitFirst(t, 3000) }
            t = SystemClock.elapsedRealtime()
            SystemClock.sleep(2000)
            say("  both asked for: first frames ${first.joinToString(" / ") { it?.toString() ?: "none" }} ms, then ${a.label} ${fps(counts[0], t)}, ${b.label} ${fps(counts[1], t)}, active ${cam.active}${cam.lost?.let { " ($it)" } ?: ""}")
            // In turns, with the zoom that makes the logical camera take that lens.
            val base = LensProbe(this).cached()!!.firstOrNull { it.label == "1x" }?.equivFocalMm ?: a.equivFocalMm
            repeat(3) { k ->
                for ((i, x) in listOf(1 to b, 0 to a)) {
                    val zoom = (x.equivFocalMm / base).coerceIn(l.zoom.lower, l.zoom.upper)
                    t = SystemClock.elapsedRealtime()
                    cam.stream(listOf(raws[i].surface, yuv.surface), zoom)
                    val ms = counts[i].waitFirst(t + 5, 2500)
                    SystemClock.sleep(600)
                    say("  change ${k + 1} to ${x.label} (zoom %.2f): first frame ${ms ?: "none in 2500"} ms, then ${fps(counts[i], t)}, active ${cam.active}".format(java.util.Locale.US, zoom))
                }
            }
        }
    }

    private fun videoZoom(l: Logical) {
        test("D. logical camera ${l.id}: its HLG video zoomed from ${l.zoom.lower} to 4 and back") { cams, _ ->
            val size = IspCamera.streamSize(this, l.id, true) ?: error("no video size")
            val count = Counter()
            val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YCBCR_P010, 4)
            reader.setOnImageAvailableListener({ r -> runCatching { r.acquireLatestImage()?.close() }; count.add() }, handler)
            try {
                val cam = Cam(l.id).also { cams += it }
                cam.open()
                cam.configure(listOf(OutputConfiguration(reader.surface).apply { dynamicRangeProfile = DynamicRangeProfiles.HLG10 }))
                val low = l.zoom.lower
                val high = minOf(4f, l.zoom.upper)
                cam.stream(listOf(reader.surface), low)
                count.waitFirst(0, 4000) ?: error("no frame")
                SystemClock.sleep(800)
                val from = SystemClock.elapsedRealtime()
                var lens = cam.active
                say("  starts on lens $lens")
                for (step in 0..180) { // 3 s up, 3 s down
                    val f = if (step <= 90) step / 90f else (180 - step) / 90f
                    val z = low * Math.pow((high / low).toDouble(), f.toDouble()).toFloat()
                    cam.stream(listOf(reader.surface), z)
                    SystemClock.sleep(30)
                    if (cam.active != lens) { say("  lens $lens → ${cam.active} at zoom %.2f".format(java.util.Locale.US, z)); lens = cam.active }
                }
                val to = SystemClock.elapsedRealtime()
                say("  ${fps(count, from)}, longest gap between frames ${count.longestGap(from, to)} ms${cam.lost?.let { " ($it)" } ?: ""}")
            } finally {
                reader.setOnImageAvailableListener(null, null)
                cams.toList().forEach { it.close() }
                cams.clear()
                reader.close()
            }
        }
    }
}
