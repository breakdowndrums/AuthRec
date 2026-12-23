package com.authrec.isp

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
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
import android.hardware.camera2.params.TonemapCurve
import android.media.ImageReader
import android.os.Handler
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.Surface

/**
 * What the ISP is asked to do to its own picture. null = leave the record template's default.
 * The values are Camera2's (NOISE_REDUCTION_MODE_*, EDGE_MODE_*, TONEMAP_MODE_*,
 * CONTROL_VIDEO_STABILIZATION_MODE_*).
 */
data class IspModes(
    val fps: Int = 30,
    val noiseReduction: Int? = null,
    val edge: Int? = null,
    /** TONEMAP_MODE_CONTRAST_CURVE (0) is sent with a straight line as its curve. */
    val tonemap: Int? = null,
    val stabilization: Int? = null,
    /** LENS_OPTICAL_STABILIZATION_MODE_*, where the lens has it. */
    val ois: Int? = null,
    /** AE compensation in the camera's steps. */
    val evSteps: Int = 0,
    /** false: the plain 8-bit stream (to compare). */
    val hlg: Boolean = true,
    val aeLock: Boolean = false,
    val awbLock: Boolean = false,
    /** With [tonemap] = CONTRAST_CURVE: out = in^(1/gamma) instead of the straight line (lab: what the curve acts on). */
    val curveGamma: Float = 1f,
    /** COLOR_CORRECTION_ABERRATION_MODE_*. */
    val aberration: Int? = null,
    /**
     * Vendor tags by name → "type:value" (b byte, i int, f float, l long; ba / ia / fa arrays,
     * comma separated), e.g. "org.codeaurora.qcamera3.saturation.use_saturation" → "i:3". A tag
     * the camera doesn't know is skipped (see [IspCamera.vendorRefused]): other phones never
     * fail on them.
     */
    val vendor: Map<String, String> = emptyMap(),
    /** CameraDevice.TEMPLATE_* the requests are made of, and CONTROL_CAPTURE_INTENT_* where it's to say something else. */
    val template: Int = CameraDevice.TEMPLATE_RECORD,
    val intent: Int? = null,
    /** Exposure by hand: shutter (ns), ISO, and the ISP's gain on top (100 = none), where the camera takes it. */
    val byHand: Triple<Long, Int, Int?>? = null,
    val fpsRange: Range<Int>? = null,
)

/** What the camera says of one frame, for its stabilization. */
internal class IspShot(val timestamp: Long, val exposureNs: Long, val skewNs: Long, val zoomRatio: Float, val lens: String? = null, val iso: Int = 0, val gain: Int = 100,
    /** The camera waits at less zoom than [zoomRatio], by this much ([IspCamera.waits]): the rest is to be enlarged. */
    val held: Float = 1f,
    /** The wide lens's last one or two after a wait: moved by the phone all at once, not to be shown. */
    val astray: Boolean = false,
    /** How far it is to be moved to lie as the next lens's (IspWait.aside), shares of this frame; null: not at all. */
    val aside: FloatArray? = null)

/**
 * The ISP source's camera (prototype): one processed video stream in 10-bit HLG
 * (DynamicRangeProfiles.HLG10) into [target], a SurfaceTexture's surface, with the record
 * template. No RAW stream at all: the ISP develops, we only grade.
 *
 * A lens is [openId], optionally routed to [physicalId] (then a small stream stays on the
 * logical camera, which the X14's HAL wants), at [zoom] (logical cameras pick their lens by it).
 * All device work runs on [handler]'s thread.
 */
class IspCamera(
    private val context: Context,
    private val handler: Handler,
    val openId: String,
    val physicalId: String?,
    /** The zoom ratio it opens with; [zoomTo] moves it. */
    zoom: Float,
    val size: Size,
    private val onFailure: (String) -> Unit,
) {
    private val manager = context.getSystemService(CameraManager::class.java)
    val characteristics: CameraCharacteristics = manager.getCameraCharacteristics(physicalId ?: openId)
    val sensorOrientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
    val front = characteristics.get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_FRONT
    val timestampsAreBoottime = characteristics.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
        CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME

    /** One AE compensation step in EV, and the steps the camera takes. */
    val evStep = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat() ?: (1f / 3)
    val evRange: Range<Int> = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE) ?: Range(0, 0)
    /** What exposure by hand can be ([IspExposure]): ISO, and the ISP's gain on top (100 = none); null: no such gain here. */
    val isoRange: Range<Int>? = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
    val gainRange: Range<Int>? = characteristics.get(CameraCharacteristics.CONTROL_POST_RAW_SENSITIVITY_BOOST_RANGE)?.takeIf { it.upper > 100 }
    /** Elapsed-realtime ms of the last [open], for the activity's watchdog. */
    @Volatile var openRequestedMs = 0L
        private set

    /** Whether this camera lists HLG10 (the stream is asked for either way: hidden ids may still take it). */
    val listsHlg10 = characteristics.get(CameraCharacteristics.REQUEST_AVAILABLE_DYNAMIC_RANGE_PROFILES)
        ?.supportedProfiles?.contains(DynamicRangeProfiles.HLG10) == true

    @Volatile var latestResult: TotalCaptureResult? = null
        private set
    @Volatile var resultsSeen = 0
        private set
    /** "configured" or why not, for the probe's report. */
    @Volatile var sessionState = "not opened"
        private set

    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var logical: ImageReader? = null
    private var generation = 0
    private var modes = IspModes()
    private var target: Surface? = null

    @SuppressLint("MissingPermission") // the activity checks CAMERA first
    fun open(target: Surface, modes: IspModes) {
        wanted = true
        handler.post { openNow(target, modes) }
    }
    /** Open, or on its way there. */
    @Volatile var wanted = false
        private set

    @SuppressLint("MissingPermission")
    private fun openNow(target: Surface, modes: IspModes) {
        wanted = true
        openRequestedMs = android.os.SystemClock.elapsedRealtime()
        runCatching { feelHolding(true) }
        this.target = target
        this.modes = modes
        val gen = ++generation
        sessionState = "opening"
        try {
            manager.openCamera(openId, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) {
                    if (gen != generation) { d.close(); return }
                    device = d
                    createSession(d)
                }

                override fun onDisconnected(d: CameraDevice) {
                    d.close()
                    if (gen == generation) fail("camera disconnected")
                }

                override fun onError(d: CameraDevice, error: Int) {
                    d.close()
                    if (gen == generation) fail("camera error $error")
                }
            }, handler)
        } catch (e: Exception) {
            fail("can't open camera $openId: ${e.message}")
        }
    }

    private fun fail(reason: String) {
        Log.w(TAG, "ISP camera $openId${physicalId?.let { "/$it" } ?: ""}: $reason")
        sessionState = reason
        closeNow()
        onFailure(reason)
    }

    private fun createSession(d: CameraDevice) {
        val gen = generation
        val surface = target ?: return
        try {
            val main = OutputConfiguration(surface).apply {
                if (modes.hlg) dynamicRangeProfile = DynamicRangeProfiles.HLG10
                physicalId?.let { setPhysicalCameraId(it) }
                // Sensor time on the frames, as the RAW path has it: audio is put on the same clock.
                timestampBase = OutputConfiguration.TIMESTAMP_BASE_SENSOR
            }
            val outputs = mutableListOf(main)
            if (physicalId != null) {
                // A stream on the logical camera too: without one the X14 fails the configure ("Broken pipe").
                val small = manager.getCameraCharacteristics(openId).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                    ?.getOutputSizes(ImageFormat.YUV_420_888)?.filter { it.width >= 320 }?.minByOrNull { it.width * it.height } ?: Size(640, 480)
                logical = ImageReader.newInstance(small.width, small.height, ImageFormat.YUV_420_888, 2).apply {
                    setOnImageAvailableListener({ r -> r.acquireLatestImage()?.close() }, handler)
                }
                outputs += OutputConfiguration(logical!!.surface)
            }
            val config = SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, { handler.post(it) },
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        fresh = true
                        if (gen != generation) { s.close(); return }
                        session = s
                        ahead = 0
                        sessionState = "configured"
                        applyModes()
                    }

                    override fun onConfigureFailed(s: CameraCaptureSession) {
                        if (gen == generation) fail("session rejected")
                    }
                })
            // Stabilization is a session key on most HALs: it only takes effect when it's known at configure.
            config.sessionParameters = request(d).build()
            d.createCaptureSession(config)
        } catch (e: Exception) {
            fail("session setup failed: ${e.message}")
        }
    }

    // The zoom ratio now asked for and where it is going. Camera thread, but for the target.
    @Volatile private var zoomNow = zoom
    /** Null: it never waits. */
    @Volatile internal var waits: IspWait? = null
    /** Since the camera started it hasn't gone from the wide lens to the next: the time the phone gets it wrong. */
    private var fresh = true
    /** What a request is for, and what it asks the camera for; [after]: IspWait.after; [aside]: IspWait.aside. */
    private class Meant(val zoom: Float, val asked: Float, val after: Boolean, val aside: FloatArray?)
    @Volatile private var zoomTarget = zoom
    /** A tap's way, how many frames of it are asked for, and which one that counts for. */
    @Volatile private var glide: ZoomGlide? = null
    private var glideFrames = 0
    private var gliding: ZoomGlide? = null
    /** Requests of single frames the camera hasn't begun yet, and when it began the last one. */
    private var ahead = 0
    private var beganMs = 0L
    private var fedMs = 0L
    private var feeding = false

    private val follow = ZoomFollow(14f, 18f)
    /** How many frames ahead a finger's zoom is asked for: as few as do, for it is that late; one more whenever they ran out. */
    private var fingerAhead = 5
    val zoomAhead get() = fingerAhead

    /**
     * The zoom on its way, a tap's ([way]) or behind a finger that is at [to]: a request for every single frame, a few of them always waiting in the camera. (A repeating request changed
     * by a timer missed a frame or gave one two steps' worth once or twice a second, whenever the timer and the sensor
     * passed each other: the picture stood still for a frame on nearly every tap; the fork's log, 2026-12-22.)
     */
    private fun feed(way: ZoomGlide?, to: Float) {
        val d = device ?: return
        val s = session ?: return
        if (way !== gliding) {
            gliding = way
            glideFrames = 0
        }
        val now = android.os.SystemClock.elapsedRealtime()
        if (ahead > 0 && now - beganMs > 500) ahead = 0 // lost with a session or a failure
        if (ahead == 0) beganMs = now
        val next = ArrayList<CaptureRequest>()
        val most = if (way != null) (AHEAD_S * modes.fps).toInt() + 1 else fingerAhead
        while (ahead + next.size < most && zoomNow != to) {
            val before = zoomNow
            zoomNow = if (way != null) way.at(++glideFrames / modes.fps.toFloat()) else follow.step(before, to, 1f / modes.fps, MOST_SPEED, MOST_GAIN)
            if (way != null) follow.speed = if (zoomNow == to) 0f else kotlin.math.ln(zoomNow / before) * modes.fps
            waits?.step(before, zoomNow, fresh)
            next += request(d, everyFrame = true).build()
            noteAsked(zoomNow)
        }
        if (next.isEmpty()) return
        ahead += next.size
        // Counts from when they should have come through, not from a start out of standstill.
        fedMs = if (feeding) now else 0L
        feeding = true
        try {
            s.captureBurst(next, frameCallback, handler)
        } catch (e: Exception) {
            return fail("request refused: ${e.message}")
        }
        applyModes() // what goes on after them
    }

    private val frameCallback = object : Results() {
        override fun onCaptureStarted(cs: CameraCaptureSession, request: CaptureRequest, timestamp: Long, frame: Long) {
            if (cs !== session) return
            ahead = (ahead - 1).coerceAtLeast(0)
            beganMs = android.os.SystemClock.elapsedRealtime()
            if (zoomQueued.get()) {
                handler.removeCallbacks(zoomStep)
                zoomStep.run()
            }
        }
    }
    private val zoomQueued = java.util.concurrent.atomic.AtomicBoolean(false)

    /**
     * Glides to zoom ratio [ratio], a step a frame: every step is a request of its own, and a
     * logical camera changes the lens behind the stream where it sees fit. [glide]: a tap's way
     * from one lens to another ([ZoomGlide]; a pinch is its own glide).
     */
    fun zoomTo(ratio: Float, glide: Boolean = false) {
        handler.removeCallbacks(fingerRests)
        finger = if (glide) 0f else ratio
        fingerAt = ratio
        if (!glide) handler.postDelayed(fingerRests, 350)
        if (!glide || ratio != zoomTarget) this.glide = if (glide && kotlin.math.abs(ratio / zoomNow - 1f) > 0.02f) ZoomGlide(zoomNow, ratio) else null
        zoomTarget = if (glide) ratio else roomFor(ratio)
        if (zoomQueued.compareAndSet(false, true)) handler.post {
            zoomStep.run()
        }
    }

    /** Where a finger wants the zoom; 0: none does (a tap, or nobody yet). The picture is brought there by [IspRenderer]. */
    @Volatile var finger = 0f
        private set
    @Volatile private var fingerAt = 0f
    /** A little wider than the finger asks for: so there is picture to go to when it turns round to zoom out, until the camera has followed. */
    private fun roomFor(ratio: Float) = (ratio / ROOM).coerceAtLeast(characteristics.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)?.lower ?: 1f)
    /** The zoom asked for lately, a value a frame with its time: most of it is still on its way. */
    private val asked = ArrayDeque<Pair<Long, Float>>()
    private fun noteAsked(ratio: Float) = synchronized(asked) {
        val now = android.os.SystemClock.elapsedRealtime()
        asked.addLast(now to ratio)
        while (asked.size > 1 && now - asked.first().first > ON_ITS_WAY_MS) asked.removeFirst()
    }
    /** The least and the most zoom among the frames still to come. */
    internal fun onItsWay(): Pair<Float, Float> = synchronized(asked) {
        val since = android.os.SystemClock.elapsedRealtime() - ON_ITS_WAY_MS
        var least = zoomNow
        var most = zoomNow
        for ((at, r) in asked) if (at >= since) { least = minOf(least, r); most = maxOf(most, r) }
        least to most
    }
    private val fingerRests = Runnable {
        zoomTarget = fingerAt
        if (zoomQueued.compareAndSet(false, true)) zoomStep.run()
    }

    private val zoomStep: Runnable = object : Runnable {
        override fun run() {
            val to = zoomTarget
            if (session == null || zoomNow == to) {
                if (session == null) zoomNow = to // the session's first request has it
                zoomQueued.set(false)
                feeding = false
                // A target set between the look at it and the flag: not lost.
                if (zoomTarget != to && zoomQueued.compareAndSet(false, true)) handler.post(this)
                return
            }
            feed(glide?.takeIf { it.to == to }, to)
            // The next frame the camera begins asks for more; this is for the case that none comes.
            if (session != null) handler.postDelayed(this, 60)
        }
    }

    private val shots = ArrayDeque<IspShot>()
    /** What the camera said of the frame with sensor time [timestamp] (else of the nearest one it has). */
    internal fun hasShot(timestamp: Long): Boolean = synchronized(shots) { shots.any { it.timestamp == timestamp } }
    internal fun shotOf(timestamp: Long): IspShot? = synchronized(shots) { shots.minByOrNull { kotlin.math.abs(it.timestamp - timestamp) } }

    // How the camera kept time since [resetTiming], for a clip's line in the event log.
    private class Pace { var frames = 0; var skipped = 0; var longNs = 0L; var isoMax = 0; var durationNs = 0L }
    private val paces = LinkedHashMap<String, Pace>()
    private var buffersLost = 0
    private var capturesFailed = 0
    private var lastResultNs = 0L
    fun resetTiming() = synchronized(paces) {
        paces.clear()
        buffersLost = 0
        capturesFailed = 0
        lastResultNs = 0L
    }
    /** One of its lenses left out a fifth of its frames or more. */
    fun skipsFrames(): Boolean = synchronized(paces) { paces.values.any { it.frames >= 60 && it.skipped > it.frames / 4 } }
    /** Lens by lens: frames, those it skipped by its own results, and the longest exposure and frame time. */
    fun timing(): String = synchronized(paces) {
        "ISP camera's own timing: " + paces.entries.joinToString("; ") { (lens, p) ->
            "lens $lens %d frames, %d skipped, exposure up to %.0f ms, frame time up to %.0f ms, ISO up to %d".format(p.frames, p.skipped, p.longNs / 1e6, p.durationNs / 1e6, p.isoMax)
        } + "; $buffersLost pictures lost, $capturesFailed captures failed"
    }
    private fun notePace(result: TotalCaptureResult, timestamp: Long, lens: String?) = synchronized(paces) {
        val p = paces.getOrPut(lens ?: "-") { Pace() }
        p.frames++
        if (lastResultNs in 1 until timestamp) p.skipped += (Math.round((timestamp - lastResultNs) * modes.fps / 1e9).toInt() - 1).coerceIn(0, 100)
        lastResultNs = timestamp
        p.longNs = maxOf(p.longNs, result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L)
        p.durationNs = maxOf(p.durationNs, result.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L)
        p.isoMax = maxOf(p.isoMax, result.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0)
    }

    private var activeLens: String? = null
    private var lensChanges = 0
    private fun noteResult(result: TotalCaptureResult, meant: Meant?) {
        val timestamp = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
        val reported = result.get(CaptureResult.CONTROL_ZOOM_RATIO)?.takeIf { it > 0f } ?: 1f
        val lens = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
        val w = waits
        w?.note(result, lens, reported)
        val ratio = if (meant != null && meant.zoom > meant.asked && kotlin.math.abs(reported / meant.asked - 1f) < 0.01f) meant.zoom else reported
        synchronized(shots) {
            shots.addLast(IspShot(timestamp, result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L, result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW) ?: 0L,
                ratio, lens,
                result.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0, result.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST) ?: 100, ratio / reported,
                w != null && meant?.after == true && lens == w.wide && reported > w.from * 1.02f,
                if (ratio > reported && lens == w?.wide) meant?.aside?.let { floatArrayOf(it[0] * reported, it[1] * reported) } else null))
            while (shots.size > 40) shots.removeFirst()
        }
        val active = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
        notePace(result, timestamp, active)
        if (active != activeLens) {
            if (activeLens != null && ++lensChanges <= 60) {
                com.authrec.EventLog.log("ISP camera $openId: lens $activeLens → $active at zoom %.2f, inside the running stream".format(
                    result.get(CaptureResult.CONTROL_ZOOM_RATIO) ?: 0f) + (w?.let { ", distance %.1f, moved by the phone up to %.1f %%".format(it.distance, it.moved * 100) + (if (fresh) ", the first since the start" else "") } ?: ""))
            }
            if (w != null && activeLens == w.wide && active != null) fresh = false
            activeLens = active
        }
    }

    /** Zoom requests take effect a few frames sooner, where the camera can (Android 14). */
    private val zoomOverride = android.os.Build.VERSION.SDK_INT >= 34 &&
        characteristics.get(CameraCharacteristics.CONTROL_AVAILABLE_SETTINGS_OVERRIDES)?.contains(CameraMetadata.CONTROL_SETTINGS_OVERRIDE_ZOOM) == true

    /** Changes the request of the running session (stabilization needs a new session: reopen). */
    fun update(modes: IspModes) = handler.post {
        this.modes = modes
        applyModes()
    }

    private open inner class Results : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(cs: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            latestResult = result
            noteResult(result, request.tag as? Meant)
            resultsSeen++
        }
        override fun onCaptureBufferLost(cs: CameraCaptureSession, request: CaptureRequest, target: Surface, frame: Long) {
            synchronized(paces) { buffersLost++ }
        }
        override fun onCaptureFailed(cs: CameraCaptureSession, request: CaptureRequest, failure: android.hardware.camera2.CaptureFailure) {
            synchronized(paces) { capturesFailed++ }
        }
    }
    private val results = object : Results() {
        override fun onCaptureStarted(cs: CameraCaptureSession, request: CaptureRequest, timestamp: Long, frame: Long) {
            // This one is only meant for when no zoom is on its way: the frames asked for had run out.
            if (cs === session && zoomQueued.get() && glide?.to != zoomTarget && android.os.SystemClock.elapsedRealtime() - fedMs in 1..100 && fingerAhead < 9) fingerAhead++
        }
    }

    private fun applyModes() {
        val d = device ?: return
        val s = session ?: return
        try {
            s.setRepeatingRequest(request(d).build(), results, handler)
        } catch (e: Exception) {
            fail("request refused: ${e.message}")
        }
    }

    /** [everyFrame]: one of a row of requests, each with its own zoom, which is to hold for that very frame. */
    private fun request(d: CameraDevice, everyFrame: Boolean = false) = d.createCaptureRequest(modes.template).apply {
        target?.let { addTarget(it) }
        logical?.let { addTarget(it.surface) }
        val m = modes
        set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, m.fpsRange ?: Range(m.fps, m.fps))
        if (zoomNow != 1f || zoomTarget != 1f) {
            val w = waits
            val meant = zoomNow.let { z -> Meant(z, w?.waitsAt?.takeIf { it > 0f && it < z } ?: z, w?.after == true, w?.takeIf { it.waitsAt == it.from }?.aside(z)) }
            set(CaptureRequest.CONTROL_ZOOM_RATIO, meant.asked)
            setTag(meant)
            if (android.os.Build.VERSION.SDK_INT >= 34 && zoomOverride) set(CaptureRequest.CONTROL_SETTINGS_OVERRIDE,
                if (everyFrame) CameraMetadata.CONTROL_SETTINGS_OVERRIDE_OFF else CameraMetadata.CONTROL_SETTINGS_OVERRIDE_ZOOM)
        }
        m.intent?.let { set(CaptureRequest.CONTROL_CAPTURE_INTENT, it) }
        if (m.evSteps != 0) set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, m.evSteps)
        m.byHand?.let { (ns, iso, boost) ->
            set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / m.fps)
            set(CaptureRequest.SENSOR_EXPOSURE_TIME, ns)
            set(CaptureRequest.SENSOR_SENSITIVITY, iso)
            boost?.let { set(CaptureRequest.CONTROL_POST_RAW_SENSITIVITY_BOOST, it) }
        }
        if (m.aeLock) set(CaptureRequest.CONTROL_AE_LOCK, true)
        if (m.awbLock) set(CaptureRequest.CONTROL_AWB_LOCK, true)
        m.noiseReduction?.let { set(CaptureRequest.NOISE_REDUCTION_MODE, it) }
        m.edge?.let { set(CaptureRequest.EDGE_MODE, it) }
        m.tonemap?.let {
            set(CaptureRequest.TONEMAP_MODE, it)
            if (it == CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE) {
                val line = if (m.curveGamma == 1f) floatArrayOf(0f, 0f, 1f, 1f) else FloatArray(128).also { pts ->
                    // 64 points, close together near black where a power curve bends most.
                    for (i in 0 until 64) {
                        val x = (i / 63f) * (i / 63f)
                        pts[i * 2] = x
                        pts[i * 2 + 1] = Math.pow(x.toDouble(), 1.0 / m.curveGamma).toFloat()
                    }
                }
                set(CaptureRequest.TONEMAP_CURVE, TonemapCurve(line, line, line))
            }
        }
        m.stabilization?.let { set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, it) }
        m.ois?.let { o ->
            if (characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.contains(o) == true) set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, o)
        }
        m.aberration?.let { set(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE, it) }
        for ((name, spec) in m.vendor) setVendor(this, name, spec)
    }

    /** Vendor tags of the current modes this camera refused (unknown tag or wrong type), with why. */
    val vendorRefused = java.util.concurrent.ConcurrentHashMap<String, String>()

    private fun setVendor(b: CaptureRequest.Builder, name: String, spec: String) {
        if (vendorRefused.containsKey(name)) return
        try {
            val type = spec.substringBefore(':')
            val v = spec.substringAfter(':')
            when (type) {
                "b" -> b.set(CaptureRequest.Key(name, Byte::class.javaObjectType), v.toInt().toByte())
                "i" -> b.set(CaptureRequest.Key(name, Int::class.javaObjectType), v.toInt())
                "f" -> b.set(CaptureRequest.Key(name, Float::class.javaObjectType), v.toFloat())
                "l" -> b.set(CaptureRequest.Key(name, Long::class.javaObjectType), v.toLong())
                "ba" -> b.set(CaptureRequest.Key(name, ByteArray::class.java), v.split(',').map { it.trim().toInt().toByte() }.toByteArray())
                "ia" -> b.set(CaptureRequest.Key(name, IntArray::class.java), v.split(',').map { it.trim().toInt() }.toIntArray())
                "fa" -> b.set(CaptureRequest.Key(name, FloatArray::class.java), v.split(',').map { it.trim().toFloat() }.toFloatArray())
                else -> throw IllegalArgumentException("type $type")
            }
        } catch (e: Exception) {
            // IllegalArgumentException: the camera has no such tag. Never a reason to fail the stream.
            vendorRefused[name] = e.message ?: e.javaClass.simpleName
            Log.i(TAG, "ISP camera $openId: vendor tag $name not set (${e.message})")
        }
    }

    /** What the last capture result says of vendor tag [name] (read as [spec]'s type), or null. */
    private fun vendorResult(r: TotalCaptureResult, name: String, spec: String): String? = runCatching {
        when (spec.substringBefore(':')) {
            "b" -> r.get(CaptureResult.Key(name, Byte::class.javaObjectType))?.toString()
            "i" -> r.get(CaptureResult.Key(name, Int::class.javaObjectType))?.toString()
            "f" -> r.get(CaptureResult.Key(name, Float::class.javaObjectType))?.toString()
            "l" -> r.get(CaptureResult.Key(name, Long::class.javaObjectType))?.toString()
            "ba" -> r.get(CaptureResult.Key(name, ByteArray::class.java))?.joinToString(",")
            "ia" -> r.get(CaptureResult.Key(name, IntArray::class.java))?.joinToString(",")
            "fa" -> r.get(CaptureResult.Key(name, FloatArray::class.java))?.joinToString(",")
            else -> null
        }
    }.getOrNull()

    /**
     * [base] with parts of the phone's own processing turned down as far as this camera lets it (owner,
     * 1.0.0: "super saturated and sharpened"; 2026-12-23: each by itself), by what the X14's HAL honoured
     * in the HLG10 stream (feedback item 136):
     *  - without [sharpening]: EDGE_MODE_OFF (the halos and the crunch go, and a third of the noise with them),
     *  - without [noiseReduction]: MINIMAL (grain instead of smeared shadows; OFF is five times the noise),
     *  - without [colourBoost]: two steps down where the camera has Qualcomm's saturation dial and is a Xiaomi
     *    (X14: 5 → 3, chroma × 0.6), which is where ordinary colours match the RAW path's (the default
     *    shows them 1.6× as saturated, one step down still 1.3–1.4×; the most saturated colours end about 0.75×).
     *    Other makers' defaults aren't known, so theirs stay.
     * Only modes the camera lists are asked for, so elsewhere this changes less or nothing.
     */
    fun processing(base: IspModes, sharpening: Boolean, noiseReduction: Boolean, colourBoost: Boolean): IspModes {
        val edges = characteristics.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES)
        val nrs = characteristics.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES)
        return base.copy(
            edge = if (!sharpening && edges?.contains(CameraMetadata.EDGE_MODE_OFF) == true) CameraMetadata.EDGE_MODE_OFF else base.edge,
            noiseReduction = if (!noiseReduction && nrs?.contains(CameraMetadata.NOISE_REDUCTION_MODE_MINIMAL) == true) CameraMetadata.NOISE_REDUCTION_MODE_MINIMAL else base.noiseReduction,
            vendor = base.vendor + listOfNotNull(if (colourBoost) null else saturationDown),
        )
    }

    /** What of [processing] the camera says it did with the last frame, for the event log. */
    fun processed(): String {
        val r = latestResult ?: return "no result"
        return "edge ${r.get(CaptureResult.EDGE_MODE)}, NR ${r.get(CaptureResult.NOISE_REDUCTION_MODE)}, saturation ${vendorResult(r, QTI_SATURATION, "i:0") ?: "—"}" +
            (vendorRefused[QTI_SATURATION]?.let { " (refused: $it)" } ?: "")
    }

    /** null: the colour boost can't be turned down here. */
    val saturationDown: Pair<String, String>? by lazy { findSaturationDown() }

    /** Qualcomm's saturation dial two steps under its default, as a vendor tag for [IspModes.vendor]; null without the dial. */
    private fun findSaturationDown(): Pair<String, String>? {
        if (!android.os.Build.MANUFACTURER.equals("Xiaomi", ignoreCase = true)) return null
        // [min, max, default, step] (X14: 0 10 5 1).
        val range = runCatching { characteristics.get(CameraCharacteristics.Key(QTI_SATURATION_RANGE, IntArray::class.java)) }.getOrNull() ?: return null
        if (range.size < 4 || range[3] <= 0) return null
        val level = (range[2] - 2 * range[3]).coerceAtLeast(range[0])
        return if (level == range[2]) null else QTI_SATURATION to "i:$level"
    }

    /** The processing asked for now, in a few words for the event log ("edge 0 NR 3 use_saturation i:3"; "defaults"). */
    fun describeModes(): String {
        val m = modes
        return listOfNotNull(m.edge?.let { "edge $it" }, m.noiseReduction?.let { "NR $it" },
            m.vendor.entries.filter { !vendorRefused.containsKey(it.key) }.joinToString(" ") { "${it.key.substringAfterLast('.')} ${it.value}" }.ifEmpty { null })
            .joinToString(" ").ifEmpty { "defaults" }
    }

    /** Which way the phone is held (m/s² along its x, y, z), while the camera is open. */
    @Volatile private var held = FloatArray(3)
    private val holding = object : android.hardware.SensorEventListener {
        override fun onSensorChanged(e: android.hardware.SensorEvent) { held = e.values.copyOf(3) }
        override fun onAccuracyChanged(s: android.hardware.Sensor?, accuracy: Int) = Unit
    }
    private val sensors by lazy { context.getSystemService(android.hardware.SensorManager::class.java) }
    private fun feelHolding(on: Boolean) {
        sensors.unregisterListener(holding)
        if (on) sensors.getDefaultSensor(android.hardware.Sensor.TYPE_ACCELEROMETER)?.let { sensors.registerListener(holding, it, 200_000, handler) }
    }

    /** What the last result says of where the picture is taken from: tilt, focus, crop, and the maker's own tags that sound like it. */
    internal fun alignment(): String {
        val r = latestResult ?: return "no result"
        val (x, y, z) = held
        val down = Math.toDegrees(kotlin.math.atan2(z.toDouble(), kotlin.math.hypot(x, y).toDouble()))
        fun one(r: CaptureResult) = "focus %.2f (state ${r.get(CaptureResult.CONTROL_AF_STATE)}, lens ${r.get(CaptureResult.LENS_STATE)}), crop ${r.get(CaptureResult.SCALER_CROP_REGION)?.flattenToString()}"
            .format(r.get(CaptureResult.LENS_FOCUS_DISTANCE) ?: -1f)
        val own = runCatching {
            r.keys.filter { k -> !k.name.startsWith("android.") && ALIGN_WORDS.any { k.name.contains(it, ignoreCase = true) } }.joinToString("; ") { k ->
                val v = runCatching { r.get(k) }.getOrNull()
                k.name.substringAfter("com.").takeLast(48) + "=" + when (v) {
                    is ByteArray -> if (v.size > 24) "${v.size} bytes" else v.joinToString(",")
                    is IntArray -> v.take(12).joinToString(",")
                    is FloatArray -> v.take(12).joinToString(",") { "%.3f".format(it) }
                    else -> v.toString().take(60)
                }
            }.take(1500)
        }.getOrDefault("")
        return "phone's back tilted %.0f° down (%.1f %.1f %.1f), ".format(down, x, y, z) + one(r) +
            runCatching { r.physicalCameraTotalResults.entries.joinToString("") { (id, p) -> "; $id: " + one(p) } }.getOrDefault("") + "; maker's: " + own.ifEmpty { "none" }
    }

    /** What the HAL's last capture result says it did, for the probe's report. */
    fun describeResult(): String {
        val r = latestResult ?: return "no capture result"
        fun <T> g(k: CaptureResult.Key<T>) = r.get(k)
        val curve = g(CaptureResult.TONEMAP_CURVE)?.let { c ->
            val n = c.getPointCount(TonemapCurve.CHANNEL_GREEN)
            val pts = (0 until n).map { c.getPoint(TonemapCurve.CHANNEL_GREEN, it) }
            // A straight line or not, and where its middle sits.
            val mid = pts.minByOrNull { kotlin.math.abs(it.x - 0.5f) }
            " curve $n pts" + (mid?.let { " (%.2f→%.2f)".format(it.x, it.y) } ?: "")
        } ?: ""
        return "NR ${g(CaptureResult.NOISE_REDUCTION_MODE)} edge ${g(CaptureResult.EDGE_MODE)} tonemap ${g(CaptureResult.TONEMAP_MODE)}$curve " +
            "stab ${g(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE)} OIS ${g(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE)} " +
            "shading ${g(CaptureResult.SHADING_MODE)} hotpixel ${g(CaptureResult.HOT_PIXEL_MODE)} " +
            "aberration ${g(CaptureResult.COLOR_CORRECTION_ABERRATION_MODE)} distortion ${g(CaptureResult.DISTORTION_CORRECTION_MODE)} " +
            "ISO ${g(CaptureResult.SENSOR_SENSITIVITY)} boost ${g(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST)} " +
            "1/${g(CaptureResult.SENSOR_EXPOSURE_TIME)?.let { (1e9 / it).toInt() }} frame ${g(CaptureResult.SENSOR_FRAME_DURATION)?.let { "%.1f ms".format(it / 1e6) }} " +
            "fps ${g(CaptureResult.CONTROL_AE_TARGET_FPS_RANGE)} zoom ${g(CaptureResult.CONTROL_ZOOM_RATIO)} crop ${g(CaptureResult.SCALER_CROP_REGION)?.flattenToString()} " +
            "active ${g(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)} AE ${g(CaptureResult.CONTROL_AE_STATE)} " +
            "AWB ${g(CaptureResult.CONTROL_AWB_STATE)} gains ${g(CaptureResult.COLOR_CORRECTION_GAINS)} effect ${g(CaptureResult.CONTROL_EFFECT_MODE)} scene ${g(CaptureResult.CONTROL_SCENE_MODE)}" +
            // The vendor tags asked for, and the ones worth knowing either way, as the result echoes them (— = not in the result).
            (modes.vendor + WATCHED_VENDOR.filterKeys { it !in modes.vendor }).entries.joinToString("") { (name, spec) ->
                val asked = if (name in modes.vendor) (if (vendorRefused.containsKey(name)) "refused" else spec.substringAfter(':')) else null
                val got = vendorResult(r, name, spec)
                if (asked == null && got == null) "" else " | ${name.substringAfter("qcamera3.").substringAfter("xiaomi.")}${asked?.let { " asked $it" } ?: ""} → ${got ?: "—"}"
            }
    }

    fun close() = handler.post { closeNow() }

    private fun closeNow() {
        wanted = false
        runCatching { feelHolding(false) }
        generation++
        runCatching { session?.close() }
        session = null
        runCatching { device?.close() }
        device = null
        logical?.close()
        logical = null
    }

    companion object {
        private const val TAG = "AuthRec"

        /** How far ahead a tap's frames are asked for: more than the camera has under way at once. */
        private const val ROOM = 1.12f
        private val ALIGN_WORDS = listOf("sat", "crop", "shift", "dist", "fov", "align", "ois", "zoom", "macro", "parallax")
        private const val ON_ITS_WAY_MS = 300L
        /** A finger's flick: 0.6x to 2.6x in a good half second, quick but without leaps from frame to frame (natural logarithm a second; and a second to get there). */
        private const val MOST_SPEED = 4f
        private const val MOST_GAIN = 30f
        private const val AHEAD_S = 0.27f

        private const val QTI_SATURATION = "org.codeaurora.qcamera3.saturation.use_saturation"
        private const val QTI_SATURATION_RANGE = "org.codeaurora.qcamera3.saturation.range"

        /** Vendor tags read back from every result in [describeResult] (name → type). */
        private val WATCHED_VENDOR = mapOf(
            "org.codeaurora.qcamera3.saturation.use_saturation" to "i:",
            "org.codeaurora.qcamera3.sharpness.strength" to "i:",
            "org.codeaurora.qcamera3.contrast.level" to "i:",
            "xiaomi.colorenhancement.enabled" to "b:",
            "xiaomi.pro.video.log.enabled" to "b:",
        )

        /**
         * The stream a lens gives for 4K or 2K ([twoK]): the widest listed size of the sensor's
         * own shape (4:3 on most) no wider than 4096 / 2048, so the frame is the RAW path's field
         * of view (X14: 4096×3072 and 1920×1440). Null where the camera lists none.
         */
        fun streamSize(context: Context, id: String, twoK: Boolean): Size? {
            val c = context.getSystemService(CameraManager::class.java).getCameraCharacteristics(id)
            val sizes = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)?.getOutputSizes(android.graphics.SurfaceTexture::class.java) ?: return null
            val array = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            val shape = if (array != null && array.height() > 0) array.width().toFloat() / array.height() else 4f / 3
            val limit = if (twoK) 2048 else 4096
            return sizes.filter { it.width <= limit && kotlin.math.abs(it.width.toFloat() / it.height - shape) < 0.02f }.maxByOrNull { it.width }
        }

        /** Whether camera [id] lists the 10-bit HLG video this source is built on. */
        fun offersHlg10(context: Context, id: String): Boolean = android.os.Build.VERSION.SDK_INT >= 33 && runCatching {
            context.getSystemService(CameraManager::class.java).getCameraCharacteristics(id)
                .get(CameraCharacteristics.REQUEST_AVAILABLE_DYNAMIC_RANGE_PROFILES)?.supportedProfiles?.contains(DynamicRangeProfiles.HLG10) == true
        }.getOrDefault(false)
    }
}
