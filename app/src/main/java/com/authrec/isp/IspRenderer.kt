package com.authrec.isp

import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import com.authrec.EventLog
import com.authrec.color.ColorMath
import com.authrec.color.CubeLut
import com.authrec.color.LogProfile
import com.authrec.color.Primaries
import com.authrec.gl.EglCore
import com.authrec.gl.Gl
import com.authrec.gl.GlassBackdrop
import com.authrec.gl.GlassRect
import com.authrec.gl.PipelineShaders
import com.authrec.gl.Renderer
import com.authrec.record.Recorder
import com.authrec.stab.FrameStabilizer
import com.authrec.stab.LensMatch
import com.authrec.stab.StabShader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * The ISP source's GL thread (prototype, feedback item 110). The camera's HLG frames arrive in a
 * SurfaceTexture ([cameraSurface]); each one is drawn straight from that external texture, once
 * into the encoder's surface as our log (or with the look baked in) and once into the viewfinder
 * with the look. No intermediate image: per recorded 4K frame the GPU does one draw of
 * [IspShaders.fragment], where the RAW path uploads 25 MB and runs prep + demosaic compute passes.
 *
 * Recording works as in gl/Renderer: a pre-roll until [commitRecording], frame time = sensor time
 * minus the first frame's, lost frames counted from timestamp gaps.
 */
internal class IspRenderer(
    private val width: Int,
    private val height: Int,
    private val timestampsAreBoottime: Boolean,
    /** false: let the driver convert Y'CbCr → R'G'B' even when it can hand over the codes. */
    private val wantY2y: Boolean,
    /** The phone's own finished picture (plain 8-bit Rec.709 video), as it comes or with a look on it (IspShaders.phoneView). Else: HLG, made into log (the lab). */
    private val native: Boolean = false,
    /** Bit depth of the one EGL config the viewfinder and the encoder share: the codec's. */
    private val tenBit: Boolean,
    /** Electronic stabilization by the gyroscope (null: none, the lab), and what the camera says of the frame with a sensor time. */
    internal val stab: FrameStabilizer? = null,
    private val shotOf: (Long) -> IspShot? = { null },
    private val onStats: (Stats) -> Unit,
) {
    /** [glMs]: this thread's time per frame, of which [latchMs] taking the camera's frame, [encodeMs] the encoder draw + hand-over, [viewMs] the viewfinder draw + swap. */
    data class Stats(val fps: Double, val glMs: Double, val viewFps: Double, val frames: Long, val dataSpace: Int, val y2y: Boolean,
                     val latchMs: Double, val encodeMs: Double, val viewMs: Double, val droppedWhileRecording: Int)

    @Volatile var profile = LogProfile.SLOG3
    /** Stops on top of the nominal HLG scale ([NOMINAL_GAIN]). */
    @Volatile var gainEv = 0f
    /** Viewfinder: the look on the log (false: the plain log, as recorded). */
    @Volatile var showLook = true
    @Volatile var lutStrength = 1f
    @Volatile var saturation = 1f
    @Volatile var vibrance = 0f
    @Volatile var toneHighlights = 0f
    @Volatile var toneShadows = 0f
    /** The log encoding the LUT expects when it isn't [profile] (as Renderer.lutInput). */
    @Volatile var lutInput: LogProfile? = null
    /** Y'CbCr range: null = by the buffers' dataspace. */
    @Volatile var fullRange: Boolean? = null
    @Volatile var rotation = 0
    @Volatile var mirror = false
    /** Share of the image's height a recording keeps (its centre band, as Renderer.frameCrop); the viewfinder marks the rest. */
    @Volatile var frameCrop = 1f
    /** The viewfinder fills the screen with the recorded frame (as Renderer.viewFill, see Renderer.place). */
    @Volatile var viewFill = false
    /** Digital zoom: the middle 1/zoom of the image, in the viewfinder and the recording (as Renderer's, without its easing). */
    @Volatile var zoom = 1f
    /** What ratio a lens's whole frame is (LogicalZoom.ownRatio). */
    @Volatile var ownRatio: (String?) -> Float = { 0f }
    /** The zoom ratio the frame shows: a lens can't show more than its whole frame, whatever is reported. */
    private var realRatio = 1f
    /** Where a finger wants the camera's zoom (IspCamera.finger; 0: nowhere), and whether the camera has said what a frame is. */
    @Volatile var fingerOf: () -> Float = { 0f }
    @Volatile var hasShot: (Long) -> Boolean = { true }
    /** The least and the most zoom among the camera's frames still to come (IspCamera.onItsWay). */
    @Volatile var onItsWay: () -> Pair<Float, Float> = { 1f to 1f }
    /**
     * What the frame is enlarged by: a finger is followed here, at once, as the RAW path does it; the camera's own zoom is a
     * third of a second and more behind. Right only because every frame is asked for by itself: then the ratio reported
     * with a frame is what it shows, to 0.3 % (with zoom overrides on it was 5 % off, and this overshot; 2026-12-22).
     */
    private var madeUp = 1f
    /** And by what the camera is behind while it waits ([IspShot.held]). */
    private var held = 1f
    /** How far the frame is moved ([IspShot.aside]). */
    private var aside: FloatArray? = null
    private var wanted = 0f
    private val follow = ZoomShown()
    private var zoomAt = 0L
    private var ratioBefore = 1f
    private var ratioStep = 1f
    /** How fast the camera zooms (natural logarithm a second), evened out. */
    private var cameraSpeed = 0f
    private fun stepZoom(timestamp: Long) {
        val dt = if (zoomAt in 1 until timestamp) ((timestamp - zoomAt) / 1e9f).coerceIn(0.005f, 0.1f) else 0.033f
        zoomAt = timestamp
        // What the camera says of a frame can come a few ms after it. Taken for the one before, the picture would
        // twitch, and a change of lens be seen a frame late.
        if (fadesLenses && SystemClock.elapsedRealtime() - zoomHintMs < 3000) {
            var tries = 0
            while (!hasShot(timestamp) && tries++ < 14) SystemClock.sleep(1)
        }
        val shot = shotOf(timestamp)
        val exact = shot == null || hasShot(timestamp)
        val ratio = if (exact) shot?.zoomRatio ?: 1f else ratioBefore * ratioStep
        held = if (exact) shot?.held ?: 1f else if (held > 1f) held * ratioStep else 1f
        // The next lens is there already: nothing of it to be enlarged.
        if (held > 1f && ownRatio(shot?.lens) > ratio / held * 1.01f) held = 1f
        if (exact) aside = shot?.aside
        if (held == 1f) aside = null
        if (exact) ratioStep = (ratio / ratioBefore).coerceIn(0.8f, 1.25f)
        ratioBefore = ratio
        val realBefore = realRatio
        realRatio = maxOf(ratio, ownRatio(shot?.lens))
        cameraSpeed += (ln(realRatio / realBefore) / dt - cameraSpeed) * 0.4f
        val finger = fingerOf()
        if (finger > 0f && fadesLenses) {
            if (wanted == 0f) {
                if (abs(finger / (realRatio * madeUp) - 1f) < 0.002f) { madeUp = 1f; return }
                wanted = realRatio * madeUp
                follow.start()
            }
            val (least, most) = onItsWay()
            wanted = follow.step(wanted, finger, realRatio, least, most, cameraSpeed, dt)
            madeUp = (wanted / realRatio).coerceIn(1f, MOST_MADE_UP)
            if (wanted == finger && abs(realRatio / finger - 1f) < 0.002f) wanted = 0f
        } else {
            wanted = 0f
            madeUp = if (madeUp < 1.003f) 1f else 1f + (madeUp - 1f) * 0.8f
        }
    }
    /** With the margin stabilization keeps (as Renderer.shownZoom). */
    private val shownZoom get() = zoom * madeUp * held * (stab?.zoom ?: 1f)
    private fun zoomed(crop: FloatArray?): FloatArray? {
        val z = shownZoom
        if (z <= 1.0005f) return crop
        val c = crop ?: FULL
        return floatArrayOf(c[0] + c[2] * (1f - 1f / z) / 2f, c[1] + c[3] * (1f - 1f / z) / 2f, c[2] / z, c[3] / z)
    }
    /**
     * Glass controls over the viewfinder, drawn with the image behind them (as Renderer.glassRects).
     * New shapes are drawn at once over the frame on screen ([redrawGlass]).
     */
    @Volatile var glassRects: List<GlassRect> = emptyList()
        set(value) {
            field = value
            if (glassQueued.compareAndSet(false, true)) handler.post { glassQueued.set(false); if (!released) redrawGlass() }
        }
    private val glassQueued = java.util.concurrent.atomic.AtomicBoolean(false)
    /** The shapes the screen shows now; null: nothing drawn on this surface yet. */
    private var drawnRects: List<GlassRect>? = null

    /**
     * The screen again with the camera's frame as it stands and the shapes as they are now (see
     * Renderer.redrawGlass). Not while recording: frames reach this thread one by one, so
     * whether one is waiting for the encoder can't be seen from here, and the viewfinder is drawn
     * with every frame there anyway.
     */
    private fun redrawGlass() {
        if (windowSurface == EGL14.EGL_NO_SURFACE || drawnRects == null || glassRects === drawnRects || recording != null) return
        egl.makeCurrent(windowSurface)
        drawView(again = true)
        EGL14.eglSwapBuffers(egl.display, windowSurface)
    }
    /** Elapsed-realtime ms of the last frame, for the activity's watchdog and the probe. */
    @Volatile var lastFrameMs = 0L
        private set
    @Volatile var frames = 0L
        private set
    /** After every camera picture handed to the screen (GL thread). */
    @Volatile var onSwap: (() -> Unit)? = null

    private val thread = HandlerThread("isp-gl").apply { start() }
    private val handler = Handler(thread.looper)
    private var released = false

    private lateinit var egl: EglCore
    private var windowSurface: EGLSurface = EGL14.EGL_NO_SURFACE
    private var viewW = 0
    private var viewH = 0
    private var plainProgram = 0
    private var keptProgram = 0
    /** [plainProgram] through stabilization's correction. */
    private var stabProgram = 0
    /** The one [useProgram] set last. */
    private var program = 0
    private var y2y = false
    private var oesTex = 0
    private lateinit var surfaceTexture: SurfaceTexture
    private val ready = CountDownLatch(1)
    private var surface: Surface? = null
    private val texMatrix = FloatArray(16)
    /** The image inside the buffer, from the SurfaceTexture's matrix without its rotation: x, y, width, height. */
    private val box = floatArrayOf(0f, 0f, 1f, 1f)
    private var dataSpace = 0

    @Volatile private var pendingLut: CubeLut? = null
    @Volatile private var lutEnabled = false
    @Volatile private var lutOnPhone = false
    private var lutTex = 0
    private var lutSize = 2

    /** The camera's output: blocks until the GL thread has made it. */
    val cameraSurface: Surface
        get() {
            ready.await(3, TimeUnit.SECONDS)
            return surface ?: error("ISP renderer: GL setup failed")
        }

    init {
        handler.post {
            runCatching { setupGl() }.onFailure { Log.e(TAG, "ISP renderer setup failed", it) }
            ready.countDown()
        }
    }

    private fun post(block: () -> Unit) = handler.post { if (!released) block() }

    private fun setupGl() {
        egl = EglCore(preferTenBit = tenBit)
        val extensions = GLES30.glGetString(GLES30.GL_EXTENSIONS).orEmpty()
        y2y = wantY2y && "GL_EXT_YUV_target" in extensions
        plainProgram = Gl.renderProgram(IspShaders.vertex, IspShaders.fragment(y2y))
        if (stab != null) stabProgram = Gl.renderProgram(StabShader.vertex("310 es"), IspShaders.fragment(y2y))
        oesTex = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex)
        for (p in intArrayOf(GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_TEXTURE_MAG_FILTER)) {
            GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, p, GLES30.GL_LINEAR)
        }
        for (p in intArrayOf(GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T)) {
            GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, p, GLES30.GL_CLAMP_TO_EDGE)
        }
        surfaceTexture = SurfaceTexture(oesTex).apply {
            setDefaultBufferSize(width, height)
            setOnFrameAvailableListener({ if (!released) onFrame() }, handler)
        }
        surface = Surface(surfaceTexture)
        lutTex = uploadLut(CubeLut("identity", 2, floatArrayOf(0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 0f, 1f, 1f, 0f, 0f, 0f, 1f, 1f, 0f, 1f, 0f, 1f, 1f, 1f, 1f, 1f)))
        Gl.check("ISP setup")
        Log.i(TAG, "ISP renderer ${width}x$height: ${if (y2y) "Y'CbCr codes (GL_EXT_YUV_target), our matrix" else "the driver's RGB"}, " +
            "EGL ${egl.recordableBits}-bit recordable")
    }

    fun attachSurface(surface: Surface, w: Int, h: Int, rotationQuarterTurns: Int) = post {
        releaseWindowSurface()
        drawnRects = null
        viewW = w
        viewH = h
        rotation = rotationQuarterTurns
        screen = surface
        showOn(surface, 0)
    }

    /** What the viewfinder is to be shown on; null: nothing. */
    private var screen: Surface? = null

    /** The renderer before this one may still have [surface], as in gl.Renderer. */
    private fun showOn(surface: Surface, tries: Int) {
        if (released || screen !== surface || windowSurface != EGL14.EGL_NO_SURFACE) return
        windowSurface = runCatching { egl.createWindowSurface(surface) }.getOrElse {
            if (tries == 0 || tries == 50) EventLog.log("The screen isn't free yet for the ISP renderer${if (tries > 0) ", after 5 s" else ""}", it)
            handler.postDelayed({ showOn(surface, tries + 1) }, 100)
            return
        }
        egl.makeCurrent(windowSurface)
        EGL14.eglSwapInterval(egl.display, 0)
    }

    fun detachSurface() = post {
        screen = null
        releaseWindowSurface()
    }

    private fun releaseWindowSurface() {
        drawnRects = null
        if (windowSurface == EGL14.EGL_NO_SURFACE) return
        egl.makeCurrent(EGL14.EGL_NO_SURFACE)
        egl.destroySurface(windowSurface)
        windowSurface = EGL14.EGL_NO_SURFACE
    }

    /** null shows the plain log, or the phone's picture. [onPhone]: a table on that picture (Looks.bakeForPhone), not on log. */
    fun setLut(lut: CubeLut?, onPhone: Boolean = false) {
        if (lut != null) lutOnPhone = onPhone
        pendingLut = lut
        lutEnabled = lut != null
    }

    // ---- Recording ----

    private class Recording(val recorder: Recorder, val bake: Boolean, val keep: Float, val surface: EGLSurface, val frameNs: Long,
                            val onFailed: (String) -> Unit) {
        var failed = false
        var preroll = true
        var commitPending = false
        var originNs = -1L
        var firstTimestamp = -1L
        var lastTimestamp = -1L
        var dropped = 0
        val gaps = StringBuilder()
        var clipFrames = 0
        var viewFrames = 0
        var clipMs = 0.0
        var slowestMs = 0.0
        var slowestSwapMs = 0.0
        /** Time paused before the frames now being recorded (see Recorder.pauses). */
        var shiftNs = 0L
    }

    private var recording: Recording? = null

    /** [keep]: the share of the image's height the frame holds (its centre band). */
    fun startRecording(recorder: Recorder, fps: Int, bake: Boolean, keep: Float = 1f, onFailed: (String) -> Unit) = handler.post {
        if (released) return@post onFailed("camera closed")
        try {
            check(egl.recordableBits == (if (recorder.config.codec.tenBit) 10 else 8)) { "EGL config doesn't fit the codec's bit depth" }
            recording = Recording(recorder, bake, keep.coerceIn(0.1f, 1f), egl.createWindowSurface(recorder.inputSurface), 1_000_000_000L / fps, onFailed)
            recorder.makeBuffers()
            egl.makeCurrent(windowSurface)
            probe("before the clip")
            probeIn = 45
        } catch (e: Exception) {
            onFailed(e.message ?: e.javaClass.simpleName)
        }
    }

    fun commitRecording() = post { recording?.commitPending = true }

    /** [onStopped] gets a line about the clip's frame timing (GL thread). */
    fun stopRecording(onStopped: (String?) -> Unit) = handler.post {
        if (released) return@post onStopped(null)
        val summary = recording?.let {
            if (!it.failed) {
                egl.makeCurrent(EGL14.EGL_NO_SURFACE)
                egl.destroySurface(it.surface)
            }
            "ISP recording timing: ${it.dropped} frames lost" + (if (it.gaps.isNotEmpty()) " (at${it.gaps})" else "") +
                ", average frame %.1f ms, slowest %.0f ms, slowest encoder hand-over %.0f ms, preview showed %d of %d frames"
                    .format(if (it.clipFrames > 0) it.clipMs / it.clipFrames else 0.0, it.slowestMs, it.slowestSwapMs, it.viewFrames, it.clipFrames) +
                (stab?.summary() ?: "")
        }
        recording = null
        onStopped(summary)
    }

    fun release() {
        val done = CountDownLatch(1)
        handler.post {
            released = true
            recording?.takeIf { !it.failed }?.let { egl.destroySurface(it.surface) }
            recording = null
            runCatching { backdrop?.release() }
            backdrop = null
            releaseWindowSurface()
            runCatching {
                surface?.release()
                surfaceTexture.release()
            }
            runCatching { egl.release() }
            thread.quitSafely()
            done.countDown()
        }
        done.await(2, TimeUnit.SECONDS)
    }

    // ---- Frames ----

    private var statsStart = 0L
    private var statsFrames = 0
    private var statsViews = 0
    private var statsNs = 0L
    private var lastViewNs = 0L
    private var latchNs = 0L
    private var encodeNs = 0L
    private var viewNs = 0L

    /** The shortest time a frame has taken from the sensor to here lately (the ISP's own delay, ~100 ms on the X14). */
    private var minLagNs = Long.MAX_VALUE

    private fun onFrame() {
        val t0 = SystemClock.elapsedRealtimeNanos()
        egl.makeCurrent(windowSurface)
        surfaceTexture.updateTexImage()
        val timestamp = surfaceTexture.timestamp
        val lag = t0 - timestamp
        minLagNs = if (minLagNs == Long.MAX_VALUE) lag else minOf(minLagNs + 100_000L, lag)
        surfaceTexture.getTransformMatrix(texMatrix)
        updateBox()
        val t1 = SystemClock.elapsedRealtimeNanos()
        if (frames == 0L) {
            dataSpace = if (android.os.Build.VERSION.SDK_INT >= 33) surfaceTexture.dataSpace else 0
            Log.i(TAG, "ISP first frame: dataspace 0x%x (%s), transform %s, box %s".format(dataSpace, dataSpaceName(dataSpace),
                texMatrix.joinToString(" ") { "%.3f".format(it) }, box.joinToString(" ") { "%.4f".format(it) }))
        }
        // A lens change can bring buffers of another kind.
        if (android.os.Build.VERSION.SDK_INT >= 33) surfaceTexture.dataSpace.let {
            if (it != dataSpace) {
                EventLog.log("ISP picture: dataspace 0x%x (%s) → 0x%x (%s)".format(dataSpace, dataSpaceName(dataSpace), it, dataSpaceName(it)))
                dataSpace = it
            }
        }
        if (y2y && (native || wantLevels)) {
            senseRange(timestamp)
            stepBridge(if (bridgeAt in 1 until timestamp) ((timestamp - bridgeAt) / 1e9f).coerceAtMost(0.2f) else 0.033f)
            bridgeAt = timestamp
        }
        if (probeIn > 0 && --probeIn == 0) probe("in the clip")
        frames++
        lastFrameMs = SystemClock.elapsedRealtime()
        pendingLut?.let {
            lutTex = uploadLut(it, lutTex)
            lutSize = it.size
            pendingLut = null
        }
        capture?.let { takeCapture(it, timestamp) }
        stepZoom(timestamp)
        stab?.let {
            val shot = shotOf(timestamp)
            // (What the picture is moved by isn't there for it.)
            val moved = aside?.let { a -> max(abs(a[0]), abs(a[1])) } ?: 0f
            it.frame(timestamp, shot?.exposureNs ?: 0L, shot?.skewNs ?: 0L, 1f / (1f / (zoom * madeUp * held) + 2.3f * moved), lensZoom = realRatio / held)
        }
        if (fadesLenses && y2y) runCatching { stepFade(timestamp) }.onFailure {
            fade = null
            fadesLenses = false
            EventLog.log("Lens fades off", it)
        }
        val rec = recording
        val t2 = SystemClock.elapsedRealtimeNanos()
        if (rec != null) encodeFrame(rec, timestamp)
        val t3 = SystemClock.elapsedRealtimeNanos()
        // The viewfinder: every frame, unless frames are waiting behind this one while recording
        // (then at least every 100 ms, as the RAW path does). Waiting shows as a frame arriving
        // later than they usually do: the ISP's own delay is in every frame (measured against the
        // sensor's time alone, every frame counted as late and the viewfinder ran at 8 fps).
        val late = timestampsAreBoottime && lag - minLagNs > 50_000_000L
        if (windowSurface != EGL14.EGL_NO_SURFACE && (rec == null || !late || SystemClock.elapsedRealtimeNanos() - lastViewNs >= 100_000_000L)) {
            drawView()
            EGL14.eglSwapBuffers(egl.display, windowSurface)
            onSwap?.invoke()
            lastViewNs = SystemClock.elapsedRealtimeNanos()
            statsViews++
            rec?.let { if (!it.preroll && !it.recorder.pauses.paused) it.viewFrames++ }
        }
        if (fadesLenses && y2y) runCatching { keepPicture() }.onFailure {
            fadesLenses = false
            fade = null
            EventLog.log("Lens fades off", it)
        }
        val ns = SystemClock.elapsedRealtimeNanos() - t0
        latchNs += t1 - t0
        encodeNs += t3 - t2
        viewNs += t0 + ns - t3
        rec?.takeIf { !it.preroll && !it.recorder.pauses.paused }?.let {
            it.clipMs += ns / 1e6
            it.slowestMs = maxOf(it.slowestMs, ns / 1e6)
        }
        statsNs += ns
        statsFrames++
        val now = SystemClock.elapsedRealtime()
        if (statsStart == 0L) statsStart = now
        if (now - statsStart >= 1000) {
            val secs = (now - statsStart) / 1000.0
            onStats(Stats(statsFrames / secs, statsNs / 1e6 / statsFrames, statsViews / secs, frames, dataSpace, y2y,
                latchNs / 1e6 / statsFrames, encodeNs / 1e6 / statsFrames, viewNs / 1e6 / statsFrames, rec?.dropped ?: 0))
            statsStart = now
            statsFrames = 0
            statsViews = 0
            statsNs = 0
            latchNs = 0
            encodeNs = 0
            viewNs = 0
        }
    }

    /**
     * Where the image sits in the buffer. The SurfaceTexture's matrix also turns the picture for
     * a portrait screen; we want the buffer as the sensor wrote it (rows top first, like the RAW
     * frames), so only its extent is taken: the corners' bounding box.
     */
    private fun updateBox() {
        var x0 = 1f; var y0 = 1f; var x1 = 0f; var y1 = 0f
        for (c in 0 until 4) {
            val s = (c and 1).toFloat()
            val t = (c shr 1).toFloat()
            val x = texMatrix[0] * s + texMatrix[4] * t + texMatrix[12]
            val y = texMatrix[1] * s + texMatrix[5] * t + texMatrix[13]
            x0 = minOf(x0, x); x1 = maxOf(x1, x); y0 = minOf(y0, y); y1 = maxOf(y1, y)
        }
        box[0] = x0; box[1] = y0; box[2] = x1 - x0; box[3] = y1 - y0
    }

    // ---- A soft change of lens (LensFade) ----

    /** The camera changes lenses by itself inside the stream: fade from one to the other. */
    @Volatile var fadesLenses = false
    @Volatile private var zoomHintMs = 0L
    /** The zoom moves: a lens change may be near. */
    fun zoomMoves() { zoomHintMs = SystemClock.elapsedRealtime() }

    private var fade: LensFade? = null
    /** The picture kept is shown instead of the camera's ([IspShot.astray]); for how many frames. */
    private var frozen = false
    private var frozenFor = 0
    /** The picture on screen as of the last frame, ready to be kept, and the one a fade goes out from: the signal, only what the zoom shows, top row first. */
    private val keptTex = IntArray(2)
    private val keptFbo = IntArray(2)
    private val keptW = minOf(width, 1920)
    private val keptH = height * keptW / width
    /** The one of [keptTex] written now. */
    private var keeping = 0
    private var keptFrame = -1L
    private var keptLens: String? = null
    private var keptZoom = 1f
    private var fadeAt = 0L
    private var lastRatio = 1f
    /** What the last frame was seen at: the lens's ratio and all that enlarges it. */
    private var lastZoom = 1f
    /** What the picture on screen came to with everything (up to a fade's own view), and how fast that went (natural logarithm a second). */
    private var shownBefore = 1f
    private var pace = 0f
    private var lookTex = 0
    private var lookFbo = 0
    private val lookPx by lazy { List(2) { ByteBuffer.allocateDirect(LensMatch.W * LensMatch.H * LensMatch.OVER * LensMatch.OVER * 4).order(ByteOrder.nativeOrder()) } }
    private var keptLook: FloatArray? = null
    private var fadesLogged = 0
    private var slowestLookMs = 0.0

    /** After a frame is shown: a copy of it, while a lens change may come with the next one. */
    private fun keepPicture() {
        if (frozen) { keptFrame = frames; return }
        val lens = shotOf(surfaceTexture.timestamp)?.lens
        keptLens = lens
        if (lens == null || fade == null && SystemClock.elapsedRealtime() - zoomHintMs > 3000) return
        if (keptProgram == 0) keptProgram = Gl.renderProgram(IspShaders.vertex, IspShaders.fragment(y2y, kept = true))
        if (keptTex[0] == 0) for (i in 0..1) {
            keptTex[i] = Gl.texture2D(GLES30.GL_RGB10_A2, keptW, keptH, linear = true)
            keptFbo[i] = target(keptTex[i])
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, keptFbo[keeping])
        GLES30.glViewport(0, 0, keptW, keptH)
        drawPicture(2, 2, true, zoomed(null), stab?.warp)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        keptFrame = frames
        keptZoom = lastZoom / (fade?.view(shownZoom)?.get(0) ?: 1f)
    }

    private fun target(tex: Int): Int {
        val fbo = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }[0]
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, tex, 0)
        check(GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER) == GLES30.GL_FRAMEBUFFER_COMPLETE) { "can't draw into a texture" }
        return fbo
    }

    private val wayNoted = StringBuilder()
    private var wayStill = 0
    private var wayLens: String? = null
    private var waysLogged = 0
    /** The zoom as the camera reports it, frame by frame, for the event log: ratios × 100, the lens where it changes, and frames that came late. */
    private fun noteWay(shot: IspShot, dt: Float, moves: Boolean) {
        if (waysLogged >= 200 || !moves && wayNoted.isEmpty()) return
        wayStill = if (moves) 0 else wayStill + 1
        if (wayNoted.length < 700) {
            if (shot.lens != wayLens || wayNoted.isEmpty()) wayNoted.append(" [").append(shot.lens).append(']')
            wayNoted.append(' ').append((shot.zoomRatio * 100).roundToInt())
            if (madeUp > 1.003f) wayNoted.append('>').append((realRatio * madeUp * 100).roundToInt())
            if (held > 1.003f) wayNoted.append('h')
            if (dt > 0.05f) wayNoted.append('!')
        }
        wayLens = shot.lens
        if (wayStill >= 8) {
            waysLogged++
            EventLog.log("Zoom, frame by frame:$wayNoted")
            wayNoted.setLength(0)
        }
    }

    /** Before a frame is shown. */
    private fun stepFade(timestamp: Long) {
        val dt = if (fadeAt in 1 until timestamp) ((timestamp - fadeAt) / 1e9f).coerceAtMost(0.1f) else 0.033f
        fadeAt = timestamp
        val shot = shotOf(timestamp) ?: return
        val seen = realRatio * shownZoom / held // (that has it already)
        val times = seen / lastZoom
        lastZoom = seen
        // Behind a finger it goes at the pace made here, else at the camera's own.
        val goes = ln(shot.zoomRatio / lastRatio) / dt
        noteWay(shot, dt, abs(goes * dt) > 0.002f)
        val paceBefore = pace
        val shownNow = seen / (fade?.view(shownZoom)?.get(0) ?: 1f)
        pace = ln(shownNow / shownBefore) / dt
        shownBefore = shownNow
        if (abs(shot.zoomRatio / lastRatio - 1f) > 0.002f) zoomMoves()
        lastRatio = shot.zoomRatio
        val lens = shot.lens
        val before = frozen
        frozen = shot.astray && lens == keptLens && keptFrame == frames - 1 && frozenFor < 6
        frozenFor = if (frozen) frozenFor + 1 else 0
        if (frozen) {
            if (!before && ++fadesLogged <= 120) EventLog.log("Lens $lens moved at once at zoom %.2f: the picture before stays".format(shot.zoomRatio))
            fade?.let { it.step(dt); it.assume(times); if (it.over) fade = null }
            return
        }
        if (lens != null && keptLens != null && lens != keptLens) {
            if (keptFrame == frames - 1) {
                // By the second, not by the frame: the first frame of another lens can come 8 ms after the last one's.
                // (Taken for a halt, that made the picture shoot 30 % past the finger's place and come back; fork, 2026-12-22.)
                if (wanted > 0f) {
                    // Behind a finger the zoom shown goes evenly by itself.
                    startFade(shot, keptLens, timestamp, follow.speed * dt, 0f)
                    pace = follow.speed
                } else {
                    val by = paceBefore.coerceIn(-5f, 5f)
                    // Only a lens that stood still at its whole frame needs a start: the camera is faster, the same way.
                    val stood = goes * by >= 0f && abs(goes) > abs(by)
                    startFade(shot, keptLens, timestamp, by * dt, if (stood) (goes - by).coerceIn(-4f, 4f) else 0f)
                    pace = by
                }
                shownBefore = seen / (fade?.view(shownZoom)?.get(0) ?: 1f)
            }
            else if (++fadesLogged <= 120) EventLog.log("Lens $keptLens → $lens without a fade: no zoom before it")
            fade?.step(dt)
            return
        }
        val f = fade ?: return
        f.step(dt)
        if (f.over) { fade = null; return }
        if (f.fading) {
            val by = f.size * times
            val fit = if (slowestLookMs < 25) look(by, LensMatch.Offset(f.x * times / by, f.y * times / by, 1f, 0f)) else null
            if (fit != null) f.found(by, fit) else f.assume(times)
            fadeNoted.append(if (fit != null) " %.3f".format(fit.whole.scale) else " -")
        } else {
            f.assume(times)
            if (fadeNoted.isNotEmpty()) {
                // Around 1: the new lens's pictures zoom as the camera says. A step here is one on the screen.
                if (fadesLogged <= 120) EventLog.log("Lens fade, size against the reported zoom:$fadeNoted, slowest comparison %.0f ms".format(slowestLookMs))
                fadeNoted.setLength(0)
            }
        }
    }
    private val fadeNoted = StringBuilder()

    private fun startFade(shot: IspShot, from: String?, timestamp: Long, pace: Float, rush: Float) {
        val t0 = SystemClock.elapsedRealtimeNanos()
        keeping = 1 - keeping // what was just written stays
        lookAt(0) { drawKept(2, 0, false, FULL, null, 1f) }
        keptLook = LensMatch.brightness(lookPx[0])
        var by = lastZoom / keptZoom
        var best: LensMatch.Fit? = null
        fun tryAll(sizes: List<Float>) {
            for (g in sizes) {
                if (worth(best) > 0.95f) return
                val fit = look(g, null) ?: continue
                if (worth(fit) > worth(best)) { best = fit; by = g }
            }
        }
        // A longer lens shows a little less than its number says (3–8 % on the X14, the most near by).
        val first = by * if (ownRatio(shot.lens) > ownRatio(from)) 1.04f else 0.95f
        tryAll(listOf(first))
        if (worth(best) < 0.75f) tryAll(listOf(first * 1.09f, first / 1.09f))
        val at = best?.whole
        if (at != null && by != lookedBy) lookNew(by) // its pixels, for the colours
        val tint = LensMatch.colour(lookPx[0], lookPx[1], at)
        fade = LensFade(by * (at?.scale ?: 1f), by * (at?.dx ?: 0f), by * (at?.dy ?: 0f), tint, best?.bend, pace, rush, shownZoom).also { f -> best?.let { f.found(by, it) } }
        if (++fadesLogged <= 120) EventLog.log(("Lens fade $from → ${shot.lens} at zoom %.2f: " + (if (at == null) "no match, by the zoom's numbers" else "match %.2f, %.0f %% seen") +
            ", size %.3f, off %.1f / %.1f %%, tint %s, %.0f ms%s").format(*listOfNotNull<Any>(shot.zoomRatio, at?.score, best?.let { it.sure * 100 },
            by * (at?.scale ?: 1f), by * (at?.dx ?: 0f) * 100, by * (at?.dy ?: 0f) * 100, tint?.joinToString("/") { "%.2f".format(it) } ?: "none",
            (SystemClock.elapsedRealtimeNanos() - t0) / 1e6, if (shot.timestamp == timestamp) "" else ", the frame's own data late").toTypedArray()))
        // Lenses' pictures that lie apart: what the phone went by. And now and then where they don't, to compare.
        val apart = maxOf(abs(by * (at?.dx ?: 0f)), abs(by * (at?.dy ?: 0f)))
        if (at != null && (apart > 0.03f && apartLogged++ < 12 || apart < 0.01f && closeLogged++ < 6)) {
            EventLog.log("Lenses ${if (apart > 0.03f) "apart" else "in line"} by %.1f %%: ".format(apart * 100) + alignment())
        }
        slowestLookMs = 0.0
    }
    private var apartLogged = 0
    private var closeLogged = 0
    /** What the camera says of how it lines its lenses up, for the event log (IspCamera.alignment). */
    @Volatile var alignment: () -> String = { "" }

    /** A match counts by how alike the pictures are and at how many places: keys of a keyboard also fit one row on, but only a few of them. */
    private fun worth(fit: LensMatch.Fit?) = fit?.let { it.whole.score + 0.3f * it.sure } ?: 0f

    /** The new lens's picture, the middle [by] of what is shown, against the kept one. */
    private fun look(by: Float, last: LensMatch.Offset?): LensMatch.Fit? {
        val t0 = SystemClock.elapsedRealtimeNanos()
        lookNew(by)
        val fit = keptLook?.let { LensMatch.fit(it, LensMatch.brightness(lookPx[1]), last) }?.takeIf { it.whole.score > 0.6f || it.sure > 0.4f }
        slowestLookMs = maxOf(slowestLookMs, (SystemClock.elapsedRealtimeNanos() - t0) / 1e6)
        return fit
    }

    /** The size [lookNew] looked at last. */
    private var lookedBy = 0f
    private fun lookNew(by: Float) {
        val c = zoomed(null) ?: FULL
        lookAt(1) {
            useProgram(2, 0, false, floatArrayOf(0.5f - c[2] * by / 2, 0.5f - c[3] * by / 2, c[2] * by, c[3] * by), stab?.warp)
            drawFrame()
        }
        lookedBy = by
    }

    private fun lookAt(i: Int, draw: () -> Unit) {
        val w = LensMatch.W * LensMatch.OVER
        val h = LensMatch.H * LensMatch.OVER
        if (lookFbo == 0) {
            lookTex = Gl.texture2D(GLES30.GL_RGBA8, w, h, linear = false)
            lookFbo = target(lookTex)
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, lookFbo)
        GLES30.glDisable(GLES30.GL_BLEND)
        GLES30.glDisable(GLES30.GL_SCISSOR_TEST)
        GLES30.glViewport(0, 0, w, h)
        draw()
        lookPx[i].rewind()
        GLES30.glReadPixels(0, 0, w, h, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, lookPx[i])
        lookPx[i].rewind()
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    /** The frame as it's to be seen, with the last lens's picture going out over it. As [useProgram] and [drawFrame]. */
    private fun drawPicture(out: Int, rotationQuarterTurns: Int, mirrored: Boolean, crop: FloatArray?, warp: FloatArray?) {
        val f = fade
        GLES30.glDisable(GLES30.GL_BLEND)
        if (frozen) {
            // The last picture that was where it belongs, at the zoom of now.
            keeping = 1 - keeping
            drawKept(out, rotationQuarterTurns, mirrored, LensFade.keptCrop(crop ?: FULL, floatArrayOf(1f, 0f, 0f), shownZoom, (lastZoom / keptZoom).coerceAtLeast(1f), 0f, 0f), null, 1f)
            keeping = 1 - keeping
            return
        }
        if (f == null) {
            useProgram(out, rotationQuarterTurns, mirrored, crop, warp)
            drawFrame()
            return
        }
        val room = shownZoom
        val view = f.view(room)
        val c = crop ?: FULL
        useProgram(out, rotationQuarterTurns, mirrored, LensFade.newCrop(c, view, room), warp)
        f.tint?.let { t ->
            val k = f.tinted
            GLES30.glUniform3f(Gl.uniform(program, "uTintGain"), 1 + (t[0] - 1) * k, 1 + (t[1] - 1) * k, 1 + (t[2] - 1) * k)
            GLES30.glUniform3f(Gl.uniform(program, "uTintAdd"), t[3] * k, t[4] * k, t[5] * k)
        }
        if (f.fading) {
            GLES30.glUniform2fv(Gl.uniform(program, "uBend"), f.bend.size / 2, f.bend, 0)
            GLES30.glUniform4f(Gl.uniform(program, "uBendAt"), room / f.looked, 0f, 0f, (1f - f.bent) * f.looked / room)
        }
        drawFrame()
        if (!f.fading) return
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFuncSeparate(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA, GLES30.GL_ZERO, GLES30.GL_ONE)
        drawKept(out, rotationQuarterTurns, mirrored, LensFade.keptCrop(c, view, room, f.size, f.keptX, f.keptY), f, f.alpha)
        GLES30.glDisable(GLES30.GL_BLEND)
    }

    private fun drawKept(out: Int, rotationQuarterTurns: Int, mirrored: Boolean, crop: FloatArray, f: LensFade?, alpha: Float) {
        useProgram(out, rotationQuarterTurns, mirrored, crop, null, kept = true)
        GLES30.glUniform1f(Gl.uniform(program, "uKept"), alpha)
        if (f == null) GLES30.glUniform4f(Gl.uniform(program, "uNew"), 0f, 0f, 1f, 1f)
        else {
            val room = shownZoom
            GLES30.glUniform4f(Gl.uniform(program, "uNew"), 0.5f + (f.keptX - f.size / 2) / room, 0.5f + (f.keptY - f.size / 2) / room, f.size / room, f.size / room)
            val s = f.size / f.looked
            GLES30.glUniform2fv(Gl.uniform(program, "uBend"), f.bend.size / 2, f.bend, 0)
            GLES30.glUniform4f(Gl.uniform(program, "uBendAt"), s, f.x / f.looked, f.y / f.looked, -f.bent / s)
        }
        drawFrame()
    }

    // ---- The same brightness across a change of lens, or of who meters ----

    /** What the picture is multiplied by (linear light) while an exposure catches up. */
    private var lift = 1f
    private var bridgeLight = 0f
    private var bridgeS = BRIDGE_S
    private var shownLight = 0f
    private var bridgeLens: String? = null
    private var bridgeAt = 0L
    /** From here on, for a second and a half, no jump in brightness: the camera is about to be exposed another way. */
    fun bridge() = post { startBridge() }
    private fun startBridge() {
        if (shownLight <= 0f) return
        bridgeLight = shownLight
        bridgeS = 0f
    }
    private fun stepBridge(dt: Float) {
        val l = levels ?: return
        val light = IspExposure.lightOf(l, fullNow, !native)
        val lens = levelsShot?.lens
        if (lens != bridgeLens) {
            if (bridgeLens != null) startBridge()
            bridgeLens = lens
        }
        if (bridgeS < BRIDGE_S) {
            bridgeS += dt
            // All of the difference at first, less and less of it in the second half.
            val t = ((bridgeS / BRIDGE_S - 0.5f) * 2f).coerceIn(0f, 1f)
            lift = (bridgeLight / light).coerceIn(0.2f, 8f).pow(1f - t * t * (3f - 2f * t))
        } else lift = 1f
        shownLight = light * lift
    }

    private val range = RangeSense(RangeSense.priorOf(android.os.Build.MODEL))
    /** The native picture's brightness codes at [RangeSense.SHARES], as of the last frame, and whether they are full range (the clip test). */
    @Volatile var levels: FloatArray? = null
        private set
    val fullNow get() = native && range.full
    /** The lens [levels] came through, and what that frame was exposed with. */
    @Volatile var levelsShot: IspShot? = null
        private set
    /** [levels] of the HLG stream as well. */
    @Volatile var wantLevels = false
    private var senseTex = 0
    private var senseFbo = 0
    private var sensePx: ByteBuffer? = null
    private var rangeChanges = 0
    /** Before a native frame is drawn: which range its codes really have. */
    private fun senseRange(timestamp: Long) {
        val w = 64
        val h = 48
        if (senseFbo == 0) {
            senseTex = Gl.texture2D(GLES30.GL_RGBA8, w, h, linear = false)
            senseFbo = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }[0]
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, senseFbo)
            GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, senseTex, 0)
            range.start((dataSpace shr 27) and 7 == 1 || dataSpace == 0x101)
        }
        val px = sensePx ?: ByteBuffer.allocateDirect(4 * w * h).order(ByteOrder.nativeOrder()).also { sensePx = it }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, senseFbo)
        GLES30.glDisable(GLES30.GL_BLEND)
        GLES30.glDisable(GLES30.GL_SCISSOR_TEST)
        GLES30.glViewport(0, 0, w, h)
        useProgram(3, 0, false)
        drawFrame()
        px.rewind()
        GLES30.glReadPixels(0, 0, w, h, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, px)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        val bytes = ByteArray(4 * w * h).also { px.rewind(); px.get(it) }
        val counts = IntArray(256)
        for (i in 0 until w * h) counts[bytes[i * 4].toInt() and 255]++
        val levels = FloatArray(RangeSense.SHARES.size)
        var sum = 0
        var k = 0
        for (c in 0..255) {
            sum += counts[c]
            while (k < levels.size && sum >= RangeSense.SHARES[k] * w * h) levels[k++] = c.toFloat()
        }
        this.levels = levels
        val shot = shotOf(timestamp)
        levelsShot = shot
        val lens = shot?.lens
        if (native && range.see(levels, lens, recording != null) && ++rangeChanges <= 20) {
            EventLog.log("ISP picture: lens $lens now writes ${if (range.full) "full" else "limited"} range (darkest codes %.0f / %.0f)%s".format(levels[0], levels[1], if (recording != null) ", in a clip" else ""))
        }
    }

    private fun isFullRange() = fullRange ?: if (native && y2y) range.full else ((dataSpace shr 27) and 7 == 1) // DataSpace.RANGE_FULL

    /** Red's and blue's share of Y', by the standard the buffer names (DataSpace.STANDARD_*). */
    private fun lumaShares(): Pair<Float, Float> = if (!native) 0.2627f to 0.0593f
    else if (dataSpace in 0x101..0x103) 0.299f to 0.114f // the names from before Android 7: JFIF, BT.601 (the X14's), BT.601 at 525 lines
    else when ((dataSpace shr 16) and 63) {
        2, 3, 4, 5 -> 0.299f to 0.114f // BT.601
        6, 7 -> 0.2627f to 0.0593f
        else -> 0.2126f to 0.0722f
    }
    /** The signal as it is; made of the codes here, as the driver's own conversion lifted the blacks of the X14's 0.6x in a recording (fork, 2026-12-22). */
    private val nativeOut get() = if (y2y) 2 else 3
    /** Nothing is to be done to the phone's picture: it's passed on untouched. */
    private val plain get() = !lutEnabled && abs(saturation - 1f) < 0.001f && abs(vibrance) < 0.001f && abs(gainEv) < 0.01f &&
        abs(toneHighlights) < 0.001f && abs(toneShadows) < 0.001f
    /** IspShaders' uOut for the native picture [withLook] or without. */
    private fun nativeOut(withLook: Boolean) = if (withLook && !plain) 1 else nativeOut

    // What the camera's frames hold, for the event log: as a clip starts and a second into it.
    private var probeIn = -1
    private fun probe(whenIs: String) = runCatching {
        val w = 96
        val h = 72
        val px = readTarget(GLES30.GL_RGBA8, w, h, 3, null, GLES30.GL_UNSIGNED_BYTE, 4 * w * h)
        val first = IntArray(w * h) { px.get(it * 4).toInt() and 255 }.also { it.sort() }
        EventLog.log("ISP picture $whenIs: ${if (y2y) "brightness" else "red"} codes darkest 1 %% %d, 5 %% %d, middle %d, brightest 1 %% %d; dataspace 0x%x (%s, %s)".format(
            first[w * h / 100], first[w * h / 20], first[w * h / 2], first[w * h * 99 / 100], dataSpace, dataSpaceName(dataSpace), if (isFullRange()) "full range" else "limited range"))
    }

    /** The frame with [useProgram]'s program and uniforms. */
    private fun drawFrame() = if (program == stabProgram) StabShader.draw() else GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)

    /** [out]: IspShaders' uOut. [warp]: the frame's stabilization, if any. */
    private fun useProgram(out: Int, rotationQuarterTurns: Int, mirrored: Boolean, crop: FloatArray? = null, warp: FloatArray? = null, kept: Boolean = false) {
        program = if (kept) keptProgram else if (warp != null) stabProgram else plainProgram
        GLES30.glUseProgram(program)
        if (warp != null) StabShader.set(program, warp)
        if (kept) Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, keptTex[1 - keeping]) else Gl.bindTexture(0, GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex)
        GLES30.glUniform3f(Gl.uniform(program, "uTintGain"), 1f, 1f, 1f)
        GLES30.glUniform3f(Gl.uniform(program, "uTintAdd"), 0f, 0f, 0f)
        GLES30.glUniform4f(Gl.uniform(program, "uBendAt"), 0f, 0f, 0f, 0f)
        GLES30.glUniform1i(Gl.uniform(program, "uTex"), 0)
        Gl.bindTexture(1, GLES30.GL_TEXTURE_3D, lutTex)
        GLES30.glUniform1i(Gl.uniform(program, "uOut"), out)
        GLES30.glUniform1i(Gl.uniform(program, "uRotation"), rotationQuarterTurns)
        GLES30.glUniform1i(Gl.uniform(program, "uMirror"), if (mirrored) 1 else 0)
        val c = crop ?: FULL
        val by = aside.takeIf { !kept }
        GLES30.glUniform4f(Gl.uniform(program, "uCrop"), c[0] - (by?.get(0) ?: 0f), c[1] - (by?.get(1) ?: 0f), c[2], c[3])
        if (kept) GLES30.glUniform4f(Gl.uniform(program, "uBox"), 0f, 0f, 1f, 1f)
        else GLES30.glUniform4f(Gl.uniform(program, "uBox"), box[0], box[1], box[2], box[3])
        // An 8-bit code c arrives as c / 255, a 10-bit one as c / 1023.
        val top = if (native) 255f else 1023f
        val unit = if (native) 1f else 4f
        if (isFullRange()) GLES30.glUniform4f(Gl.uniform(program, "uRange"), 0f, 1f, 128f * unit / top, 1f)
        else GLES30.glUniform4f(Gl.uniform(program, "uRange"), 16f * unit / top, top / (219f * unit), 128f * unit / top, top / (224f * unit))
        val (kr, kb) = lumaShares()
        val kg = 1f - kr - kb
        GLES30.glUniform4f(Gl.uniform(program, "uMatrix"), 2 * (1 - kr), 2 * kb * (1 - kb) / kg, 2 * kr * (1 - kr) / kg, 2 * (1 - kb))
        val p = profile
        GLES30.glUniform1f(Gl.uniform(program, "uGain"), if (native) 2f.pow(gainEv) else NOMINAL_GAIN * 2f.pow(gainEv) * if (kept) 1f else lift)
        GLES30.glUniform1i(Gl.uniform(program, "uPhone"), if (native) 1 else 0)
        GLES30.glUniform1i(Gl.uniform(program, "uLutOnPhone"), if (lutOnPhone) 1 else 0)
        GLES30.glUniform1f(Gl.uniform(program, "uLift"), if (kept) 1f else lift.pow(if (native) 1 / 2.2f else 0.5f))
        GLES30.glUniformMatrix3fv(Gl.uniform(program, "uToTarget"), 1, false,
            ColorMath.toGlColumnMajor(ColorMath.convert(Primaries.REC2020, p.primaries)), 0)
        if (native) GLES30.glUniformMatrix3fv(Gl.uniform(program, "uFrom709"), 1, false,
            ColorMath.toGlColumnMajor(ColorMath.convert(Primaries.REC709, p.primaries)), 0)
        GLES30.glUniform1i(Gl.uniform(program, "uCurve"), p.shaderId)
        // The view half, per pixel (PipelineShaders.viewCommon; no baked view LUT in the prototype).
        GLES30.glUniform1i(Gl.uniform(program, "uUseLut"), if (lutEnabled) 1 else 0)
        val lutIn = lutInput?.takeIf { it != p }
        GLES30.glUniform1i(Gl.uniform(program, "uLutConvert"), if (lutIn != null) 1 else 0)
        if (lutIn != null) {
            GLES30.glUniform1i(Gl.uniform(program, "uLutCurve"), lutIn.shaderId)
            GLES30.glUniformMatrix3fv(Gl.uniform(program, "uLutGamut"), 1, false,
                ColorMath.toGlColumnMajor(ColorMath.convert(p.primaries, lutIn.primaries)), 0)
        }
        val toneOn = abs(toneHighlights) > 0.001f || abs(toneShadows) > 0.001f
        GLES30.glUniform1i(Gl.uniform(program, "uTone"), if (toneOn) 1 else 0)
        if (toneOn) {
            GLES30.glUniform1f(Gl.uniform(program, "uToneHi"), toneHighlights)
            GLES30.glUniform1f(Gl.uniform(program, "uToneLo"), toneShadows)
            val toXyz = ColorMath.rgbToXyz(p.primaries)
            GLES30.glUniform3f(Gl.uniform(program, "uLumaW"), toXyz[3].toFloat(), toXyz[4].toFloat(), toXyz[5].toFloat())
        }
        GLES30.glUniform1f(Gl.uniform(program, "uLutSize"), lutSize.toFloat())
        GLES30.glUniform1f(Gl.uniform(program, "uLutStrength"), lutStrength)
        GLES30.glUniform1f(Gl.uniform(program, "uSaturation"), if (out == 1) saturation else 1f)
        GLES30.glUniform1f(Gl.uniform(program, "uVibrance"), if (out == 1) vibrance else 0f)
    }

    private var backdrop: GlassBackdrop? = null
    private var lastGlassNs = 0L
    private var viewTex = 0
    private var viewFbo = 0
    private var viewTexW = 0
    private var viewTexH = 0
    private var copyProgram = 0
    private var maskProgram = 0
    private val density = android.content.res.Resources.getSystem().displayMetrics.density

    /** [again]: the same frame once more, for new glass shapes ([redrawGlass]); the blurred copy is kept. */
    private fun drawView(again: Boolean = false) {
        val quarter = rotation % 2 == 1
        val imgAspect = if (quarter) height.toFloat() / width else width.toFloat() / height
        val place = Renderer.place(imgAspect, frameCrop, bandAcross = !quarter, viewW, viewH, viewFill)
        val vw = place.w
        val vh = place.h
        val letterbox = place.rect
        // The part of the image on screen: the zoom's middle, less what Fill puts past the screen.
        val crop = place.crop(quarter, shownZoom)
        val warp = stab?.warp
        val out = if (native) nativeOut(true) else if (showLook) 1 else 0
        val rects = glassRects
        drawnRects = rects
        if (rects.isNotEmpty()) {
            // The Glass controls show the image behind them (GlassBackdrop), which wants it as a
            // texture: the view is made once at the size it has on screen, of the part on screen
            // only (rows top first, like the RAW path's view textures) and the screen and the
            // glass both draw from that.
            val tw = (if (quarter) vh else vw).coerceAtLeast(2)
            val th = (if (quarter) vw else vh).coerceAtLeast(2)
            ensureViewTarget(tw, th)
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, viewFbo)
            GLES30.glViewport(0, 0, tw, th)
            drawPicture(out, 2, true, crop, warp) // upside down for GL: its row 0 gets the image's top
            val glass = backdrop ?: GlassBackdrop().also { backdrop = it }
            val now = SystemClock.elapsedRealtimeNanos()
            // Every frame behind an open frosted panel, as in Renderer (this source has the time for it in a clip too).
            val refresh = !again && (rects.any { GlassBackdrop.frosted(it, viewH) } ||
                now - lastGlassNs >= if (recording == null) 50_000_000L else 500_000_000L)
            if (refresh) lastGlassNs = now
            glass.prepare(viewTex, tw, th, rotation, mirror, letterbox, viewW, viewH, place.keep, refresh = refresh)
            clearScreen()
            GLES30.glViewport(letterbox[0], letterbox[1], vw, vh)
            if (copyProgram == 0) copyProgram = Gl.renderProgram(IspShaders.vertex, IspShaders.copyFragment)
            GLES30.glUseProgram(copyProgram)
            Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, viewTex)
            GLES30.glUniform1i(Gl.uniform(copyProgram, "uImg"), 0)
            GLES30.glUniform1i(Gl.uniform(copyProgram, "uRotation"), rotation)
            GLES30.glUniform1i(Gl.uniform(copyProgram, "uMirror"), if (mirror) 1 else 0)
            GLES30.glUniform4f(Gl.uniform(copyProgram, "uCrop"), 0f, 0f, 1f, 1f)
            GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
            drawFrameMask(place)
            glass.drawShapes(rects, viewW, viewH, density)
            return
        }
        clearScreen()
        GLES30.glViewport(letterbox[0], letterbox[1], vw, vh)
        drawPicture(out, rotation, mirror, crop, warp)
        drawFrameMask(place)
    }

    private fun clearScreen() {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glViewport(0, 0, viewW, viewH)
        GLES30.glClearColor(0f, 0f, 0f, 1f)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
    }

    private fun ensureViewTarget(w: Int, h: Int) {
        if (w == viewTexW && h == viewTexH && viewTex != 0) return
        if (viewTex != 0) GLES30.glDeleteTextures(1, intArrayOf(viewTex), 0)
        if (viewFbo == 0) viewFbo = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }[0]
        viewTex = Gl.texture2D(GLES30.GL_RGB10_A2, w, h, linear = true)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, viewFbo)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, viewTex, 0)
        viewTexW = w
        viewTexH = h
    }

    /** Darkens what a cropped frame leaves out and draws thin lines at its edges (as Renderer.drawFrameMask). */
    private fun drawFrameMask(place: Renderer.Placement) {
        if (place.keep >= 0.999f) return
        if (maskProgram == 0) maskProgram = Gl.renderProgram(PipelineShaders.displayVertex, PipelineShaders.solidFragment)
        Renderer.frameMask(maskProgram, place)
    }

    private fun encodeFrame(rec: Recording, captured: Long) {
        if (rec.failed) return
        // Paused (Recorder.pause): this frame isn't recorded, and after a pause frames move back by
        // the time paused, as in gl/Renderer and as the audio does. Without it the picture ran on
        // through a pause while the sound stopped, and the two were apart from there on.
        val shift = rec.recorder.pauses.shift(captured) ?: return
        if (shift != rec.shiftNs) {
            rec.shiftNs = shift
            rec.lastTimestamp = -1L // the frame interval across the pause isn't a loss
        }
        val timestamp = captured - shift
        if (rec.originNs < 0) {
            rec.originNs = timestamp
            rec.recorder.onFirstVideoFrame(timestamp)
        }
        if (rec.commitPending) {
            rec.commitPending = false
            rec.preroll = false
            rec.recorder.commit(timestamp)
            rec.firstTimestamp = timestamp
            rec.lastTimestamp = -1L
        }
        if (!rec.preroll && rec.lastTimestamp >= 0) {
            val lost = ((timestamp - rec.lastTimestamp).toDouble() / rec.frameNs).roundToInt() - 1
            if (lost > 0) {
                rec.dropped += lost
                if (rec.gaps.length < 120) rec.gaps.append(" %.2f s ×%d".format((timestamp - rec.firstTimestamp) / 1e9, lost))
            }
        }
        rec.lastTimestamp = timestamp
        if (!rec.preroll) rec.clipFrames++
        val ok = runCatching { egl.makeCurrent(rec.surface) }.isSuccess
        if (!ok) return encoderFailed(rec, "eglMakeCurrent failed")
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glDisable(GLES30.GL_BLEND)
        GLES30.glViewport(0, 0, rec.recorder.width, rec.recorder.height)
        // Half turns baked in like the RAW path (a front camera is upside down in landscape);
        // the frame's centre band of the image (open gate: all of it).
        val keep = rec.keep
        drawPicture(if (native) nativeOut(rec.bake) else if (rec.bake) 1 else 0, if (rotation == 2) 2 else 0, mirror, zoomed(floatArrayOf(0f, (1f - keep) / 2f, 1f, keep)), stab?.warp)
        EGLExt.eglPresentationTimeANDROID(egl.display, rec.surface, timestamp - rec.originNs)
        val s0 = SystemClock.elapsedRealtimeNanos()
        val swapped = EGL14.eglSwapBuffers(egl.display, rec.surface)
        if (!rec.preroll) rec.slowestSwapMs = maxOf(rec.slowestSwapMs, (SystemClock.elapsedRealtimeNanos() - s0) / 1e6)
        egl.makeCurrent(windowSurface)
        if (!swapped) encoderFailed(rec, "eglSwapBuffers failed")
    }

    private fun encoderFailed(rec: Recording, why: String) {
        rec.failed = true
        runCatching {
            egl.makeCurrent(windowSurface)
            egl.destroySurface(rec.surface)
        }
        EventLog.log("ISP recording stopped: the encoder's surface failed ($why)")
        rec.onFailed(why)
    }

    // ---- Probe captures (what the ISP delivers, pixel for pixel) ----

    /**
     * [count] frames' [crop]×[crop] pixels around ([centreX], [centreY]) of the frame as the sampler returns them (Y'CbCr codes with
     * GL_EXT_YUV_target, else the driver's R'G'B'), each as 16-bit triples (value × 65535), their
     * sensor timestamps, and the first frame whole as the HLG signal at [thumbWidth] px (8-bit).
     */
    class Capture(val count: Int, val crop: Int, val thumbWidth: Int, val centreX: Float = 0.5f, val centreY: Float = 0.5f, val onDone: (Capture) -> Unit) {
        val frames = ArrayList<ShortArray>()
        val timestamps = ArrayList<Long>()
        var thumb: Bitmap? = null
        var y2y = false
        var fullRange = false
        var dataSpace = 0
        var error: String? = null
    }

    private var capture: Capture? = null

    fun capture(c: Capture) = post { capture = c }

    private fun takeCapture(c: Capture, timestamp: Long) {
        try {
            c.y2y = y2y
            c.fullRange = isFullRange()
            c.dataSpace = dataSpace
            if (c.frames.isEmpty()) {
                val tw = c.thumbWidth
                val th = tw * height / width
                val bytes = readTarget(GLES30.GL_RGBA8, tw, th, 2, null, GLES30.GL_UNSIGNED_BYTE, 4 * tw * th)
                c.thumb = Bitmap.createBitmap(tw, th, Bitmap.Config.ARGB_8888).apply { copyPixelsFromBuffer(bytes) }
            }
            val n = c.crop
            // The crop's centre as asked, kept inside the frame; whole pixels so nothing is resampled.
            val x0 = (c.centreX * width - n / 2f).roundToInt().coerceIn(0, width - n)
            val y0 = (c.centreY * height - n / 2f).roundToInt().coerceIn(0, height - n)
            val cropBox = floatArrayOf(x0.toFloat() / width, y0.toFloat() / height, n.toFloat() / width, n.toFloat() / height)
            val floats = readTarget(GLES30.GL_RGBA32F, n, n, 3, cropBox, GLES30.GL_FLOAT, 16 * n * n).asFloatBuffer()
            val out = ShortArray(n * n * 3)
            for (i in 0 until n * n) for (k in 0 until 3) out[i * 3 + k] = (floats.get(i * 4 + k).coerceIn(0f, 1f) * 65535f).roundToInt().toShort()
            c.frames += out
            c.timestamps += timestamp
        } catch (e: Exception) {
            c.error = e.message ?: e.javaClass.simpleName
        }
        if (c.frames.size >= c.count || c.error != null) {
            capture = null
            c.onDone(c)
        }
    }

    /** Draws the current frame ([out]: uOut) into a [w]×[h] texture of [format] and reads it back; row 0 = the image's top. */
    private fun readTarget(format: Int, w: Int, h: Int, out: Int, crop: FloatArray?, type: Int, bytes: Int): ByteBuffer {
        val tex = Gl.texture2D(format, w, h, linear = false)
        val fbo = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }[0]
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, tex, 0)
        try {
            check(GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER) == GLES30.GL_FRAMEBUFFER_COMPLETE) { "can't render to format 0x%x".format(format) }
            GLES30.glViewport(0, 0, w, h)
            // Rotation 2 + mirror = upside down: GL's row 0 is the bottom, so the read comes back top first.
            useProgram(out, 2, true, crop)
            drawFrame()
            val buf = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())
            GLES30.glReadPixels(0, 0, w, h, GLES30.GL_RGBA, type, buf)
            Gl.check("ISP capture")
            return buf
        } finally {
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
            GLES30.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
            GLES30.glDeleteTextures(1, intArrayOf(tex), 0)
        }
    }

    private fun uploadLut(lut: CubeLut, old: Int = 0): Int {
        if (old != 0) GLES30.glDeleteTextures(1, intArrayOf(old), 0)
        val n = lut.size
        val rgba = FloatArray(n * n * n * 4)
        for (i in 0 until n * n * n) {
            rgba[i * 4] = lut.rgb[i * 3]
            rgba[i * 4 + 1] = lut.rgb[i * 3 + 1]
            rgba[i * 4 + 2] = lut.rgb[i * 3 + 2]
            rgba[i * 4 + 3] = 1f
        }
        val buf = ByteBuffer.allocateDirect(rgba.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().put(rgba)
        buf.rewind()
        val tex = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, tex)
        GLES30.glTexStorage3D(GLES30.GL_TEXTURE_3D, 1, GLES30.GL_RGBA16F, n, n, n)
        GLES30.glTexSubImage3D(GLES30.GL_TEXTURE_3D, 0, 0, 0, 0, n, n, n, GLES30.GL_RGBA, GLES30.GL_FLOAT, buf)
        for (p in intArrayOf(GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_TEXTURE_MAG_FILTER)) GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, p, GLES30.GL_LINEAR)
        for (p in intArrayOf(GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_TEXTURE_WRAP_R)) {
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, p, GLES30.GL_CLAMP_TO_EDGE)
        }
        return tex
    }

    companion object {
        private const val TAG = "AuthRec"
        private val FULL = floatArrayOf(0f, 0f, 1f, 1f)
        /** HLG's 18 % grey (signal 0.38, scene light 0.38² / 3) to the log curves' 0.18. */
        /** For how long a change of lens is evened out. */
        private const val MOST_MADE_UP = 2.2f
        private const val BRIDGE_S = 1.5f
        const val NOMINAL_GAIN = 0.18f / (0.38f * 0.38f / 3f)

        fun dataSpaceName(d: Int): String {
            val standard = (d shr 16) and 0x3f
            val transfer = (d shr 22) and 0x1f
            val range = (d shr 27) and 7
            return "standard ${when (standard) { 1 -> "BT709"; 6 -> "BT2020"; 10 -> "P3"; else -> "$standard" }}, " +
                "transfer ${when (transfer) { 2 -> "sRGB"; 3 -> "SMPTE170M"; 7 -> "PQ"; 8 -> "HLG"; else -> "$transfer" }}, " +
                "range ${when (range) { 1 -> "full"; 2 -> "limited"; else -> "$range" }}"
        }
    }
}
