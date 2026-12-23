package com.authrec.camera

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Handler
import android.os.SystemClock
import android.util.Size
import com.authrec.EventLog

/**
 * All back lenses in one session of one logical camera ([LogicalZoom]), each with a RAW stream of
 * its own ([RawCamera]s made with this deck). Which of them run is a matter of the next request:
 * the lens in use alone, or with it the one a zoom is about to reach, so that it is delivering by
 * the time it is needed. Nothing is closed or opened for a lens change.
 *
 * The X14 refuses its 0.6x and 1x as two open cameras (MAX_CAMERAS_IN_USE), but streams RAW from
 * both, 30 a second each, inside one (WarmLensActivity, 2026-12-22); starting a prepared
 * stream takes it about 200 ms, starting a camera 550–700.
 *
 * Everything runs on [handler]'s thread but [cams], [show] and the calls the [RawCamera]s pass on.
 */
internal class LensDeck(private val context: Context, private val handler: Handler, private val id: String, private val onFailure: (String) -> Unit) {
    /** Set once, before [open]. */
    var cams: List<RawCamera> = emptyList()

    private val manager = context.getSystemService(CameraManager::class.java)
    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var generation = 0
    private var opened = false
    /** The lens whose settings, focus and metering count: the camera's own 3A runs on it. */
    private var lead: RawCamera? = null
    private var running: List<RawCamera> = emptyList()

    /** The camera's own small picture, for its brightness (RawCamera's metering stream; one for all). */
    private val metering: ImageReader = (manager.getCameraCharacteristics(id).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        ?.getOutputSizes(ImageFormat.YUV_420_888)?.filter { it.width >= 320 && kotlin.math.abs(it.width * 3 - it.height * 4) < 16 }
        ?.minByOrNull { it.width * it.height } ?: Size(640, 480)).let { ImageReader.newInstance(it.width, it.height, ImageFormat.YUV_420_888, 2) }.apply {
        setOnImageAvailableListener({ r -> r.acquireLatestImage()?.use { img -> cams.forEach { it.noteIspPicture(img) } } }, handler)
    }

    /** Exposure and white balance stay as they are: [lead] only focuses for a moment, and what it sees isn't what is shown. */
    private var holdLight = false

    /** [run] deliver, by [lead]'s zoom (one of them, or not). Any thread. */
    fun show(lead: RawCamera, run: List<RawCamera>, holdLight: Boolean = false) = handler.post {
        this.lead = lead
        this.holdLight = holdLight
        running = run.distinct()
        apply(false)
    }

    /** One request serves all lenses: the settings are everyone's. */
    fun settings(s: CaptureSettings) = cams.forEach { it.prepare(s) }

    /** [cam]'s zoom and coordinates from the next request on (a tapped spot is a place in its picture). */
    fun leadBy(cam: RawCamera) = handler.post {
        lead = cam
        holdLight = false
    }

    @SuppressLint("MissingPermission") // CameraActivity checks CAMERA before opening
    fun open(first: RawCamera) {
        cams.forEach { it.noteOpening() }
        handler.post {
            if (opened) return@post
            opened = true
            if (lead == null) { lead = first; running = listOf(first) }
            val gen = ++generation
            val t0 = SystemClock.elapsedRealtime()
            EventLog.log("Opening camera $id with ${cams.size} lenses")
            try {
                manager.openCamera(id, object : CameraDevice.StateCallback() {
                    override fun onOpened(d: CameraDevice) {
                        if (gen != generation) return d.close()
                        device = d
                        configure(d, gen, t0)
                    }
                    override fun onDisconnected(d: CameraDevice) {
                        d.close()
                        if (gen == generation) fail("camera disconnected (another app took it, or the camera service restarted)")
                    }
                    override fun onError(d: CameraDevice, error: Int) {
                        d.close()
                        if (gen == generation) fail("camera error $error")
                    }
                }, handler)
            } catch (e: Exception) {
                fail("can't open camera $id: ${e.message}")
            }
        }
    }

    private fun configure(d: CameraDevice, gen: Int, t0: Long) {
        try {
            d.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR,
                cams.map { it.rawOutput() } + OutputConfiguration(metering.surface), { handler.post(it) },
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        if (gen != generation) return s.close()
                        session = s
                        EventLog.log("Camera $id: ${cams.size} RAW streams prepared after ${SystemClock.elapsedRealtime() - t0} ms")
                        apply(false)
                    }
                    override fun onConfigureFailed(s: CameraCaptureSession) {
                        if (gen == generation) fail("session with ${cams.size} RAW streams rejected")
                    }
                }))
        } catch (e: Exception) {
            fail("session with ${cams.size} RAW streams failed: ${e.message}")
        }
    }

    /** The repeating request as things stand. Camera thread. */
    fun apply(triggerAf: Boolean) {
        val d = device ?: return
        val s = session ?: return
        val cam = lead ?: return
        val now = running
        try {
            val builder = cam.buildRequest(d, now.map { it.reader.surface } + metering.surface)
            if (holdLight) {
                builder.set(CaptureRequest.CONTROL_AE_LOCK, true)
                builder.set(CaptureRequest.CONTROL_AWB_LOCK, true)
            }
            val callback = object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(cs: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                    // Each lens goes by its own result; the logical camera's is only the lead's to fall back on.
                    for (c in now) if (now.size == 1 || c.hasOwnResult(result)) c.captureCallback.onCaptureCompleted(cs, request, result)
                }
                override fun onCaptureFailed(cs: CameraCaptureSession, request: CaptureRequest, failure: android.hardware.camera2.CaptureFailure) =
                    cam.captureCallback.onCaptureFailed(cs, request, failure)
            }
            s.setRepeatingRequest(builder.build(), callback, handler)
            if (triggerAf && cam.takesAfTrigger()) {
                builder.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START)
                s.capture(builder.build(), callback, handler)
            }
        } catch (e: Exception) {
            EventLog.log("Camera $id: request not applied: ${e.message}")
        }
    }

    private fun fail(reason: String) {
        EventLog.log("Camera $id with ${cams.size} lenses failed: $reason")
        closeNow()
        onFailure(reason)
    }

    fun close() = handler.post { closeNow() }

    /** Closes the camera and every lens's reader. */
    fun release() = handler.post {
        closeNow()
        cams.forEach { it.releaseReader() }
        metering.close()
    }

    private fun closeNow() {
        generation++
        opened = false
        runCatching { session?.close() }
        session = null
        runCatching { device?.close() }
        device = null
    }
}
