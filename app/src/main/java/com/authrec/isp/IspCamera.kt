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
    /** AE compensation in the camera's steps. */
    val evSteps: Int = 0,
    /** false: the plain 8-bit stream (to compare). */
    val hlg: Boolean = true,
    val aeLock: Boolean = false,
    val awbLock: Boolean = false,
    /** With [tonemap] = CONTRAST_CURVE: out = in^(1/gamma) instead of the straight line (lab: what the curve acts on). */
    val curveGamma: Float = 1f,
)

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
    val zoom: Float,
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
    fun open(target: Surface, modes: IspModes) = handler.post {
        openRequestedMs = android.os.SystemClock.elapsedRealtime()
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
                        if (gen != generation) { s.close(); return }
                        session = s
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

    /** Changes the request of the running session (stabilization needs a new session: reopen). */
    fun update(modes: IspModes) = handler.post {
        this.modes = modes
        applyModes()
    }

    private fun applyModes() {
        val d = device ?: return
        val s = session ?: return
        try {
            s.setRepeatingRequest(request(d).build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(cs: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                    latestResult = result
                    resultsSeen++
                }
            }, handler)
        } catch (e: Exception) {
            fail("request refused: ${e.message}")
        }
    }

    private fun request(d: CameraDevice) = d.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
        target?.let { addTarget(it) }
        logical?.let { addTarget(it.surface) }
        val m = modes
        set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(m.fps, m.fps))
        if (zoom != 1f) set(CaptureRequest.CONTROL_ZOOM_RATIO, zoom)
        if (m.evSteps != 0) set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, m.evSteps)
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
            "active ${g(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)} AE ${g(CaptureResult.CONTROL_AE_STATE)}"
    }

    fun close() = handler.post { closeNow() }

    private fun closeNow() {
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
