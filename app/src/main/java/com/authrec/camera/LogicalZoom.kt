package com.authrec.camera

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.os.Build
import android.util.Range
import com.authrec.EventLog
import com.authrec.isp.IspCamera
import com.authrec.isp.IspWait
import kotlin.math.abs
import kotlin.math.hypot

/**
 * One camera id that stands for several back lenses and changes between them by its zoom
 * (Android's logical multi-camera): the way the phone's own camera app zooms. The stream runs on
 * while the phone swaps the sensor behind it, lines the pictures up and evens out their colour, so
 * a zoom through the lenses has no break, in a clip either. Only for the ISP source: a RAW stream
 * belongs to one sensor.
 */
class LogicalZoom private constructor(
    val id: String,
    /** 35 mm-equivalent focal length at zoom ratio 1. */
    private val baseMm: Float,
    private val range: Range<Float>,
    /** The lenses behind it: their ids and equivalent focal lengths. */
    private val behind: List<Pair<String, Float>>,
) {
    private val lensMm get() = behind.map { it.second }
    /** The zoom ratio from which lens [id] can show what is asked: under it, it stands at its whole frame, whatever ratio the camera reports. */
    fun ownRatio(id: String?): Float = behind.firstOrNull { it.first == id }?.let { it.second / baseMm } ?: 0f
    /**
     * Where the camera is made to wait before its next lens takes over (IspWait); null: nowhere. Measured on the X14 (2026-12-24,
     * camera 8, frame by frame): from 0.70 on it moves the 0.6x's picture, evenly up to the change of lens, to where it takes
     * the 1x's to lie. Mostly that is right to 1 %. But with something near by, and now and then on the first zoom after the
     * start, it was off by 12 to 27 %, in and out: a lunge into the corner. Asked for 0.70 and then 1.02 it doesn't move it at
     * all. The same with the 1x's picture from 2.30 on: by 5 % and 21 % within a frame each, on the way to a 2.58 that
     * it shows with its 1x all the same (its 2.6x comes from 2.61 on).
     */
    internal val waits: IspWait? get() {
        if (!Build.MODEL.startsWith("23127PN0C") || behind.size < 2 || !near(behind[0].second / baseMm, 0.6f)) return null
        val tele = behind.getOrNull(2)?.let { near(it.second / baseMm, 2.58f) } == true
        return IspWait(0.70f, behind[1].second / baseMm * 0.999f, behind[0].first, if (tele) 2.26f else Float.MAX_VALUE, if (tele) 2.605f else Float.MAX_VALUE)
    }
    /** Its longest lens, where that's clearly a tele: id and equivalent focal length. */
    val tele: Pair<String, Float>? get() = behind.lastOrNull()?.takeIf { it.second > baseMm * 1.7f }

    /** Other cameras that zoom through the very same lenses: they can be worse or better at it ([forVideo]). */
    private var twins: List<LogicalZoom> = emptyList()

    /**
     * The one of this camera and its twins to take the phone's own video from (the ISP source): the first not in
     * [skipping]. The X14's camera 5 delivers 18 frames a second of its 0.6x whatever is asked of it, its camera 8, with
     * the same three lenses, all 30 (tools/mac.sh widetest, 2026-12-22). For RAW camera 5 is as good as any.
     */
    fun forVideo(skipping: Set<String>): LogicalZoom = (listOf(this) + twins).firstOrNull { it.id !in skipping && it.id !in KNOWN_SKIPPING } ?:
        (listOf(this) + twins).firstOrNull { it.id !in skipping } ?: this

    /**
     * [l] as a RAW stream of this camera (camera.LensDeck), or null where it hasn't got it as good:
     * a sensor can offer fewer bits there than through its own id.
     */
    fun rawLens(context: Context, l: Lens): Lens? {
        if (!covers(l)) return null
        val cm = context.getSystemService(CameraManager::class.java)
        val pid = behind.minByOrNull { abs(it.second - l.equivFocalMm) }?.first ?: return null
        val own = cm.getCameraCharacteristics(l.sensorId)
        val here = cm.getCameraCharacteristics(pid)
        val size = LensProbe.rawSize(here)
        val white = here.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 0
        val ownWhite = own.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 0
        if (size == null || white < ownWhite || size.width < l.rawWidth * 0.98f) {
            EventLog.log("Lens ${l.label} as $id/$pid: RAW $size with white $white, less than its own ${l.rawWidth}x${l.rawHeight} with $ownWhite")
            return null
        }
        val own1 = ratio(l.equivFocalMm).let { if (abs(it - 1f) < 0.02f) 1f else it }
        // The X14 takes its 2.6x only from a zoom of 3.04–3.11 on (and leaves it again under 2.26): at
        // 2.58 that lens streams, but it's the 1x the camera focuses. Its RAW is whole at any zoom.
        val over = if (own1 > 1.2f) minOf(1.25f, range.upper / own1) else 1f
        return l.copy(overZoom = over, openId = id, physicalId = pid, zoomRatio = own1 * over, logicalStream = true, rawWidth = size.width, rawHeight = size.height)
    }
    /** Whether [l]'s field of view is one of this camera's own lenses', within its zoom. */
    fun covers(l: Lens) = !l.front && lensMm.any { near(it, l.equivFocalMm) } &&
        l.equivFocalMm / baseMm >= range.lower * 0.95f && l.equivFocalMm / baseMm <= range.upper

    /** The zoom ratio for a field of view of [mm] (35 mm equivalent), as far as the camera goes. */
    fun ratio(mm: Float): Float = (mm / baseMm).coerceIn(range.lower, range.upper)

    /** What is left to enlarge past the camera's longest zoom. */
    fun digital(mm: Float): Float = (mm / baseMm / ratio(mm)).coerceAtLeast(1f)

    override fun toString() = "camera $id, zoom %.2f–%.1f, lenses %s mm".format(range.lower, range.upper, lensMm.joinToString("/") { "%.0f".format(it) })

    companion object {
        private val KNOWN_SKIPPING = if (Build.MODEL.startsWith("23127PN0C")) setOf("5") else emptySet()

        private fun near(a: Float, b: Float) = abs(a / b - 1f) < 0.08f

        private fun equivMm(c: CameraCharacteristics): Float? {
            val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return null
            val sensor = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: return null
            return focal * 43.27f / hypot(sensor.width, sensor.height)
        }

        /**
         * The logical back camera with 10-bit HLG video that covers the most of [lenses], at least
         * two; null where there is none. Hidden ids too, as [LensProbe] looks for them. What each
         * candidate offers goes to the event log. Opens nothing.
         */
        fun find(context: Context, lenses: List<Lens>): LogicalZoom? {
            val cm = context.getSystemService(CameraManager::class.java)
            val listed = runCatching { cm.cameraIdList.toList() }.getOrDefault(emptyList())
            val ids = (listed + lenses.map { it.openId } + (0..20).map { "$it" }).distinct()
            val found = ids.mapNotNull { id ->
                val c = runCatching { cm.getCameraCharacteristics(id) }.getOrNull() ?: return@mapNotNull null
                if (c.get(CameraCharacteristics.LENS_FACING) != CameraMetadata.LENS_FACING_BACK) return@mapNotNull null
                val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: return@mapNotNull null
                if (CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA !in caps) return@mapNotNull null
                val range = c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) ?: return@mapNotNull null
                val base = equivMm(c) ?: return@mapNotNull null
                val behind = c.physicalCameraIds.mapNotNull { p -> runCatching { equivMm(cm.getCameraCharacteristics(p)) }.getOrNull()?.let { p to it } }.sortedBy { it.second }
                val hlg = IspCamera.offersHlg10(context, id)
                val zoom = LogicalZoom(id, base, range, behind)
                EventLog.log("Logical $zoom (ids ${c.physicalCameraIds.joinToString("/")}), " + (if (hlg) "HLG10" else "no HLG10") +
                    ", video stabilization modes ${c.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)?.joinToString("/") ?: "none"}" +
                    (if (id in listed) "" else ", hidden") +
                    ", settings per lens: " + (runCatching { c.availablePhysicalCameraRequestKeys?.joinToString { it.name.removePrefix("android.") } }.getOrNull()?.ifEmpty { null } ?: "none") +
                    ", focus distances " + c.physicalCameraIds.joinToString("/") { p ->
                        when (runCatching { cm.getCameraCharacteristics(p).get(CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION) }.getOrNull()) {
                            CameraMetadata.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_CALIBRATED -> "calibrated"
                            CameraMetadata.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_APPROXIMATE -> "approximate"
                            CameraMetadata.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_UNCALIBRATED -> "uncalibrated"
                            else -> "?"
                        }
                    })
                zoom.takeIf { hlg && IspCamera.streamSize(context, id, false) != null }
            }
            if (Build.VERSION.SDK_INT >= 30) runCatching {
                EventLog.log("Cameras that may run together: " + cm.concurrentCameraIds.joinToString { it.joinToString("+") }.ifEmpty { "none" })
            }
            fun count(z: LogicalZoom) = lenses.filter { z.covers(it) }.map { "%.0f".format(it.equivFocalMm) }.distinct().size
            val best = found.maxByOrNull { count(it) }?.takeIf { count(it) >= 2 } // the first of equals: listed ids lead
            best?.let { b -> b.twins = found.filter { it !== b && it.behind.map { l -> l.first } == b.behind.map { l -> l.first } } }
            EventLog.log("Zoom through the lenses: " + (best?.let { b -> "$b" + if (b.twins.isEmpty()) "" else ", the same through camera ${b.twins.joinToString("/") { it.id }}" } ?: "no camera for it"))
            return best
        }
    }
}
