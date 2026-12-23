package com.authrec.color

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * A simple, LUT-bakeable grade on top of a log profile: log → linear → Rec.709 → exposure and
 * white balance → filmic tone curve → contrast / highlights / shadows → colour (saturation,
 * vibrance, colour mixer) → split toning → fade. Every built-in "film" look is just a preset of
 * these parameters, and the look editor edits the same parameters, so any look can be tweaked
 * and exported as a .cube.
 */
data class LookParams(
    /** Stops. */
    val exposure: Float = 0f,
    /** −1..1 */
    val contrast: Float = 0f,
    /** −1..1; negative rolls highlights off softly. */
    val highlights: Float = 0f,
    /** −1..1; positive opens shadows up. */
    val shadows: Float = 0f,
    /** 0..1; lifts blacks and lowers whites like a faded print. */
    val fade: Float = 0f,
    /** −1 (cool) .. 1 (warm). */
    val temperature: Float = 0f,
    /** −1 (green) .. 1 (magenta). */
    val tint: Float = 0f,
    /** 0..2 */
    val saturation: Float = 1f,
    /** −1..1; changes muted colours more than already-saturated ones. */
    val vibrance: Float = 0f,
    /** Hue in degrees and amount 0..1 tinting the shadows. */
    val shadowHue: Float = 210f,
    val shadowTint: Float = 0f,
    val highlightHue: Float = 40f,
    val highlightTint: Float = 0f,
    val mono: Boolean = false,
    /**
     * Colour mixer, one value per [Looks.MIX_BANDS] band: hue shift in degrees (−30..30, positive
     * turns red towards yellow, yellow towards green and so on), saturation −1..1 (−1 = grey) and
     * lightness −1..1. Colours between two bands get a blend of both.
     */
    val mixHue: List<Float> = NO_MIX,
    val mixSat: List<Float> = NO_MIX,
    val mixLum: List<Float> = NO_MIX,
    /**
     * Which tonal maths: 1 = as first shipped (a positive [shadows] adds to the dark end, black
     * included, which greys the blacks), 2 = a positive [shadows] is a gain on the darks that
     * leaves black black. Looks saved before 2 existed, the built-ins and the look AI's are 1 and
     * render as they always did; the editor's Shadows slider writes 2.
     */
    val tone: Int = 1,
    /**
     * Custom tone curve after the tonal sliders: points as x, y pairs (display brightness in and
     * out, 0..1, x rising), joined smoothly ([ToneCurve]). Empty: none.
     */
    val curve: List<Float> = emptyList(),
) {
    val hasMix get() = mixHue.any { it != 0f } || mixSat.any { it != 0f } || mixLum.any { it != 0f }

    fun toJson(): JSONObject = JSONObject().apply {
        put("exposure", exposure.toDouble()); put("contrast", contrast.toDouble())
        put("highlights", highlights.toDouble()); put("shadows", shadows.toDouble())
        put("fade", fade.toDouble()); put("temperature", temperature.toDouble()); put("tint", tint.toDouble())
        put("saturation", saturation.toDouble()); put("vibrance", vibrance.toDouble())
        put("shadowHue", shadowHue.toDouble()); put("shadowTint", shadowTint.toDouble())
        put("highlightHue", highlightHue.toDouble()); put("highlightTint", highlightTint.toDouble())
        put("mono", mono)
        if (hasMix) {
            put("mixHue", JSONArray(mixHue.map { it.toDouble() }))
            put("mixSat", JSONArray(mixSat.map { it.toDouble() }))
            put("mixLum", JSONArray(mixLum.map { it.toDouble() }))
        }
        // Only when used: a look without them is the same file as before they existed.
        if (tone != 1) put("tone", tone)
        if (curve.isNotEmpty()) put("curve", JSONArray(curve.map { it.toDouble() }))
    }

    companion object {
        val NO_MIX: List<Float> = List(8) { 0f }

        private fun bands(j: JSONObject, key: String): List<Float> {
            val a = j.optJSONArray(key) ?: return NO_MIX
            return List(NO_MIX.size) { i -> a.optDouble(i, 0.0).toFloat() }
        }

        fun fromJson(j: JSONObject) = LookParams(
            exposure = j.optDouble("exposure", 0.0).toFloat(),
            contrast = j.optDouble("contrast", 0.0).toFloat(),
            highlights = j.optDouble("highlights", 0.0).toFloat(),
            shadows = j.optDouble("shadows", 0.0).toFloat(),
            fade = j.optDouble("fade", 0.0).toFloat(),
            temperature = j.optDouble("temperature", 0.0).toFloat(),
            tint = j.optDouble("tint", 0.0).toFloat(),
            saturation = j.optDouble("saturation", 1.0).toFloat(),
            vibrance = j.optDouble("vibrance", 0.0).toFloat(),
            shadowHue = j.optDouble("shadowHue", 210.0).toFloat(),
            shadowTint = j.optDouble("shadowTint", 0.0).toFloat(),
            highlightHue = j.optDouble("highlightHue", 40.0).toFloat(),
            highlightTint = j.optDouble("highlightTint", 0.0).toFloat(),
            mono = j.optBoolean("mono", false),
            mixHue = bands(j, "mixHue"),
            mixSat = bands(j, "mixSat"),
            mixLum = bands(j, "mixLum"),
            tone = j.optInt("tone", 1),
            curve = ToneCurve.clean(j.optJSONArray("curve")?.let { a -> List(a.length()) { a.optDouble(it, 0.0).toFloat() } } ?: emptyList()),
        )
    }
}

/**
 * A tone curve through points (x, y pairs, 0..1, x rising): a monotone cubic between them
 * (Fritsch–Carlson), so it passes through every point and never swings past one. Flat before
 * the first point and after the last.
 */
class ToneCurve(points: List<Float>) {
    private val n = points.size / 2
    private val xs = DoubleArray(n) { points[2 * it].toDouble() }
    private val ys = DoubleArray(n) { points[2 * it + 1].toDouble() }
    private val m = DoubleArray(n)

    init {
        val d = DoubleArray(n - 1) { (ys[it + 1] - ys[it]) / (xs[it + 1] - xs[it]) }
        m[0] = d[0]
        m[n - 1] = d[n - 2]
        for (k in 1 until n - 1) m[k] = if (d[k - 1] * d[k] <= 0) 0.0 else (d[k - 1] + d[k]) / 2
        for (k in 0 until n - 1) {
            if (d[k] == 0.0) { m[k] = 0.0; m[k + 1] = 0.0; continue }
            val a = m[k] / d[k]
            val b = m[k + 1] / d[k]
            val s = a * a + b * b
            if (s > 9) {
                val t = 3 / sqrt(s)
                m[k] = t * a * d[k]
                m[k + 1] = t * b * d[k]
            }
        }
    }

    fun at(x: Double): Double {
        if (x <= xs[0]) return ys[0]
        if (x >= xs[n - 1]) return ys[n - 1]
        var k = 0
        while (x > xs[k + 1]) k++
        val h = xs[k + 1] - xs[k]
        val t = (x - xs[k]) / h
        val t2 = t * t
        val t3 = t2 * t
        return ((2 * t3 - 3 * t2 + 1) * ys[k] + (t3 - 2 * t2 + t) * h * m[k] +
            (-2 * t3 + 3 * t2) * ys[k + 1] + (t3 - t2) * h * m[k + 1]).coerceIn(0.0, 1.0)
    }

    companion object {
        val STRAIGHT = listOf(0f, 0f, 1f, 1f)
        /** A gentle S: darks a little down, brights a little up, the middle where it was. */
        val S = listOf(0f, 0f, 0.25f, 0.18f, 0.75f, 0.82f, 1f, 1f)

        /** The curve for [points], or null where they change nothing. */
        fun of(points: List<Float>): ToneCurve? = if (points.size < 4 || points == STRAIGHT) null else ToneCurve(points)

        /** Points as a curve can use them: in range, x rising; empty where that leaves no curve. */
        fun clean(points: List<Float>): List<Float> {
            val pairs = points.chunked(2).filter { it.size == 2 && it.all { v -> v.isFinite() } }
                .map { it[0].coerceIn(0f, 1f) to it[1].coerceIn(0f, 1f) }.sortedBy { it.first }
            val kept = mutableListOf<Pair<Float, Float>>()
            for (p in pairs) if (kept.isEmpty() || p.first - kept.last().first > 1e-3f) kept += p
            val flat = kept.flatMap { listOf(it.first, it.second) }
            return if (kept.size < 2 || flat == STRAIGHT) emptyList() else flat
        }
    }
}

/** A named look; user looks live as `<name>.look.json` in the app's luts folder. */
data class Look(val name: String, val params: LookParams, val file: File? = null) {

    /** The look as a LUT for [profile]'s log. The last one baked is kept: a lens switch asks for the same again. */
    fun toLut(profile: LogProfile, size: Int = 33): CubeLut {
        val key = Triple(this, profile, size)
        synchronized(Look) { if (lastKey == key) lastLut?.let { return it } }
        return Looks.bake(name, params, profile, size).also { synchronized(Look) { lastKey = key; lastLut = it } }
    }

    /** The look for the phone's finished picture ([Looks.bakeForPhone]); the last one is kept. */
    fun toPhoneLut(): CubeLut = synchronized(Look) {
        lastPhone?.takeIf { it.first == this }?.second ?: Looks.bakeForPhone(name, params).also { lastPhone = this to it }
    }

    fun save(dir: File): File {
        val f = File(dir, "${safeName(name)}$SUFFIX")
        f.writeText(JSONObject().put("name", name).put("params", params.toJson()).toString(2))
        return f
    }

    companion object {
        const val SUFFIX = ".look.json"
        private var lastKey: Triple<Look, LogProfile, Int>? = null
        private var lastLut: CubeLut? = null
        private var lastPhone: Pair<Look, CubeLut>? = null

        fun load(f: File): Look {
            val j = JSONObject(f.readText())
            return Look(j.optString("name", f.name.removeSuffix(SUFFIX)), LookParams.fromJson(j.getJSONObject("params")), f)
        }

        fun safeName(name: String) = name.trim().replace(Regex("[^A-Za-z0-9 _.-]"), "_").ifEmpty { "Look" }
    }
}

object Looks {

    val REC709 = Look("Rec.709", LookParams())

    /** Colour mixer bands: name and hue centre in degrees (red 0, yellow 60, green 120, …, magenta 300). */
    val MIX_BANDS = listOf("Red" to 0f, "Orange" to 30f, "Yellow" to 60f, "Green" to 120f,
        "Aqua" to 180f, "Blue" to 240f, "Purple" to 270f, "Magenta" to 300f)

    /**
     * Built-in looks. Loosely inspired by classic film stocks and print processes, but these are
     * our own parameter sets, not reproductions of any product.
     */
    val presets = listOf(
        REC709,
        Look("Warm Portrait", LookParams(contrast = -0.15f, highlights = -0.35f, shadows = 0.15f, fade = 0.2f,
            temperature = 0.12f, saturation = 0.92f, vibrance = 0.15f,
            shadowHue = 170f, shadowTint = 0.15f, highlightHue = 40f, highlightTint = 0.25f)),
        Look("Slide", LookParams(contrast = 0.35f, highlights = -0.15f, shadows = -0.2f, temperature = -0.08f,
            saturation = 1.2f, vibrance = 0.25f, shadowHue = 225f, shadowTint = 0.25f)),
        Look("Tungsten Night", LookParams(contrast = 0.15f, temperature = -0.25f, saturation = 1.1f,
            shadowHue = 200f, shadowTint = 0.2f, highlightHue = 15f, highlightTint = 0.2f)),
        Look("Teal & Orange", LookParams(contrast = 0.2f, saturation = 1.05f,
            shadowHue = 190f, shadowTint = 0.45f, highlightHue = 30f, highlightTint = 0.35f)),
        Look("Bleach Bypass", LookParams(contrast = 0.5f, highlights = 0.1f, saturation = 0.45f)),
        Look("Faded Matte", LookParams(contrast = -0.25f, fade = 0.45f, saturation = 0.85f,
            shadowHue = 210f, shadowTint = 0.1f, highlightHue = 45f, highlightTint = 0.15f)),
        Look("Mono 400", LookParams(contrast = 0.35f, shadows = -0.1f, fade = 0.05f, mono = true)),
        // Moody automotive grade (the owner's reference: a black E38 by a rapeseed field at dusk):
        // lifted blue-black shadows, faintly mint greys, greens muted by about half while yellows
        // get stronger, warm capped highlights.
        Look("Autobahn", LookParams(exposure = -0.1f, contrast = 0.15f, highlights = -0.3f, shadows = -0.05f, fade = 0.42f,
            temperature = 0.02f, tint = -0.05f, saturation = 1f, vibrance = -0.45f,
            shadowHue = 212f, shadowTint = 0.3f, highlightHue = 52f, highlightTint = 0.3f,
            mixHue = listOf(0f, 2f, -3f, 4f, 0f, 0f, 0f, 0f),
            mixSat = listOf(0f, 0f, 0.35f, -0.55f, -0.3f, -0.15f, -0.15f, -0.15f),
            mixLum = listOf(0f, 0.05f, 0.08f, -0.2f, 0f, -0.05f, 0f, 0f))),
    )

    /**
     * Looks for the ISP source, on the phone's finished picture (fork, 2026-12-23). Gentler than
     * [presets]: contrast, colour and sharpness are the phone's already. [REC709] is that picture itself.
     */
    val phonePresets = listOf(
        Look("Soft", LookParams(contrast = -0.12f, highlights = -0.3f, shadows = 0.25f, temperature = 0.05f, vibrance = 0.1f, tone = 2)),
        Look("Vivid", LookParams(contrast = 0.12f, vibrance = 0.28f, saturation = 1.03f)),
        Look("Clean", LookParams(temperature = -0.1f, contrast = 0.08f, highlights = -0.12f, saturation = 0.95f)),
        Look("Golden Hour", LookParams(temperature = 0.16f, highlights = -0.15f, vibrance = 0.1f,
            shadowHue = 20f, shadowTint = 0.12f, highlightHue = 42f, highlightTint = 0.35f)),
        Look("Cinema", LookParams(contrast = 0.2f, highlights = -0.22f, saturation = 0.93f,
            shadowHue = 195f, shadowTint = 0.4f, highlightHue = 34f, highlightTint = 0.28f)),
        Look("Film Print", LookParams(contrast = 0.1f, highlights = -0.3f, fade = 0.32f, saturation = 0.88f,
            shadowHue = 165f, shadowTint = 0.16f, highlightHue = 46f, highlightTint = 0.24f)),
        Look("Night", LookParams(temperature = -0.2f, contrast = 0.2f, shadows = -0.12f, vibrance = 0.15f,
            shadowHue = 218f, shadowTint = 0.4f, highlightHue = 25f, highlightTint = 0.3f)),
        Look("Black & White", LookParams(mono = true, contrast = 0.25f, highlights = -0.1f)),
    )

    /** [p] as a table on the phone's finished picture (sRGB-coded Rec.709): our film curve off, then the whole look. */
    fun bakeForPhone(name: String, p: LookParams, size: Int = 33): CubeLut {
        val out = FloatArray(size * size * size * 3)
        val curve = ToneCurve.of(p.curve)
        val light = DoubleArray(size) { unfilmic(srgbDecode(it.toDouble() / (size - 1))) }
        var i = 0
        for (b in 0 until size) for (g in 0 until size) for (r in 0 until size) {
            val rgb = render(doubleArrayOf(light[r], light[g], light[b]), p, curve)
            for (c in 0..2) out[i++] = rgb[c].toFloat()
        }
        return CubeLut("$name (phone's picture)", size, out)
    }

    /** The light [filmic] makes [y] of. */
    private fun unfilmic(y: Double): Double {
        val a = 2.51 - 2.43 * y
        val b = 0.03 - 0.59 * y
        return (sqrt(b * b + 0.56 * a * y) - b) / (2 * a) / 0.6
    }

    private fun srgbDecode(s: Double) = if (s <= 0.04045) s / 12.92 else ((s + 0.055) / 1.055).pow(2.4)

    fun bake(name: String, p: LookParams, profile: LogProfile, size: Int = 33): CubeLut {
        val toRec709 = ColorMath.convert(profile.primaries, Primaries.REC709)
        val out = FloatArray(size * size * size * 3)
        val curve = ToneCurve.of(p.curve)
        var i = 0
        val lin = DoubleArray(3)
        for (b in 0 until size) for (g in 0 until size) for (r in 0 until size) {
            lin[0] = profile.decode(r.toDouble() / (size - 1))
            lin[1] = profile.decode(g.toDouble() / (size - 1))
            lin[2] = profile.decode(b.toDouble() / (size - 1))
            val rgb = render(ColorMath.apply(toRec709, lin), p, curve)
            for (c in 0..2) out[i++] = rgb[c].toFloat()
        }
        return CubeLut("$name (${profile.label})", size, out)
    }

    /** Scene-linear Rec.709 → display-referred sRGB 0..1. */
    fun render(lin: DoubleArray, p: LookParams, curve: ToneCurve? = ToneCurve.of(p.curve)): DoubleArray {
        val gain = 2.0.pow(p.exposure.toDouble())
        // White balance as simple channel gains in linear light.
        val r = lin[0] * gain * (1 + 0.3 * p.temperature)
        val g = lin[1] * gain * (1 - 0.25 * p.tint)
        val b = lin[2] * gain * (1 - 0.3 * p.temperature)

        // Filmic shoulder + display encoding, then the tonal sliders per channel (like film dyes).
        val rgb = doubleArrayOf(r, g, b).map { x ->
            var y = srgbEncode(filmic(x))
            val c = p.contrast.toDouble()
            y = if (c >= 0) y + (smooth(y) - y) * c else 0.5 + (y - 0.5) * (1 + c)
            y += p.highlights * 0.3 * smoothstep(0.45, 1.0, y) * (if (p.highlights > 0) 1 - y else y)
            // The first shadow lift: an amount added to the dark end, most of it at black itself
            // (+100 puts black at 0.30 and squeezes 0..0.3 into 0.30..0.39: grey and flat).
            if (p.tone < 2 || p.shadows < 0) y += p.shadows * 0.3 * (1 - smoothstep(0.0, 0.55, y)) * (if (p.shadows > 0) 1 - y else y)
            y.coerceIn(0.0, 1.0)
        }.toDoubleArray()
        if (p.tone >= 2 && p.shadows > 0) liftShadows(rgb, p.shadows.toDouble())
        if (curve != null) for (c in 0..2) rgb[c] = curve.at(rgb[c])

        // Colour.
        val toneLuma = luma(rgb)
        if (p.mono) {
            rgb.fill(toneLuma)
        } else {
            val sat = rgb.max() - rgb.min()
            val amount = p.saturation * (1 + p.vibrance * (1 - sat.coerceIn(0.0, 1.0)))
            for (c in 0..2) rgb[c] = toneLuma + (rgb[c] - toneLuma) * amount
            if (p.hasMix) mix(rgb, p)
        }

        // Split toning: push shadows and highlights towards a hue without changing brightness.
        val luma = luma(rgb)
        val shadowW = 1 - smoothstep(0.0, 0.55, luma)
        val highW = smoothstep(0.45, 1.0, luma)
        val sTone = hueOffset(p.shadowHue)
        val hTone = hueOffset(p.highlightHue)
        for (c in 0..2) {
            rgb[c] += p.shadowTint * 0.15 * shadowW * sTone[c] + p.highlightTint * 0.15 * highW * hTone[c]
        }

        // Fade: lifted blacks, slightly dulled whites.
        val f = p.fade.toDouble()
        for (c in 0..2) rgb[c] = (0.1 * f + rgb[c] * (1 - 0.15 * f)).coerceIn(0.0, 1.0)
        return rgb
    }

    /**
     * Shadows up the way a raw developer does it, as far as a LUT can: a gain on the darks that
     * is largest near black (×2.5 at +100, about three stops of light) and gone by 0.6, so black
     * stays black, a dark tone moves further than its darker neighbour (the shadows keep their
     * contrast: the curve's slope never falls under a half) and the midtones and up are left
     * alone. One gain for all three channels, from the pixel's brightness, so colours keep their
     * hue and saturation instead of washing towards grey. (What a LUT cannot do is tell a dark
     * object from a shadow: a raw developer's lift looks at the neighbourhood too.)
     */
    private fun liftShadows(rgb: DoubleArray, amount: Double) {
        // Brightness with the strongest channel weighed in: a dark but saturated colour (deep
        // blue: luma 0.07, blue 1.0) must not be pushed past white.
        val v = 0.5 * luma(rgb) + 0.5 * rgb.max()
        val t = (1 - v / 0.6).coerceAtLeast(0.0)
        val gain = 1 + 1.5 * amount * t * t
        for (c in 0..2) rgb[c] = (rgb[c] * gain).coerceIn(0.0, 1.0)
    }

    /**
     * Colour mixer on display-referred RGB: hue rotation around the grey axis, saturation and
     * lightness per hue band, blended linearly between neighbouring band centres. Luma is restored
     * after the rotation and scaling, so only the lightness slider changes brightness, and only for
     * colourful pixels (greys have no hue to belong to a band).
     */
    private fun mix(rgb: DoubleArray, p: LookParams) {
        val chroma = rgb.max() - rgb.min()
        if (chroma < 1e-4) return
        val hue = (Math.toDegrees(atan2(sqrt(3.0) * (rgb[1] - rgb[2]), 2 * rgb[0] - rgb[1] - rgb[2])) + 360) % 360
        val j = MIX_BANDS.indices.last { MIX_BANDS[it].second <= hue }
        val start = MIX_BANDS[j].second
        val end = if (j == MIX_BANDS.lastIndex) 360f else MIX_BANDS[j + 1].second
        val f = (hue - start) / (end - start)
        val k = (j + 1) % MIX_BANDS.size
        fun band(values: List<Float>) = values[j] * (1 - f) + values[k] * f
        val angle = Math.toRadians(band(p.mixHue))
        val sat = 1 + band(p.mixSat)
        val lum = band(p.mixLum)

        val l0 = luma(rgb)
        val grey = (rgb[0] + rgb[1] + rgb[2]) / 3
        val c = DoubleArray(3) { rgb[it] - grey }
        // Rodrigues rotation around (1,1,1)/√3; c is perpendicular to it, so two terms suffice.
        val s3 = 1 / sqrt(3.0)
        val kxc = doubleArrayOf(s3 * (c[2] - c[1]), s3 * (c[0] - c[2]), s3 * (c[1] - c[0]))
        val ca = cos(angle)
        val sa = sin(angle)
        for (i in 0..2) rgb[i] = grey + sat * (c[i] * ca + kxc[i] * sa)
        val dl = luma(rgb) - l0
        val gain = 2.0.pow(lum * 0.6 * smoothstep(0.0, 0.25, chroma))
        for (i in 0..2) rgb[i] = (rgb[i] - dl) * gain
    }

    /** Fully saturated colour at [hue] minus its own luma: a brightness-neutral tint direction. */
    private fun hueOffset(hue: Float): DoubleArray {
        val h = ((hue % 360 + 360) % 360) / 60.0
        val x = 1 - abs(h % 2 - 1)
        val c = when (h.toInt()) {
            0 -> doubleArrayOf(1.0, x, 0.0)
            1 -> doubleArrayOf(x, 1.0, 0.0)
            2 -> doubleArrayOf(0.0, 1.0, x)
            3 -> doubleArrayOf(0.0, x, 1.0)
            4 -> doubleArrayOf(x, 0.0, 1.0)
            else -> doubleArrayOf(1.0, 0.0, x)
        }
        val l = luma(c)
        return DoubleArray(3) { c[it] - l }
    }

    private fun luma(c: DoubleArray) = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    private fun smooth(y: Double) = y * y * (3 - 2 * y)

    private fun smoothstep(e0: Double, e1: Double, x: Double): Double {
        val t = ((x - e0) / (e1 - e0)).coerceIn(0.0, 1.0)
        return t * t * (3 - 2 * t)
    }

    /** Narkowicz's ACES filmic fit; middle grey 0.18 lands around sRGB 0.42. */
    private fun filmic(x: Double): Double {
        val v = (x * 0.6).coerceAtLeast(0.0)
        return ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).coerceIn(0.0, 1.0)
    }

    private fun srgbEncode(x: Double) = if (x <= 0.0031308) 12.92 * x else 1.055 * x.pow(1 / 2.4) - 0.055
}
