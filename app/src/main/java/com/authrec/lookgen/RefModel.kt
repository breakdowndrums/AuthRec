package com.authrec.lookgen

import com.authrec.color.LookParams
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Reference picture → look: the small network trained on the desk (tools/lookgen/learn_ref.py,
 * weights exported by export_android.py to assets/lookgen/ref_model.bin). Colour statistics of
 * a 64×64 sRGB thumbnail in, a look out: no runtime, ~0.3 M multiply-adds.
 *
 * Plain Kotlin with no Android types, so tools/lookgen/check_ref.py can run it on the Mac and
 * compare with torch.
 */
class RefModel(weights: InputStream) {

    private val mu: FloatArray
    private val sd: FloatArray
    private val w1: FloatArray; private val b1: FloatArray
    private val w2: FloatArray; private val b2: FloatArray
    private val w3: FloatArray; private val b3: FloatArray

    init {
        val buf = ByteBuffer.wrap(weights.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        fun take(n: Int) = FloatArray(n).also { buf.get(it) }
        mu = take(NIN); sd = take(NIN)
        w1 = take(HID * NIN); b1 = take(HID)
        w2 = take(HID * HID); b2 = take(HID)
        w3 = take(OUT * HID); b3 = take(OUT)
        require(!buf.hasRemaining()) { "ref_model.bin: ${buf.remaining()} floats too many" }
    }

    /** Raw network output for [features] (for the parity check). */
    fun forward(features: FloatArray): FloatArray {
        val x = FloatArray(NIN) { (features[it] - mu[it]) / sd[it] }
        val h1 = dense(x, w1, b1, HID).also { gelu(it) }
        val h2 = dense(h1, w2, b2, HID).also { gelu(it) }
        return dense(h2, w3, b3, OUT)
    }

    /** sRGB thumbnail, 64×64×3 interleaved, 0..1 → look. */
    fun predict(srgb: FloatArray): LookParams = toParams(forward(features(srgb)))

    companion object {
        const val SIZE = 64
        const val NIN = 272
        const val HID = 512
        const val OUT = 38

        /** learn_ref.SC with fit.SCALAR_RANGES (the editor's ranges). */
        private val SCALARS = listOf(-2f to 2f, -1f to 1f, -1f to 1f, -1f to 1f, 0f to 1f, -1f to 1f, -1f to 1f,
            0f to 2f, -1f to 1f)

        private fun dense(x: FloatArray, w: FloatArray, b: FloatArray, n: Int): FloatArray {
            val k = x.size
            return FloatArray(n) { o ->
                var s = b[o]
                val row = o * k
                for (i in 0 until k) s += w[row + i] * x[i]
                s
            }
        }

        /** torch's default (exact) GELU. */
        private fun gelu(v: FloatArray) {
            for (i in v.indices) v[i] = (0.5 * v[i] * (1 + erf(v[i] / sqrt(2.0)))).toFloat()
        }

        /** erf to ~1e-7 (Numerical Recipes' erfc Chebyshev fit). */
        private fun erf(x: Double): Double {
            val z = abs(x)
            val t = 1 / (1 + 0.5 * z)
            val r = t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
                t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
                t * (-0.82215223 + t * 0.17087277)))))))))
            return if (x >= 0) 1 - r else r - 1
        }

        private fun sigmoid(x: Float) = 1 / (1 + exp(-x.toDouble())).toFloat()

        fun toParams(z: FloatArray): LookParams {
            val s = FloatArray(SCALARS.size) { i -> SCALARS[i].let { (lo, hi) -> lo + (hi - lo) * sigmoid(z[i]) } }
            val n = SCALARS.size
            fun tone(j: Int): Pair<Float, Float> {
                val x = z[n + 2 * j] * 0.5f
                val y = z[n + 2 * j + 1] * 0.5f
                val deg = Math.toDegrees(atan2(y, x).toDouble()).toFloat()
                return ((deg % 360f) + 360f) % 360f to min(hypot(x, y), 1f)
            }
            val (sh, st) = tone(0)
            val (hh, ht) = tone(1)
            val m = n + 4
            return LookParams(
                exposure = s[0], contrast = s[1], highlights = s[2], shadows = s[3], fade = s[4],
                temperature = s[5], tint = s[6], saturation = s[7], vibrance = s[8],
                shadowHue = sh, shadowTint = st, highlightHue = hh, highlightTint = ht,
                mono = sigmoid(z[OUT - 1]) > 0.5f,
                mixHue = List(8) { 30f * tanh(z[m + it]) },
                mixSat = List(8) { tanh(z[m + 8 + it]) },
                mixLum = List(8) { tanh(z[m + 16 + it]) },
            )
        }

        /** In float32 like torch: greys sit on an a-b histogram bin edge, and double precision tips them over. */
        private fun decode(v: Float): Float {
            val c = v.coerceIn(0f, 1f)
            return if (c <= 0.04045f) c / 12.92f else ((c + 0.055f) / 1.055f).toDouble().pow(2.4).toFloat()
        }

        /** torch.quantile (linear) of a sorted array. */
        private fun quantile(sorted: FloatArray, q: Double): Float {
            val pos = q * (sorted.size - 1)
            val i = floor(pos).toInt()
            val j = min(i + 1, sorted.size - 1)
            return (sorted[i] + (sorted[j] - sorted[i]) * (pos - i)).toFloat()
        }

        /** learn_ref.features: 272 colour statistics of a 64×64 sRGB picture. */
        fun features(srgb: FloatArray): FloatArray {
            val np = srgb.size / 3
            val L = FloatArray(np); val A = FloatArray(np); val B = FloatArray(np); val C = FloatArray(np)
            val d = 6f / 29
            fun f(t: Float) = if (t > d * d * d) t.toDouble().pow(1.0 / 3).toFloat() else t / (3 * d * d) + 4f / 29
            for (p in 0 until np) {
                val r = decode(srgb[3 * p]); val g = decode(srgb[3 * p + 1]); val b = decode(srgb[3 * p + 2])
                val fx = f((0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / 0.95047f)
                val fy = f((0.2126729f * r + 0.7151522f * g + 0.0721750f * b) / 1f)
                val fz = f((0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / 1.08883f)
                L[p] = 116 * fy - 16; A[p] = 500 * (fx - fy); B[p] = 200 * (fy - fz)
                C[p] = hypot(A[p], B[p])
            }
            val out = ArrayList<Float>(NIN)
            fun bin(v: Float, lo: Float, hi: Float, n: Int) = ((v - lo) / (hi - lo) * n).toInt().coerceIn(0, n - 1)
            val hist = FloatArray(24)
            for (p in 0 until np) hist[bin(L[p], 0f, 100f, 24)] += 1f
            hist.forEach { out += it / np }
            val sl = L.sortedArray()
            for (q in doubleArrayOf(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)) out += quantile(sl, q) / 100
            val sc = C.sortedArray()
            for (q in doubleArrayOf(0.25, 0.5, 0.75, 0.9, 0.98)) out += quantile(sc, q) / 50
            for ((lo, hi) in listOf(0f to 35f, 35f to 70f, 70f to 101f)) {
                var cnt = 0f; var sa = 0.0; var sb = 0.0; var sC = 0.0
                for (p in 0 until np) if (L[p] >= lo && L[p] < hi) { cnt++; sa += A[p]; sb += B[p]; sC += C[p] }
                val n = cnt + 1
                val ma = sa / n; val mb = sb / n
                var va = 0.0; var vb = 0.0
                val h2 = FloatArray(64)
                for (p in 0 until np) if (L[p] >= lo && L[p] < hi) {
                    va += (A[p] - ma).pow(2); vb += (B[p] - mb).pow(2)
                    h2[bin(A[p], -60f, 60f, 8) * 8 + bin(B[p], -60f, 60f, 8)] += 1f
                }
                out += (ma / 20).toFloat(); out += (mb / 20).toFloat(); out += (sC / n / 30).toFloat()
                out += (sqrt(va / n) / 20).toFloat(); out += (sqrt(vb / n) / 20).toFloat(); out += cnt / np
                h2.forEach { out += it / n }
            }
            val sec = FloatArray(8); val secC = FloatArray(8); val secL = FloatArray(8)
            for (p in 0 until np) if (C[p] > 8) {
                val hue = Math.toDegrees(atan2(B[p], A[p]).toDouble()).toFloat()
                val k = ((((hue + 22.5f) % 360f + 360f) % 360f) / 45).toInt().coerceIn(0, 7)
                sec[k] += 1f; secC[k] += C[p]; secL[k] += L[p]
            }
            sec.forEach { out += it / np }
            for (k in 0 until 8) out += secC[k] / (sec[k] + 1) / 50
            for (k in 0 until 8) out += secL[k] / (sec[k] + 1) / 100
            check(out.size == NIN) { "features: ${out.size}" }
            return out.toFloatArray()
        }
    }
}
