package com.authrec.color

import kotlin.math.abs
import kotlin.math.max

/**
 * Hard steps in a LUT, and a softer copy of it.
 *
 * Some looks jump between neighbouring nodes: the owner's 13_Chiseled_Cyan, 16_Electric_Blue,
 * 12_Faded_Teal and the bundled tealmaxx go up to 0.40–0.59 of the output range from one node of
 * a 33-node LUT to the next (a plain contrast curve: 0.14–0.16, 02_Monochrome_Classic and
 * 19_Silver_Grain). A scene that sits on such a step (purple LED light under Chiseled Cyan: blue
 * input past a third) comes out as flat patches with hard borders, and noise flips pixels across
 * it (owner, 2026-12-19: "blue channel being blown out with sharp transitions").
 *
 * Steps are counted per 1/32 of the input range, so a LUT's size doesn't change them.
 */
object LutSoften {

    /** A step up to here is a look's own contrast and stays as it is. */
    const val LIMIT = 0.16f
    /** A cell with a step past this shows as a hard border ([hardCells]). */
    const val HARD = 0.25f
    private const val PASSES = 16

    /** The largest step from each node to a neighbour along an axis, over the three channels. */
    fun steps(lut: CubeLut): FloatArray {
        val n = lut.size
        val scale = (n - 1) / 32f
        val out = FloatArray(n * n * n)
        val stride = intArrayOf(1, n, n * n)
        for (b in 0 until n) for (g in 0 until n) for (r in 0 until n) {
            val i = (b * n + g) * n + r
            val pos = intArrayOf(r, g, b)
            for (axis in 0..2) {
                if (pos[axis] == n - 1) continue
                val j = i + stride[axis]
                var d = 0f
                for (c in 0..2) d = max(d, abs(lut.rgb[j * 3 + c] - lut.rgb[i * 3 + c]))
                d *= scale
                if (d > out[i]) out[i] = d
                if (d > out[j]) out[j] = d
            }
        }
        return out
    }

    fun maxStep(lut: CubeLut) = steps(lut).maxOrNull() ?: 0f

    /**
     * [lut] with its hard steps spread over a few nodes: where a node's step is past [LIMIT] it
     * moves towards the average of its neighbours, pass after pass, until the steps are about
     * [LIMIT] (0.4–0.59 came down to ~0.2 in 8–11 passes, a tenth of the nodes moved by more than
     * 0.02). Everything smoother than that is left alone, so a look without hard steps comes back
     * as it is ([lut] itself).
     */
    fun soften(lut: CubeLut): CubeLut {
        val n = lut.size
        var steps = steps(lut)
        if ((steps.maxOrNull() ?: 0f) <= LIMIT * 1.25f) return lut
        val rgb = lut.rgb.copyOf()
        val weight = FloatArray(n * n * n)
        val tmp = FloatArray(rgb.size)
        for (pass in 0 until PASSES) {
            for (i in weight.indices) weight[i] = ((steps[i] - LIMIT) / LIMIT).coerceIn(0f, 1f)
            // The weight spread too, so a softened patch has no border of its own.
            blur(weight, n, 1, tmp)
            System.arraycopy(rgb, 0, tmp, 0, rgb.size)
            val smooth = tmp.copyOf()
            blur(smooth, n, 3, tmp)
            for (i in weight.indices) {
                val w = weight[i]
                if (w <= 0f) continue
                for (c in 0..2) rgb[i * 3 + c] += (smooth[i * 3 + c] - rgb[i * 3 + c]) * w
            }
            steps = steps(CubeLut(lut.name, n, rgb))
            if ((steps.maxOrNull() ?: 0f) <= LIMIT * 1.25f) break
        }
        return CubeLut(lut.name, n, rgb)
    }

    /** [1 2 1]/4 along each axis in place ([channels] values a node; the ends repeat). */
    private fun blur(a: FloatArray, n: Int, channels: Int, scratch: FloatArray) {
        val stride = intArrayOf(1, n, n * n)
        for (axis in 0..2) {
            System.arraycopy(a, 0, scratch, 0, n * n * n * channels)
            val s = stride[axis]
            for (i in 0 until n * n * n) {
                val p = (i / s) % n
                val lo = if (p == 0) i else i - s
                val hi = if (p == n - 1) i else i + s
                for (c in 0 until channels) {
                    a[i * channels + c] = 0.25f * scratch[lo * channels + c] + 0.5f * scratch[i * channels + c] + 0.25f * scratch[hi * channels + c]
                }
            }
        }
    }

    /**
     * The cells of [lut] (between nodes; (size−1)³, red fastest) with a step past [HARD] along
     * one of their edges, or null when it has none.
     */
    fun hardCells(lut: CubeLut): BooleanArray? {
        val n = lut.size
        val m = n - 1
        val scale = m / 32f
        val cells = BooleanArray(m * m * m)
        var any = false
        val stride = intArrayOf(1, n, n * n)
        val pos = IntArray(3)
        for (b in 0 until n) for (g in 0 until n) for (r in 0 until n) {
            val i = (b * n + g) * n + r
            pos[0] = r; pos[1] = g; pos[2] = b
            for (axis in 0..2) {
                if (pos[axis] == m) continue
                val j = i + stride[axis]
                var d = 0f
                for (c in 0..2) d = max(d, abs(lut.rgb[j * 3 + c] - lut.rgb[i * 3 + c]))
                if (d * scale <= HARD) continue
                // The (up to four) cells that share this edge.
                val a1 = (axis + 1) % 3
                val a2 = (axis + 2) % 3
                val cell = IntArray(3)
                cell[axis] = pos[axis]
                for (u in -1..0) for (v in -1..0) {
                    cell[a1] = pos[a1] + u
                    cell[a2] = pos[a2] + v
                    if (cell[a1] !in 0 until m || cell[a2] !in 0 until m) continue
                    cells[(cell[2] * m + cell[1]) * m + cell[0]] = true
                    any = true
                }
            }
        }
        return if (any) cells else null
    }

    /** Share of the packed ARGB [pixels] (a LUT's input, 0..255 a channel) inside [cells] of a LUT of [size]. */
    fun hardShare(cells: BooleanArray, size: Int, pixels: IntArray): Float {
        if (pixels.isEmpty()) return 0f
        val m = size - 1
        var hit = 0
        for (p in pixels) {
            val r = (((p shr 16) and 0xFF) * m / 255).coerceAtMost(m - 1)
            val g = (((p shr 8) and 0xFF) * m / 255).coerceAtMost(m - 1)
            val b = ((p and 0xFF) * m / 255).coerceAtMost(m - 1)
            if (cells[(b * m + g) * m + r]) hit++
        }
        return hit.toFloat() / pixels.size
    }
}
