package com.authrec.stab

import android.opengl.GLES30
import com.authrec.gl.Gl

/**
 * Draws a picture through a [Stabilizer]'s correction: PipelineShaders.displayVertex (and
 * isp/IspShaders.vertex, the same thing) on a mesh, each corner of which reads the image where
 * the correction puts it. The correction bends so little within one cell of the mesh that the
 * straight line between corners is right to a fifth of a pixel at 4K, and the fragments cost
 * nothing extra.
 */
internal object StabShader {
    private const val CELLS_X = 16
    private const val CELLS_Y = 24
    const val VERTICES = CELLS_X * CELLS_Y * 6

    /** [version]: the fragment shader's ("300 es", "310 es"). Same uniforms as the plain vertex shaders, and uWarp. */
    fun vertex(version: String) = """
        #version $version
        out highp vec2 vUv;
        uniform int uRotation;  // quarter turns clockwise
        uniform vec4 uCrop;     // x, y, width, height of the image to show
        uniform bool uMirror;
        uniform highp mat3 uWarp[${Stabilizer.ROWS}];  // steady picture → image, for rows spread evenly over the image
        vec2 warped(vec2 p, float row) {
            float f = clamp(row, 0.0, 1.0) * ${Stabilizer.ROWS - 1}.0;
            int i = min(int(f), ${Stabilizer.ROWS - 2});
            vec3 q = mix(uWarp[i] * vec3(p, 1.0), uWarp[i + 1] * vec3(p, 1.0), f - float(i));
            return q.xy / q.z;
        }
        void main() {
            int cell = gl_VertexID / 6;
            int corner = gl_VertexID - cell * 6;
            ivec2 at = ivec2(cell % $CELLS_X, cell / $CELLS_X);
            // Two triangles a cell: corners 0 1 2 and 2 1 3.
            if (corner == 1 || corner == 4 || corner == 5) at.x += 1;
            if (corner == 2 || corner == 3 || corner == 5) at.y += 1;
            vec2 pos = vec2(at) / vec2($CELLS_X.0, $CELLS_Y.0) * 2.0 - 1.0;
            gl_Position = vec4(pos, 0.0, 1.0);
            vec2 uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);  // image row 0 = top of screen
            if (uMirror) uv.x = 1.0 - uv.x;
            for (int i = 0; i < uRotation; i++) uv = vec2(uv.y, 1.0 - uv.x);
            vec4 crop = uCrop.z > 0.0 ? uCrop : vec4(0.0, 0.0, 1.0, 1.0);
            vec2 p = crop.xy + uv * crop.zw;
            // The row it comes from decides the correction, which moves the row: twice is enough.
            vUv = warped(p, warped(p, p.y).y);
        }
    """.trimIndent()

    /** The correction for [program] (in use, linked with [vertex]). */
    fun set(program: Int, warp: FloatArray) = GLES30.glUniformMatrix3fv(Gl.uniform(program, "uWarp"), Stabilizer.ROWS, false, warp, 0)

    /** The mesh, in place of the plain shaders' one triangle. */
    fun draw() = GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, VERTICES)

    /**
     * [crop] (null = all) moved by what [warp] does at its middle: for the Glass controls, whose
     * own shaders show the picture behind them unwarped. Within them that is the same picture to a pixel or two.
     */
    fun shifted(crop: FloatArray?, warp: FloatArray): FloatArray {
        val c = crop ?: floatArrayOf(0f, 0f, 1f, 1f)
        val x = c[0] + c[2] / 2
        val y = c[1] + c[3] / 2
        val m = Stabilizer.ROWS / 2 * 9
        val z = warp[m + 2] * x + warp[m + 5] * y + warp[m + 8]
        return floatArrayOf(c[0] + (warp[m] * x + warp[m + 3] * y + warp[m + 6]) / z - x, c[1] + (warp[m + 1] * x + warp[m + 4] * y + warp[m + 7]) / z - y, c[2], c[3])
    }

    /**
     * How much of the steady picture (the middle [reach]th of it, 1 = all) the camera's image really has with
     * [warp]: more than the crop that is always safe, as a hand is seldom at the margin's end.
     */
    fun reach(warp: FloatArray?): Float {
        if (warp == null) return 1f
        fun at(row: Float, x: Float, y: Float, out: FloatArray) {
            val f = row.coerceIn(0f, 1f) * (Stabilizer.ROWS - 1)
            val i = minOf(f.toInt(), Stabilizer.ROWS - 2)
            val t = f - i
            val q = FloatArray(3) { r ->
                fun m(k: Int) = warp[k * 9 + r] * x + warp[k * 9 + 3 + r] * y + warp[k * 9 + 6 + r]
                m(i) * (1 - t) + m(i + 1) * t
            }
            out[0] = q[0] / q[2]
            out[1] = q[1] / q[2]
        }
        val p = FloatArray(2)
        var s = 1f
        while (s > 0.6f) {
            var inside = true
            for (k in 0 until 9) {
                if (k == 4) continue
                val x = 0.5f + (k % 3 - 1) * 0.5f * s
                val y = 0.5f + (k / 3 - 1) * 0.5f * s
                at(y, x, y, p)
                at(p[1], x, y, p)
                if (p[0] < 0f || p[0] > 1f || p[1] < 0f || p[1] > 1f) { inside = false; break }
            }
            if (inside) return s
            s -= 0.01f
        }
        return s
    }
}
