package com.authrec.isp

import com.authrec.gl.PipelineShaders

/**
 * The ISP source's one shader (prototype, feedback item 110): the camera's own 10-bit HLG video
 * frame (an external texture, Y'CbCr BT.2020) → the app's log encoding → optionally the view
 * (the same [PipelineShaders.viewCommon] the RAW path uses: eDR, LUT, saturation).
 *
 * The conversion, per pixel:
 *  1. Y'CbCr → R'G'B' with the BT.2020 non-constant-luminance matrix (ours, when the driver
 *     gives the stored codes through GL_EXT_YUV_target; else the driver's own conversion).
 *  2. R'G'B' → scene light with the inverse HLG OETF (BT.2100): E = E'²/3 up to E' = 0.5, above
 *     (exp((E' − c) / a) + b) / 12. E runs 0..1; HLG's reference 18 % grey sits at E' = 0.38,
 *     E = 0.048 (BT.2408), so a gain of 0.18 / 0.048 = 3.74 puts grey where the log curves expect
 *     it and the signal's top at 3.74, 4.4 stops above grey.
 *  3. BT.2020 primaries → the log profile's (a 3×3 matrix on linear light), then the profile's
 *     curve.
 * What that can't undo: it's the ISP's rendering, not the sensor's light. Its tone mapping (local
 * and global), noise reduction, sharpening and highlight roll-off are in the signal before us.
 */
internal object IspShaders {

    val vertex = """
        #version 310 es
        out vec2 vUv;
        uniform int uRotation;  // quarter turns clockwise
        uniform vec4 uCrop;     // x, y, width, height of the image to show; unset = all
        uniform bool uMirror;
        void main() {
            // One oversized triangle covering the viewport (as PipelineShaders.displayVertex).
            vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
            gl_Position = vec4(pos, 0.0, 1.0);
            vec2 uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);  // image row 0 = top of screen
            if (uMirror) uv.x = 1.0 - uv.x;
            for (int i = 0; i < uRotation; i++) uv = vec2(uv.y, 1.0 - uv.x);
            vec4 crop = uCrop.z > 0.0 ? uCrop : vec4(0.0, 0.0, 1.0, 1.0);
            vUv = crop.xy + uv * crop.zw;
        }
    """.trimIndent()

    /** A plain copy of a 2D texture (the view kept for the Glass controls), with [vertex]. */
    val copyFragment = """
        #version 310 es
        precision mediump float;
        in highp vec2 vUv;
        uniform sampler2D uImg;
        out vec4 fragColor;
        void main() { fragColor = vec4(texture(uImg, vUv).rgb, 1.0); }
    """.trimIndent()

    /**
     * [y2y]: sample the stored Y'CbCr codes (GL_EXT_YUV_target) and convert them here; without it
     * the driver converts to R'G'B' by the buffer's dataspace.
     */
    fun fragment(y2y: Boolean) = """
        #version 310 es
        #extension GL_OES_EGL_image_external_essl3 : require
        ${if (y2y) "#extension GL_EXT_YUV_target : require" else ""}
        precision highp float;
        precision highp int;
        in highp vec2 vUv;
        uniform ${if (y2y) "__samplerExternal2DY2YEXT" else "samplerExternalOES"} uTex;
        uniform vec4 uBox;         // the image inside the buffer (x, y, width, height in texture coordinates), sensor rows top first
        uniform int uOut;          // 0 our log, 1 the view of it, 2 the HLG signal R'G'B', 3 what the sampler returns
        uniform bool uFullRange;   // Y'CbCr codes use 0..1023 (else 64..940 / 64..960)
        uniform float uGain;       // on scene light (HLG's peak = 1) before the log curve
        uniform mat3 uToTarget;    // linear BT.2020 → the log profile's primaries
        uniform int uCurve;        // LogProfile.shaderId
        out vec4 fragColor;
    """.trimIndent() + "\n" + PipelineShaders.viewCommon + """
        vec3 sampled(vec2 uv) { return texture(uTex, uBox.xy + uv * uBox.zw).rgb; }

        /** The HLG signal R'G'B' (BT.2020), 0..1 nominal. */
        vec3 hlgSignal(vec2 uv) {
            vec3 s = sampled(uv);
            ${if (y2y) """
            // 10-bit codes arrive as code / 1023.
            float y = uFullRange ? s.r : (s.r * 1023.0 - 64.0) / 876.0;
            vec2 c = uFullRange ? s.gb - 512.0 / 1023.0 : (s.gb * 1023.0 - 512.0) / 896.0;
            return vec3(y + 1.4746 * c.y, y - 0.16455 * c.x - 0.57135 * c.y, y + 1.8814 * c.x);
            """ else "return s;"}
        }

        /** Inverse HLG OETF: signal → scene light, 1 at the signal's peak. Odd around 0, so noise around black stays balanced. */
        float hlgInverse(float e) {
            float m = abs(e);
            float lin = m <= 0.5 ? m * m / 3.0 : (exp((m - 0.55991073) / 0.17883277) + 0.28466892) / 12.0;
            return sign(e) * lin;
        }

        vec3 logOf(vec3 hlg) {
            vec3 lin = uToTarget * (vec3(hlgInverse(hlg.r), hlgInverse(hlg.g), hlgInverse(hlg.b)) * uGain);
            return vec3(encodeLogAs(uCurve, lin.r), encodeLogAs(uCurve, lin.g), encodeLogAs(uCurve, lin.b));
        }

        void main() {
            if (uOut == 3) { fragColor = vec4(sampled(vUv), 1.0); return; }
            vec3 hlg = hlgSignal(vUv);
            if (uOut == 2) { fragColor = vec4(hlg, 1.0); return; }
            vec3 logc = logOf(hlg);
            fragColor = vec4(uOut == 1 ? viewOf(logc) : logc, 1.0);
        }
    """.trimIndent()
}
