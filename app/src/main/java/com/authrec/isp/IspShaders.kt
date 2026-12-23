package com.authrec.isp

import com.authrec.gl.PipelineShaders
import com.authrec.stab.LensMatch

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
    private const val BEND = LensMatch.GX * LensMatch.GY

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
     * the driver converts to R'G'B' by the buffer's dataspace. [kept]: the last lens's picture ([LensFade]), kept as a
     * texture of the signal, to be blended over the new one's.
     */
    fun fragment(y2y: Boolean, kept: Boolean = false) = """
        #version 310 es
        #extension GL_OES_EGL_image_external_essl3 : require
        ${if (y2y) "#extension GL_EXT_YUV_target : require" else ""}
        precision highp float;
        precision highp int;
        in highp vec2 vUv;
        uniform ${if (kept) "highp sampler2D" else if (y2y) "__samplerExternal2DY2YEXT" else "samplerExternalOES"} uTex;
        uniform vec4 uBox;         // the image inside the buffer (x, y, width, height in texture coordinates), sensor rows top first
        uniform int uOut;          // 0 our log, 1 the view of it, 2 the HLG signal R'G'B', 3 what the sampler returns
        uniform vec4 uRange;       // Y'CbCr codes as sampled: Y's black and 1 / its span, chroma's middle and 1 / its span
        uniform vec4 uMatrix;      // R from Cr, G from Cb and Cr, B from Cb (the buffer's standard)
        uniform float uLift;       // on the native picture's signal: evens out a change of lens
        uniform vec3 uTintGain;    // on the signal: the colours of the lens before, see LensFade
        uniform vec3 uTintAdd;
        uniform vec2 uBend[$BEND];       // how far places lie off (LensMatch.Fit.bend), on a grid over the picture
        uniform vec4 uBendAt;      // place in that grid = ½ + (uv − ½) · x + yz; w: how much of it (0: none)
        uniform float uKept;       // the kept picture: how much of it is seen
        uniform vec4 uNew;         // the kept picture: place in the new one = xy + uv · zw
        uniform bool uPhone;       // the native picture (Rec.709, developed by the phone): see phoneView
        uniform bool uLutOnPhone;  // the table takes the phone's picture itself (Looks.bakeForPhone), not log
        uniform mat3 uFrom709;     // linear Rec.709 → the log profile's primaries
        uniform float uGain;       // on scene light (HLG's peak = 1) before the log curve
        uniform mat3 uToTarget;    // linear BT.2020 → the log profile's primaries
        uniform int uCurve;        // LogProfile.shaderId
        out vec4 fragColor;
    """.trimIndent() + "\n" + PipelineShaders.viewCommon + """
        vec3 sampled(vec2 uv) { return texture(uTex, uBox.xy + uv * uBox.zw).rgb; }

        /** The signal R'G'B' as it was made, 0..1 nominal: HLG in BT.2020, or the native picture's Rec.709. */
        vec3 hlgSignal(vec2 uv) {
            vec3 s = sampled(uv);
            ${if (y2y && !kept) """
            float y = (s.r - uRange.x) * uRange.y;
            vec2 c = (s.gb - uRange.z) * uRange.w;
            return vec3(y + uMatrix.x * c.y, y - uMatrix.y * c.x - uMatrix.z * c.y, y + uMatrix.w * c.x);
            """ else "return s;"}
        }

        vec2 bendAt(vec2 p) {
            vec2 g = clamp(p, 0.0, 1.0) * vec2(${LensMatch.GX - 1}.0, ${LensMatch.GY - 1}.0);
            ivec2 i = min(ivec2(g), ivec2(${LensMatch.GX - 2}, ${LensMatch.GY - 2}));
            vec2 f = g - vec2(i);
            int k = i.y * ${LensMatch.GX} + i.x;
            return mix(mix(uBend[k], uBend[k + 1], f.x), mix(uBend[k + ${LensMatch.GX}], uBend[k + ${LensMatch.GX + 1}], f.x), f.y);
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

        float undevelop(float s) {
            s = clamp(s, 0.0, 1.0);
            float y = s <= 0.04045 ? s / 12.92 : pow((s + 0.055) / 1.055, 2.4);
            float a = 2.51 - 2.43 * y, b = 0.03 - 0.59 * y;
            return (sqrt(b * b + 0.56 * a * y) - b) / (2.0 * a) / 0.6;
        }

        float develop(float x) {
            float v = max(0.6 * x, 0.0);
            float y = clamp(v * (2.51 * v + 0.03) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0);
            return y <= 0.0031308 ? 12.92 * y : 1.055 * pow(y, 1.0 / 2.4) - 0.055;
        }

        /**
         * A look on the phone's finished picture without a second film curve. Every look starts
         * with one (Looks.render: filmic, then sRGB), made for undeveloped light; so ours is taken
         * off the phone's picture first, exactly. The look then puts it back, and what's left is
         * the look alone. Our looks come as a table on the picture with both steps in it (exact, where
         * a table on log was up to 45 codes off in the purest colours); imported LUTs get log. Plain Rec.709 gives the phone's picture as it was, without a table.
         */
        vec3 phoneView(vec3 s) {
            vec3 lin = vec3(undevelop(s.r), undevelop(s.g), undevelop(s.b)) * uGain;
            if (uTone) {  // as balanceTone, on the light itself
                float y = dot(lin, vec3(0.2126, 0.7152, 0.0722));
                if (y > 1e-5) {
                    float e = log2(y / 0.18);
                    lin *= exp2(0.6 * uToneHi * softplus(e - 1.0, 0.5) + 2.5 * uToneLo * tanh(softplus(-1.0 - e, 0.5) / 5.0));
                }
            }
            vec3 plain = vec3(develop(lin.r), develop(lin.g), develop(lin.b));
            if (!uUseLut) return look(plain);
            if (uLutOnPhone) return look(mix(plain, lutTetra(plain), uLutStrength));
            vec3 t = uFrom709 * lin;
            vec3 c = vec3(encodeLogAs(uCurve, t.r), encodeLogAs(uCurve, t.g), encodeLogAs(uCurve, t.b));
            return look(mix(plain, lutTetra(uLutConvert ? toLutInput(c) : c), uLutStrength));
        }

        void main() {
            if (uOut == 3) { fragColor = vec4(sampled(vUv), 1.0); return; }
            vec2 at = vUv;
            if (uBendAt.w != 0.0) at += bendAt(0.5 + (vUv - 0.5) * uBendAt.x + uBendAt.yz) * uBendAt.w;
            float a = 1.0;
            ${if (kept) """
            vec2 e = min(vUv, 1.0 - vUv);
            vec2 n = uNew.xy + vUv * uNew.zw;
            vec2 m = min(n, 1.0 - n);
            // Seen in full where the new lens's picture doesn't reach.
            a = max(uKept, smoothstep(0.03, 0.0, min(m.x, m.y))) * smoothstep(0.0, 0.02, min(e.x, e.y));
            """ else ""}
            vec3 hlg = hlgSignal(at);
            if (uOut == 2) { fragColor = vec4(hlg * uLift * uTintGain + uTintAdd, a); return; }
            if (uPhone) { fragColor = vec4(phoneView(hlg * uLift * uTintGain + uTintAdd), a); return; }
            vec3 logc = logOf(hlg * uTintGain + uTintAdd);
            fragColor = vec4(uOut == 1 ? viewOf(logc) : logc, a);
        }
    """.trimIndent()
}
