package com.authrec.gl

/**
 * The shaders of a full-size recording's shorter way through the GPU ([QuadPath]).
 * What a 4K frame cost before was mostly memory traffic: a 50 MB mosaic in 32-bit
 * floats, a 100 MB view and, with the dials, another 100 MB finished view, each written by one pass
 * to be read by the next (about 1 GB a frame with a look, Texture, Clarity and Dehaze baked). Here:
 * - the prepared RAW is one 16-bit image of 2×2 quads, 25 MB, and a pixel's demosaic reads 6 of its
 *   texels, a quad's 9, where a pixel took 13 reads;
 * - the last pass draws into the encoder's surface itself, so there's no finished image to copy;
 * - the dials keep one pyramid instead of two and fill its first level while developing.
 *
 * The maths is [PipelineShaders]' own (view, log curves, dials), so what is recorded stays the same
 * to within a code or so of 10 bits (measured with tools/glbench: README there).
 *
 * As written the sources take red for the quad's top left pixel; [forRed] turns them for other sensors.
 */
internal object QuadShaders {

    private const val RED = "const ivec2 RED = ivec2(0, 0);"
    private const val ORDER = "#define ORDER wzxy"

    /** [source] for a sensor whose red is at ([x], [y]) in its 2×2 quad. */
    fun forRed(source: String, x: Int, y: Int): String {
        if (x == 0 && y == 0) return source
        // textureGather's order: x (0, 1), y (1, 1), z (1, 0), w (0, 0).
        val at = arrayOf("wz", "xy").map { it.toCharArray() }
        val order = String(charArrayOf(at[y][x], at[y][1 - x], at[1 - y][x], at[1 - y][1 - x]))
        return source.replace(RED, "const ivec2 RED = ivec2($x, $y);").replace(ORDER, "#define ORDER $order")
    }

    /**
     * An image of quads holds the sensor's red, the green on its row, the green on blue's row and
     * blue, in this order wherever they lie in the 2×2; TOWARD steps from red's side to blue's.
     */
    private const val HEAD = """
        #version 310 es
        precision highp float;
        precision highp int;
        $RED
        const ivec2 TOWARD = 1 - 2 * RED;
    """

    /** One triangle over the whole target; the fragment shaders go by gl_FragCoord. */
    val vertex = """
        #version 310 es
        void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }
    """.trimIndent()

    /**
     * A quad of the RAW (the one under this fragment, a target pixel a quad): normalised, hot and dead pixels
     * repaired, lens shading and white balance, clipped neutral, as [PipelineShaders.prepFixDefects] (the
     * same tests in RAW counts; FIX left out: [PipelineShaders.prep]).
     *
     * The fix looks at the two neighbours in a pixel's own rows first, which nearly every pixel passes, and
     * at the other six only where they don't clear it: the same picture, and what makes reading the
     * camera's own buffer ([RawBuffers], in rows) cost 1.08× a texture's instead of 1.67×. Slower,
     * though each looked cheaper: all four straight neighbours first (1.12×), one shading read a
     * quad and its slope (1.14×).
     */
    private val prepared = """
        #define FIX
        $ORDER
        layout(binding = 0) uniform highp usampler2D uRaw;
        layout(binding = 2) uniform mediump sampler2D uShading;  // R, G_even, G_odd, B gains
        uniform vec4 uBlack;    // R, G_even, G_odd, B
        uniform float uWhite;
        uniform vec4 uWb;
        #define BLOCK(x, y) textureGatherOffset(uRaw, uv, ivec2(x, y)).ORDER
        vec4 prepared() {
            vec2 texel = 1.0 / vec2(textureSize(uRaw, 0));
            vec2 uv = gl_FragCoord.xy * 2.0 * texel;
            mediump uvec4 q = BLOCK(0, 0);
            vec4 v = vec4(q), range = uWhite - uBlack;
        #ifdef FIX
            // Over twice the brightest neighbour + 0.02, or under half the darkest - 0.02, normalised.
            #define BAD greaterThan(max(v - 2.0 * hi - (0.02 * range - uBlack), lo - 2.0 * v + (uBlack - 0.04 * range)), vec4(0.0))
            mediump uvec4 a = BLOCK(2, 0), b = BLOCK(-2, 0);
            vec4 hi = vec4(max(a, b)), lo = vec4(min(a, b));
            if (any(BAD)) {
                mediump uvec4 c = BLOCK(0, 2), d = BLOCK(0, -2), e = BLOCK(2, 2), f = BLOCK(-2, -2), g = BLOCK(2, -2), h = BLOCK(-2, 2);
                hi = max(hi, vec4(max(max(c, d), max(max(e, f), max(g, h)))));
                lo = min(lo, vec4(min(min(c, d), min(min(e, f), min(g, h)))));
                v = mix(v, 0.25 * (vec4(a) + vec4(b) + vec4(c) + vec4(d)), BAD);
            }
        #endif
            v = (v - uBlack) / range;
            // The gains at each of the four pixels, and the clip at the lowest of them (see prep's shade).
            vec2 t = 0.5 * vec2(TOWARD) * texel;
            vec4 g0 = texture(uShading, uv - t) * uWb, g1 = texture(uShading, uv + vec2(t.x, -t.y)) * uWb;
            vec4 g2 = texture(uShading, uv + vec2(-t.x, t.y)) * uWb, g3 = texture(uShading, uv + t) * uWb;
            return min(v * vec4(g0.x, g1.y, g2.z, g3.w), vec4(min(min(g0.x, g0.y), min(g0.z, g0.w)), min(min(g1.x, g1.y), min(g1.z, g1.w)),
                                                            min(min(g2.x, g2.y), min(g2.z, g2.w)), min(min(g3.x, g3.y), min(g3.z, g3.w))));
        }
    """.trimIndent() + "\n"

    /** A pass that reads the RAW, without the pixel fix (clean-up off). */
    fun plain(source: String) = source.replace("#define FIX", "")

    /**
     * RAW → the image of quads, drawn. Written as fixed point over exactly the range the values can
     * have (uPack): in a 16-bit float image the light next to a lamp came out up to 21 codes off, the
     * demosaic taking large values from each other there. On the X14 0.57× what the compute pass into R32F cost.
     */
    val prep = HEAD.trimIndent() + "\n" + prepared + """
        uniform vec2 uPack;     // value * x + y fills the image's 0..1
        layout(location = 0) out highp vec4 oQuad;
        void main() { oQuad = prepared() * uPack.x + uPack.y; }
    """.trimIndent()

    /** [prep] without the pixel fix. */
    val prepPlain get() = plain(prep)

    /** Camera colour (as [prep] packed it) → log, all three channels at once ([PipelineShaders]' encodeLog). */
    private val log = """
        uniform mat3 uCamToTarget;  // white-balanced camera RGB → linear target gamut, with the gain and the packing's scale in it
        uniform vec3 uCamOffset;    // and what undoes the packing's offset
        uniform int uCurve;         // LogProfile.shaderId
        vec3 logOf(vec3 cam) {
            vec3 x = uCamToTarget * cam + uCamOffset;
            if (uCurve == 0) {  // Apple Log
                vec3 toe = max(x + 0.05641088, 0.0);
                return mix(47.28711236 * toe * toe, 0.08550479 * log2(max(x + 0.00964052, 1e-6)) + 0.69336945, greaterThanEqual(x, vec3(0.01)));
            } else if (uCurve == 1) {  // S-Log3
                const float K = 261.5 * 0.30102999566 / 1023.0;
                return mix(x * ((171.2102946929 - 95.0) / 0.01125 / 1023.0) + 95.0 / 1023.0,
                    K * log2(max(x + 0.01, 1e-6)) + (420.0 / 1023.0 + K * 2.39592867633), greaterThanEqual(x, vec3(0.01125)));
            }
            // LogC3 EI 800
            return mix(5.367655 * x + 0.092809, 0.247190 * 0.30102999566 * log2(max(5.555556 * x + 0.052272, 1e-6)) + 0.385537,
                greaterThan(x, vec3(0.010591)));
        }
    """.trimIndent() + "\n"

    /** Malvar-He-Cutler ([PipelineShaders]' mhc: the same kernels) for one pixel, from the six quads its 5×5 diamond touches. */
    private val mhcPixel = """
        vec3 demosaic(ivec2 p) {
            ivec2 q = p >> 1, at = p & 1, side = at * 2 - 1, last = textureSize(uQuads, 0) - 1;
            ivec2 n = clamp(q + side, ivec2(0), last), f = clamp(q - side, ivec2(0), last);  // the quads nearer this pixel, and beyond
            vec4 c = texelFetch(uQuads, q, 0), hn = texelFetch(uQuads, ivec2(n.x, q.y), 0), hf = texelFetch(uQuads, ivec2(f.x, q.y), 0);
            vec4 vn = texelFetch(uQuads, ivec2(q.x, n.y), 0), vf = texelFetch(uQuads, ivec2(q.x, f.y), 0), dn = texelFetch(uQuads, n, 0);
            // One-hot: this pixel's channel; swizzled, its neighbour's across x, across y and across both.
            ivec2 site = at ^ RED;
            vec2 A = vec2(site), B = 1.0 - A;
            vec4 own = vec4(B.x * B.y, A.x * B.y, B.x * A.y, A.x * A.y);
            vec4 row = c + hn;
            float C = dot(c, own), H = dot(row, own.yxwz), V = dot(c + vn, own.zwxy), X = dot(row + vn + dn, own.wzyx);
            float H2 = dot(hn + hf, own), V2 = dot(vn + vf, own);
            if (site.x == site.y) {
                float green = 0.5 * C + 0.25 * (H + V) - 0.125 * (H2 + V2);
                float across = 0.75 * C + 0.25 * X - 0.1875 * (H2 + V2);
                return site.x == 0 ? vec3(C, green, across) : vec3(across, green, C);
            }
            float beside = 0.625 * C + 0.5 * H - 0.125 * (X + H2) + 0.0625 * V2;
            float above = 0.625 * C + 0.5 * V - 0.125 * (X + V2) + 0.0625 * H2;
            return site.x == 1 ? vec3(beside, C, above) : vec3(above, C, beside);
        }
    """.trimIndent() + "\n"

    /**
     * The same for a quad's four pixels at once, from 3×3 quads: channel by channel, in the quads' own
     * order; [smoothed]: each one's 3×3 brightness for colour NR (mhc's a), still packed.
     */
    private val mhcQuad = """
        #define Q(x, y) textureLodOffset(uQuads, uv, 0.0, ivec2(x, y) * TOWARD)
        void demosaic(ivec2 quad, out vec4 r, out vec4 g, out vec4 b, out vec4 smoothed) {
            // A hair past the quad's centre: the filter cuts positions to steps of 1/256, and where the size's reciprocal
            // isn't exact (2040 quads: the X14's 0.6x and 2.6x) the centre came out a step short, 1/256 of the quad before mixed in.
            vec2 uv = (vec2(quad) + 0.501) / vec2(textureSize(uQuads, 0));
            vec4 q = Q(0, 0), l = Q(-1, 0), o = Q(1, 0), u = Q(0, -1), d = Q(0, 1);
            float ul = Q(-1, -1).w, ur = Q(1, -1).z, dl = Q(-1, 1).y, dr = Q(1, 1).x;
            vec4 h2 = l + o, v2 = u + d;
            vec4 h = vec4(l.y, q.x, l.w, q.z) + vec4(q.y, o.x, q.w, o.z);
            vec4 v = vec4(u.z, u.w, q.x, q.y) + vec4(q.z, q.w, d.x, d.y);
            vec4 x = vec4(ul, u.z, l.y, q.x) + vec4(u.w, ur, q.y, o.x) + vec4(l.w, q.z, dl, d.x) + vec4(q.w, o.z, d.y, dr);
            // At red and blue: green, and the other of the two.
            vec2 a2 = h2.xw + v2.xw;
            vec2 green = 0.5 * q.xw + 0.25 * (h.xw + v.xw) - 0.125 * a2;
            vec2 across = 0.75 * q.xw + 0.25 * x.xw - 0.1875 * a2;
            // At the greens (on red's row, on blue's): the colour beside them, and the one above and below.
            vec2 beside = 0.625 * q.yz + 0.5 * h.yz - 0.125 * (x.yz + h2.yz) + 0.0625 * v2.yz;
            vec2 above = 0.625 * q.yz + 0.5 * v.yz - 0.125 * (x.yz + v2.yz) + 0.0625 * h2.yz;
            r = vec4(q.x, beside.x, above.y, across.y);
            g = vec4(green.x, q.y, q.z, green.y);
            b = vec4(across.x, above.x, beside.y, q.w);
            smoothed = 0.25 * q + 0.125 * (h + v) + 0.0625 * x;
        }
    """.trimIndent() + "\n"

    private const val DRAWN = """
        layout(binding = 0) uniform highp sampler2D uQuads;
        uniform ivec4 uMap;     // the image's pixel at the target's fragment (0, 0), and the step per fragment (±1)
        layout(location = 0) out highp vec4 oColour;
        ${PipelineShaders.SHARE}
    """

    /** Develop, drawn into whatever takes the frame (the encoder's surface): the log. */
    val developLog = HEAD.trimIndent() + "\n" + DRAWN.trimIndent() + "\n" + log + mhcPixel +
        "void main() { oColour = vec4(withSharedColour(logOf(demosaic(uMap.xy + uMap.zw * ivec2(gl_FragCoord.xy)))), 1.0); }\n"

    /** The view (a clip with the look baked in). */
    val developView = HEAD.trimIndent() + "\n" + DRAWN.trimIndent() + "\n" + log + PipelineShaders.viewCommon + mhcPixel +
        "void main() { oColour = vec4(withSharedColour(viewOf(logOf(demosaic(uMap.xy + uMap.zw * ivec2(gl_FragCoord.xy))))), 1.0); }\n"

    /**
     * What the dials measure of a pixel, one image a level: log brightness, and beside it what Dehaze
     * takes from the surroundings: below 0 the bloom's colour, else the darkest channel.
     */
    private val measure = PipelineShaders.FINISH_COMMON.trimIndent() + "\n" + """
        vec4 measured(vec3 c) {
            vec2 a = brightnessAndDark(c);
            return uDehaze < 0.0 ? vec4(a.x, glowSource(c)) : vec4(a, 0.0, 0.0);
        }
    """.trimIndent() + "\n"

    /**
     * Develop for the dials, a quad per thread: the view, and level 0 of their pyramid from it (it was
     * a pass of its own, reading the whole view again). The view stays in half floats, packed a
     * quad to a texel in two images (12 numbers in 128 + 64 bits): a store costs by the texel as
     * well as by the byte, and four RGBA16F ones were a third of this pass.
     */
    val developForDials = HEAD.trimIndent() + "\n" + """
        layout(local_size_x = 8, local_size_y = 8) in;
        layout(binding = 0) uniform highp sampler2D uQuads;
        layout(rgba32ui, binding = 0) writeonly uniform highp uimage2D uOutA;
        layout(rgba16f, binding = 1) writeonly uniform highp image2D uOutB;
        layout(rgba16f, binding = 2) writeonly uniform highp image2D uOutLevel;
        uniform float uDehaze;
    """.trimIndent() + "\n" + log + PipelineShaders.viewCommon + mhcQuad + measure + """
        void main() {
            ivec2 o = ivec2(gl_GlobalInvocationID.xy);
            vec4 r, g, b, smoothed;
            demosaic(o, r, g, b, smoothed);
            vec3 c0 = viewOf(logOf(vec3(r.x, g.x, b.x))), c1 = viewOf(logOf(vec3(r.y, g.y, b.y)));
            vec3 c2 = viewOf(logOf(vec3(r.z, g.z, b.z))), c3 = viewOf(logOf(vec3(r.w, g.w, b.w)));
            imageStore(uOutA, o, uvec4(packHalf2x16(c0.rg), packHalf2x16(vec2(c0.b, c1.r)), packHalf2x16(c1.gb), packHalf2x16(c2.rg)));
            imageStore(uOutB, o, vec4(c2.b, c3));
            imageStore(uOutLevel, o, 0.25 * (measured(c0) + measured(c1) + measured(c2) + measured(c3)));
        }
    """.trimIndent()

    /**
     * [developForDials] with what stays the same for a whole clip written in as constants: the log
     * [curve], and with [oneTable] that the look is the one baked table ([ViewLut]'s: no conversion,
     * tone balance or strength left to do here). The same picture; on the X14 this pass takes 0.58×
     * the time with the curve known and 0.49× with both. In the passes that are drawn it changes nothing.
     */
    fun developForDials(curve: Int, oneTable: Boolean) = written(developForDials, curve, oneTable)

    private fun written(develop: String, curve: Int, oneTable: Boolean): String {
        var source = fix(develop, "int uCurve", "$curve")
        if (oneTable) for ((name, value) in listOf("bool uUseLut" to "true", "bool uLutConvert" to "false", "bool uTone" to "false",
            "float uLutStrength" to "1.0")) source = fix(source, name, value)
        return source
    }

    private fun fix(source: String, uniform: String, value: String): String {
        check("uniform $uniform;" in source) { "no uniform $uniform" }
        return source.replace("uniform $uniform;", "const $uniform = $value;")
    }

    /** [PipelineShaders.coarseColour] from the quads: the mean colour of each 4×4 block of the RAW. */
    val blocks = HEAD.trimIndent() + "\n" + """
        layout(local_size_x = 16, local_size_y = 16) in;
        layout(binding = 0) uniform highp sampler2D uQuads;
        layout(rgba16f, binding = 0) writeonly uniform highp image2D uOut;
        uniform vec2 uUnpack;   // a quad's value * x + y is the prepared RAW's
        void main() {
            ivec2 o = ivec2(gl_GlobalInvocationID.xy), q = o * 2;
            if (any(greaterThanEqual(o, textureSize(uQuads, 0) / 2))) return;
            vec4 m = 0.25 * (texelFetch(uQuads, q, 0) + texelFetch(uQuads, q + ivec2(1, 0), 0) + texelFetch(uQuads, q + ivec2(0, 1), 0) + texelFetch(uQuads, q + 1, 0));
            m = m * uUnpack.x + uUnpack.y;
            imageStore(uOut, o, vec4(m.x, 0.5 * (m.y + m.z), m.w, 1.0));
        }
    """.trimIndent()

    /**
     * Develop with colour NR, a quad per thread, into the packed view of [developForDials] (or the packed log): the
     * maths of [PipelineShaders]' qualityNr and fastNr step by step, whose notes say what it does and
     * why. A quad's four pixels sit in one thread here, and the history has one colour a quad: Quality
     * shares only the colours its neighbours need, and waits for them once instead of twice.
     */
    private val developNr = HEAD.trimIndent() + "\n" + """
        // 16×16 pixels, as PipelineShaders.DEVELOP_GROUP: Quality's 3×3 neighbourhoods end at the group's edge.
        layout(local_size_x = 8, local_size_y = 8) in;
        layout(binding = 0) uniform highp sampler2D uQuads;
        layout(binding = 2) uniform highp sampler2D uHistIn;
        layout(binding = 3) uniform highp sampler2D uChange;
        layout(std430, binding = 0) readonly buffer Motion { uint motion[]; };
        layout(rgba32ui, binding = 0) writeonly uniform highp uimage2D uOutA;
        layout(rgba16f, binding = 1) writeonly uniform highp image2D uOutB;
        layout(rgba16f, binding = 2) writeonly uniform highp image2D uHistOut;
        layout(rgba16f, binding = 3) writeonly uniform highp image2D uOutLevel;
        uniform vec2 uUnpack;
        uniform float uDehaze;
        uniform int uTnr;           // 1: on, 2: on and starting over (nothing usable in the history)
        uniform float uTnrAlpha;
        uniform vec2 uNoise;
        uniform int uSlot;
        uniform float uWindows;
    """.trimIndent() + "\n" + log + PipelineShaders.viewCommon + mhcQuad + measure + """
        // Where the quad's four numbers lie in its 2×2 pixels.
        const vec4 X = vec4(RED.x, 1 - RED.x, RED.x, 1 - RED.x), Y = vec4(RED.y, RED.y, 1 - RED.y, 1 - RED.y);

        /** What colour NR works on: the frame as it's recorded. */
        vec3 recorded(vec3 cam) {
        #ifdef ON_LOG
            return logOf(cam);
        #else
            return viewOf(logOf(cam));
        #endif
        }

        /** The windows' colour test at each of quad [o]'s pixels: uChange read bilinearly (the four lie between the same four texels). */
        vec4 windowKeep(ivec2 o) {
            vec4 g = textureGather(uChange, vec2((o >> 1) + 1) / vec2(textureSize(uChange, 0)));
            vec4 fx = (float((o.x & 1) * 2) + X + 0.5) * 0.25, fy = (float((o.y & 1) * 2) + Y + 0.5) * 0.25;
            return mix(mix(vec4(g.w), vec4(g.z), fx), mix(vec4(g.x), vec4(g.y), fx), fy);
        }

        /** The history's weight where nothing moved: less while the camera does. */
        float strength() {
            float excess = float(motion[uSlot]) / (16.0 * uWindows) - 2.0;
            return uTnrAlpha * (1.0 - 0.7 * smoothstep(1.0, 3.0, excess));
        }

        void store(ivec2 o, vec3 c0, vec3 c1, vec3 c2, vec3 c3) {
            imageStore(uOutA, o, uvec4(packHalf2x16(c0.rg), packHalf2x16(vec2(c0.b, c1.r)), packHalf2x16(c1.gb), packHalf2x16(c2.rg)));
            imageStore(uOutB, o, vec4(c2.b, c3));
        #ifdef LEVEL
            // Colours after NR can lie outside 0..1, which finishDown cuts off first.
            imageStore(uOutLevel, o, 0.25 * (measured(clamp(c0, 0.0, 1.0)) + measured(clamp(c1, 0.0, 1.0)) + measured(clamp(c2, 0.0, 1.0)) + measured(clamp(c3, 0.0, 1.0))));
        #endif
        }

        #ifdef FAST
        vec3 blended(vec2 p, vec3 t, float smoothed, float windowKeep, float alpha) {
            float luma = dot(t, W709);
            vec2 cur = vec2(t.r - luma, t.b - luma), col = cur;
            float bright = smoothed, var = 0.01;
            if (uTnr == 1) {
                vec4 h = texture(uHistIn, (p + float(uSlot)) / vec2(textureSize(uHistIn, 0)));
                float sigma = sqrt(max(smoothed, 0.0) * uNoise.x + uNoise.y);
                float moved = abs(smoothed - h.b) / max(sigma, 1e-7);
                float keep = (1.0 - smoothstep(1.0, 2.0, moved)) * windowKeep;
                vec2 d = cur - h.rg;
                float len = length(d), lim = 2.0 * sqrt(h.a + 1e-7);
                vec2 hc = len > lim ? cur - d * (lim / len) : h.rg;
                float blend = alpha * keep;
                col = mix(cur, hc, blend);
                bright = mix(smoothed, h.b, blend);
                var = len > lim ? min(h.a * 1.01, 1.0) : (keep > 0.5 ? mix(len * len, h.a, 0.9) : h.a);
            }
            imageStore(uHistOut, ivec2(p), vec4(col, bright, var));
            return vec3(luma) + vec3(col.x, -(W709.r * col.x + W709.b * col.y) / W709.g, col.y);
        }

        void main() {
            ivec2 o = ivec2(gl_GlobalInvocationID.xy), size = textureSize(uQuads, 0);
            if (o.x >= size.x || o.y >= size.y) return;
            vec4 r, g, b, s;
            demosaic(o, r, g, b, s);
            s = s * uUnpack.x + uUnpack.y;
            vec4 keep = windowKeep(o);
            float alpha = strength();
            vec2 p = vec2(o * 2);
            store(o, blended(p + vec2(X.x, Y.x), recorded(vec3(r.x, g.x, b.x)), s.x, keep.x, alpha),
                     blended(p + vec2(X.y, Y.y), recorded(vec3(r.y, g.y, b.y)), s.y, keep.y, alpha),
                     blended(p + vec2(X.z, Y.z), recorded(vec3(r.z, g.z, b.z)), s.z, keep.z, alpha),
                     blended(p + vec2(X.w, Y.w), recorded(vec3(r.w, g.w, b.w)), s.w, keep.w, alpha));
        }
        #else
        shared mediump vec3 sColour[256];

        /** Colour [c] blended with the history's at [at], that held to [n] neighbours' mean ± 1 σ ([s1], [s2]: their sum, and their squares'). */
        vec3 blended(vec3 c, vec3 s1, vec3 s2, float n, vec2 at, float weight) {
            vec3 mean = s1 / n;
            vec3 box = sqrt(max(s2 / n - mean * mean, vec3(0.0))) + 0.002;
            return mix(c, clamp(texture(uHistIn, at).rgb, mean - box, mean + box), weight);
        }

        void main() {
            ivec2 o = ivec2(gl_GlobalInvocationID.xy), size = textureSize(uQuads, 0), l = ivec2(gl_LocalInvocationID.xy) * 2;
            vec4 r, g, b, s;
            demosaic(o, r, g, b, s); // outside the image: clamped reads, not used
            mediump vec3 t0 = recorded(vec3(r.x, g.x, b.x)), t1 = recorded(vec3(r.y, g.y, b.y));
            mediump vec3 t2 = recorded(vec3(r.z, g.z, b.z)), t3 = recorded(vec3(r.w, g.w, b.w));
            float bright = dot(s, vec4(0.25)) * uUnpack.x + uUnpack.y;
            int at = l.y * 16 + l.x;
            sColour[at + RED.y * 16 + RED.x] = t0 - dot(t0, W709);
            sColour[at + RED.y * 16 + 1 - RED.x] = t1 - dot(t1, W709);
            sColour[at + (1 - RED.y) * 16 + RED.x] = t2 - dot(t2, W709);
            sColour[at + (1 - RED.y) * 16 + 1 - RED.x] = t3 - dot(t3, W709);
            memoryBarrierShared();
            barrier();
            if (o.x >= size.x || o.y >= size.y) return;

            float l0 = dot(t0, W709), l1 = dot(t1, W709), l2 = dot(t2, W709), l3 = dot(t3, W709);
            vec3 c0 = t0 - l0, c1 = t1 - l1, c2 = t2 - l2, c3 = t3 - l3;
            float was = bright;
            vec4 weight = vec4(0.0);
            if (uTnr == 1) {
                was = texelFetch(uHistIn, o, 0).a;
                float sigma = sqrt(max(bright, 0.0) * uNoise.x + uNoise.y);
                float moved = abs(bright - was) / max(sigma, 1e-7);
                weight = strength() * (1.0 - smoothstep(1.0, 2.0, moved)) * windowKeep(o);
                // The 4×4 pixels around the quad, those outside the group or the image left out: summed
                // by columns, over the rows about its upper two pixels and about its lower two.
                vec4 wx = vec4(l.x > 0 ? 1.0 : 0.0, 1.0, 1.0, l.x < 14 && o.x + 1 < size.x ? 1.0 : 0.0);
                vec4 wy = vec4(l.y > 0 ? 1.0 : 0.0, 1.0, 1.0, l.y < 14 && o.y + 1 < size.y ? 1.0 : 0.0);
                vec3 a1[4], a2[4], b1[4], b2[4];
                for (int x = 0; x < 4; x++) {
                    int column = clamp(l.x - 1 + x, 0, 15);
                    vec3 above = sColour[max(l.y - 1, 0) * 16 + column] * wy.x, below = sColour[min(l.y + 2, 15) * 16 + column] * wy.w;
                    vec3 u = sColour[l.y * 16 + column], d = sColour[(l.y + 1) * 16 + column];
                    vec3 both = u + d, squares = u * u + d * d;
                    a1[x] = (above + both) * wx[x];
                    a2[x] = (above * above + squares) * wx[x];
                    b1[x] = (both + below) * wx[x];
                    b2[x] = (squares + below * below) * wx[x];
                }
                vec3 A1 = a1[1] + a1[2], A2 = a2[1] + a2[2], B1 = b1[1] + b1[2], B2 = b2[1] + b2[2];
                vec2 n = vec2(wx.x, wx.w) + 2.0, m = vec2(wy.x, wy.w) + 2.0;
                vec2 texel = 0.5 / vec2(size), p = (vec2(o * 2) + 0.5) * texel;
                #define ONE(c, x, y, w) blended(c, y == 0 ? A1 + a1[x * 3] : B1 + b1[x * 3], y == 0 ? A2 + a2[x * 3] : B2 + b2[x * 3], n[x] * m[y], p + vec2(x, y) * texel, w)
                c0 = ONE(c0, RED.x, RED.y, weight.x);
                c1 = ONE(c1, (1 - RED.x), RED.y, weight.y);
                c2 = ONE(c2, RED.x, (1 - RED.y), weight.z);
                c3 = ONE(c3, (1 - RED.x), (1 - RED.y), weight.w);
            }
            imageStore(uHistOut, o, vec4(0.25 * (c0 + c1 + c2 + c3), mix(bright, was, dot(weight, vec4(0.25)))));
            store(o, l0 + c0, l1 + c1, l2 + c2, l3 + c3);
        }
        #endif
    """.trimIndent()

    /** [developNr] for a clip: its log [curve], the look in one table, NR's [fast] variant, [onLog] (or on the view), and the [dials]' level 0 as well. */
    fun developNr(curve: Int, oneTable: Boolean, fast: Boolean, onLog: Boolean, dials: Boolean): String {
        val defines = (if (fast) "#define FAST\n" else "") + (if (onLog) "#define ON_LOG\n" else "") + if (dials) "#define LEVEL\n" else ""
        return written(developNr.replaceFirst("precision highp float;", defines + "precision highp float;"), curve, oneTable)
    }

    /**
     * The viewfinder between clips with the dials on: level 0 of their pyramid from a colour per
     * quad, as [viewfinder] shows it (its own brightness, as [PipelineShaders.photoFinish]'s uB0Self at half size).
     */
    val measureQuads = HEAD.trimIndent() + "\n" + """
        layout(local_size_x = 8, local_size_y = 8) in;
        layout(binding = 0) uniform highp sampler2D uQuads;
        layout(rgba16f, binding = 0) writeonly uniform highp image2D uOutLevel;
        uniform float uDehaze;
    """.trimIndent() + "\n" + log + PipelineShaders.viewCommon + measure + """
        void main() {
            ivec2 o = ivec2(gl_GlobalInvocationID.xy);
            if (o.x >= imageSize(uOutLevel).x || o.y >= imageSize(uOutLevel).y) return;
            vec4 q = texelFetch(uQuads, o, 0);
            imageStore(uOutLevel, o, measured(viewOf(logOf(vec3(q.x, 0.5 * (q.y + q.z), q.w)))));
        }
    """.trimIndent()

    /** Each level past 0 from the one below: [PipelineShaders.finishDown]'s [1 3 3 1] each way, for all channels at once. */
    val down = """
        #version 310 es
        precision highp float;
        precision highp int;
        layout(local_size_x = 16, local_size_y = 16) in;
        layout(binding = 0) uniform highp sampler2D uIn;
        layout(rgba16f, binding = 0) writeonly uniform highp image2D uOut;
        void main() {
            ivec2 o = ivec2(gl_GlobalInvocationID.xy);
            if (o.x >= imageSize(uOut).x || o.y >= imageSize(uOut).y) return;
            vec2 texel = 1.0 / vec2(textureSize(uIn, 0)), a = (vec2(o * 2) + 0.25) * texel, b = a + 1.5 * texel;
            imageStore(uOut, o, 0.25 * (texture(uIn, a) + texture(uIn, vec2(b.x, a.y)) + texture(uIn, vec2(a.x, b.y)) + texture(uIn, b)));
        }
    """.trimIndent()

    /** What the last pass needs of the coarse levels on level 1's grid: [PipelineShaders.finishUp], in one image. */
    val up = """
        #version 310 es
        precision highp float;
        precision highp int;
        layout(local_size_x = 16, local_size_y = 16) in;
        layout(binding = 0) uniform highp sampler2D uL1;
        layout(binding = 1) uniform highp sampler2D uL2;
        layout(binding = 2) uniform highp sampler2D uL3;
        layout(binding = 3) uniform highp sampler2D uL4;
        layout(binding = 4) uniform highp sampler2D uL5;
        layout(rgba16f, binding = 0) writeonly uniform highp image2D uOut;
        uniform float uDehaze;
    """.trimIndent() + "\n" + PipelineShaders.SMOOTH_READ.trimIndent() + "\n" + """
        void main() {
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            ivec2 size = imageSize(uOut);
            if (p.x >= size.x || p.y >= size.y) return;
            vec2 uv = (vec2(p) + 0.5) / vec2(size);
            vec4 far = smoothRead(uL5, uv);
            if (uDehaze < 0.0) {
                vec3 glow = 0.05 * smoothRead(uL1, uv).gba + 0.25 * smoothRead(uL2, uv).gba + 0.25 * smoothRead(uL3, uv).gba
                          + 0.35 * smoothRead(uL4, uv).gba + 0.1 * far.gba;
                imageStore(uOut, p, vec4(far.r, glow));
            } else {
                imageStore(uOut, p, vec4(far.r, smoothRead(uL3, uv).g, 0.0, 0.0));
            }
        }
    """.trimIndent()

    /** [developForDials]' and [developNr]'s packed picture, drawn from. */
    private const val PACKED = """
        layout(binding = 0) uniform highp usampler2D uViewA;
        layout(binding = 4) uniform highp sampler2D uViewB;
        uniform ivec4 uMap;
        layout(location = 0) out highp vec4 oColour;
        ${PipelineShaders.SHARE}
        vec3 viewAt(ivec2 p) {
            uvec4 a = texelFetch(uViewA, p >> 1, 0);
            vec4 b = texelFetch(uViewB, p >> 1, 0);
            ivec2 site = (p & 1) ^ RED;
            if (site.y == 0) return site.x == 0 ? vec3(unpackHalf2x16(a.x), unpackHalf2x16(a.y).x) : vec3(unpackHalf2x16(a.y).y, unpackHalf2x16(a.z));
            return site.x == 0 ? vec3(unpackHalf2x16(a.w), b.x) : b.yzw;
        }
    """

    /** The packed picture as it is: a clip with colour NR and no dials. */
    val unpacked = HEAD.trimIndent() + "\n" + PACKED.trimIndent() + "\n" +
        "void main() { oColour = vec4(withSharedColour(viewAt(uMap.xy + uMap.zw * ivec2(gl_FragCoord.xy))), 1.0); }\n"

    /** The view of a packed log: a still from a clip that records log with colour NR. */
    val unpackedView = HEAD.trimIndent() + "\n" + PACKED.trimIndent() + "\n" + log + PipelineShaders.viewCommon +
        "void main() { oColour = vec4(viewOf(viewAt(uMap.xy + uMap.zw * ivec2(gl_FragCoord.xy))), 1.0); }\n"

    private const val PYRAMID = """
        layout(binding = 5) uniform highp sampler2D uL0;
        layout(binding = 6) uniform highp sampler2D uL1;
        layout(binding = 7) uniform highp sampler2D uCoarse;
        uniform float uTexture;
        uniform float uClarity;
        uniform float uDehaze;
    """

    /**
     * The dials' last step, drawn like [developView]: [PipelineShaders.photoFinish] on the [view] that viewAt
     * reads there, a picture of [size], with [own], log brightness at the pixel's own scale.
     * Level 1 and [up]'s image lie on one grid, so their B-spline's weights are worked out once
     * (0.89×). Their eight reads are nearly half of this pass; read bilinearly the picture came out
     * up to 11 codes off, and made at half size first it was no faster.
     */
    private fun finish(view: String, size: String, own: String) = HEAD.trimIndent() + "\n" + view.trimIndent() + "\n" + PYRAMID.trimIndent() + "\n" +
        PipelineShaders.FINISH_COMMON.trimIndent() + "\n" + PipelineShaders.DIALS.trimIndent() + "\n" + """
        void main() {
            ivec2 p = uMap.xy + uMap.zw * ivec2(gl_FragCoord.xy);
            vec2 uv = (vec2(p) + 0.5) / vec2($size);
            // PipelineShaders' smoothRead, for both images at once.
            vec2 size = vec2(textureSize(uL1, 0));
            vec2 x = uv * size - 0.5;
            vec2 i = floor(x);
            vec2 f = x - i;
            vec2 f2 = f * f;
            vec2 f3 = f2 * f;
            vec2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
            vec2 w3 = f3 / 6.0;
            vec2 g0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0 + w1;
            vec2 g1 = 1.0 - g0;
            vec2 h0 = (i - 0.5 + w1 / g0) / size;
            vec2 h1 = (i + 1.5 + w3 / g1) / size;
            vec2 h10 = vec2(h1.x, h0.y), h01 = vec2(h0.x, h1.y);
            vec4 k = vec4(g0.x * g0.y, g1.x * g0.y, g0.x * g1.y, g1.x * g1.y);
            float b1 = dot(k, vec4(texture(uL1, h0).r, texture(uL1, h10).r, texture(uL1, h01).r, texture(uL1, h1).r));
            vec4 coarse = k.x * texture(uCoarse, h0) + k.y * texture(uCoarse, h10) + k.z * texture(uCoarse, h01) + k.w * texture(uCoarse, h1);
            vec3 c = clamp(viewAt(p), 0.0, 1.0);
            oColour = vec4(withSharedColour(dials(c, $own, b1, coarse.xy, coarse.gba)), 1.0);
        }
    """.trimIndent()

    /** On the packed view. */
    val finish = finish(PACKED, size = "textureSize(uL0, 0) * 2", own = "texture(uL0, uv).r")

    /**
     * The viewfinder's image, about as large as it's shown: a colour per quad ([PipelineShaders]'
     * superpixelMain bins the RAW like this), and the dials from the clip's own pyramid or
     * [measureQuads]' (bilinear reads: finer than the screen shows).
     */
    val viewfinder = HEAD.trimIndent() + "\n" + """
        layout(binding = 0) uniform highp sampler2D uQuads;
        layout(location = 0) out highp vec4 oColour;
        uniform vec2 uSize;     // the target's
        uniform bool uDials;
        // In a clip with colour NR its history has this frame's colours already: 1 Quality's, 2 Fast's (0: none).
        layout(binding = 2) uniform highp sampler2D uHist;
        uniform int uNr;
        uniform bool uNrOnLog;
    """.trimIndent() + "\n" + PYRAMID.trimIndent() + "\n" + log + PipelineShaders.viewCommon +
        PipelineShaders.FINISH_COMMON.trimIndent() + "\n" + PipelineShaders.DIALS.trimIndent() + "\n" + """
        vec3 denoised(vec3 c, vec2 uv) {
            vec3 h = texture(uHist, uv).rgb;
            return dot(c, W709) + (uNr == 1 ? h : vec3(h.r, -(W709.r * h.r + W709.b * h.g) / W709.g, h.g));
        }
        void main() {
            vec2 uv = gl_FragCoord.xy / uSize;
            vec4 q = texture(uQuads, uv);
            vec3 c = logOf(vec3(q.x, 0.5 * (q.y + q.z), q.w));
            if (uNr != 0 && uNrOnLog) c = denoised(c, uv);
            c = viewOf(c);
            if (uNr != 0 && !uNrOnLog) c = denoised(c, uv);
            if (uDials) {
                vec4 coarse = texture(uCoarse, uv);
                c = dials(clamp(c, 0.0, 1.0), texture(uL0, uv).r, texture(uL1, uv).r, coarse.xy, coarse.gba);
            }
            oColour = vec4(c, 1.0);
        }
    """.trimIndent()

    // ---- A 2K clip without colour NR: a colour a quad, no demosaic, so no image of quads either ----

    /**
     * RAW → the frame, in one draw into the image that the encoder and the screen both take: a quad's
     * colour as [PipelineShaders]' superpixelMain bins it, developed. Over the image of quads it was written and
     * read once more, then as a view in half floats (recording log: and a log). On the X14 0.80× the GPU
     * time of that with a look, 0.70× recording log, 0.81× with the dials, and 0.59×, 0.57× and 0.69× the long
     * way's; next to nothing (a code of 1023 on one value in 10000) from the long way's picture, since nothing
     * is rounded on the way.
     */
    private fun superpixel(view: Boolean) = HEAD.trimIndent() + "\n" + prepared + log + (if (view) PipelineShaders.viewCommon else "") + """
        layout(location = 0) out highp vec4 oColour;
        void main() {
            vec4 q = prepared();
            vec3 c = logOf(vec3(q.x, 0.5 * (q.y + q.z), q.w));
            oColour = vec4(${if (view) "viewOf(c)" else "c"}, 1.0);
        }
    """.trimIndent()
    val superpixelLog = superpixel(view = false)
    val superpixelView = superpixel(view = true)

    /** With dials, from that view in half floats: their pyramid's level 1, [PipelineShaders.finishDown]'s level 0 there (the frame is as large as this one's level 0). */
    val superpixelLevel = """
        #version 310 es
        precision highp float;
        precision highp int;
        layout(local_size_x = 16, local_size_y = 16) in;
        layout(binding = 0) uniform highp sampler2D uView;
        layout(rgba16f, binding = 0) writeonly uniform highp image2D uOut;
        uniform float uDehaze;
    """.trimIndent() + "\n" + measure + """
        void main() {
            ivec2 o = ivec2(gl_GlobalInvocationID.xy), last = textureSize(uView, 0) - 1;
            if (o.x >= imageSize(uOut).x || o.y >= imageSize(uOut).y) return;
            vec4 sum = vec4(0.0);
            for (int i = 0; i < 4; i++) sum += measured(clamp(texelFetch(uView, min(o * 2 + ivec2(i & 1, i >> 1), last), 0).rgb, 0.0, 1.0));
            imageStore(uOut, o, 0.25 * sum);
        }
    """.trimIndent()

    /** And their last step, from it into the frame. */
    val superpixelFinish = finish("""
        layout(binding = 0) uniform highp sampler2D uView;
        uniform ivec4 uMap;
        layout(location = 0) out highp vec4 oColour;
        ${PipelineShaders.SHARE}
        vec3 viewAt(ivec2 p) { return texelFetch(uView, p, 0).rgb; }
    """, size = "textureSize(uView, 0)", own = "brightnessAndDark(c).x")

    /** The viewfinder's image of a frame recorded as log. */
    val superpixelLook = HEAD.trimIndent() + "\n" + """
        layout(binding = 0) uniform highp sampler2D uLog;
        layout(location = 0) out highp vec4 oColour;
        uniform vec2 uSize;     // the target's
        uniform int uCurve;
    """.trimIndent() + "\n" + PipelineShaders.viewCommon + """
        void main() { oColour = vec4(viewOf(texture(uLog, gl_FragCoord.xy / uSize).rgb), 1.0); }
    """.trimIndent()

    /** An image as it is, pixel by pixel ([QuadPath.compare]: the long way's picture without the resampling of a draw; a 2K clip's frame on its way to the encoder). */
    val copy = HEAD.trimIndent() + "\n" + """
        layout(binding = 0) uniform highp sampler2D uImage;
        uniform ivec4 uMap;
        layout(location = 0) out highp vec4 oColour;
        ${PipelineShaders.SHARE}
        void main() { oColour = vec4(withSharedColour(texelFetch(uImage, uMap.xy + uMap.zw * ivec2(gl_FragCoord.xy), 0).rgb), 1.0); }
    """.trimIndent()

    /**
     * A RAW with something of everything in it, for trying the short way on a GPU it hasn't run on
     * ([Renderer.tryQuads]): patches of colour, 12 stops of brightness, fine stripes at all
     * angles, noise, clipped spots, hot and dead pixels (enough of them for a pixel fix that does nothing to show).
     */
    val pattern = """
        #version 310 es
        precision highp float;
        precision highp int;
        uniform vec4 uBlack;    // per 2×2 position, row-major
        uniform float uWhite;
        uniform int uNoise;     // another number, other noise (and one patch in eight another colour): the frames colour NR is tried on
        layout(location = 0) out highp uint oRaw;
        uint hash(uint x) { x = (x ^ (x >> 16)) * 0x45d9f3bu; x = (x ^ (x >> 16)) * 0x45d9f3bu; return x ^ (x >> 16); }
        void main() {
            ivec2 p = ivec2(gl_FragCoord.xy);
            uint n = hash(uint(p.x) + uint(p.y) * 8191u + uint(uNoise) * 104729u);
            uint field = hash(uint(p.x / 96) + uint(p.y / 96) * 977u);
            if (uNoise > 0 && (field & 0x7000000u) == 0u) field = hash(field + uint(uNoise));
            int at = (p.y & 1) * 2 + (p.x & 1);
            // Each site its own share per field: colours come out differently by where red is, which is as good.
            float share = 0.15 + 0.85 * float((field >> (at * 5)) & 31u) / 31.0;
            vec2 c = vec2(p % 192) - 96.0;
            float stops = -12.0 * fract(float(p.x) / 700.0 + float(p.y) / 1900.0);
            float v = exp2(stops) * share * (0.7 + 0.3 * sin(dot(c, c) * 0.02));
            v += (float(n & 255u) + float((n >> 8) & 255u) - 255.0) / 255.0 * 0.004 * sqrt(v + 0.01);
            if ((n >> 16) % 503u == 0u) v = float(n & 1u);
            if ((field >> 24) % 11u == 0u && dot(c, c) < 900.0) v = 1.2;
            float black = uBlack[at];
            oRaw = uint(clamp(black + v * (uWhite - black) + 0.5, 0.0, uWhite));
        }
    """.trimIndent()

    /** Changes when any of these sources does, or one of the long way's they were held against: what was found out on a phone no longer counts then. */
    val revision by lazy {
        val long = PipelineShaders.run { listOf(prepFixDefects, develop, developFast, developSuperpixel, developQuads(false), developQuads(true), coarseColour, colourChange, finishDown, finishUp, photoFinish) }
        (listOf(prep, developLog, developView, developForDials(0, oneTable = true), blocks, developNr(0, oneTable = true, fast = false, onLog = false, dials = true),
            developNr(0, oneTable = true, fast = true, onLog = true, dials = false), measureQuads, down, up, finish, unpacked, unpackedView, viewfinder,
            superpixelLog, superpixelView, superpixelLevel, superpixelFinish, superpixelLook, copy, pattern) + long).hashCode()
    }
}
