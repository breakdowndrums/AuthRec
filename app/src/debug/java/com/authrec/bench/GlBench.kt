package com.authrec.bench

import android.graphics.ImageFormat
import android.media.ImageReader
import android.media.ImageWriter
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLExt
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLES30
import android.opengl.GLES31
import android.os.SystemClock
import com.authrec.gl.Gl
import com.authrec.gl.PipelineShaders
import com.authrec.gl.QuadShaders
import com.authrec.gl.RawBuffers
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import kotlin.math.abs

/**
 * GL passes from a job file, run on a fixed input: timed (paced like camera frames, or back to
 * back) and compared (what two chains of passes leave in the same image). The passes come as GLSL
 * files or, with `@name`, as the app's own ([builtin]), so shaders can be tried without building
 * anything. tools/glbench/README.md says how to use it.
 *
 * Job: { textures: {name: {fmt, w, h, d?, linear?, data?, camera?: true (RAW in a buffer like the camera's)}}, buffers: {name: bytes},
 *   programs: {name: {cs} | {vs, fs}, defs?: {from: to}, red?: [x, y] (QuadShaders.forRed)},
 *   passes: {name: {prog, tex: {unit: name}, img: {unit: [name, fmt]}, ssbo: {unit: name}, u: {uniform: value},
 *            groups: [x, y] | indirect: buffer | target: name | [names], view: [w, h], keep: true (the target's
 *            old content is needed), barrier: false}},
 *   chains: {name: [passes]},
 *   run: [ {do: "time", chains: [...], fps, frames, rounds} | {do: "cmp", a, b, tex, tex_b?} | {do: "dump", chain, tex, file}
 *        | {do: "info"} ] }
 */
internal class GlBench(private val dir: File, private val out: File, private val show: (String) -> Unit) {

    private class Tex(val id: Int, val target: Int, val fmt: Int, val w: Int, val h: Int, val fmtName: String)
    private class Uniform(val loc: Int, val type: Int)
    private class Prog(val id: Int, val compute: Boolean, val uniforms: Map<String, Uniform>)
    private class Pass(val name: String, val prog: Prog, val tex: List<Pair<Int, Tex>>, val img: List<Triple<Int, Tex, Int>>, val ssbo: List<Pair<Int, Int>>,
                       val uniforms: List<Pair<Uniform, FloatArray>>, val groups: IntArray?, val indirect: Int, val fbo: Int, val targets: Int,
                       val view: IntArray, val keep: Boolean, val barrier: Int)

    private val textures = HashMap<String, Tex>()
    private val buffers = HashMap<String, Int>()
    private val programs = HashMap<String, Prog>()
    private val passes = HashMap<String, Pass>()
    private val chains = HashMap<String, List<Pass>>()

    private fun log(s: String) {
        android.util.Log.i("GLBENCH", s)
        out.appendText(s + "\n")
        show(s)
    }

    fun run(job: File) {
        val j = JSONObject(job.readText())
        val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        check(EGL14.eglInitialize(display, IntArray(2), 0, IntArray(2), 1))
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        EGL14.eglChooseConfig(display, intArrayOf(EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR, EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_NONE), 0, configs, 0, 1, count, 0)
        val context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE), 0)
        val surface = EGL14.eglCreatePbufferSurface(display, configs[0], intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0)
        check(EGL14.eglMakeCurrent(display, surface, surface, context)) { "eglMakeCurrent" }
        try {
            load(j)
            val runs = j.getJSONArray("run")
            for (i in 0 until runs.length()) {
                val r = runs.getJSONObject(i)
                when (r.getString("do")) {
                    "time" -> time(r)
                    "duel" -> duel(r)
                    "cmp" -> compare(r)
                    "dump" -> dump(r)
                    "info" -> info(display)
                    "sleep" -> SystemClock.sleep(r.getLong("ms"))
                }
            }
        } finally {
            // Left open they keep the whole context's memory, some 700 MB: after 16 of check.py's jobs the system killed this process.
            for ((buffers, writer, reader) in held) {
                buffers.release()
                writer.close()
                reader.close()
            }
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            EGL14.eglDestroySurface(display, surface)
            EGL14.eglDestroyContext(display, context)
        }
    }

    // ---- The job's textures, programs and passes ----

    private fun source(name: String, defs: JSONObject?, red: JSONArray? = null): String {
        var s = if (name.startsWith("@")) builtin(name.drop(1)) else File(dir, name).readText().trimStart()
        if (red != null) s = QuadShaders.forRed(s, red.getInt(0), red.getInt(1))
        defs?.keys()?.forEach { k ->
            check(s.contains(k)) { "$name: nothing to replace for $k" }
            s = s.replace(k, defs.getString(k))
        }
        return s
    }

    /**
     * A shader of the app's by its name in [PipelineShaders], or in another object there
     * ("QuadShaders.prep"); one that's a function with what it takes ("QuadShaders.developForDials(1,true)").
     */
    private fun builtin(path: String): String {
        val name = path.substringBefore('(').substringAfter('.')
        val cls = if ('.' in path.substringBefore('(')) Class.forName("com.authrec.gl." + path.substringBefore('.')) else PipelineShaders::class.java
        val self = cls.getDeclaredField("INSTANCE").get(null)
        val args = if ('(' in path) path.substringAfter('(').removeSuffix(")").split(',').map { it.trim().toIntOrNull() ?: it.trim().toBoolean() } else emptyList()
        val getter = "get" + name.replaceFirstChar { it.uppercase() }
        val method = cls.declaredMethods.firstOrNull { it.parameterCount == args.size && it.name.substringBefore('$') == if (args.isEmpty()) getter else name }
        if (method != null) {
            method.isAccessible = true
            return method.invoke(self, *args.toTypedArray()) as String
        }
        check(args.isEmpty()) { "no $path" }
        return cls.getDeclaredField(name).apply { isAccessible = true }.get(self) as String
    }

    private fun load(j: JSONObject) {
        val tj = j.getJSONObject("textures")
        for (name in tj.keys()) {
            val t = tj.getJSONObject(name)
            val fmtName = t.getString("fmt")
            val fmt = format(fmtName)
            val w = t.getInt("w")
            val h = t.getInt("h")
            if (t.optBoolean("camera")) {
                textures[name] = Tex(cameraBuffer(t.getString("data"), w, h), GLES30.GL_TEXTURE_2D, fmt, w, h, fmtName)
                continue
            }
            val d = t.optInt("d", 0)
            val target = if (d > 0) GLES30.GL_TEXTURE_3D else GLES30.GL_TEXTURE_2D
            val id = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            GLES30.glBindTexture(target, id)
            if (d > 0) GLES30.glTexStorage3D(target, 1, fmt, w, h, d) else GLES30.glTexStorage2D(target, 1, fmt, w, h)
            val filter = if (t.optBoolean("linear")) GLES30.GL_LINEAR else GLES30.GL_NEAREST
            GLES30.glTexParameteri(target, GLES30.GL_TEXTURE_MIN_FILTER, filter)
            // "cubic": GL_CUBIC_IMG (IMG_texture_filter_cubic) for magnification, where the GPU has it.
            GLES30.glTexParameteri(target, GLES30.GL_TEXTURE_MAG_FILTER, if (t.optBoolean("cubic")) 0x9139 else filter)
            for (wrap in intArrayOf(GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_TEXTURE_WRAP_R)) {
                GLES30.glTexParameteri(target, wrap, GLES30.GL_CLAMP_TO_EDGE)
            }
            t.optString("data").takeIf { it.isNotEmpty() }?.let { file ->
                val (ext, type, bytes) = transfer(fmtName)
                RandomAccessFile(File(dir, file), "r").use { f ->
                    val size = w.toLong() * h * maxOf(d, 1) * bytes
                    check(f.length() >= size) { "$file: ${f.length()} bytes, $size needed" }
                    val map = f.channel.map(FileChannel.MapMode.READ_ONLY, 0, size).order(ByteOrder.nativeOrder())
                    GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
                    if (d > 0) GLES30.glTexSubImage3D(target, 0, 0, 0, 0, w, h, d, ext, type, map)
                    else GLES30.glTexSubImage2D(target, 0, 0, 0, w, h, ext, type, map)
                }
            }
            glCheck("texture $name")
            textures[name] = Tex(id, target, fmt, w, h, fmtName)
        }
        j.optJSONObject("buffers")?.let { b ->
            for (name in b.keys()) {
                val id = IntArray(1).also { GLES30.glGenBuffers(1, it, 0) }[0]
                val bytes = b.getInt(name)
                GLES30.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, id)
                GLES30.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, bytes, ByteBuffer.allocateDirect(bytes), GLES30.GL_DYNAMIC_DRAW)
                buffers[name] = id
            }
        }
        val pj = j.getJSONObject("programs")
        for (name in pj.keys()) {
            val p = pj.getJSONObject(name)
            val defs = p.optJSONObject("defs")
            val red = p.optJSONArray("red")
            val t0 = SystemClock.elapsedRealtimeNanos()
            val id = try {
                if (p.has("cs")) Gl.computeProgram(source(p.getString("cs"), defs, red)) else Gl.renderProgram(source(p.getString("vs"), null), source(p.getString("fs"), defs, red))
            } catch (e: IllegalStateException) {
                log("PROGRAM $name: ${e.message}")
                continue
            }
            android.util.Log.i("GLBENCH", "program $name compiled in %.0f ms".format((SystemClock.elapsedRealtimeNanos() - t0) / 1e6))
            val uniforms = HashMap<String, Uniform>()
            val n = IntArray(1).also { GLES30.glGetProgramiv(id, GLES30.GL_ACTIVE_UNIFORMS, it, 0) }[0]
            for (i in 0 until n) {
                val size = IntArray(1)
                val type = IntArray(1)
                val un = GLES30.glGetActiveUniform(id, i, size, 0, type, 0)
                uniforms[un] = Uniform(GLES30.glGetUniformLocation(id, un), type[0])
            }
            programs[name] = Prog(id, p.has("cs"), uniforms)
        }
        val aj = j.getJSONObject("passes")
        for (name in aj.keys()) {
            val p = aj.getJSONObject(name)
            val prog = programs[p.getString("prog")] ?: continue
            fun named(key: String): List<Pair<Int, String>> = p.optJSONObject(key)?.let { o -> o.keys().asSequence().map { it.toInt() to o.getString(it) }.toList() } ?: emptyList()
            fun tex(n: String) = textures[n] ?: error("$name: no texture $n")
            val img = p.optJSONObject("img")?.let { o -> o.keys().asSequence().map { k -> o.getJSONArray(k).let { a -> Triple(k.toInt(), tex(a.getString(0)), format(a.getString(1))) } }.toList() } ?: emptyList()
            val uniforms = ArrayList<Pair<Uniform, FloatArray>>()
            p.optJSONObject("u")?.let { o ->
                for (un in o.keys()) {
                    val u = prog.uniforms[un] ?: continue // unused in this variant
                    val v = o.get(un)
                    uniforms += u to if (v is JSONArray) FloatArray(v.length()) { v.getDouble(it).toFloat() } else floatArrayOf(when (v) { is Boolean -> if (v) 1f else 0f; else -> (v as Number).toFloat() })
                }
            }
            var fbo = 0
            var targets = 0
            var view = intArrayOf(0, 0)
            if (p.has("target")) {
                val names = p.optJSONArray("target")?.let { a -> List(a.length()) { a.getString(it) } } ?: listOf(p.getString("target"))
                fbo = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }[0]
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo)
                names.forEachIndexed { i, n -> GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0 + i, GLES30.GL_TEXTURE_2D, tex(n).id, 0) }
                GLES30.glDrawBuffers(names.size, IntArray(names.size) { GLES30.GL_COLOR_ATTACHMENT0 + it }, 0)
                val status = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
                if (status != GLES30.GL_FRAMEBUFFER_COMPLETE) { log("PASS $name: framebuffer 0x${status.toString(16)}"); continue }
                targets = names.size
                view = intArrayOf(tex(names[0]).w, tex(names[0]).h)
                p.optJSONArray("view")?.let { view = intArrayOf(it.getInt(0), it.getInt(1)) }
            }
            val barrier = if (p.has("barrier") && !p.getBoolean("barrier")) 0
                else GLES31.GL_TEXTURE_FETCH_BARRIER_BIT or GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or
                    (if (p.has("ssbo")) GLES31.GL_SHADER_STORAGE_BARRIER_BIT or GLES31.GL_COMMAND_BARRIER_BIT else 0)
            passes[name] = Pass(name, prog, named("tex").map { it.first to tex(it.second) }, img, named("ssbo").map { it.first to (buffers[it.second] ?: error("no buffer ${it.second}")) },
                uniforms, p.optJSONArray("groups")?.let { intArrayOf(it.getInt(0), it.getInt(1)) }, p.optString("indirect").takeIf { it.isNotEmpty() }?.let { buffers[it]!! } ?: 0,
                fbo, targets, view, p.optBoolean("keep"), barrier)
        }
        val cj = j.getJSONObject("chains")
        for (name in cj.keys()) {
            val a = cj.getJSONArray(name)
            val list = List(a.length()) { passes[a.getString(it)] }
            if (list.any { it == null }) log("CHAIN $name left out: ${List(a.length()) { a.getString(it) }.filterIndexed { i, _ -> list[i] == null }} missing")
            else chains[name] = list.map { it!! }
        }
        glCheck("load")
    }

    /** What [cameraBuffer] opened. */
    private val held = ArrayList<Triple<RawBuffers, ImageWriter, ImageReader>>()

    /** The RAW in [file] in a buffer like the camera's, read by the GPU as it is (the app's [RawBuffers]). */
    private fun cameraBuffer(file: String, w: Int, h: Int): Int {
        val reader = ImageReader.newInstance(w, h, ImageFormat.RAW_SENSOR, 2)
        val writer = ImageWriter.newInstance(reader.surface, 2, ImageFormat.RAW_SENSOR)
        val into = writer.dequeueInputImage()
        RandomAccessFile(File(dir, file), "r").use { f -> into.planes[0].buffer.put(f.channel.map(FileChannel.MapMode.READ_ONLY, 0, w * h * 2L)) }
        writer.queueInputImage(into)
        val until = SystemClock.elapsedRealtime() + 3000
        var image = reader.acquireNextImage()
        while (image == null && SystemClock.elapsedRealtime() < until) { SystemClock.sleep(5); image = reader.acquireNextImage() }
        val buffers = RawBuffers.of(w, h)!!
        held.add(Triple(buffers, writer, reader))
        return buffers.take(image!!).also { check(it != 0) { "the driver won't have a RAW buffer as a texture" } }
    }

    private fun setUniform(u: Uniform, v: FloatArray) {
        when (u.type) {
            GLES30.GL_FLOAT -> GLES30.glUniform1f(u.loc, v[0])
            GLES30.GL_FLOAT_VEC2 -> GLES30.glUniform2fv(u.loc, 1, v, 0)
            GLES30.GL_FLOAT_VEC3 -> GLES30.glUniform3fv(u.loc, 1, v, 0)
            GLES30.GL_FLOAT_VEC4 -> GLES30.glUniform4fv(u.loc, 1, v, 0)
            GLES30.GL_FLOAT_MAT3 -> GLES30.glUniformMatrix3fv(u.loc, 1, false, v, 0)
            GLES30.GL_INT_VEC2 -> GLES30.glUniform2i(u.loc, v[0].toInt(), v[1].toInt())
            GLES30.GL_INT_VEC4 -> GLES30.glUniform4i(u.loc, v[0].toInt(), v[1].toInt(), v[2].toInt(), v[3].toInt())
            GLES30.GL_UNSIGNED_INT -> GLES30.glUniform1ui(u.loc, v[0].toInt())
            else -> GLES30.glUniform1i(u.loc, v[0].toInt()) // int, bool, samplers
        }
    }

    private fun runPass(p: Pass) {
        GLES30.glUseProgram(p.prog.id)
        for ((unit, t) in p.tex) Gl.bindTexture(unit, t.target, t.id)
        for ((unit, t, fmt) in p.img) GLES31.glBindImageTexture(unit, t.id, 0, t.target == GLES30.GL_TEXTURE_3D, 0, GLES31.GL_WRITE_ONLY, fmt)
        for ((unit, b) in p.ssbo) GLES30.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, unit, b)
        for ((u, v) in p.uniforms) setUniform(u, v)
        if (p.prog.compute) {
            if (p.indirect != 0) {
                GLES30.glBindBuffer(GLES31.GL_DISPATCH_INDIRECT_BUFFER, p.indirect)
                GLES31.glDispatchComputeIndirect(0)
            } else GLES31.glDispatchCompute(p.groups!![0], p.groups[1], 1)
        } else {
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, p.fbo)
            if (!p.keep) GLES30.glInvalidateFramebuffer(GLES30.GL_FRAMEBUFFER, p.targets, IntArray(p.targets) { GLES30.GL_COLOR_ATTACHMENT0 + it }, 0)
            GLES30.glDisable(GLES30.GL_BLEND)
            GLES30.glDisable(GLES30.GL_SCISSOR_TEST)
            GLES30.glViewport(0, 0, p.view[0], p.view[1])
            GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        }
        if (p.barrier != 0) GLES31.glMemoryBarrier(p.barrier)
    }

    // ---- Timing ----

    /** Waits for everything submitted so far; true when the GPU got there. */
    private fun waitGpu() {
        val f = GLES30.glFenceSync(GLES30.GL_SYNC_GPU_COMMANDS_COMPLETE, 0)
        GLES30.glClientWaitSync(f, GLES30.GL_SYNC_FLUSH_COMMANDS_BIT, 2_000_000_000L)
        GLES30.glDeleteSync(f)
    }

    private var meterProgram = 0
    private var meterBuffer = 0

    /**
     * How long a fixed amount of arithmetic takes now (ms): proportional to 1 / GPU clock, and to nothing else
     * (no memory in it), so two readings say how the clocks compare without root.
     */
    private fun meter(): Double {
        if (meterProgram == 0) {
            meterProgram = Gl.computeProgram("""#version 310 es
                precision highp float;
                layout(local_size_x = 128) in;
                layout(std430, binding = 0) buffer Out { float o[]; };
                uniform float uA;
                void main() {
                    float x = float(gl_GlobalInvocationID.x) * 1e-6, y = x + 0.5;
                    for (int i = 0; i < 512; i++) { x = x * uA + y; y = y * uA + x; x = x * uA - y; y = y * uA - x; }
                    if (x == 12345.678) o[0] = x + y;
                }""")
            meterBuffer = IntArray(1).also { GLES30.glGenBuffers(1, it, 0) }[0]
            GLES30.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, meterBuffer)
            GLES30.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, 16, null, GLES30.GL_DYNAMIC_DRAW)
        }
        GLES30.glUseProgram(meterProgram)
        GLES30.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, meterBuffer)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(meterProgram, "uA"), 0.5f)
        val t0 = SystemClock.elapsedRealtimeNanos()
        GLES31.glDispatchCompute(1024, 1, 1)
        waitGpu()
        return (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
    }

    /** Uptime in seconds, the clock of /proc/uptime (what the script samples gpubusy against). */
    private fun uptime() = SystemClock.elapsedRealtimeNanos() / 1e9

    private fun time(r: JSONObject) {
        val names = r.getJSONArray("chains").let { a -> List(a.length()) { a.getString(it) } }
        val fps = r.optDouble("fps", 0.0) // 0: back to back
        val frames = r.optInt("frames", 60)
        val rounds = r.optInt("rounds", 3)
        val meterEvery = r.optInt("meter", 15)
        val warm = r.optInt("warm", if (fps > 0) fps.toInt() else 10)
        val ms = HashMap<String, ArrayList<Double>>()
        val meters = HashMap<String, ArrayList<Double>>()
        val costs = HashMap<String, ArrayList<Double>>()
        for (round in 0 until rounds) for (name in if (round % 2 == 0) names else names.reversed()) {
            val chain = chains[name] ?: continue
            val list = ms.getOrPut(name) { ArrayList() }
            val clock = meters.getOrPut(name) { ArrayList() }
            val cost = costs.getOrPut(name) { ArrayList() }
            val period = if (fps > 0) (1e9 / fps).toLong() else 0L
            var next = SystemClock.elapsedRealtimeNanos()
            // At least 0.4 s back to back: the governor needs that to settle on its clock.
            val warmUntil = if (period > 0) 0L else SystemClock.elapsedRealtimeNanos() + 400_000_000L
            var warmed = 0
            while (warmed++ < warm || SystemClock.elapsedRealtimeNanos() < warmUntil) {
                if (period > 0) { sleepUntil(next); next += period }
                chain.forEach(::runPass)
                waitGpu()
            }
            log("start $name round $round at %.3f".format(uptime()))
            if (period > 0) {
                repeat(frames) { i ->
                    sleepUntil(next)
                    next += period
                    val t0 = SystemClock.elapsedRealtimeNanos()
                    chain.forEach(::runPass)
                    waitGpu()
                    list += (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
                    if (i % meterEvery == meterEvery - 1) { clock += meter(); cost += list.last() / clock.last() }
                }
            } else {
                val batch = 5
                repeat(frames / batch) {
                    val t0 = SystemClock.elapsedRealtimeNanos()
                    repeat(batch) { chain.forEach(::runPass) }
                    waitGpu()
                    list += (SystemClock.elapsedRealtimeNanos() - t0) / 1e6 / batch
                    clock += meter()
                    cost += list.last() / clock.last()
                }
            }
            log("stop $name round $round at %.3f".format(uptime()))
            glCheck(name)
        }
        for (name in names) {
            val l = ms[name]?.sorted() ?: continue
            val m = meters[name]!!.sorted()
            val c = costs[name]!!.sorted()
            log("TIME %-24s %s cost %6.3f (10 %% %.3f, 90 %% %.3f)  %7.2f ms  (%.2f .. %.2f; meter %.3f ms, %.3f .. %.3f)".format(name, if (fps > 0) "%.0f fps".format(fps) else "burst ",
                c[c.size / 2], c[c.size / 10], c[c.size * 9 / 10], l[l.size / 2], l[l.size / 10], l[l.size * 9 / 10], m[m.size / 2], m[m.size / 10], m[m.size * 9 / 10]))
        }
    }

    /**
     * Chains taking turns batch by batch, so all of them see the same clock and memory speed: each one's time
     * over the first chain's in the same turn (median and quartiles), and over the meter's.
     */
    private fun duel(r: JSONObject) {
        val names = r.getJSONArray("chains").let { a -> List(a.length()) { a.getString(it) } }.filter { chains.containsKey(it) }
        val turns = r.optInt("turns", 40)
        val batch = r.optInt("batch", 4)
        val warmUntil = SystemClock.elapsedRealtimeNanos() + 600_000_000L
        while (SystemClock.elapsedRealtimeNanos() < warmUntil) for (n in names) { chains[n]!!.forEach(::runPass); waitGpu() }
        val ratio = Array(names.size) { ArrayList<Double>() }
        val cost = Array(names.size) { ArrayList<Double>() }
        val ms = Array(names.size) { ArrayList<Double>() }
        for (turn in 0 until turns) {
            val t = DoubleArray(names.size)
            for (k in names.indices) {
                val i = if (turn % 2 == 0) k else names.size - 1 - k // both orders
                val t0 = SystemClock.elapsedRealtimeNanos()
                repeat(batch) { chains[names[i]]!!.forEach(::runPass) }
                waitGpu()
                t[i] = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6 / batch
            }
            val m = meter()
            for (i in names.indices) { ratio[i] += t[i] / t[0]; cost[i] += t[i] / m; ms[i] += t[i] }
        }
        glCheck("duel")
        for (i in names.indices) {
            val q = ratio[i].sorted()
            val c = cost[i].sorted()
            val l = ms[i].sorted()
            log("DUEL %-22s x%.3f (%.3f .. %.3f)  cost %6.3f  %6.2f ms".format(names[i], q[q.size / 2], q[q.size / 4], q[q.size * 3 / 4], c[c.size / 2], l[l.size / 2]))
        }
    }

    private fun sleepUntil(ns: Long) {
        while (true) {
            val left = ns - SystemClock.elapsedRealtimeNanos()
            if (left <= 0) return
            if (left > 1_500_000) SystemClock.sleep((left - 1_000_000) / 1_000_000) else Thread.yield()
        }
    }

    // ---- Comparing ----

    private fun read(t: Tex): ByteBuffer {
        val fbo = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }[0]
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, t.id, 0)
        val (ext, type, bytes) = when (t.fmtName) {
            "RGB10_A2" -> Triple(GLES30.GL_RGBA, GLES30.GL_UNSIGNED_INT_2_10_10_10_REV, 4)
            "RGBA8" -> Triple(GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, 4)
            "R32UI", "RGBA8UI" -> Triple(GLES30.GL_RGBA_INTEGER, GLES30.GL_UNSIGNED_INT, 16)
            "RGBA16", "RG16", "R16" -> Triple(GLES30.GL_RGBA, GLES30.GL_UNSIGNED_SHORT, 8)
            else -> Triple(GLES30.GL_RGBA, GLES30.GL_FLOAT, 16)
        }
        val buf = ByteBuffer.allocateDirect(t.w * t.h * bytes).order(ByteOrder.nativeOrder())
        GLES30.glPixelStorei(GLES30.GL_PACK_ALIGNMENT, 1)
        GLES30.glReadPixels(0, 0, t.w, t.h, ext, type, buf)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
        val e = GLES30.glGetError()
        check(e == 0) { "reading ${t.fmtName} back: GL error 0x${e.toString(16)}" } // else two untouched buffers compare as identical
        return buf
    }

    /** The image chain [b] leaves against chain [a]'s: per channel in codes (10 bits) or in value (float images). */
    private fun compare(r: JSONObject) {
        val a = r.getString("a")
        val b = r.getString("b")
        val ta = textures[r.getString("tex")]!!
        val tb = textures[r.optString("tex_b", r.getString("tex"))]!!
        val ca = chains[a] ?: return log("CMP $a: no such chain")
        val cb = chains[b] ?: return log("CMP $b: no such chain")
        ca.forEach(::runPass)
        GLES30.glFinish()
        val pa = read(ta)
        cb.forEach(::runPass)
        GLES30.glFinish()
        val pb = read(tb)
        val n = ta.w * ta.h
        val edge = r.optInt("edge", 0)
        val max = DoubleArray(3)
        val sum = DoubleArray(3)
        val signed = DoubleArray(3)
        val differ = LongArray(3)
        val over = LongArray(3)
        var where = -1
        var worst = 0.0
        var counted = 0L
        var level = 0L
        if (ta.fmtName == "RGB10_A2") {
            val ia = pa.asIntBuffer()
            val ib = pb.asIntBuffer()
            for (i in 0 until n) {
                val x = i % ta.w
                val y = i / ta.w
                if (x < edge || y < edge || x >= ta.w - edge || y >= ta.h - edge) continue
                counted++
                val va = ia.get(i)
                val vb = ib.get(i)
                level += (va ushr 10) and 1023
                if ((va xor vb) and 0x3FFFFFFF == 0) continue
                for (c in 0..2) {
                    val d = ((vb ushr (10 * c)) and 1023) - ((va ushr (10 * c)) and 1023)
                    if (d == 0) continue
                    val m = abs(d).toDouble()
                    differ[c]++
                    if (m > 1) over[c]++
                    sum[c] += m
                    signed[c] += d.toDouble()
                    if (m > max[c]) max[c] = m
                    if (m > worst) { worst = m; where = i }
                }
            }
        } else {
            fun floats(b: ByteBuffer, t: Tex) = if (b.capacity() == n * 8) b.asShortBuffer().let { s -> FloatBuffer.wrap(FloatArray(n * 4) { (s.get(it).toInt() and 0xffff) / 65535f }) } else b.asFloatBuffer()
            val fa = floats(pa, ta)
            val fb = floats(pb, tb)
            for (i in 0 until n) {
                counted++
                for (c in 0..2) {
                    val d = (fb.get(i * 4 + c) - fa.get(i * 4 + c)).toDouble()
                    if (d == 0.0) continue
                    val m = abs(d)
                    differ[c]++
                    if (m > 1e-3) over[c]++
                    sum[c] += m
                    signed[c] += d
                    if (m > max[c]) max[c] = m
                    if (m > worst) { worst = m; where = i }
                }
            }
        }
        val unit = if (ta.fmtName == "RGB10_A2") "codes of 1023, >1:" else "in value, >0.001:"
        log("CMP %s vs %s [%s]: largest %s, mean %s, signed %s, differing %s %%, %s %s %% %s".format(b, a, r.getString("tex"),
            max.joinToString("/") { "%.4g".format(it) }, sum.joinToString("/") { "%.5f".format(it / counted) }, signed.joinToString("/") { "%+.5f".format(it / counted) },
            differ.joinToString("/") { "%.3f".format(100.0 * it / counted) }, unit, over.joinToString("/") { "%.5f".format(100.0 * it / counted) },
            (if (where >= 0) "worst at ${where % ta.w},${where / ta.w}" else "IDENTICAL") +
                if (ta.fmtName == "RGB10_A2") ", mean level ${level / maxOf(counted, 1)}" else ""))
    }

    private fun dump(r: JSONObject) {
        chains[r.getString("chain")]?.forEach(::runPass) ?: return log("DUMP: no chain")
        GLES30.glFinish()
        val buf = read(textures[r.getString("tex")]!!)
        RandomAccessFile(File(dir, r.getString("file")), "rw").use { f ->
            f.setLength(0)
            f.channel.write(buf)
        }
        log("DUMP ${r.getString("file")}: ${buf.capacity()} bytes")
    }

    private fun info(display: android.opengl.EGLDisplay) {
        log("GL " + GLES30.glGetString(GLES30.GL_RENDERER) + " | " + GLES30.glGetString(GLES30.GL_VERSION))
        log("GL_EXTENSIONS " + GLES30.glGetString(GLES30.GL_EXTENSIONS))
        log("EGL " + EGL14.eglQueryString(display, EGL14.EGL_VERSION) + " | " + EGL14.eglQueryString(display, EGL14.EGL_EXTENSIONS))
        fun i(what: String, e: Int) = log("$what ${IntArray(1).also { GLES30.glGetIntegerv(e, it, 0) }[0]}")
        i("MAX_FRAGMENT_IMAGE_UNIFORMS", 0x90CE)
        i("MAX_COMPUTE_IMAGE_UNIFORMS", 0x91BD)
        i("MAX_FRAGMENT_SHADER_STORAGE_BLOCKS", 0x90DA)
        i("MAX_COMPUTE_SHARED_MEMORY_SIZE", 0x8262)
        i("MAX_COMPUTE_WORK_GROUP_INVOCATIONS", 0x90EB)
        i("SUBGROUP_SIZE_KHR", 0x9532)
        i("SUBGROUP_SUPPORTED_STAGES", 0x9533)
        i("SUBGROUP_SUPPORTED_FEATURES", 0x9534)
        i("SUBGROUP_QUAD_ALL_STAGES", 0x9535)
        GLES30.glGetError()
        // Every config that can draw YUV, or be given to an encoder.
        val n = IntArray(1)
        EGL14.eglGetConfigs(display, null, 0, 0, n, 0)
        val all = arrayOfNulls<EGLConfig>(n[0])
        EGL14.eglGetConfigs(display, all, 0, all.size, n, 0)
        val v = IntArray(1)
        fun attr(c: EGLConfig, a: Int) = if (EGL14.eglGetConfigAttrib(display, c, a, v, 0)) v[0] else { EGL14.eglGetError(); -1 }
        log("${n[0]} EGL configs")
        for (c in all.filterNotNull()) {
            val type = attr(c, 0x303F)
            if (type == 0x308E && attr(c, 0x3142) != 1) continue
            log("EGL config id %d type 0x%x rgba %d%d%d%d buffer %d visual 0x%x recordable %d surface 0x%x renderable 0x%x yuv(order 0x%x planes %d subsample 0x%x depth 0x%x csc 0x%x bpp 0x%x)".format(
                attr(c, 0x3028), type, attr(c, 0x3024), attr(c, 0x3023), attr(c, 0x3022), attr(c, 0x3021), attr(c, 0x3020), attr(c, 0x302E), attr(c, 0x3142), attr(c, 0x3033), attr(c, 0x3040),
                attr(c, 0x3301), attr(c, 0x3311), attr(c, 0x3312), attr(c, 0x3317), attr(c, 0x330A), attr(c, 0x331A)))
        }
    }

    private fun format(name: String): Int = when (name) {
        "R16UI" -> GLES30.GL_R16UI
        "R32UI" -> GLES30.GL_R32UI
        "RGBA16UI" -> GLES30.GL_RGBA16UI
        "RGBA32UI" -> GLES30.GL_RGBA32UI
        "RG16UI" -> GLES30.GL_RG16UI
        "R32F" -> GLES30.GL_R32F
        "R16F" -> GLES30.GL_R16F
        "RG16F" -> GLES30.GL_RG16F
        "RGBA16" -> 0x805B // GL_RGBA16_EXT (GL_EXT_texture_norm16)
        "RG16" -> 0x822C
        "R16" -> 0x822A
        "RGBA16F" -> GLES30.GL_RGBA16F
        "RGBA32F" -> GLES30.GL_RGBA32F
        "RGB10_A2" -> GLES30.GL_RGB10_A2
        "R11F_G11F_B10F" -> GLES30.GL_R11F_G11F_B10F
        "RGBA8" -> GLES30.GL_RGBA8
        "R8" -> GLES30.GL_R8
        "RG8" -> GLES30.GL_RG8
        else -> error("format $name")
    }

    private fun transfer(name: String): Triple<Int, Int, Int> = when (name) {
        "R16UI" -> Triple(GLES30.GL_RED_INTEGER, GLES30.GL_UNSIGNED_SHORT, 2)
        "RG16UI" -> Triple(GLES30.GL_RG_INTEGER, GLES30.GL_UNSIGNED_SHORT, 4)
        "RGBA16UI" -> Triple(GLES30.GL_RGBA_INTEGER, GLES30.GL_UNSIGNED_SHORT, 8)
        "R32UI" -> Triple(GLES30.GL_RED_INTEGER, GLES30.GL_UNSIGNED_INT, 4)
        "R32F" -> Triple(GLES30.GL_RED, GLES30.GL_FLOAT, 4)
        "RGBA16F" -> Triple(GLES30.GL_RGBA, GLES30.GL_FLOAT, 16)
        else -> error("no data for $name")
    }

    private fun glCheck(where: String) {
        val e = GLES20.glGetError()
        if (e != 0) log("GL ERROR 0x${e.toString(16)} at $where")
    }
}
