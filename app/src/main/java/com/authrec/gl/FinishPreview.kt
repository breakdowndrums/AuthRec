package com.authrec.gl

import android.graphics.Bitmap
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.opengl.GLES31
import android.opengl.GLUtils
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Texture, Clarity and Dehaze on a still picture, for the look editor's preview: the camera's own
 * passes ([PipelineShaders.finishDown], `finishUp`, `photoFinish`), bound as [Renderer] binds
 * them, in a context of its own without a window. The picture is taken as a quarter of the
 * camera's each way (about 1000 px of a 4K frame), the scale at which the renderer reads the
 * pyramids for its smallest viewfinder: Clarity's and Dehaze's radii come out as the camera's,
 * Texture's detail (1 to 3 px of the full picture) is finer than such a picture holds, so it is
 * shown on the finest detail there is, coarser than the camera applies it.
 *
 * All calls on one thread. [apply] returns null where the passes can't run (no compute shaders:
 * some emulators), and from then on.
 */
internal class FinishPreview {

    private var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var context: EGLContext = EGL14.EGL_NO_CONTEXT
    private var surface: EGLSurface = EGL14.EGL_NO_SURFACE
    private var failed = false
    private var downProgram = 0
    private var upProgram = 0
    private var finishProgram = 0
    private var blitProgram = 0
    private var input = 0
    private var framebuffer = 0
    private var target: Target? = null

    /** The pyramids, finishUp's images and both results for one picture size (as Renderer's FinishTarget). */
    private class Target(val width: Int, val height: Int) {
        val levelW = IntArray(LEVELS)
        val levelH = IntArray(LEVELS)
        val brightness = IntArray(LEVELS)
        val glow = IntArray(LEVELS)
        init {
            var lw = (width + 1) / 2
            var lh = (height + 1) / 2
            for (k in 0 until LEVELS) {
                levelW[k] = lw
                levelH[k] = lh
                brightness[k] = Gl.texture2D(GLES30.GL_RGBA16F, lw, lh, linear = true)
                glow[k] = Gl.texture2D(GLES30.GL_RGBA16F, lw, lh, linear = true)
                lw = maxOf(1, (lw + 1) / 2)
                lh = maxOf(1, (lh + 1) / 2)
            }
        }
        /** (Level 1 of the full picture is this picture's level 0 at either scale.) */
        val coarseLevel = 0
        val coarse = Gl.texture2D(GLES30.GL_RGBA16F, levelW[coarseLevel], levelH[coarseLevel], linear = true)
        val coarseGlow = Gl.texture2D(GLES30.GL_RGBA16F, levelW[coarseLevel], levelH[coarseLevel], linear = true)
        val out = Gl.texture2D(GLES30.GL_RGBA16F, width, height, linear = true)
        val shown = Gl.texture2D(GLES30.GL_RGBA8, width, height, linear = false)
        fun release() {
            GLES30.glDeleteTextures(LEVELS, brightness, 0)
            GLES30.glDeleteTextures(LEVELS, glow, 0)
            GLES30.glDeleteTextures(4, intArrayOf(coarse, coarseGlow, out, shown), 0)
        }
    }

    /**
     * [picture] (display colour, look applied) with the dials, each −1..1; null: can't be shown
     * here. [octave]: how many halvings under the camera's full picture it is (2, or more).
     */
    fun apply(picture: Bitmap, texture: Float, clarity: Float, dehaze: Float, octave: Int = 2): Bitmap? {
        if (failed) return null
        return runCatching { run(picture, texture, clarity, dehaze, octave.coerceAtLeast(2)) }.getOrElse {
            android.util.Log.w("AuthRec", "FinishPreview: ${it.message}")
            failed = true
            release()
            null
        }
    }

    private fun run(picture: Bitmap, texture: Float, clarity: Float, dehaze: Float, octave: Int): Bitmap {
        /** The level as blurred as level [n] of the full picture's (Renderer.applyFinish). */
        fun level(n: Int) = (n - octave).coerceIn(0, LEVELS - 1)
        if (context == EGL14.EGL_NO_CONTEXT) start()
        check(EGL14.eglMakeCurrent(display, surface, surface, context)) { "eglMakeCurrent failed" }
        val w = picture.width
        val h = picture.height
        val t = target?.takeIf { it.width == w && it.height == h } ?: run {
            target?.release()
            Target(w, h).also { target = it }
        }
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, input)
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, picture, 0)

        // From here as Renderer.applyFinish, for a view [octave] halvings under the full picture.
        GLES30.glUseProgram(downProgram)
        for (k in 0 until LEVELS) {
            Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, if (k == 0) input else t.brightness[k - 1])
            Gl.bindTexture(1, GLES30.GL_TEXTURE_2D, if (k == 0) input else t.glow[k - 1])
            GLES31.glBindImageTexture(0, t.brightness[k], 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
            GLES31.glBindImageTexture(1, t.glow[k], 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
            GLES30.glUniform1i(Gl.uniform(downProgram, "uLevel"), k)
            GLES31.glDispatchCompute((t.levelW[k] + 15) / 16, (t.levelH[k] + 15) / 16, 1)
            GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
        }
        GLES30.glUseProgram(upProgram)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, t.brightness[level(3)])
        Gl.bindTexture(1, GLES30.GL_TEXTURE_2D, t.brightness[level(5)])
        (1..5).forEachIndexed { i, n -> Gl.bindTexture(2 + i, GLES30.GL_TEXTURE_2D, t.glow[level(n)]) }
        GLES31.glBindImageTexture(0, t.coarse, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        GLES31.glBindImageTexture(1, t.coarseGlow, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        GLES30.glUniform1i(Gl.uniform(upProgram, "uGlow"), if (dehaze < 0f) 1 else 0)
        GLES31.glDispatchCompute((t.levelW[t.coarseLevel] + 15) / 16, (t.levelH[t.coarseLevel] + 15) / 16, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
        GLES30.glUseProgram(finishProgram)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, input)
        Gl.bindTexture(1, GLES30.GL_TEXTURE_2D, t.brightness[level(0)])
        Gl.bindTexture(2, GLES30.GL_TEXTURE_2D, t.brightness[level(1)])
        Gl.bindTexture(3, GLES30.GL_TEXTURE_2D, t.coarse)
        Gl.bindTexture(4, GLES30.GL_TEXTURE_2D, t.coarseGlow)
        GLES31.glBindImageTexture(0, t.out, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        GLES30.glUniform1i(Gl.uniform(finishProgram, "uB0Self"), 1)
        GLES30.glUniform1f(Gl.uniform(finishProgram, "uTexture"), texture)
        GLES30.glUniform1f(Gl.uniform(finishProgram, "uClarity"), clarity)
        GLES30.glUniform1f(Gl.uniform(finishProgram, "uDehaze"), dehaze)
        GLES31.glDispatchCompute((w + 15) / 16, (h + 15) / 16, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT or GLES31.GL_FRAMEBUFFER_BARRIER_BIT)

        // The result as 8 bits, read back (a 16-bit float image can't be read everywhere).
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, framebuffer)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, t.shown, 0)
        GLES30.glViewport(0, 0, w, h)
        GLES30.glUseProgram(blitProgram)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, t.out)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        val pixels = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
        GLES30.glPixelStorei(GLES30.GL_PACK_ALIGNMENT, 1)
        GLES30.glReadPixels(0, 0, w, h, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, pixels)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        val error = GLES30.glGetError()
        check(error == GLES30.GL_NO_ERROR) { "GL error 0x${error.toString(16)}" }
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply { copyPixelsFromBuffer(pixels) }
    }

    private fun start() {
        display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        check(EGL14.eglInitialize(display, IntArray(2), 0, IntArray(2), 1)) { "eglInitialize failed" }
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        EGL14.eglChooseConfig(display, intArrayOf(
            EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_NONE,
        ), 0, configs, 0, 1, count, 0)
        check(count[0] > 0) { "no GLES3 EGL config" }
        context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE), 0)
        check(context != EGL14.EGL_NO_CONTEXT) { "eglCreateContext failed" }
        surface = EGL14.eglCreatePbufferSurface(display, configs[0], intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0)
        check(EGL14.eglMakeCurrent(display, surface, surface, context)) { "eglMakeCurrent failed" }
        downProgram = Gl.computeProgram(PipelineShaders.finishDown)
        upProgram = Gl.computeProgram(PipelineShaders.finishUp)
        finishProgram = Gl.computeProgram(PipelineShaders.photoFinish)
        blitProgram = Gl.renderProgram(BLIT_VERTEX, BLIT_FRAGMENT)
        input = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, input)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        framebuffer = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }[0]
    }

    /** On the thread of [apply]. */
    fun release() {
        if (display == EGL14.EGL_NO_DISPLAY) return
        // (The context's textures and programs go with it.)
        EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
        if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface)
        if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
        surface = EGL14.EGL_NO_SURFACE
        context = EGL14.EGL_NO_CONTEXT
        display = EGL14.EGL_NO_DISPLAY
        target = null
    }

    private companion object {
        /** As Renderer's FINISH_LEVELS. */
        const val LEVELS = 6
        const val BLIT_VERTEX = """#version 300 es
            out vec2 vUv;
            void main() {
                vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
                gl_Position = vec4(pos, 0.0, 1.0);
                vUv = pos * 0.5 + 0.5;
            }
        """
        const val BLIT_FRAGMENT = """#version 300 es
            precision highp float;
            in vec2 vUv;
            uniform sampler2D uImage;
            out vec4 fragColor;
            void main() { fragColor = vec4(texture(uImage, vUv).rgb, 1.0); }
        """
    }
}
