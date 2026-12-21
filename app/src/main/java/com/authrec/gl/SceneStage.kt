package com.authrec.gl

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.opengl.EGL14
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.opengl.GLUtils
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.view.Surface

/**
 * Debug: the Glass controls over a picture, with no camera at all (adb
 * `--es scene sunset.jpg --ez stage true`). The picture stands where the camera's image would
 * (4:3 across a landscape screen, 3:4 on an upright one, cut from the picture's middle) and the
 * real [GlassBackdrop] draws the controls' glass over it, 30 times a second, so the look of the
 * controls can be judged over any scene: on the emulator, whose camera stops after a few frames,
 * or on the phone without its camera running hot (owner, 2026-12-19: "put like a purple etc diff
 * scenes / pictures in the middle as a simulated scene so you wouldnt have to even use the
 * phone"). The camera and its renderer are shut down for as long as the activity lives; what the
 * GPU costs still has to be measured on the phone with the camera running (`glasstiming`).
 */
internal class SceneStage(private val path: String) {
    private val thread = HandlerThread("stage").apply { start() }
    private val handler = Handler(thread.looper)
    private var egl: EglCore? = null
    private var window: EGLSurface = EGL14.EGL_NO_SURFACE
    private var viewW = 0
    private var viewH = 0
    private var program = 0
    private var tex = 0
    private var texW = 4
    private var texH = 3
    private var backdrop: GlassBackdrop? = null
    private var released = false
    private val density = android.content.res.Resources.getSystem().displayMetrics.density

    @Volatile var glassRects: List<GlassRect> = emptyList()
        set(value) {
            field = value
            // New shapes at once, as the renderers do (Renderer.redrawGlass), not at the next tick.
            if (glassQueued.compareAndSet(false, true)) handler.post {
                glassQueued.set(false)
                if (!released && window != EGL14.EGL_NO_SURFACE && drawn && glassRects !== drawnRects) {
                    draw(again = true)
                    EGL14.eglSwapBuffers(egl!!.display, window)
                }
            }
        }
    private val glassQueued = java.util.concurrent.atomic.AtomicBoolean(false)
    private var drawnRects: List<GlassRect>? = null
    private var drawn = false
    /** The recorded frame's share of the picture's height (Renderer.frameCrop) and Fit / Fill, as the renderer shows them. */
    @Volatile var frameKeep = 1f
    @Volatile var viewFill = false
    private var maskProgram = 0

    private val tick = object : Runnable {
        override fun run() {
            if (released || window == EGL14.EGL_NO_SURFACE) return
            draw()
            EGL14.eglSwapBuffers(egl!!.display, window)
            handler.postDelayed(this, 33)
        }
    }

    fun attach(surface: Surface, width: Int, height: Int) {
        handler.removeCallbacksAndMessages(ATTACH)
        handler.post { attachNow(surface, width, height, tries = 20) }
    }

    /** The renderer before us may be a moment from giving the surface back: tried again for 3 s. */
    private fun attachNow(surface: Surface, width: Int, height: Int, tries: Int) {
        if (released) return
        runCatching {
            val e = egl ?: EglCore().also { egl = it }
            dropWindow()
            window = e.createWindowSurface(surface)
            e.makeCurrent(window)
            viewW = width
            viewH = height
            if (program == 0) program = Gl.renderProgram(PipelineShaders.displayVertex, PICTURE_FRAGMENT)
            loadPicture(upright = height > width)
            handler.removeCallbacks(tick)
            tick.run()
        }.onFailure {
            Log.w("AuthRec", "scene stage: ${it.message}")
            runCatching { dropWindow() }
            if (tries > 0 && surface.isValid) handler.postAtTime({ attachNow(surface, width, height, tries - 1) }, ATTACH, android.os.SystemClock.uptimeMillis() + 150)
        }
    }

    fun detach() {
        handler.removeCallbacksAndMessages(ATTACH)
        handler.post { dropWindow() }
    }

    fun release() {
        handler.post {
            released = true
            backdrop?.release()
            dropWindow()
            egl?.release()
        }
        thread.quitSafely()
    }

    private fun dropWindow() {
        handler.removeCallbacks(tick)
        drawn = false
        val e = egl ?: return
        if (window == EGL14.EGL_NO_SURFACE) return
        e.makeCurrent(EGL14.EGL_NO_SURFACE)
        e.destroySurface(window)
        window = EGL14.EGL_NO_SURFACE
    }

    /** The picture's middle in the shape the camera's image has on this screen. */
    private fun loadPicture(upright: Boolean) {
        if (tex != 0) GLES30.glDeleteTextures(1, intArrayOf(tex), 0)
        tex = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, tex)
        for (name in intArrayOf(GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_TEXTURE_MAG_FILTER)) GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, name, GLES30.GL_LINEAR)
        for (name in intArrayOf(GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T)) GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, name, GLES30.GL_CLAMP_TO_EDGE)
        val whole = BitmapFactory.decodeFile(path) ?: Bitmap.createBitmap(4, 3, Bitmap.Config.ARGB_8888).also {
            Log.w("AuthRec", "scene stage: can't read $path")
        }
        val aspect = if (upright) 3f / 4f else 4f / 3f
        val w = minOf(whole.width, (whole.height * aspect).toInt()).coerceAtLeast(1)
        val h = minOf(whole.height, (w / aspect).toInt()).coerceAtLeast(1)
        val cut = Bitmap.createBitmap(whole, (whole.width - w) / 2, (whole.height - h) / 2, w, h)
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, cut, 0)
        texW = w
        texH = h
        if (cut !== whole) cut.recycle()
        whole.recycle()
    }

    private fun draw(again: Boolean = false) {
        // The picture placed in the view as the renderer places the camera's image. It is cut
        // already turned, so the frame's band runs across a landscape screen and down an upright one.
        val bandAcross = viewW > viewH
        val place = Renderer.place(texW.toFloat() / texH, frameKeep, bandAcross, viewW, viewH, viewFill)
        val crop = place.crop(quarter = false, zoom = 1f)
        val letterbox = place.rect
        val rects = glassRects
        drawnRects = rects
        drawn = true
        val glass = if (rects.isNotEmpty()) (backdrop ?: GlassBackdrop().also { backdrop = it }) else null
        glass?.prepare(tex, texW, texH, 0, false, letterbox, viewW, viewH, place.keep, refresh = !again, crop = crop, bandAcross = bandAcross)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glViewport(0, 0, viewW, viewH)
        GLES30.glClearColor(0f, 0f, 0f, 1f)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        GLES30.glViewport(place.x, place.y, place.w, place.h)
        GLES30.glUseProgram(program)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, tex)
        GLES30.glUniform1i(Gl.uniform(program, "uTex"), 0)
        GLES30.glUniform1i(Gl.uniform(program, "uRotation"), 0)
        GLES30.glUniform1i(Gl.uniform(program, "uMirror"), 0)
        val c = crop ?: floatArrayOf(0f, 0f, 0f, 0f)
        GLES30.glUniform4f(Gl.uniform(program, "uCrop"), c[0], c[1], c[2], c[3])
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        if (place.keep < 0.999f) {
            if (maskProgram == 0) maskProgram = Gl.renderProgram(PipelineShaders.displayVertex, PipelineShaders.solidFragment)
            Renderer.frameMask(maskProgram, place)
        }
        glass?.drawShapes(rects, viewW, viewH, density)
    }

    companion object {
        /** Token of a waiting attach retry. */
        private val ATTACH = Any()
        private val PICTURE_FRAGMENT = """
            #version 300 es
            precision mediump float;
            in vec2 vUv;
            uniform sampler2D uTex;
            out vec4 fragColor;
            void main() { fragColor = vec4(texture(uTex, vUv).rgb, 1.0); }
        """.trimIndent()
    }
}
