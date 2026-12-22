package com.authrec.gl

import android.media.Image
import android.opengl.GLES30
import com.authrec.EventLog
import java.nio.ByteBuffer

/**
 * The camera's RAW frames for the GPU as they are, in the camera's own buffers. Uploading copies
 * 25 MB a frame at 4K: 17 ms of CPU time on the X14 at its low clocks, spread over the GL thread and four of
 * the driver's. In return a frame's Image stays open until the GPU has read it ([take], [given]), so
 * the reader needs room for [MOST] more, and the GPU reads rows instead of tiles, more slowly where
 * a pass needs several rows at once: for passes that read the RAW once. And only where the driver
 * can: rows of 4080 pixels (8160 bytes, no multiple of 64; the X14's 0.6x and 2.6x) it copies itself at the
 * first draw, 10 ms on the GL thread, so Renderer times both ways first. GL thread, main context.
 */
internal class RawBuffers(private val w: Int, private val h: Int) {

    private class Held(val image: Image, val egl: Long) { var fence = 0L }

    /** Taken and not closed yet, oldest first. */
    private val held = ArrayDeque<Held>()
    private var texture = 0

    private external fun imageOf(buffer: android.hardware.HardwareBuffer): Long
    private external fun show(image: Long)
    private external fun destroy(image: Long)

    /**
     * [image]'s buffer in [texture]: the EGL image over it, 0 when the driver won't have it. Made
     * anew for every frame (0.5 ms on the X14), not kept for the buffer's next turn: while the GPU
     * has a buffer mapped, opening it for the CPU (the exposure's samples) cleans the caches of all of it, 3 ms.
     */
    private fun attach(image: Image): Long {
        val egl = runCatching { image.hardwareBuffer?.use(::imageOf) }.getOrNull() ?: 0L
        if (egl == 0L) return 0L
        Gl.clearErrors()
        if (texture == 0) {
            texture = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
            Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, texture)
            for (filter in intArrayOf(GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_TEXTURE_MAG_FILTER)) {
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, filter, GLES30.GL_NEAREST)
            }
            for (wrap in intArrayOf(GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T)) {
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, wrap, GLES30.GL_CLAMP_TO_EDGE)
            }
        }
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, texture)
        show(egl)
        if (GLES30.glGetError() == GLES30.GL_NO_ERROR) return egl
        destroy(egl)
        return 0L
    }

    /**
     * [image]'s RAW as a texture, good until the next one is taken; the image is closed here once
     * the GPU is done with it. 0: not possible, and the image still the caller's.
     */
    fun take(image: Image): Int {
        given()
        val egl = attach(image)
        if (egl == 0L) return 0
        closeRead() // last frame's, now that the texture has let go of it
        held.addLast(Held(image, egl))
        return texture
    }

    /** For frames that aren't taken: closes what the GPU is done with, and lets go of the last buffer too. */
    fun idle() {
        closeRead()
        if (held.isEmpty() && texture != 0) {
            GLES30.glDeleteTextures(1, intArrayOf(texture), 0)
            texture = 0
        }
    }

    /** Closes the images the GPU has read; one that is more than [MOST] frames behind is waited for. */
    private fun closeRead() {
        given()
        while (held.isNotEmpty() && done(held.first(), wait = held.size >= MOST)) close(held.removeFirst())
    }

    /** The image taken last (still open). */
    val last get() = held.lastOrNull()?.image

    /** All that reads the image taken last has been handed to the GPU. */
    fun given() {
        held.lastOrNull()?.takeIf { it.fence == 0L }?.let { it.fence = GLES30.glFenceSync(GLES30.GL_SYNC_GPU_COMMANDS_COMPLETE, 0) }
    }

    private fun done(h: Held, wait: Boolean): Boolean {
        repeat(if (wait) WAITS else 1) {
            val said = GLES30.glClientWaitSync(h.fence, if (wait) GLES30.GL_SYNC_FLUSH_COMMANDS_BIT else 0, if (wait) WAIT_NS else 0L)
            if (said != GLES30.GL_TIMEOUT_EXPIRED) return true
        }
        if (wait) EventLog.log("The GPU hasn't read a RAW frame after ${WAITS * WAIT_NS / 1_000_000} ms: given back to the camera")
        return wait
    }

    private fun close(h: Held) {
        if (h.fence != 0L) GLES30.glDeleteSync(h.fence)
        destroy(h.egl)
        h.image.close()
    }

    /** Whether the GPU sees in [image]'s buffer what an upload of it left in the texture [copy], pixel by pixel. Waits for the GPU. */
    fun same(image: Image, copy: Int): Boolean {
        val egl = attach(image)
        if (egl == 0L) return false
        val program = Gl.renderProgram(QuadShaders.vertex, DIFFER)
        val small = Gl.texture2D(GLES30.GL_RGBA8, w / 16, h / 16, linear = false)
        val framebuffer = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, framebuffer[0])
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, small, 0)
        GLES30.glViewport(0, 0, w / 16, h / 16)
        GLES30.glDisable(GLES30.GL_BLEND)
        GLES30.glDisable(GLES30.GL_SCISSOR_TEST)
        GLES30.glUseProgram(program)
        Gl.bindTexture(0, GLES30.GL_TEXTURE_2D, texture)
        Gl.bindTexture(1, GLES30.GL_TEXTURE_2D, copy)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
        val out = ByteBuffer.allocateDirect(w / 16 * (h / 16) * 4)
        GLES30.glReadPixels(0, 0, w / 16, h / 16, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, out)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glDeleteFramebuffers(1, framebuffer, 0)
        GLES30.glDeleteTextures(1, intArrayOf(small), 0)
        GLES30.glDeleteProgram(program)
        destroy(egl)
        // 1 in every block where all is alike (0 would also be what a draw that never happened leaves).
        return GLES30.glGetError() == GLES30.GL_NO_ERROR && (0 until out.capacity()).all { out.get(it) == 255.toByte() }
    }

    /** Closes every image and lets go of the buffers. */
    fun release() {
        given()
        while (held.isNotEmpty()) held.removeFirst().let { done(it, wait = true); close(it) }
        if (texture != 0) GLES30.glDeleteTextures(1, intArrayOf(texture), 0)
        texture = 0
    }

    companion object {
        /** Images held at once at most, beside the one in work: the GPU is that many frames behind only when it can't keep up anyway. */
        const val MOST = 3
        private const val WAIT_NS = 200_000_000L
        private const val WAITS = 10

        /** Null when this phone has no such library (an unusual ABI): RAW is uploaded then. */
        fun of(w: Int, h: Int): RawBuffers? = try {
            System.loadLibrary("authrec_raw")
            RawBuffers(w, h)
        } catch (e: UnsatisfiedLinkError) {
            EventLog.log("No RAW without a copy: ${e.message}")
            null
        }

        /** Per 16×16 block: 1 if two RAW textures hold the same in it, the first read as [QuadShaders.prep] reads it. */
        private val DIFFER = """
            #version 310 es
            precision highp float;
            precision highp int;
            layout(binding = 0) uniform highp usampler2D uA;
            layout(binding = 1) uniform highp usampler2D uB;
            layout(location = 0) out vec4 oSame;
            #define COPY(at) uvec4(texelFetch(uB, (at) + ivec2(0, 1), 0).r, texelFetch(uB, (at) + ivec2(1, 1), 0).r, texelFetch(uB, (at) + ivec2(1, 0), 0).r, texelFetch(uB, at, 0).r)
            void main() {
                vec2 texel = 1.0 / vec2(textureSize(uA, 0));
                uvec4 d = uvec4(0u);
                for (int y = 0; y < 16; y += 2) for (int x = 0; x < 16; x += 2) {
                    ivec2 p = ivec2(gl_FragCoord.xy) * 16 + ivec2(x, y);
                    vec2 uv = vec2(p + 1) * texel;
                    d |= textureGather(uA, uv) ^ COPY(p);
                    if (p.x >= 2) d |= textureGatherOffset(uA, uv, ivec2(-2, 0)) ^ COPY(p - ivec2(2, 0));
                    if (p.y >= 2) d |= textureGatherOffset(uA, uv, ivec2(0, -2)) ^ COPY(p - ivec2(0, 2));
                }
                oSame = vec4(d == uvec4(0u) ? 1.0 : 0.0);
            }
        """.trimIndent()
    }
}
