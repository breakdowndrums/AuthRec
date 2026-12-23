package com.authrec.ui

import android.app.Activity
import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Shader
import android.graphics.drawable.BitmapDrawable
import android.graphics.drawable.ColorDrawable
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.view.PixelCopy
import android.view.SurfaceView
import com.authrec.EventLog
import com.authrec.gl.GlassRect

/**
 * Pictures of the screens under the gallery and under its player, seen as a finger pushes those away (fork, 2026-12-22),
 * so that no black shows. The screens themselves are stopped meanwhile, the camera
 * off. Of the camera's screen it's the controls without the camera's picture, which would be an old one.
 */
internal object Behind {
    class Shot {
        @Volatile internal var picture: Bitmap? = null
        /** The controls alone, clear where the camera's picture shows ([take] with a surface). */
        @Volatile internal var controls: Bitmap? = null
        /** When it was taken (elapsed realtime). */
        @Volatile internal var ms = 0L
    }
    val camera = Shot()
    val gallery = Shot()

    private val worker by lazy { Handler(HandlerThread("behind").apply { start() }.looper) }

    /** [from]'s screen into [shot], as another is opened over it. [surface]: of what is drawn there only what lies in [glass] counts (px of its own). */
    fun take(shot: Shot, from: Activity, surface: SurfaceView? = null, glass: List<GlassRect> = emptyList()) {
        shot.picture = null
        shot.controls = null
        shot.ms = SystemClock.elapsedRealtime()
        val decor = from.window.decorView
        val w = decor.width
        val h = decor.height
        if (w <= 0 || h <= 0) return
        val ms = shot.ms
        runCatching {
            val controls = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            fun done(under: Bitmap?, x: Float, y: Float) {
                val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                val c = Canvas(out)
                c.drawColor(Color.BLACK)
                if (under != null) {
                    val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { shader = BitmapShader(under, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP) }
                    c.save()
                    c.translate(x, y)
                    for (g in glass) {
                        c.save()
                        g.clip?.let { c.clipRect(it) }
                        c.drawRoundRect(g.left, g.top, g.right, g.bottom, g.radius, g.radius, paint)
                        c.restore()
                    }
                    c.restore()
                    under.recycle()
                }
                c.drawBitmap(controls, 0f, 0f, null)
                if (shot.ms == ms) {
                    shot.controls = controls.takeIf { surface != null }
                    shot.picture = out
                }
            }
            PixelCopy.request(from.window, controls, { result ->
                if (result != PixelCopy.SUCCESS) return@request
                val s = surface?.takeIf { it.width > 0 && it.height > 0 && it.holder.surface?.isValid == true && glass.isNotEmpty() }
                val at = IntArray(2).also { s?.getLocationInWindow(it) }
                val under = s?.let { Bitmap.createBitmap(it.width, it.height, Bitmap.Config.ARGB_8888) }
                val asked = under != null && runCatching {
                    PixelCopy.request(s, under, { r -> done(under.takeIf { r == PixelCopy.SUCCESS }, at[0].toFloat(), at[1].toFloat()) }, worker)
                }.isSuccess
                if (!asked) done(null, 0f, 0f)
            }, worker)
        }.onFailure { EventLog.log("No picture of the screen behind", it) }
    }

    /** Puts [shot] under [on]'s screen, where it was taken the way up this is held now; else black. */
    fun show(shot: Shot, on: Activity) {
        val decor = on.window.decorView
        val p = shot.picture?.takeIf { it.width == decor.width && it.height == decor.height }
        on.window.setBackgroundDrawable(if (p != null) BitmapDrawable(on.resources, p) else ColorDrawable(Color.BLACK))
    }

    /** [by] (created at [ms]) is over: what was taken for it isn't needed any more. */
    fun drop(shot: Shot, ms: Long) {
        if (shot.ms <= ms) {
            shot.picture = null
            shot.controls = null
        }
    }
}
