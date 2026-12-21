package com.authrec

import android.app.Activity
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Outline
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.ViewOutlineProvider
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import com.authrec.color.ColorMath
import com.authrec.color.LogProfile
import com.authrec.color.LookParams
import com.authrec.color.Looks
import com.authrec.ui.Glass
import com.authrec.ui.UiKit
import com.authrec.ui.dp

/**
 * Reference scenes to judge a look on when the camera's own frame is no use (a dark room): log
 * frames in `assets/frames`, painted by `tools/refframes/make.py` (daylight, skin tones, a night
 * street, an interior, a chart), so nobody's photograph. The files are Apple Log; [load] hands
 * one out in whichever log the look is being made for. A file's name is its label.
 */
internal object ReferenceFrames {

    class Frame(val label: String, val asset: String)

    private const val DIR = "frames"

    fun list(context: Context): List<Frame> = context.assets.list(DIR).orEmpty().filter { it.endsWith(".webp") }.sorted().map { name ->
        val label = name.removeSuffix(".webp").replace(Regex("^\\d+-"), "").replace('-', ' ').replaceFirstChar { it.uppercase() }
        Frame(label, "$DIR/$name")
    }

    fun find(context: Context, asset: String?) = list(context).firstOrNull { it.asset == asset }

    /** The frame as a log picture in [profile]; [sample]: a power of two to read it smaller by. */
    fun load(context: Context, frame: Frame, profile: LogProfile, sample: Int = 1): Bitmap {
        val bmp = context.assets.open(frame.asset).use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
        } ?: error("can't read ${frame.asset}")
        if (profile == LogProfile.APPLE_LOG) return bmp
        // Apple Log code → scene light → the other log's primaries → its code.
        val from = LogProfile.APPLE_LOG
        val decode = DoubleArray(256) { from.decode(it / 255.0) }
        val m = ColorMath.convert(from.primaries, profile.primaries)
        val px = IntArray(bmp.width * bmp.height)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        val lin = DoubleArray(3)
        for (i in px.indices) {
            val p = px[i]
            lin[0] = decode[p shr 16 and 0xFF]
            lin[1] = decode[p shr 8 and 0xFF]
            lin[2] = decode[p and 0xFF]
            val v = ColorMath.apply(m, lin)
            fun code(x: Double) = (profile.encode(x) * 255 + 0.5).toInt().coerceIn(0, 255)
            px[i] = (0xFF shl 24) or (code(v[0]) shl 16) or (code(v[1]) shl 8) or code(v[2])
        }
        return Bitmap.createBitmap(px, bmp.width, bmp.height, Bitmap.Config.ARGB_8888)
    }

    /**
     * A row of the scenes as small pictures (plain Rec.709), to pick one from; first in it, where
     * there is a camera frame to go back to ([camera]), a cell for that. [onPick]: the scene, or
     * null for the camera's frame.
     */
    fun strip(activity: Activity, kit: UiKit, camera: Boolean, chosen: Frame?, onPick: (Frame?) -> Unit): View {
        val w = activity.dp(100)
        val h = activity.dp(56)
        val row = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        fun cell(picture: View, label: String, on: Boolean, pick: () -> Unit) {
            picture.outlineProvider = object : ViewOutlineProvider() {
                override fun getOutline(view: View, outline: Outline) = outline.setRoundRect(0, 0, view.width, view.height, activity.dp(10).toFloat())
            }
            picture.clipToOutline = true
            row.addView(LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                addView(picture, LinearLayout.LayoutParams(w, h))
                addView(kit.label(label, 11f, dim = !on).apply { gravity = Gravity.CENTER }, LinearLayout.LayoutParams(w, WRAP_CONTENT).apply { topMargin = activity.dp(4) })
                setOnClickListener { pick() }
            }, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginEnd = activity.dp(8) })
        }
        if (camera) cell(kit.label("Camera", 12f).apply {
            gravity = Gravity.CENTER
            background = GradientDrawable().apply { setColor(Glass.TRACK) }
        }, "Camera's frame", chosen == null) { onPick(null) }
        val view = Looks.bake("thumb", LookParams(), LogProfile.APPLE_LOG, 17)
        for (f in list(activity)) {
            val log = runCatching { load(activity, f, LogProfile.APPLE_LOG, sample = 4) }.getOrNull() ?: continue
            val src = IntArray(log.width * log.height).also { log.getPixels(it, 0, log.width, 0, 0, log.width, log.height) }
            val dst = IntArray(src.size)
            view.applyTo(src, dst)
            cell(ImageView(activity).apply {
                scaleType = ImageView.ScaleType.CENTER_CROP
                setImageBitmap(Bitmap.createBitmap(dst, log.width, log.height, Bitmap.Config.ARGB_8888))
            }, f.label, chosen?.asset == f.asset) { onPick(f) }
        }
        return HorizontalScrollView(activity).apply {
            isHorizontalScrollBarEnabled = false
            isHorizontalFadingEdgeEnabled = true
            setFadingEdgeLength(activity.dp(16))
            addView(row)
        }
    }
}
