package com.authrec.lookgen

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.graphics.Color
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.authrec.LookEditorActivity
import com.authrec.color.LogProfile
import com.authrec.color.Look
import com.authrec.color.LookParams
import com.authrec.ui.dp
import java.io.File

/**
 * Prototype, adb only (no launcher entry, nothing else opens it):
 *   adb shell am start -n com.authrec/.lookgen.LookGenActivity
 *   (… --ez cancelDownload true: cancel a queued model download and close)
 *
 * A look from words (Gemma 4 E2B on the phone, [Llm]) or from a picture ([RefModel]), handed to
 * the Look Editor as a look file, shown on the last frame the camera gave the editor. Save it
 * there to use it. The dials (Texture / Clarity / Dehaze) and grain the model also proposes are
 * shown here: the editor has no dials.
 */
class LookGenActivity : Activity() {

    private lateinit var store: ModelStore
    private lateinit var modelText: TextView
    private lateinit var modelButtons: LinearLayout
    private lateinit var words: EditText
    private lateinit var describeButton: Button
    private lateinit var result: TextView

    private val worker = HandlerThread("lookgen").apply { start() }
    private val work = Handler(worker.looper)
    private val main = Handler(Looper.getMainLooper())
    private var llm: Llm? = null          // worker thread only
    private var busy = false              // main thread only
    private val prompt by lazy { Llm.Prompt.read(this) }
    private val refModel by lazy { assets.open("lookgen/ref_model.bin").use { RefModel(it) } }

    private val poll = object : Runnable {
        override fun run() {
            showModel()
            if (store.state() is ModelStore.State.Downloading) main.postDelayed(this, 1000)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        store = ModelStore(this)
        // adb: … --ez cancelDownload true cancels a queued download without the screen (works
        // behind the lock screen, where the Cancel button can't be reached).
        if (intent.getBooleanExtra("cancelDownload", false)) {
            store.cancelDownload()
            android.util.Log.i("lookgen", "download cancelled over adb")
            finish()
            return
        }
        buildUi()
    }

    override fun onResume() {
        super.onResume()
        main.post(poll)
    }

    override fun onPause() {
        main.removeCallbacks(poll)
        super.onPause()
    }

    override fun onDestroy() {
        work.post { llm?.close(); llm = null }
        worker.quitSafely()
        super.onDestroy()
    }

    // ---- UI ----

    private fun text(size: Float, color: Int = Color.LTGRAY) = TextView(this).apply {
        textSize = size
        setTextColor(color)
        setPadding(0, dp(4), 0, dp(4))
    }

    private fun button(label: String, onClick: () -> Unit) = Button(this).apply {
        text = label
        isAllCaps = false
        textSize = 13f
        setOnClickListener { onClick() }
    }

    private fun row(vararg views: android.view.View) = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        views.forEach { addView(it) }
    }

    private fun buildUi() {
        modelText = text(13f)
        modelButtons = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        words = EditText(this).apply {
            hint = "e.g. grungy, grainy black and white that is dreamy"
            setTextColor(Color.WHITE)
            setHintTextColor(Color.GRAY)
            textSize = 15f
            maxLines = 3
        }
        describeButton = button("Make the look") { describe() }
        result = text(12f, Color.WHITE).apply { setTextIsSelectable(true) }
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(16), dp(20), dp(24))
            addView(text(20f, Color.WHITE).apply { text = "Look from words or a picture (prototype)" })
            addView(text(15f, Color.WHITE).apply { text = "Describe a look" })
            addView(modelText)
            addView(modelButtons)
            addView(words, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
            addView(describeButton)
            addView(text(15f, Color.WHITE).apply { text = "\nFrom a picture"; })
            addView(text(13f).apply {
                text = "Its colours (tones, casts, saturation) become a look. Small model in the app, no download."
            })
            addView(button("Pick a picture…") { pickPicture() })
            addView(result)
        }
        setContentView(ScrollView(this).apply {
            setBackgroundColor(Color.rgb(16, 16, 16))
            addView(col)
        })
    }

    private fun showModel() {
        val i = store.info
        val about = "${i.name}\nLicence ${i.licence} · from Hugging Face (${i.repo}) · ${ModelStore.gb(i.size)}"
        modelButtons.removeAllViews()
        when (val s = store.state()) {
            ModelStore.State.Absent -> {
                modelText.text = "$about\nNot on the phone yet."
                modelButtons.addView(button("Download…") { askDownload() })
                modelButtons.addView(button("Import a file…") { pickModelFile() })
            }
            is ModelStore.State.Downloading -> {
                modelText.text = "$about\nDownloading: ${ModelStore.gb(s.done)} of ${ModelStore.gb(s.total)}" +
                    (if (s.reason.isNotEmpty()) " (${s.reason})" else "")
                modelButtons.addView(button("Cancel") { store.cancelDownload(); showModel() })
            }
            ModelStore.State.Unchecked -> {
                modelText.text = "$about\nChecking the file…"
                if (!busy) verify()
            }
            ModelStore.State.Ready -> {
                modelText.text = "$about\nReady · ${ModelStore.gb(store.file.length())} on the phone."
                modelButtons.addView(button("Delete") { askDelete() })
            }
            is ModelStore.State.Failed -> {
                modelText.text = "$about\nThe download failed (${s.why})."
                modelButtons.addView(button("Try again…") { askDownload() })
                modelButtons.addView(button("Import a file…") { pickModelFile() })
            }
        }
        describeButton.isEnabled = !busy && store.state() == ModelStore.State.Ready
    }

    private fun askDownload() {
        val i = store.info
        val about = "${i.name}, ${ModelStore.gb(i.size)}, from Hugging Face (${i.repo}). Licence ${i.licence}. " +
            "Made by Google; it runs on this phone only, nothing you type leaves it.\n\n"
        val b = AlertDialog.Builder(this).setTitle("Download the look model?").setNegativeButton("Cancel", null)
        if (store.canDownload) {
            b.setMessage(about + "Wi-Fi recommended. The download continues in the background, with a notification.")
                .setPositiveButton("On Wi-Fi") { _, _ -> store.download(wifiOnly = true); main.post(poll) }
                .setNeutralButton("Now, any network") { _, _ -> store.download(wifiOnly = false); main.post(poll) }
        } else {
            b.setMessage(about + "AuthRec doesn't go online itself: your browser downloads the file (Wi-Fi " +
                "recommended). When it's done, come back, tap \"Import a file…\" and pick ${i.file} from " +
                "Downloads. AuthRec checks it and keeps its own copy; you can then delete the one in Downloads.")
                .setPositiveButton("Open in the browser") { _, _ ->
                    runCatching { startActivity(Intent(Intent.ACTION_VIEW, android.net.Uri.parse(i.url))) }
                        .onFailure { result.text = "No browser to open ${i.url}" }
                }
        }
        b.show()
    }

    private fun askDelete() {
        AlertDialog.Builder(this)
            .setMessage("Delete the look model (${ModelStore.gb(store.file.length())})? You can download it again.")
            .setPositiveButton("Delete") { _, _ ->
                work.post {
                    llm?.close(); llm = null
                    store.delete()
                    main.post { showModel() }
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun verify() {
        busy = true
        work.post {
            val ok = runCatching { store.verify { n -> main.post { modelText.text = "Checking the file: ${ModelStore.gb(n)}…" } } }
                .getOrDefault(false)
            main.post {
                busy = false
                if (!ok) result.text = "The model file didn't match its checksum and was removed."
                showModel()
            }
        }
    }

    private fun pickModelFile() {
        startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }, REQ_MODEL)
    }

    private fun pickPicture() {
        startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "image/*"
        }, REQ_PICTURE)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri = data?.data ?: return
        if (resultCode != RESULT_OK) return
        when (requestCode) {
            REQ_MODEL -> {
                busy = true
                showModel()
                work.post {
                    val r = runCatching { store.import(uri) { n -> main.post { modelText.text = "Copying: ${ModelStore.gb(n)}…" } } }
                    main.post {
                        busy = false
                        r.exceptionOrNull()?.let { result.text = "Import failed: ${it.message}" }
                        showModel()
                    }
                }
            }
            REQ_PICTURE -> work.post {
                val r = runCatching {
                    val t = System.nanoTime()
                    val bmp = ImageDecoder.decodeBitmap(ImageDecoder.createSource(contentResolver, uri)) { d, _, _ ->
                        d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                        d.setTargetSampleSize(4)
                    }
                    val p = refModel.predict(thumbnail(bmp))
                    p to (System.nanoTime() - t) / 1e6
                }
                main.post {
                    r.onSuccess { (p, ms) ->
                        android.util.Log.i("lookgen", "picture: %.0f ms %s".format(ms, summary(p)))
                        result.text = "From the picture (%.0f ms): %s".format(ms, summary(p))
                        openEditor("From a picture", p)
                    }.onFailure { result.text = "Couldn't read the picture: ${it.message}" }
                }
            }
        }
    }

    private fun describe() {
        val text = words.text.toString().trim()
        if (text.isEmpty() || busy) return
        busy = true
        showModel()
        result.text = if (llm == null) "Loading the model (the first time takes a little while)…" else "Thinking…"
        work.post {
            val r = runCatching {
                val m = llm ?: Llm.load(store.file, prompt).also { llm = it }
                main.post { result.text = "Thinking…" }
                m.describe(text)
            }
            main.post {
                busy = false
                showModel()
                r.onSuccess {
                    android.util.Log.i("lookgen", "\"$text\": ${it.stats} ${it.json}")
                    result.text = "“$text”\n${summary(it.params)}\nDials: Texture ${it.texture}, Clarity ${it.clarity}, " +
                        "Dehaze ${it.dehaze}, grain ${it.grain} (no grain dial yet)\n\n${it.stats}\n\n${it.json}"
                    openEditor(text.take(40), it.params)
                }.onFailure { result.text = "Failed: ${it.message}" }
            }
        }
    }

    private fun summary(p: LookParams) = buildString {
        if (p.mono) append("mono, ")
        append("exposure %+.2f, contrast %+.2f, highlights %+.2f, shadows %+.2f, fade %.2f, temp %+.2f, tint %+.2f, sat %.2f, vib %+.2f"
            .format(p.exposure, p.contrast, p.highlights, p.shadows, p.fade, p.temperature, p.tint, p.saturation, p.vibrance))
        if (p.shadowTint > 0.01f) append(", shadows tinted %.0f° × %.2f".format(p.shadowHue, p.shadowTint))
        if (p.highlightTint > 0.01f) append(", highlights tinted %.0f° × %.2f".format(p.highlightHue, p.highlightTint))
        if (p.hasMix) append(", colour mixer")
    }

    /** The look into the editor, on the frame the camera last gave it (its log profile from the camera's settings). */
    private fun openEditor(name: String, p: LookParams) {
        val f = Look(Look.safeName(name), p).save(File(cacheDir, "lookgen").apply { mkdirs() })
        val profile = runCatching {
            LogProfile.valueOf(getSharedPreferences("authrec", MODE_PRIVATE).getString("profile", null)!!)
        }.getOrDefault(LogProfile.APPLE_LOG)
        val intent = Intent(this, LookEditorActivity::class.java)
            .putExtra(LookEditorActivity.EXTRA_LOOK, f.absolutePath)
            .putExtra(LookEditorActivity.EXTRA_PROFILE, profile.name)
        File(cacheDir, "look-sample.png").takeIf { it.exists() }?.let {
            intent.putExtra(LookEditorActivity.EXTRA_SAMPLE, it.absolutePath)
        }
        startActivity(intent)
    }

    companion object {
        private const val REQ_MODEL = 1
        private const val REQ_PICTURE = 2

        /** 64×64 sRGB 0..1 by area averaging (learn_ref resizes with antialiased bilinear: close, not identical). */
        fun thumbnail(src: Bitmap): FloatArray {
            val w = src.width; val h = src.height
            val px = IntArray(w * h).also { src.getPixels(it, 0, w, 0, 0, w, h) }
            val n = RefModel.SIZE
            val sum = DoubleArray(n * n * 3); val cnt = IntArray(n * n)
            for (y in 0 until h) {
                val ty = y * n / h
                for (x in 0 until w) {
                    val c = px[y * w + x]
                    val t = ty * n + x * n / w
                    sum[3 * t] += (c shr 16 and 255) / 255.0
                    sum[3 * t + 1] += (c shr 8 and 255) / 255.0
                    sum[3 * t + 2] += (c and 255) / 255.0
                    cnt[t]++
                }
            }
            return FloatArray(n * n * 3) { (sum[it] / maxOf(1, cnt[it / 3])).toFloat() }
        }
    }
}
