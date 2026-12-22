package com.authrec.bench

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.view.WindowManager
import android.widget.TextView
import java.io.File
import kotlin.concurrent.thread

/**
 * Runs a job file on a black screen: `am start -n com.authrec/.bench.GlBenchActivity --es job name.json --el t <unique>`,
 * the file (and what it names) pushed to /sdcard/Android/data/com.authrec/files/glbench/. See [GlBench].
 */
class GlBenchActivity : Activity() {
    private lateinit var text: TextView

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        text = TextView(this).apply {
            setBackgroundColor(Color.BLACK)
            setTextColor(0xFF404040.toInt())
            textSize = 12f
            setPadding(60, 60, 60, 60)
        }
        setContentView(text)
        getExternalFilesDir("glbench")?.mkdirs()
        start(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        start(intent)
    }

    private fun start(intent: Intent) {
        val job = intent.getStringExtra("job") ?: return
        if (busy) return
        busy = true
        thread(name = "glbench", priority = Thread.MAX_PRIORITY) {
            val dir = getExternalFilesDir("glbench")!!
            val out = File(dir, job.removeSuffix(".json") + ".out.txt")
            out.delete()
            try {
                GlBench(dir, out) { line -> runOnUiThread { text.text = line } }.run(File(dir, job))
            } catch (t: Throwable) {
                android.util.Log.e("GLBENCH", "job failed", t)
                out.appendText("FAILED ${t.message}\n")
            }
            busy = false // before the word bench.py waits for: it sends the next job at once
            out.appendText("DONE\n")
            android.util.Log.i("GLBENCH", "DONE $job")
        }
    }

    private companion object {
        @Volatile var busy = false
    }
}
