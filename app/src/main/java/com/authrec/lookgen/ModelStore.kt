package com.authrec.lookgen

import android.app.DownloadManager
import android.content.Context
import android.net.Uri
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * The text → look model file, fetched once on request into the app's external files folder (no
 * permission needed; removed with the app), then checked against the SHA-256 Hugging Face lists
 * for it. Or imported from a file the user already has. Its own prefs file: nothing here touches
 * the app's settings.
 *
 * Two ways to fetch it. **On Wi-Fi**: the system's DownloadManager (waits for Wi-Fi, survives the
 * app being closed, shows its own notification). **Now**: the app's own download, because
 * DownloadManager holds a file larger than the phone's "recommended size over mobile data" for
 * Wi-Fi whatever the request allows, and apps cannot lift that (the X14: 2 GiB; the model is
 * 2.84 GB; seen 2026-12-19). It runs while AuthRec is open, resumes with an HTTP Range request
 * where it stopped (the next time this screen asks for the state, if the app was closed), and
 * retries after network errors.
 */
class ModelStore(private val context: Context) {

    class Info(val name: String, val licence: String, val repo: String, val url: String, val file: String,
               val size: Long, val sha256: String)

    sealed class State {
        object Absent : State()
        /** [inApp]: the app's own download, which needs AuthRec open (see the class note). */
        data class Downloading(val done: Long, val total: Long, val paused: Boolean, val reason: String,
                               val inApp: Boolean = false) : State()
        object Unchecked : State()
        object Ready : State()
        data class Failed(val why: String) : State()
    }

    val info: Info = JSONObject(context.assets.open("lookgen/prompt.json").bufferedReader().readText())
        .getJSONObject("model").let {
            Info(it.getString("name"), it.getString("licence"), it.getString("repo"), it.getString("url"),
                it.getString("file"), it.getLong("size"), it.getString("sha256"))
        }

    private val dir get() = File(context.getExternalFilesDir(null), "models").apply { mkdirs() }
    val file get() = File(dir, info.file)
    /** The model's evaluated instructions, kept between loads (~15 MB; [Llm.load] checks it matches). */
    val stateFile get() = File(dir, "prompt.state")
    private val part get() = File(dir, info.file + ".part")
    private val prefs = context.getSharedPreferences("lookgen", Context.MODE_PRIVATE)
    private val dm = context.getSystemService(DownloadManager::class.java)

    fun state(): State {
        if (prefs.getBoolean(KEY_IN_APP, false)) {
            InApp.error?.let {
                InApp.error = null
                prefs.edit().remove(KEY_IN_APP).apply()
                part.delete()
                return State.Failed(it)
            }
            if (InApp.thread == null) startInApp()  // the app was closed during it: carry on from the part
            return State.Downloading(InApp.done, info.size, InApp.reason.isNotEmpty(), InApp.reason, inApp = true)
        }
        val id = prefs.getLong(KEY_DOWNLOAD, -1L)
        if (id >= 0) {
            dm.query(DownloadManager.Query().setFilterById(id))?.use { c ->
                if (c.moveToFirst()) {
                    val status = c.getInt(c.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS))
                    val done = c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR))
                    val reason = c.getInt(c.getColumnIndexOrThrow(DownloadManager.COLUMN_REASON))
                    when (status) {
                        DownloadManager.STATUS_SUCCESSFUL -> {
                            prefs.edit().remove(KEY_DOWNLOAD).apply()
                            if (part.exists()) { part.renameTo(file); prefs.edit().putBoolean(KEY_CHECKED, false).apply() }
                        }
                        DownloadManager.STATUS_FAILED -> {
                            prefs.edit().remove(KEY_DOWNLOAD).apply()
                            part.delete()
                            return State.Failed("download failed (code $reason)")
                        }
                        else -> return State.Downloading(done, info.size, status == DownloadManager.STATUS_PAUSED,
                            when (reason) {
                                DownloadManager.PAUSED_QUEUED_FOR_WIFI -> "waiting for Wi-Fi"
                                // Wi-Fi only with Wi-Fi off reports this one too (seen on the X14).
                                DownloadManager.PAUSED_WAITING_FOR_NETWORK ->
                                    if (prefs.getBoolean(KEY_WIFI_ONLY, false)) "waiting for Wi-Fi" else "waiting for a network"
                                DownloadManager.PAUSED_WAITING_TO_RETRY -> "retrying"
                                else -> ""
                            })
                    }
                } else prefs.edit().remove(KEY_DOWNLOAD).apply()
            }
        }
        return when {
            !file.exists() -> State.Absent
            prefs.getBoolean(KEY_CHECKED, false) && file.length() == info.size -> State.Ready
            else -> State.Unchecked
        }
    }

    /**
     * Both ways need the INTERNET permission: AuthRec has it for this download alone (the owner's
     * choice, 2026-12-19, over the browser and an import).
     */
    fun download(wifiOnly: Boolean) {
        cancelDownload()
        stateFile.delete()
        if (!wifiOnly) {
            prefs.edit().putBoolean(KEY_IN_APP, true).apply()
            startInApp()
            return
        }
        val req = DownloadManager.Request(Uri.parse(info.url))
            .setTitle("AuthRec: look model")
            .setDescription("${info.name}, ${gb(info.size)}")
            .setDestinationUri(Uri.fromFile(part))
            .setAllowedOverMetered(!wifiOnly)
            .setAllowedOverRoaming(false)
            .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
        prefs.edit().putLong(KEY_DOWNLOAD, dm.enqueue(req)).putBoolean(KEY_WIFI_ONLY, wifiOnly).apply()
    }

    fun cancelDownload() {
        val id = prefs.getLong(KEY_DOWNLOAD, -1L)
        if (id >= 0) dm.remove(id)
        prefs.edit().remove(KEY_DOWNLOAD).remove(KEY_IN_APP).apply()
        InApp.thread?.let { t ->
            InApp.stop = true
            t.interrupt()  // a wait between tries
            InApp.conn?.let { c -> Thread { runCatching { c.disconnect() } }.start() }  // a blocked read
            t.join(3000)
        }
        InApp.error = null
        part.delete()
    }

    /** The app's own download (one per process, whichever screen started it). */
    private object InApp {
        @Volatile var thread: Thread? = null
        @Volatile var conn: HttpURLConnection? = null
        @Volatile var stop = false
        @Volatile var done = 0L
        @Volatile var reason = ""
        @Volatile var error: String? = null
    }

    @Synchronized
    private fun startInApp() {
        if (InApp.thread?.isAlive == true) return
        InApp.stop = false
        InApp.error = null
        InApp.reason = ""
        InApp.done = part.length()
        InApp.thread = Thread({ fetch() }, "lookgen-download").apply { start() }
    }

    private fun fetch() {
        var failures = 0
        try {
            while (!InApp.stop) {
                try {
                    if (fetchOnce()) {
                        file.delete()
                        part.renameTo(file)
                        prefs.edit().putBoolean(KEY_CHECKED, false).remove(KEY_IN_APP).apply()
                        return
                    }
                    failures = 0  // the connection ended early but brought data: carry on
                } catch (e: IOException) {
                    if (InApp.stop) return
                    if (++failures > MAX_FAILURES) { InApp.error = e.message ?: e.toString(); return }
                    InApp.reason = "no connection, trying again"
                    Thread.sleep(minOf(30_000L, 2_000L * failures))
                }
            }
        } catch (_: InterruptedException) {
        } finally {
            if (InApp.stop) part.delete()
            InApp.thread = null
        }
    }

    /** One connection: appends to the part from where it ends. True once the whole file is there. */
    private fun fetchOnce(): Boolean {
        val have = if (part.exists()) part.length() else 0L
        if (have == info.size) return true
        if (have > info.size) part.delete()
        var url = URL(info.url)
        var conn: HttpURLConnection
        var hops = 0
        while (true) {  // Hugging Face answers with a redirect to its CDN; follow it by hand to keep the Range
            conn = (url.openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 30_000
                setRequestProperty("User-Agent", "AuthRec")
                if (have in 1 until info.size) setRequestProperty("Range", "bytes=$have-")
            }
            val code = conn.responseCode
            if (code in 300..399 && hops++ < 8) {
                url = URL(url, conn.getHeaderField("Location") ?: throw IOException("redirect without a location"))
                conn.disconnect()
                continue
            }
            if (code != 200 && code != 206) { conn.disconnect(); throw IOException("HTTP $code") }
            break
        }
        try {
            val append = conn.responseCode == 206
            var done = if (append) have else 0L
            InApp.conn = conn
            InApp.done = done
            InApp.reason = ""
            conn.inputStream.use { input ->
                FileOutputStream(part, append).use { out ->
                    val buf = ByteArray(1 shl 20)
                    while (!InApp.stop) {
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        done += n
                        InApp.done = done
                    }
                }
            }
            return !InApp.stop && done == info.size
        } finally {
            InApp.conn = null
            conn.disconnect()
        }
    }

    /** Copies a file the user picked (an already-downloaded GGUF); check it with [verify] next. */
    fun import(uri: Uri, progress: (Long) -> Unit) {
        part.delete()
        stateFile.delete()
        context.contentResolver.openInputStream(uri)!!.use { input ->
            part.outputStream().use { out ->
                val buf = ByteArray(1 shl 20)
                var total = 0L
                while (true) {
                    val n = input.read(buf)
                    if (n < 0) break
                    out.write(buf, 0, n)
                    total += n
                    if (total % (64L shl 20) < n) progress(total)
                }
            }
        }
        file.delete()
        part.renameTo(file)
        prefs.edit().putBoolean(KEY_CHECKED, false).apply()
    }

    /** SHA-256 of the file against the one Hugging Face lists (a few seconds per GB). Deletes a bad file. */
    fun verify(progress: (Long) -> Unit): Boolean {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(1 shl 20)
            var total = 0L
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
                total += n
                if (total % (128L shl 20) < n) progress(total)
            }
        }
        val ok = md.digest().joinToString("") { "%02x".format(it) } == info.sha256
        if (ok) prefs.edit().putBoolean(KEY_CHECKED, true).apply() else file.delete()
        return ok
    }

    fun delete() {
        cancelDownload()
        file.delete()
        stateFile.delete()
        prefs.edit().remove(KEY_CHECKED).apply()
    }

    companion object {
        private const val KEY_DOWNLOAD = "downloadId"
        private const val KEY_CHECKED = "checked"
        private const val KEY_WIFI_ONLY = "wifiOnly"
        private const val KEY_IN_APP = "inAppDownload"
        private const val MAX_FAILURES = 20
        fun gb(bytes: Long) = "%.2f GB".format(bytes / 1e9)
    }
}
