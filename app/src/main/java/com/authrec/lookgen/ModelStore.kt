package com.authrec.lookgen

import android.app.DownloadManager
import android.content.Context
import android.net.Uri
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest

/**
 * The text → look model file: fetched once on request through the system's DownloadManager
 * (resumes, survives the app being closed, shows its own notification) into the app's external
 * files folder (no permission needed; removed with the app), then checked against the SHA-256
 * Hugging Face lists for it. Or imported from a file the user already has. Its own prefs file:
 * nothing here touches the app's settings.
 */
class ModelStore(private val context: Context) {

    class Info(val name: String, val licence: String, val repo: String, val url: String, val file: String,
               val size: Long, val sha256: String)

    sealed class State {
        object Absent : State()
        data class Downloading(val done: Long, val total: Long, val paused: Boolean, val reason: String) : State()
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
     * DownloadManager only takes requests from apps with the INTERNET permission: AuthRec has it
     * for this download alone (the owner's choice, 2026-12-19, over the browser and an import).
     */
    fun download(wifiOnly: Boolean) {
        part.delete()
        stateFile.delete()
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
        prefs.edit().remove(KEY_DOWNLOAD).apply()
        part.delete()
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
        fun gb(bytes: Long) = "%.2f GB".format(bytes / 1e9)
    }
}
