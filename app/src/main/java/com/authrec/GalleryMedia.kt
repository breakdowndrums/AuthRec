package com.authrec

import android.content.ContentUris
import android.content.Context
import android.database.ContentObserver
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.util.Log
import android.util.Size
import java.util.concurrent.Executors

/**
 * What the gallery shows, all from MediaStore: the clips in `Movies/AuthRec` ([record.Recorder])
 * and the photos in `Pictures/AuthRec` ([record.PhotoSaver]), where a DNG beside a JPEG of the
 * same name is one photo. MediaStore lists the files this install made without any permission;
 * READ_MEDIA_VIDEO (asked once by the gallery) adds clips an earlier install made. There is no
 * such permission for pictures: the app asks for nothing more, so an earlier install's photos
 * don't show (the phone's own gallery has them).
 */
internal object GalleryMedia {

    val VIDEO_FOLDER = "${Environment.DIRECTORY_MOVIES}/AuthRec"
    val PICTURE_FOLDER = "${Environment.DIRECTORY_PICTURES}/AuthRec"

    /** A photo: its JPEG, its DNG, or both (shown as one, with a RAW mark). */
    class Photo(val name: String, val jpeg: Uri?, val dng: Uri?, val bytes: Long, val width: Int, val height: Int, val addedS: Long) {
        /** What to show: our JPEG (look and all) where there is one. */
        val uri: Uri get() = jpeg ?: dng!!
        val uris: List<Uri> get() = listOfNotNull(jpeg, dng)
    }

    /** The newest clip or photo: what the camera's gallery button shows. */
    class Latest(val uri: Uri, val video: Boolean, val takenS: Long)

    /** Every photo in Pictures/AuthRec, newest first. Empty if MediaStore says no. */
    fun photos(context: Context): List<Photo> = runCatching {
        val uri = MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        val projection = arrayOf(MediaStore.Images.Media._ID, MediaStore.Images.Media.DISPLAY_NAME, MediaStore.Images.Media.MIME_TYPE,
            MediaStore.Images.Media.SIZE, MediaStore.Images.Media.WIDTH, MediaStore.Images.Media.HEIGHT, MediaStore.Images.Media.DATE_ADDED)
        class Row(val uri: Uri, val name: String, val dng: Boolean, val bytes: Long, val w: Int, val h: Int, val added: Long)
        val rows = context.contentResolver.query(uri, projection,
            "${MediaStore.Images.Media.RELATIVE_PATH} LIKE ? AND ${MediaStore.Images.Media.IS_PENDING} = 0",
            arrayOf("$PICTURE_FOLDER%"), "${MediaStore.Images.Media.DATE_ADDED} DESC, ${MediaStore.Images.Media.DISPLAY_NAME} DESC")?.use { c ->
            buildList {
                while (c.moveToNext()) {
                    val name = c.getString(1) ?: continue
                    val dng = c.getString(2)?.contains("dng") == true || name.endsWith(".dng", ignoreCase = true)
                    add(Row(ContentUris.withAppendedId(uri, c.getLong(0)), name, dng, c.getLong(3), c.getInt(4), c.getInt(5), c.getLong(6)))
                }
            }
        } ?: emptyList()
        // PhotoSaver names both files of a photo after the second it was taken ("AuthRec_20261221_
        // 101500.jpg" + ".dng"; MediaStore adds " (1)" to a second photo in the same second, to
        // both of its files). The pair is one photo, placed where its newer file is.
        val byName = LinkedHashMap<String, MutableList<Row>>()
        rows.forEach { byName.getOrPut(it.name.substringBeforeLast('.')) { mutableListOf() } += it }
        byName.map { (base, files) ->
            val jpeg = files.firstOrNull { !it.dng }
            val dng = files.firstOrNull { it.dng }
            val shown = jpeg ?: dng!!
            Photo(base, jpeg?.uri, dng?.uri, files.sumOf { it.bytes }, shown.w, shown.h, files.maxOf { it.added })
        }
    }.getOrElse {
        Log.w(TAG, "listing photos failed", it)
        emptyList()
    }

    /**
     * The newest published clip or photo, in the order the gallery lists them. A clip counts from
     * its end: its row is made when it starts, so a photo snapped during it was "added" later.
     */
    fun latest(context: Context): Latest? {
        fun newest(collection: Uri, folder: String, video: Boolean): Latest? = runCatching {
            val added = MediaStore.MediaColumns.DATE_ADDED
            val args = Bundle().apply {
                putString(android.content.ContentResolver.QUERY_ARG_SQL_SELECTION,
                    "${MediaStore.MediaColumns.RELATIVE_PATH} LIKE ? AND ${MediaStore.MediaColumns.IS_PENDING} = 0" +
                        // A DNG's thumbnail is the sensor's plain image: the JPEG beside it is the photo.
                        if (video) "" else " AND ${MediaStore.MediaColumns.MIME_TYPE} = 'image/jpeg'")
                putStringArray(android.content.ContentResolver.QUERY_ARG_SQL_SELECTION_ARGS, arrayOf("$folder%"))
                // (Spelt out: QUERY_ARG_SORT_DIRECTION goes to the last of several columns only, and
                // the button showed the oldest photo.)
                putString(android.content.ContentResolver.QUERY_ARG_SQL_SORT_ORDER, "$added DESC, ${MediaStore.MediaColumns.DISPLAY_NAME} DESC")
                putInt(android.content.ContentResolver.QUERY_ARG_LIMIT, 1)
            }
            context.contentResolver.query(collection, arrayOf(MediaStore.MediaColumns._ID, added, MediaStore.MediaColumns.DURATION), args, null)?.use { c ->
                if (!c.moveToFirst()) null
                else Latest(ContentUris.withAppendedId(collection, c.getLong(0)), video, c.getLong(1) + if (video) c.getLong(2) / 1000 else 0)
            }
        }.onFailure { Log.w(TAG, "newest in $folder", it) }.getOrNull()
        val clip = newest(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, VIDEO_FOLDER, true)
        val photo = newest(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, PICTURE_FOLDER, false)
        return listOfNotNull(clip, photo).maxByOrNull { it.takenS }
    }

    /** MediaStore's thumbnail of [uri] within [px] (turned upright), or null. */
    fun thumbnail(context: Context, uri: Uri, px: Int): Bitmap? =
        runCatching { context.contentResolver.loadThumbnail(uri, Size(px, px), null) }
            .onFailure { Log.w(TAG, "thumbnail of $uri", it) }.getOrNull()

    /**
     * Keeps the newest clip or photo and its thumbnail ([px] across) up to date while started:
     * MediaStore says when anything in it changes (a clip or photo saved, one deleted in the
     * gallery or another app), and the newest is looked up again on a thread of its own.
     * [onChange] runs on the main thread with the newest (null: none) and its thumbnail.
     */
    class Watcher(private val context: Context, private val px: Int, private val onChange: (Latest?, Bitmap?) -> Unit) {
        private val main = Handler(Looper.getMainLooper())
        private var started = false
        /** The newest as last shown (read on the lookup thread too). */
        @Volatile private var shown: Pair<Uri, Long>? = null
        /** Counts lookups, so an older one finishing late doesn't overwrite a newer one's answer. */
        private var generation = 0
        private val observer = object : ContentObserver(main) {
            override fun onChange(selfChange: Boolean) = refreshSoon()
        }
        private val refresh = Runnable { refreshNow() }

        fun start() {
            if (started) return
            started = true
            runCatching {
                context.contentResolver.registerContentObserver(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, true, observer)
                context.contentResolver.registerContentObserver(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, true, observer)
            }.onFailure { Log.w(TAG, "watching MediaStore", it) }
            refreshNow()
        }

        fun stop() {
            if (!started) return
            started = false
            main.removeCallbacks(refresh)
            generation++
            runCatching { context.contentResolver.unregisterContentObserver(observer) }
        }

        /** A save is a few changes in a row (pending row, file, published): one lookup after them. */
        private fun refreshSoon() {
            if (!started) return
            main.removeCallbacks(refresh)
            main.postDelayed(refresh, 350)
        }

        private fun refreshNow() {
            val gen = ++generation
            worker.execute {
                val latest = latest(context)
                val key = latest?.let { it.uri to it.takenS }
                if (key != null && key == shown) return@execute
                val bitmap = latest?.let { thumbnail(context, it.uri, px) }
                main.post {
                    if (gen != generation || !started) return@post
                    shown = key
                    onChange(latest, bitmap)
                }
            }
        }
    }

    /** One thread for the lookups of every [Watcher] (one layout's at a time). */
    private val worker = Executors.newSingleThreadExecutor { r -> Thread(r, "gallery-latest").apply { priority = Thread.MIN_PRIORITY } }

    private const val TAG = "AuthRec"
}
