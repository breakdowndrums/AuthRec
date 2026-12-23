package com.authrec.isp

import kotlin.math.abs

/**
 * Whether the camera's 8-bit Y'CbCr codes run 0..255 (full range) or 16..235 (limited), from the
 * pictures themselves. The X14's 0.6x says limited all the time, but writes full range until a clip
 * starts and limited while it runs (darkest codes 6, then 21; 2026-12-22): read by its word, black was
 * crushed in the viewfinder and right in the clip, or the picture changed as the recording began.
 *
 * Two things tell: codes well under 16 only exist in full range; and from one frame to the next a
 * picture hardly changes, unless its range does, and then every brightness moves by the one known rule.
 */
internal class RangeSense(
    /** What is known of the phone: whether its lens [String] writes full range, in a clip or not; null: nothing. */
    private val prior: (String?, Boolean) -> Boolean? = { _, _ -> null },
) {
    var full = false
        private set
    private var before: FloatArray? = null
    private var lens: String? = null
    private var recording = false
    /** What was seen for certain, by lens and whether a clip was running. */
    private val known = HashMap<Pair<String?, Boolean>, Boolean>()
    /** Frames since the lens changed or a clip began or ended. */
    private var settled = 0
    /** Frames for which a clip's beginning or end may not have reached the camera yet. */
    private var late = 0
    /** Codes only full range has have been seen of these. */
    private val certain = HashSet<Pair<String?, Boolean>>()
    private fun expected(key: Pair<String?, Boolean>): Boolean? = if (key in certain) true else prior(key.first, key.second) ?: known[key]

    /** What the buffers say, to begin with. */
    fun start(says: Boolean) {
        full = says
        before = null
    }

    /** [levels]: brightness codes (0..255) at the same few percentiles every time, the darkest 1 % and 5 % first. True: another range from this frame on. */
    fun see(levels: FloatArray, lens: String?, recording: Boolean): Boolean {
        val was = full
        val last = before
        val otherLens = lens != this.lens
        val key = lens to recording
        if (otherLens || recording != this.recording) settled = 0 else settled++
        if (recording != this.recording) late = LATE_FRAMES else if (late > 0) late--
        // Another lens comes with its own at once; a clip's beginning and end reach the camera a few frames late, and
        // are seen by the change below. If that was missed, what is known counts after a while.
        if (otherLens || settled == LATE_FRAMES) expected(key)?.let { full = it }
        this.lens = lens
        this.recording = recording
        if (last != null && !otherLens) {
            val same = apart(levels) { last[it] }
            val changed = apart(levels) { if (was) 16f + last[it] * 219f / 255f else (last[it] - 16f) * 255f / 219f }
            if (same > 4f && changed < same * 0.45f) {
                full = !was
                known[key] = full
            }
        }
        if (levels[0] < 11f || levels[1] < 14f) {
            full = true
            known[key] = true
            if (settled > LATE_FRAMES) certain += key
        }
        // On a phone that is known, no single odd frame (one of the last lens under the new one's name, a lamp) counts.
        if (late == 0 && key !in certain) prior(lens, recording)?.let { full = it }
        before = levels
        return full != was
    }

    private inline fun apart(levels: FloatArray, other: (Int) -> Float): Float {
        var sum = 0f
        for (i in levels.indices) sum += abs(levels[i] - other(i).coerceIn(0f, 255f))
        return sum / levels.size
    }

    companion object {
        private const val LATE_FRAMES = 24
        /** The X14 (tools/mac.sh cliptest, 2026-12-22): full range, but limited from the 0.6x while an encoder runs. */
        fun priorOf(model: String): (String?, Boolean) -> Boolean? = if (!model.startsWith("23127PN0C")) { _, _ -> null } else { lens, recording ->
            if (lens == null) null else !(lens == "3" && recording)
        }
        val SHARES = floatArrayOf(0.01f, 0.05f, 0.25f, 0.5f, 0.75f, 0.95f, 0.99f)
    }
}
