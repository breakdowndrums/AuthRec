package com.authrec.camera

/**
 * Where the autofocus of a lens opened by itself looks: [RawCamera.MIDDLE], or most of the picture
 * ([RawCamera.WIDE]). The middle comes first, as on every camera. But where it finds nothing to go by
 * a phone's autofocus may call that "in focus" too and stay wherever it is, as the X14's telephoto
 * does (5 diopters off, in a dim room; 2026-12-22). So once it rests and the middle shows hardly more
 * than noise, it's to look at more; and at the middle again once there's something to be seen there.
 *
 * Fed a few times a second ([look]). No Android in here: tools/evosim runs it on made-up lenses.
 */
class FocusArea {
    var wide = false
        private set
    private var since = -1L
    private var changedMs = -1L
    /** How long the middle has to show something before it's taken back: longer each time that didn't last. */
    private var patience = 1000L

    /**
     * The middle's detail (Renderer.middle) and how much of it noise alone would give, and whether the
     * autofocus says it's [resting]. True: [wide] has just changed.
     */
    fun look(ms: Long, detail: Float, noise: Float, resting: Boolean): Boolean {
        val change = if (wide) resting && detail > SOMETHING * noise else detail < NOTHING * noise
        if (!change) {
            since = -1
            return false
        }
        if (since < 0) since = ms
        if (ms - since < (if (wide) patience else if (resting) RESTS_MS else SEARCHES_MS)) return false
        if (!wide) patience = if (changedMs >= 0 && ms - changedMs < 5000) minOf(patience * 4, 60_000L) else 1000L
        wide = !wide
        changedMs = ms
        since = -1
        return true
    }

    private companion object {
        /** Times the noise (by the sensor's word, which is on the safe side). The X14's telephoto in a dim room: in focus 25 to 35, 5 diopters off 2.6. */
        const val NOTHING = 6f
        const val SOMETHING = 9f
        const val RESTS_MS = 400L
        const val SEARCHES_MS = 1800L
    }
}
