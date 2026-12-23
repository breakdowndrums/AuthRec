package com.authrec.stab

/**
 * How two lenses' pictures of the same view lie to each other. The lenses sit a centimetre or two
 * apart, point a little differently and enlarge a little differently than their data sheets say,
 * and how much of that shows depends on how near things are: so it is measured on the pictures
 * themselves, right before one takes over from the other.
 */
internal object LensMatch {
    /** Pictures are compared at this size (brightness, row 0 at the top). */
    const val W = 128
    const val H = 96

    /**
     * What is at (x, y) of the first picture is at ½ + ((x, y) − ½) · [scale] + ([dx], [dy]) of the
     * second (shares of its width and height). [score]: 1 = the same picture.
     */
    class Offset(val dx: Float, val dy: Float, val scale: Float, val score: Float)

    /** The local offsets' grid: places spread evenly over the second picture, its edges included. */
    const val GX = 7
    const val GY = 5

    /**
     * [whole]: how the pictures lie to each other altogether. [bend]: for each place of the grid (row
     * by row; x, y; shares of the size) how much further what is there lies off than [whole] says:
     * near things more than far ones, as the lenses sit side by side. [sure]: the share of the grid it was
     * really seen at (the rest is filled in from around).
     */
    class Fit(val whole: Offset, val bend: FloatArray, val sure: Float)

    /** Pictures are drawn this many times larger and averaged: single samples of a sharp picture would differ by chance. */
    const val OVER = 4

    /**
     * [first] on [second], starting from what was found a moment ago ([last]). Null where the two
     * have too little in common to say (a blank wall, a picture still out of focus).
     */
    fun fit(first: FloatArray, second: FloatArray, last: Offset?): Fit? {
        val out = FloatArray(5 + GX * GY * 2)
        if (!nativeFit(first, second, last?.let { floatArrayOf(it.dx, it.dy, it.scale) }, out)) return null
        return Fit(Offset(out[0], out[1], out[2], out[3]), out.copyOfRange(5, out.size), out[4])
    }

    /** The brightness of a picture of [OVER] times the size as glReadPixels gives it (RGBA, bottom row first; a direct buffer). */
    fun brightness(pixels: java.nio.ByteBuffer) = FloatArray(W * H).also { nativeBrightness(pixels, OVER, it) }

    /**
     * How [first]'s colours come out of [second]'s (both as for [brightness]): times the first three,
     * plus the last three (red, green, blue; 0..1). [at]: how they lie to each other, if known.
     */
    fun colour(first: java.nio.ByteBuffer, second: java.nio.ByteBuffer, at: Offset?): FloatArray? {
        val out = FloatArray(6)
        return out.takeIf { nativeColour(first, second, OVER, floatArrayOf(at?.dx ?: 0f, at?.dy ?: 0f, at?.scale ?: 1f), out) }
    }

    // cpp/lens_match.c: in a debug build this took the phone too long in Kotlin.
    init { System.loadLibrary("authrec_match") }
    @JvmStatic private external fun nativeFit(first: FloatArray, second: FloatArray, last: FloatArray?, out: FloatArray): Boolean
    @JvmStatic private external fun nativeColour(first: java.nio.ByteBuffer, second: java.nio.ByteBuffer, over: Int, whole: FloatArray, out: FloatArray): Boolean
    @JvmStatic private external fun nativeBrightness(pixels: java.nio.ByteBuffer, over: Int, out: FloatArray)
}
