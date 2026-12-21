package com.authrec.ui

import android.view.View
import android.widget.Button
import android.widget.LinearLayout

/**
 * One of the camera screen's layouts ("Glass" or "Classic"). The activity owns all state and
 * actions and a few views both layouts place (the preview, info text, focus square, EV slider,
 * focus bar); a layout builds the rest and reflects the state in [update].
 */
internal interface CameraUi {
    val root: View
    /** Popup menus for lenses and looks attach here. */
    val lensAnchor: View
    val lookAnchor: View

    /** Brings every control in line with the activity's state. */
    fun update()

    /** Closes an open panel or sheet; true if one was open (a tap on the image then does only that). */
    fun dismissPanels(): Boolean

    /** A panel or sheet is open: what Back closes first ([CameraActivity.syncBack]). */
    val panelOpen: Boolean

    /** A one-off suggestion with one action (e.g. the eDR hint); [onClose] runs either way. */
    fun showHint(text: String, action: String, onAction: () -> Unit, onClose: () -> Unit = {})

    /** About once a second with fresh camera metadata: auto exposure values and the like. */
    fun onStats() = Unit

    /** adb `open=<name>`: opens a panel for screenshots on phones without input injection. */
    fun openForTest(name: String) = Unit

    /** The phone's pose, quarter turns clockwise from the screen's landscape: the controls turn to read upright (Glass). */
    fun setTurn(turn: Int) = Unit

    /** The pose the controls are in (or turning to), as [setTurn] takes it: dialogs open the same way up. */
    val heldTurn: Int get() = 0

    /**
     * The layout follows the screen as it really turns with the phone (Glass), rather than
     * staying in the landscape the activity starts in (Classic).
     */
    val rotatesWithScreen: Boolean get() = false

    /** The screen has turned (see [rotatesWithScreen]): lay the controls out for its new shape. */
    fun onScreenTurned() = Unit

    /** The zoom moved (CameraActivity.zoom): show it. */
    fun onZoom() = Unit
}

/** "− value +" control (classic exposure bar, priority limits). */
internal class Stepper(kit: UiKit, onStep: (Int) -> Unit) {
    val minus: Button = kit.button("−") { onStep(-1) }
    val value: Button = kit.button("") { }.apply { isClickable = false }
    val plus: Button = kit.button("+") { onStep(1) }
    val views = listOf(minus, value, plus)
    var visible: Boolean = true
        set(v) {
            field = v
            views.forEach { it.visibility = if (v) View.VISIBLE else View.GONE }
        }

    fun addTo(row: LinearLayout) = views.forEach { row.addView(it) }
}
