package com.wazeomatic.detector

/** Small pure helpers for the status line and the notification: frame heartbeat, frame shape, battery state. */
object RunHealth {
    /** No processed frame for longer than this while running counts as a stall. */
    const val STALL_AFTER_MS = 5000L

    /**
     * "stalled Ns" when the last processed frame (or the start of the source, before the first
     * frame) is more than [afterMs] old, else null. Both times come from one monotonic clock.
     */
    fun stallNote(nowMs: Long, lastFrameMs: Long, afterMs: Long = STALL_AFTER_MS): String? {
        val age = nowMs - lastFrameMs
        return if (age > afterMs) "stalled ${age / 1000}s" else null
    }

    /** Warning for upright frames; the models are trained on landscape dashcam pictures. */
    fun frameWarning(width: Int, height: Int): String? =
        if (height > width) "portrait frames ${width}x$height (model is trained on landscape)" else null

    fun batteryNote(ignoringOptimizations: Boolean): String =
        if (ignoringOptimizations) "battery: unrestricted" else "battery: restricted"

    const val WATCHING = "Wazeomatic is watching the road"
    const val NOT_DETECTING = "Wazeomatic is not detecting"

    /**
     * The foreground notification's title and text: the run's [base] ("source: camera (dry run)") and [notes]. When
     * the service's [status] holds a part that stops detection on [source] (ScreenRules.blockingPart), the title says
     * so and the text leads with that part: with Waze in front, the notification is what the driver sees.
     */
    fun notification(status: String, source: String, base: String, notes: List<String?>): Pair<String, String> {
        val blocked = ScreenRules.blockingPart(status, source)
        return (if (blocked == null) WATCHING else NOT_DETECTING) to (listOf(blocked, base) + notes).filterNotNull().joinToString(" | ")
    }
}
