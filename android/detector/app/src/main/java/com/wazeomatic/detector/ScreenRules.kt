package com.wazeomatic.detector

import android.content.Intent

/**
 * The small decisions of the main screen, the settings screen and the service, kept free of views so the JVM tests
 * can check them (ScreenRulesTest, StatusLineTest).
 */
object ScreenRules {
    /**
     * Whether the detector has to restart so it runs the saved settings: it is [running] with [runSettings] (what it
     * read when it started), those differ from [saved], and no start with [saved] is already on its way
     * ([requested]: what the last DetectorService.start read, null once the service has picked it up).
     */
    fun shouldRestart(running: Boolean, runSettings: Settings?, saved: Settings, requested: Settings?): Boolean =
        running && runSettings != null && runSettings != saved && requested != saved

    /**
     * Whether the main screen applies its launch intent (extras such as dry_run, source, autostart, stop, or a shared
     * clip): only for a fresh launch. Not for an activity recreated after a rotation ([restored]), and not for a
     * launch from Recents ([intentFlags] with FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY), which hands back the intent that
     * first opened the task, so an old `am start --ez dry_run false --es source camera` would run again.
     */
    fun appliesLaunch(intentFlags: Int, restored: Boolean): Boolean =
        !restored && (intentFlags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) == 0

    /** The main screen's state pill. */
    enum class RunState(val label: String) {
        STOPPED("STOPPED"),
        STARTING("STARTING"),
        RUNNING("RUNNING"),
        LISTENING("LISTENING"),
        FINISHED("CLIP ENDED"),
        STALLED("STALLED"),
        PROBLEM("PROBLEM"),
    }

    /**
     * Status parts that mean the run cannot detect anything until someone acts (see [runState]). The playing clip's
     * part is "video <file name>", and a file name can hold any word: the player's failures are matched with their
     * colon, so a clip named error_case.mp4 is still just the clip.
     */
    private val BLOCKING_PREFIXES = listOf("init failed", "camera error", "video not found:", "video error:", "no video track")
    private val BLOCKING = setOf("model missing", "camera permission missing")

    /**
     * The state pill from whether the service is [running], its [status] line (PipelineBus.status), the [source] and
     * whether a frame has reached the screen since the start ([sawFrame]). A part that stops detection (no model,
     * the camera refused or failing, a clip that cannot be read, a TCP-only listener that could not open its port) is
     * a PROBLEM; so is a start the system refused, which leaves the service stopped.
     */
    fun runState(running: Boolean, status: String, source: String, sawFrame: Boolean): RunState {
        val parts = StatusLine.split(status)
        if (!running) {
            val refused = parts.any { it.startsWith("init failed") || it.startsWith("could not start foreground service") }
            return if (refused) RunState.PROBLEM else RunState.STOPPED
        }
        return when {
            blockingPart(status, source) != null -> RunState.PROBLEM
            parts.any { it.startsWith("stalled ") } -> RunState.STALLED
            parts.any { it.startsWith("video finished (") } -> RunState.FINISHED
            parts.firstOrNull()?.startsWith("loading models") == true -> RunState.STARTING
            source == "tcp" -> RunState.LISTENING
            !sawFrame -> RunState.STARTING
            else -> RunState.RUNNING
        }
    }

    /**
     * The first part of a running [status] that stops detection on [source] (what makes [runState] a PROBLEM), or
     * null. A port the listener could not open only stops the TCP-only source.
     */
    fun blockingPart(status: String, source: String): String? = StatusLine.split(status).firstOrNull { p ->
        p in BLOCKING || BLOCKING_PREFIXES.any { p.startsWith(it) } || (source == "tcp" && p.startsWith("tcp: could not listen"))
    }

    /**
     * What the picture says (message, hint) in the PROBLEM state: the part of [status] that stops detection, in
     * words, with what to do where there is something to do.
     */
    fun problemText(status: String): Pair<String, String> {
        val parts = StatusLine.split(status)
        fun find(p: (String) -> Boolean) = parts.firstOrNull(p)
        find { it == "camera permission missing" }?.let { return "Camera not allowed" to "Tap App info and allow the camera; detection then starts" }
        find { it.startsWith("camera error") }?.let { return "Camera error" to it }
        find { it.startsWith("video not found:") }?.let { return "Clip not found" to "Choose another clip" }
        find { it.startsWith("video error:") || it.startsWith("no video track") }?.let {
            // the player's own words stay, after what to do: "Failed to instantiate extractor" alone says nothing
            return "Cannot play the clip" to "Choose another clip (${it.removePrefix("video error: ").trimEnd('.')})"
        }
        find { it.startsWith("init failed") }?.let { return "Models did not load" to it }
        find { it == "model missing" }?.let { return "Model missing" to "Build with the models in models/ (see README)" }
        find { it.startsWith("tcp: could not listen") }?.let { return "TCP port not open" to it.removePrefix("tcp: ") }
        find { it.startsWith("could not start foreground service") }?.let { return "Could not start" to it }
        val alert = StatusLine.parts(status).firstOrNull { it.kind == StatusLine.Kind.ALERT }?.text
        return "Not detecting" to (alert ?: "See Status")
    }

    /** Whether a run in [state] is looking for hazards, so no counts on the status line means none has qualified. */
    fun counting(state: RunState): Boolean =
        state == RunState.RUNNING || state == RunState.LISTENING || state == RunState.STALLED || state == RunState.FINISHED

    /**
     * Whether coming back to the main screen should start the detector again: it is [running] on the camera with
     * "camera permission missing" on its [status], the camera is [granted] now (allowed in App info meanwhile), and
     * no start is already on its way ([requested]: what the last DetectorService.start read, null once the service
     * has picked it up). That start checks the camera again; the permission prompt's answer sends one before the
     * screen resumes, and a second start would load the models twice and leave an empty drive log.
     */
    fun restartForCamera(running: Boolean, status: String, source: String, granted: Boolean, requested: Settings?): Boolean =
        running && granted && requested == null && source == "camera" && "camera permission missing" in StatusLine.split(status)

    enum class ToggleStep { NONE, WRITE, ASK_LIVE }

    /**
     * What a settings switch [key] turned to [on] does while the saved value is [stored]: nothing when they match,
     * ask first when it switches dry run off (real Waze reports), otherwise write it.
     */
    fun toggleStep(key: String, on: Boolean, stored: Boolean): ToggleStep = when {
        on == stored -> ToggleStep.NONE
        key == "dry_run" && !on -> ToggleStep.ASK_LIVE
        else -> ToggleStep.WRITE
    }
}
