package com.wazeomatic.detector

import android.content.Intent
import com.wazeomatic.detector.ScreenRules.RunState
import com.wazeomatic.detector.ScreenRules.ToggleStep
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ScreenRulesTest {
    private val dry = Settings()
    private val live = Settings().copy(dryRun = false)

    @Test
    fun restartsARunningDetectorWhoseSettingsAreNotTheSavedOnes() {
        // left Settings with Home after turning dry run back on: the detector still runs live
        assertTrue(ScreenRules.shouldRestart(running = true, runSettings = live, saved = dry, requested = null))
        // any setting counts, not only dry run
        assertTrue(ScreenRules.shouldRestart(true, dry, dry.copy(cooldownS = 30f), null))
    }

    @Test
    fun noRestartWhenItRunsTheSavedSettings() {
        assertFalse(ScreenRules.shouldRestart(true, dry, Settings(), null))
        assertFalse(ScreenRules.shouldRestart(true, dry, dry, dry))
    }

    @Test
    fun noRestartWhenStoppedOrStopping() {
        assertFalse(ScreenRules.shouldRestart(running = false, runSettings = live, saved = dry, requested = null))
        // DetectorService.stop clears the run's settings: a stop is not turned into a restart
        assertFalse(ScreenRules.shouldRestart(running = true, runSettings = null, saved = dry, requested = null))
    }

    @Test
    fun theSameRestartIsNotAskedTwice() {
        // asked for (Settings' onStop, or a start on the main screen) but not picked up by the service yet
        assertFalse(ScreenRules.shouldRestart(true, live, dry, requested = dry))
        // a request with other settings than the saved ones does not count
        assertTrue(ScreenRules.shouldRestart(true, live, dry, requested = live))
        assertTrue(ScreenRules.shouldRestart(true, live, dry, requested = dry.copy(minHits = 4)))
    }

    @Test
    fun launchExtrasOnlyForAFreshLaunch() {
        assertTrue(ScreenRules.appliesLaunch(0, restored = false))
        assertTrue(ScreenRules.appliesLaunch(Intent.FLAG_ACTIVITY_NEW_TASK, restored = false))
        // rotation: the activity is recreated with the same intent
        assertFalse(ScreenRules.appliesLaunch(0, restored = true))
        // reopened from Recents after the task finished: the first adb intent (dry_run=false, autostart) comes back
        val fromRecents = Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY or Intent.FLAG_ACTIVITY_NEW_TASK
        assertFalse(ScreenRules.appliesLaunch(fromRecents, restored = false))
        assertFalse(ScreenRules.appliesLaunch(fromRecents, restored = true))
    }

    private val models = "hazard: 640x384 rect 7 cls xnnpack | coco: 640x384 rect 80 cls xnnpack | scene traffic"

    @Test
    fun thePillFollowsTheRun() {
        assertEquals(RunState.STOPPED, ScreenRules.runState(false, "stopped", "camera", sawFrame = false))
        assertEquals(RunState.STARTING, ScreenRules.runState(true, "loading models...", "camera", sawFrame = false))
        // models in, no frame on the screen yet
        assertEquals(RunState.STARTING, ScreenRules.runState(true, "$models | battery: unrestricted", "camera", sawFrame = false))
        assertEquals(RunState.RUNNING, ScreenRules.runState(true, "$models | battery: unrestricted", "camera", sawFrame = true))
        assertEquals(RunState.LISTENING, ScreenRules.runState(true, "tcp only, listening on 8765, no token", "tcp", sawFrame = false))
        assertEquals(RunState.STALLED, ScreenRules.runState(true, "$models | video a.mp4 | stalled 7s", "video", sawFrame = true))
        assertEquals(RunState.FINISHED, ScreenRules.runState(true, "$models | video finished (900 frames)", "video", sawFrame = true))
        assertEquals("CLIP ENDED", RunState.FINISHED.label)
    }

    @Test
    fun whatKeepsTheRunFromDetectingIsAProblem() {
        for (tail in listOf("camera permission missing", "camera error: CAMERA_IN_USE", "video not found: /x/a.mp4",
            "video error: decoder died", "no video track in a.mp4")) {
            assertEquals(tail, RunState.PROBLEM, ScreenRules.runState(true, "$models | $tail", "camera", sawFrame = false))
        }
        assertEquals(RunState.PROBLEM, ScreenRules.runState(true, "model missing | battery: unrestricted", "camera", false))
        assertEquals(RunState.PROBLEM, ScreenRules.runState(true, "init failed: out of memory", "video", false))
        // a camera error used to leave the pill on STARTING for good
        assertEquals(RunState.PROBLEM, ScreenRules.runState(true, "$models | camera error: x", "camera", sawFrame = true))
        // a start the system refused stops the service: the pill says why it is not running
        assertEquals(RunState.PROBLEM, ScreenRules.runState(false, "could not start foreground service: x", "camera", false))
    }

    @Test
    fun aPortTheListenerCouldNotOpenOnlyStopsTheTcpSource() {
        val err = "tcp: could not listen on 8765 (Address already in use)"
        assertEquals(RunState.PROBLEM, ScreenRules.runState(true, "tcp only, listening on 8765, no token | $err", "tcp", false))
        assertEquals(RunState.RUNNING, ScreenRules.runState(true, "$models | tcp:8765 no token | $err", "camera", sawFrame = true))
        // the time limit stops the run; the status card says why
        assertEquals(RunState.STOPPED, ScreenRules.runState(false, "stopped: Android's time limit was reached", "video", false))
        // a clip whose name only looks like a state is still just the clip
        assertEquals(RunState.RUNNING, ScreenRules.runState(true, "$models | video stalled 2.mp4", "video", sawFrame = true))
    }

    @Test
    fun aClipNamedLikeAnErrorIsStillJustTheClip() {
        // the player's failures have a colon ("video error: ...", "video not found: ..."); a file name can hold any word
        for (clip in listOf("video error_case.mp4", "video not found_clip.mp4", "video finished_run.mp4",
            "video no video track.mp4", "video load failed.mp4")) {
            val line = "$models | $clip | battery: unrestricted"
            assertEquals(clip, RunState.RUNNING, ScreenRules.runState(true, line, "video", sawFrame = true))
            assertEquals(clip, null, ScreenRules.blockingPart(line, "video"))
            assertEquals(clip, RunHealth.WATCHING, RunHealth.notification(line, "video", "source: video", emptyList()).first)
            assertEquals(clip, StatusLine.Kind.NOW, StatusLine.kindOf(clip))
        }
        // the failures themselves still stop the run
        assertEquals(RunState.PROBLEM, ScreenRules.runState(true, "$models | video error: decoder died", "video", sawFrame = true))
        assertEquals(RunState.PROBLEM, ScreenRules.runState(true, "$models | video not found: /x/error.mp4", "video", false))
    }

    @Test
    fun thePictureNamesTheProblemAndWhatToDo() {
        assertEquals("Camera not allowed" to "Tap App info and allow the camera; detection then starts",
            ScreenRules.problemText("$models | battery: restricted | camera permission missing"))
        assertEquals("Camera error" to "camera error: CAMERA_IN_USE", ScreenRules.problemText("$models | camera error: CAMERA_IN_USE"))
        assertEquals("Clip not found" to "Choose another clip", ScreenRules.problemText("$models | video not found: /x/a.mp4"))
        assertEquals("Cannot play the clip" to "Choose another clip (no video track in a.mp4)",
            ScreenRules.problemText("$models | no video track in a.mp4"))
        // a file that is not a video (seen on the N10 with a 2.5 GB file of zeros)
        assertEquals("Cannot play the clip" to "Choose another clip (Failed to instantiate extractor)",
            ScreenRules.problemText("$models | video error: Failed to instantiate extractor. | battery: unrestricted"))
        assertEquals("Models did not load", ScreenRules.problemText("init failed: out of memory").first)
        assertEquals("TCP port not open" to "could not listen on 8765 (in use)",
            ScreenRules.problemText("tcp only, listening on 8765, no token | tcp: could not listen on 8765 (in use)"))
        assertEquals("Could not start", ScreenRules.problemText("could not start foreground service: x").first)
        // the part that stops detection wins over an earlier alert such as a core model left out
        assertEquals("Camera not allowed", ScreenRules.problemText("hazard: missing | coco: x | camera permission missing").first)
        assertEquals("Not detecting" to "See Status", ScreenRules.problemText(models))
    }

    @Test
    fun countsAreExpectedOnceTheRunLooksForHazards() {
        assertTrue(ScreenRules.counting(RunState.RUNNING))
        assertTrue(ScreenRules.counting(RunState.LISTENING))
        assertTrue(ScreenRules.counting(RunState.STALLED))
        assertTrue(ScreenRules.counting(RunState.FINISHED))
        assertFalse(ScreenRules.counting(RunState.STARTING))
        assertFalse(ScreenRules.counting(RunState.PROBLEM))
        assertFalse(ScreenRules.counting(RunState.STOPPED))
    }

    @Test
    fun aCameraAllowedInAppInfoStartsTheRunAgain() {
        val refused = "$models | camera permission missing"
        assertTrue(ScreenRules.restartForCamera(running = true, status = refused, source = "camera", granted = true, requested = null))
        // still refused, stopped, or some other source: nothing to do
        assertFalse(ScreenRules.restartForCamera(true, refused, "camera", granted = false, requested = null))
        assertFalse(ScreenRules.restartForCamera(false, refused, "camera", granted = true, requested = null))
        assertFalse(ScreenRules.restartForCamera(true, refused, "video", granted = true, requested = null))
        assertFalse(ScreenRules.restartForCamera(true, "$models | battery: unrestricted", "camera", granted = true, requested = null))
    }

    @Test
    fun aCameraAllowedAtThePromptStartsTheRunOnce() {
        // the prompt's answer comes before onResume and has already asked for a start, which the service has not
        // picked up yet: the screen does not ask again (that loaded the models twice and left an empty drive log)
        val refused = "$models | camera permission missing"
        assertFalse(ScreenRules.restartForCamera(true, refused, "camera", granted = true, requested = dry))
        // once the service has started it (requested back to null) and still reports the camera refused, it may
        assertTrue(ScreenRules.restartForCamera(true, refused, "camera", granted = true, requested = null))
    }

    @Test
    fun turningDryRunOffAsksFirst() {
        assertEquals(ToggleStep.ASK_LIVE, ScreenRules.toggleStep("dry_run", on = false, stored = true))
        // back to dry run is one tap
        assertEquals(ToggleStep.WRITE, ScreenRules.toggleStep("dry_run", on = true, stored = false))
    }

    @Test
    fun aSwitchThatMatchesTheSavedValueWritesNothing() {
        // e.g. the switch put back on while the go-live question is open, or turned off after the answer was saved
        assertEquals(ToggleStep.NONE, ScreenRules.toggleStep("dry_run", on = true, stored = true))
        assertEquals(ToggleStep.NONE, ScreenRules.toggleStep("dry_run", on = false, stored = false))
        assertEquals(ToggleStep.NONE, ScreenRules.toggleStep("loop", on = true, stored = true))
    }

    @Test
    fun otherSwitchesWriteStraightAway() {
        assertEquals(ToggleStep.WRITE, ScreenRules.toggleStep("loop", on = false, stored = true))
        assertEquals(ToggleStep.WRITE, ScreenRules.toggleStep("rect_input", on = true, stored = false))
    }
}
