package com.wazeomatic.detector

import android.content.Intent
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
