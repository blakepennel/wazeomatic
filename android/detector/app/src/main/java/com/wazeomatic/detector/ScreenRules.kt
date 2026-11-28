package com.wazeomatic.detector

import android.content.Intent

/**
 * The small decisions of the main screen, the settings screen and the service, kept free of views so the JVM tests
 * can check them (ScreenRulesTest).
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
