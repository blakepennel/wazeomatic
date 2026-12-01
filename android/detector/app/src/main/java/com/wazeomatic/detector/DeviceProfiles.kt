package com.wazeomatic.detector

import android.content.Context

/**
 * Settings sized for one kind of phone. A profile only sets a few existing settings (no new key is stored), so the
 * settings screen shows the profile whose values match the saved ones, or "Custom" once one of them is changed.
 *
 * Only speed settings are in a profile: thresholds, floors and models stay the evaluated defaults on every phone.
 */
object DeviceProfiles {
    class Profile(
        val id: String,
        val label: String,
        val help: String,
        val maxFps: Float,
        val vehicleCrops: Int,
        val realtime: Boolean,
    ) {
        fun applyTo(s: Settings): Settings = s.copy(maxFps = maxFps, vehicleCrops = vehicleCrops, realtime = realtime)

        fun matches(s: Settings): Boolean = s.maxFps == maxFps && s.vehicleCrops == vehicleCrops && s.realtime == realtime
    }

    private val defaults = Settings()

    val STANDARD = Profile(
        "standard", "Standard",
        "The shipped defaults, sized for a slow phone (the OnePlus Nord N10 test phone): " +
            "up to ${defaults.maxFps.toInt()} frames a second, clips run every Nth frame for repeatable tests.",
        defaults.maxFps, defaults.vehicleCrops, defaults.realtime,
    )

    /**
     * Tensor G4: about 2.5 times the N10's CPU (docs/model-research.md), so twice the frame rate with room for Waze
     * and for the phone heating up, more vehicles checked for police livery per frame, and clips played at real speed
     * like a camera. Its memory (16 GB, about 10.5 GB free) is no limit: the models use well under 1 GB.
     */
    val PIXEL_9_PRO = Profile(
        "pixel9pro", "Pixel 9 Pro",
        "Up to 12 frames a second, 6 vehicles checked for police per frame, clips played at real speed like a camera.",
        12f, 6, true,
    )

    val ALL = listOf(STANDARD, PIXEL_9_PRO)

    fun byId(id: String?): Profile? = ALL.firstOrNull { it.id == id }

    /** The profile the saved settings match, or null ("Custom"). */
    fun current(s: Settings): Profile? = ALL.firstOrNull { it.matches(s) }

    private const val PREFS = "device_profile"

    /**
     * On the first start of a build made with -PdeviceProfile, switches the saved settings to that profile once;
     * later changes on the settings screen are kept.
     */
    fun applyBuildDefault(ctx: Context) {
        val profile = byId(BuildConfig.DEVICE_PROFILE) ?: return
        val prefs = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        if (prefs.getBoolean("applied", false)) return
        profile.applyTo(Settings.load(ctx)).save(ctx)
        prefs.edit().putBoolean("applied", true).apply()
    }
}
