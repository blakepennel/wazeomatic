package com.wazeomatic.detector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceProfilesTest {
    @Test
    fun theDefaultsAreTheStandardProfile() {
        assertSame(DeviceProfiles.STANDARD, DeviceProfiles.current(Settings()))
    }

    @Test
    fun pixelProfileSetsOnlyItsSpeedSettings() {
        val before = Settings(source = "video", video = "a.mp4", dryRun = true, confThreshold = 0.5f)
        val after = DeviceProfiles.PIXEL_9_PRO.applyTo(before)
        assertEquals(12f, after.maxFps)
        assertEquals(6, after.vehicleCrops)
        assertTrue(after.realtime)
        // everything else, thresholds and dry run included, is left as it was
        assertEquals(before.copy(maxFps = 12f, vehicleCrops = 6, realtime = true), after)
        assertSame(DeviceProfiles.PIXEL_9_PRO, DeviceProfiles.current(after))
    }

    @Test
    fun standardUndoesThePixelProfile() {
        val pixel = DeviceProfiles.PIXEL_9_PRO.applyTo(Settings())
        assertEquals(Settings(), DeviceProfiles.STANDARD.applyTo(pixel))
    }

    @Test
    fun aChangedSpeedSettingIsCustom() {
        val s = DeviceProfiles.PIXEL_9_PRO.applyTo(Settings()).copy(maxFps = 10f)
        assertNull(DeviceProfiles.current(s))
        assertFalse(DeviceProfiles.PIXEL_9_PRO.matches(s))
    }

    @Test
    fun profilesStayInsideTheSliderRanges() {
        val fps = SettingsSpec.ALL.first { it.key == "max_fps" } as SettingSpec.Range
        val crops = SettingsSpec.ALL.first { it.key == "vehicle_crops" } as SettingSpec.Range
        for (p in DeviceProfiles.ALL) {
            assertEquals(p.maxFps, fps.snap(p.maxFps))
            assertEquals(p.vehicleCrops.toFloat(), crops.snap(p.vehicleCrops.toFloat()))
        }
    }

    @Test
    fun profilesAreFoundById() {
        assertSame(DeviceProfiles.PIXEL_9_PRO, DeviceProfiles.byId("pixel9pro"))
        assertNull(DeviceProfiles.byId(""))
        assertNull(DeviceProfiles.byId("pixel"))
    }
}
