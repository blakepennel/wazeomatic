package com.wazeomatic.detector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SettingsTest {
    /** What an older build stored: every key, the listener on (its default then). */
    private val oldStore = mapOf("source" to "camera", "tcp" to true, "tcp_port" to 8765, "dry_run" to true)

    @Test
    fun upgradeFromBeforeTheVersionKeyDropsTheStoredListener() {
        assertEquals(setOf("tcp"), Settings.migrate(oldStore, 0))
        assertFalse("the new default is off", Settings().tcpEnabled)
    }

    @Test
    fun aStoreWithoutTheKeyHasNothingToDrop() {
        assertTrue(Settings.migrate(emptyMap<String, Any?>(), 0).isEmpty())
        assertTrue(Settings.migrate(oldStore - "tcp", 0).isEmpty())
    }

    @Test
    fun aCurrentStoreKeepsTheListenerTheUserSwitchedOn() {
        assertTrue(Settings.migrate(oldStore, Settings.SETTINGS_VERSION).isEmpty())
        assertTrue("a newer build's store is left alone", Settings.migrate(oldStore, Settings.SETTINGS_VERSION + 1).isEmpty())
    }

    @Test
    fun aTokenExtraTheSettingsScreenWouldRefuseKeepsTheOldToken() {
        // --es tcp_token goes through the same rule as the screen; twin of test_token_rule_matches_the_app
        val old = "pi-hotspot-2026"
        assertEquals(old, Settings.acceptedToken("short", old))
        assertEquals(old, Settings.acceptedToken("has a space", old))
        assertEquals(old, Settings.acceptedToken("tab\tinside1", old))
        assertEquals("new-token-1", Settings.acceptedToken("  new-token-1 ", old))
        assertEquals("an empty extra turns the token off", "", Settings.acceptedToken("", old))
        assertEquals("", Settings.acceptedToken("   ", old))
        val ui = SettingsSpec.ALL.first { it.key == "tcp_token" } as SettingSpec.Text
        for (s in listOf("", "short", "has a space", "12345678", "pi-hotspot-2026")) {
            assertEquals(s, ui.validate(s), Settings.tokenError(s))
        }
    }

    @Test
    fun aPinIntervalThatIsNotAFiniteNumberKeepsTheOldOne() {
        // --ef waze_pins_s NaN would get past coerceIn and run the screenshot loop with no pause; the desktop's
        // --waze-pins refuses such a value (test_waze_pin_interval_limits_match_the_phone)
        assertEquals(3f, Settings.acceptedPinsS(Float.NaN, 3f), 0f)
        assertEquals(3f, Settings.acceptedPinsS(Float.POSITIVE_INFINITY, 3f), 0f)
        assertEquals(3f, Settings.acceptedPinsS(Float.NEGATIVE_INFINITY, 3f), 0f)
        assertEquals(60f, Settings.acceptedPinsS(120f, 3f), 0f)
        assertEquals(0f, Settings.acceptedPinsS(-1f, 3f), 0f)
        assertEquals(5f, Settings.acceptedPinsS(5f, 3f), 0f)
        assertEquals("0 turns the screenshots off", 0f, Settings.acceptedPinsS(0f, 3f), 0f)
    }

    @Test
    fun aLaunchWithABadTokenIsRefusedAsAWhole() {
        // fail closed: on a fresh install the old token is "", so keeping it would leave the listener open
        // to any sender; the desktop listener refuses to start instead (test_token_rule_matches_the_app)
        assertTrue(Settings.launchRefusal("pi-1234")!!.startsWith("tcp_token refused (at least 8 characters)"))
        assertTrue(Settings.launchRefusal("has a space")!!.startsWith("tcp_token refused (no spaces)"))
        assertEquals("no tcp_token extra", null, Settings.launchRefusal(null))
        assertEquals("an empty extra turns the token off", null, Settings.launchRefusal(""))
        assertEquals(null, Settings.launchRefusal("  pi-hotspot-2026 "))
    }

    @Test
    fun theVersionKeyIsNotALaunchKey() {
        assertTrue(Settings.SETTINGS_VERSION >= 1)
        assertFalse(Settings.VERSION_KEY in Settings.KNOWN_KEYS)
    }

    /** What a version 1 build stored with the Car on shoulder rule switched on. */
    private val v1Store = mapOf("source" to "camera", "tcp" to true, "shoulder_cars" to true,
        "shoulder_camera_speed" to false, "police_stopped_only" to true)

    @Test
    fun upgradeFromVersionOneDropsTheOldShoulderSettings() {
        // the old rule's switch must not switch on the rule that came back under the same key
        assertEquals(2, Settings.SETTINGS_VERSION)
        assertEquals(setOf("shoulder_cars", "shoulder_camera_speed"), Settings.migrate(v1Store, 1))
        assertEquals("a listener switched on under version 1 stays", true, v1Store["tcp"])
        assertEquals(setOf("tcp", "shoulder_cars", "shoulder_camera_speed"), Settings.migrate(v1Store, 0))
        assertTrue(Settings.migrate(v1Store - Settings.V1_DROPPED_KEYS, 1).isEmpty())
        assertTrue("a version 2 store keeps the new switch", Settings.migrate(v1Store, 2).isEmpty())
    }

    @Test
    fun carOnShoulderIsOffByDefaultLikeTheCommandLine() {
        assertFalse(Settings().shoulderCars)
        assertFalse(Settings().sceneConfigOrNull()!!.shoulderCars)
        assertTrue(Settings(shoulderCars = true).sceneConfigOrNull()!!.shoulderCars)
        assertTrue("shoulder_cars" in Settings.KNOWN_KEYS)
        assertTrue(SettingsSpec.ALL.any { it.key == "shoulder_cars" })
    }

    @Test
    fun removedKeysAreNoLongerSettings() {
        for (k in Settings.REMOVED_KEYS) {
            assertFalse(k, k in Settings.KNOWN_KEYS)
            assertFalse(k, SettingsSpec.ALL.any { it.key == k })
        }
    }
}
