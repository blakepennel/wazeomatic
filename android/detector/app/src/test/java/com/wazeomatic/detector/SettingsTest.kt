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
    fun theVersionKeyIsNotALaunchKey() {
        assertTrue(Settings.SETTINGS_VERSION >= 1)
        assertFalse(Settings.VERSION_KEY in Settings.KNOWN_KEYS)
    }
}
