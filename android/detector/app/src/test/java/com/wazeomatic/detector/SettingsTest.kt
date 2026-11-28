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
    fun theVersionKeyIsNotALaunchKey() {
        assertTrue(Settings.SETTINGS_VERSION >= 1)
        assertFalse(Settings.VERSION_KEY in Settings.KNOWN_KEYS)
    }
}
