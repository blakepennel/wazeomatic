package com.wazeomatic.detector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Same cases as tests/test_light_guard.py. */
class LightGuardTest {
    private var now = 1000.0
    private val status = "Dark: pothole, crash, signal, traffic reports paused"

    /** A frame of one colour, as the pixel reader the pipeline passes (ARGB). */
    private fun solid(r: Int, g: Int, b: Int): (Int, Int) -> Int = { _, _ -> (0xFF shl 24) or (r shl 16) or (g shl 8) or b }

    /** Feed a constant level from t0 to t1 (exclusive); returns the state after each frame. */
    private fun feed(g: LightGuard, t0: Double, t1: Double, level: Double, fps: Double = 10.0): List<Boolean> {
        val out = ArrayList<Boolean>()
        var t = t0
        while (t < t1 - 1e-9) {
            out.add(g.updateLevel(t, level))
            t += 1.0 / fps
        }
        return out
    }

    @Test
    fun gridPointsAreTheCellCentresOfTheUpperRegion() {
        val d = LightGuard()
        val (xs, ys) = LightGuard.gridPoints(1280, 720, d.region, d.gridX, d.gridY)
        assertEquals(32, xs.size)
        assertEquals(12, ys.size)
        assertEquals(listOf(20, 60, 100), xs.take(3))
        assertEquals(listOf(1220, 1260), xs.takeLast(2))
        assertEquals(listOf(13, 40, 67), ys.take(3))
        assertEquals(listOf(283, 310), ys.takeLast(2))
        val (tx, ty) = LightGuard.gridPoints(7, 5, d.region, d.gridX, d.gridY)
        assertTrue(tx.all { it in 0..6 } && ty.all { it in 0..4 })
    }

    @Test
    fun lightLevelReadsTheUpperPartNotTheRoad() {
        val g = LightGuard()
        assertEquals(0.299 * 30 + 0.587 * 20 + 0.114 * 10, g.lightLevel(1280, 720, solid(30, 20, 10)), 1e-9)
        // road lit by the headlights leaves the level alone
        val sky = solid(30, 20, 10)
        assertEquals(21.85, g.lightLevel(1280, 720) { x, y -> if (y >= (0.45 * 720).toInt()) -1 else sky(x, y) }, 1e-9)
        // an even number of samples: like numpy, the median of half 0 and half 100 is their mean
        assertEquals(50.0, g.lightLevel(1280, 720) { x, _ -> if (x < 640) 0xFF000000.toInt() else solid(100, 100, 100)(0, 0) }, 1e-9)
    }

    @Test
    fun firstFrameSetsTheStateAtOnce() {
        val night = LightGuard()
        assertTrue(night.update(0.0, 64, 36, solid(5, 5, 5)))
        assertEquals(status, night.status())
        val day = LightGuard()
        assertFalse(day.updateLevel(0.0, day.lightAbove + 40))
        assertNull(day.status())
        assertEquals(0, night.changes + day.changes)
    }

    @Test
    fun levelsBetweenTheThresholdsNeverSwitch() {
        val g = LightGuard()
        val mid = (g.darkBelow + g.lightAbove) / 2
        g.updateLevel(0.0, g.lightAbove + 40)
        assertTrue(feed(g, 0.1, 120.0, mid).none { it })
        val g2 = LightGuard()
        g2.updateLevel(0.0, g2.darkBelow - 30)
        assertTrue(feed(g2, 0.1, 120.0, mid).all { it })
        assertEquals(0, g.changes + g2.changes)
    }

    @Test
    fun flickerAroundTheThresholdDoesNotFlipTheState() {
        val g = LightGuard()
        val mid = (g.darkBelow + g.lightAbove) / 2
        g.updateLevel(0.0, g.lightAbove + 40)
        var t = 0.1
        for (i in 0 until 1200) {
            g.updateLevel(t, if (i % 2 == 1) mid - 25 else mid + 25)
            t += 0.1
        }
        assertEquals(0, g.changes)
        assertFalse(g.dark)
    }

    @Test
    fun aShortTunnelDoesNotSwitchAndALongDarkStretchSwitchesOnce() {
        val g = LightGuard(darkBelow = 50.0, lightAbove = 65.0, smoothS = 2.0, holdS = 3.0)
        g.updateLevel(0.0, 120.0)
        feed(g, 0.1, 10.0, 120.0)
        assertTrue(feed(g, 10.0, 14.0, 15.0).none { it })           // a 4 s tunnel
        feed(g, 14.0, 30.0, 120.0)
        assertEquals(0, g.changes)
        val states = feed(g, 30.0, 45.0, 15.0)                      // dusk falls for good
        assertFalse(states.first())
        assertTrue(states.last())
        assertEquals(1, g.changes)
        // level under 50 after ~2.2 s, then the 3 s hold: dark from about 5.2 s, never before 5 s
        val first = 30.0 + states.indexOf(true) / 10.0
        assertTrue("dark at $first", first in 35.0..36.0)
        val back = feed(g, 45.0, 60.0, 120.0)
        assertTrue(back.first())
        assertFalse(back.last())
        assertEquals(2, g.changes)
    }

    @Test
    fun heldReasonNamesDarkOnlyForTheListedTypes() {
        val only = setOf("HAZARD_ON_ROAD_CONSTRUCTION")
        val day = LightGuard(darkHazards = only)
        day.updateLevel(0.0, 120.0)
        assertNull(day.heldReason("HAZARD_ON_ROAD_CONSTRUCTION"))
        val g = LightGuard(darkHazards = only)
        g.updateLevel(0.0, 5.0)
        assertEquals("dark", g.heldReason("HAZARD_ON_ROAD_CONSTRUCTION"))
        assertNull(g.heldReason("POLICE"))
        assertEquals("Dark: construction reports paused", g.status())
        val nothing = LightGuard(darkHazards = emptySet())
        nothing.updateLevel(0.0, 5.0)
        assertTrue(nothing.dark)
        assertNull(nothing.status())                                  // nothing held, nothing to say
    }

    @Test
    fun theDefaultListHoldsPotholesAndNotWorkZones() {
        val g = LightGuard()
        g.updateLevel(0.0, 5.0)
        for (t in listOf("HAZARD_ON_ROAD_POTHOLE", "CRASH", "HAZARD_ON_ROAD_TRAFFIC_LIGHT", "TRAFFIC_STANDSTILL")) {
            assertEquals(t, "dark", g.heldReason(t))
        }
        // Car on shoulder: no rule on the phone reports it any more, and events over TCP are never held
        for (t in listOf("HAZARD_ON_ROAD_CONSTRUCTION", "HAZARD_ON_ROAD_OBJECT", "BLOCKED_LANE_LEFT",
                "HAZARD_SHOULDER_ANIMALS", "POLICE", "WEATHER_FOG", "HAZARD_SHOULDER_CAR_STOPPED")) {
            assertNull(t, g.heldReason(t))
        }
        // one name per kind of report, in list order; an unnamed type falls back to its lower-case name
        assertEquals(status, LightGuard.statusText(LightGuard.DEFAULT_DARK_HAZARDS))
        assertEquals("Dark: weather_fog, crash reports paused", LightGuard.statusText(listOf("WEATHER_FOG", "CRASH")))
    }

    private val pothole = Detection("pothole", 0.9f, BBox(0.5f, 0.6f, 0.05f, 0.08f))

    private fun run(m: ReportManager, frames: Int, det: Detection): List<HazardEvent> {
        val out = ArrayList<HazardEvent>()
        repeat(frames) { now += 0.1; out += m.update(listOf(det)) }
        return out
    }

    @Test
    fun reportManagerHoldsADarkTypeAndCountsItOncePerCooldown() {
        val g = LightGuard()
        g.updateLevel(0.0, 5.0)
        val m = ReportManager(ReportConfig(globalCooldownS = 0.0), "phone", guard = g) { now }
        assertEquals(mapOf("cooldown" to 0, "waze" to 0, "dark" to 0), m.heldBackByReason)
        assertTrue(run(m, 10, pothole).isEmpty())
        assertEquals(mapOf("cooldown" to 0, "waze" to 0, "dark" to 1), m.heldBackByReason)
        now += 61.0                                                   // past the 60 s cooldown of the type
        assertTrue(run(m, 5, pothole).isEmpty())
        assertEquals(2, m.heldBackByReason["dark"])
        // light again: the dark hits are gone, so the pothole needs three fresh ones
        feed(g, 0.1, 10.0, 200.0)
        assertFalse(g.dark)
        assertTrue(m.update(listOf(pothole)).isEmpty())
        assertTrue(m.update(listOf(pothole)).isEmpty())
        assertEquals(listOf("HAZARD_ON_ROAD_POTHOLE"), m.update(listOf(pothole)).map { it.hazardType })
    }

    @Test
    fun reportManagerStillReportsATypeTheGuardDoesNotHold() {
        val g = LightGuard()
        g.updateLevel(0.0, 5.0)
        val m = ReportManager(ReportConfig(globalCooldownS = 0.0), "phone", guard = g) { now }
        val cone = Detection("cone", 0.9f, BBox(0.5f, 0.6f, 0.05f, 0.08f))
        assertEquals(listOf("HAZARD_ON_ROAD_CONSTRUCTION"), run(m, 3, cone).map { it.hazardType })
        assertEquals(0, m.heldBackByReason["dark"])
    }

    @Test
    fun tcpEventsAreNotHeldInTheDark() {
        // the guard reads the phone camera's light; an event from the Pi (ReportManager.admit) comes with its own
        val g = LightGuard()
        g.updateLevel(0.0, 5.0)
        val m = ReportManager(ReportConfig(globalCooldownS = 0.0), "phone", guard = g) { now }
        assertTrue(run(m, 3, pothole).isEmpty())                       // the phone's own pothole: held, dark
        assertEquals(listOf(LightGuard.DARK), m.lastHeldBack.map { it.reason })
        val pi = HazardEvent("HAZARD_ON_ROAD_POTHOLE", 0.8, source = "pi", ts = 5.0)
        assertEquals(Admit.SENT, m.admit(pi))
        assertTrue(m.lastHeldBack.isEmpty())
        assertEquals(mapOf("cooldown" to 0, "waze" to 0, "dark" to 1), m.heldBackByReason)
    }

    @Test
    fun aGuardThatHasSeenNoFrameHoldsNothing() {
        // the TCP events only source runs no camera and no Pipeline: its ReportManager has no guard, and a guard no
        // frame has reached is not dark
        val g = LightGuard()
        assertNull(g.level); assertFalse(g.dark); assertNull(g.status())
        assertTrue(LightGuard.DEFAULT_DARK_HAZARDS.all { g.heldReason(it) == null })
        assertNull(Pipeline.newReportManager(Settings()).guard)
        assertTrue(Pipeline.newReportManager(Settings(), g).guard === g)
    }

    @Test
    fun noGuardKeepsTheTwoReasons() {
        assertEquals(mapOf("cooldown" to 0, "waze" to 0), ReportManager(ReportConfig(), "phone") { now }.heldBackByReason)
    }

    @Test
    fun theSettingIsOnByDefault() {
        assertTrue(Settings().lightGuard)
        assertTrue("light_guard" in Settings.KNOWN_KEYS)
    }
}
