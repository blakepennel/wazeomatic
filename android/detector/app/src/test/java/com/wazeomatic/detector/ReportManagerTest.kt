package com.wazeomatic.detector

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ReportManagerTest {
    private var now = 1000.0
    private fun rm(cfg: ReportConfig = ReportConfig()) = ReportManager(cfg, "phone") { now }

    private fun det(label: String, conf: Float = 0.8f, bbox: BBox = BBox(0.5f, 0.5f, 0.1f, 0.1f)) =
        Detection(label, conf, bbox, "coco")

    @Test
    fun needsThreeHitsInWindow() {
        val m = rm()
        assertTrue(m.update(listOf(det("dog"))).isEmpty())
        assertTrue(m.update(emptyList()).isEmpty())
        assertTrue(m.update(listOf(det("dog"))).isEmpty())
        val ev = m.update(listOf(det("dog", 0.9f)))
        assertEquals(1, ev.size)
        assertEquals("HAZARD_SHOULDER_ANIMALS", ev[0].hazardType)
        assertEquals(0.9, ev[0].confidence, 1e-6)
        assertEquals("dog", ev[0].label)
        assertEquals(4, ev[0].frameIndex)
        assertEquals("phone", ev[0].source)
    }

    @Test
    fun hitsOutsideWindowAreForgotten() {
        val m = rm()
        m.update(listOf(det("dog")), frameIndex = 1)
        m.update(listOf(det("dog")), frameIndex = 2)
        // frame 12: hits at 1 and 2 are older than the 10-frame window
        assertTrue(m.update(listOf(det("dog")), frameIndex = 12).isEmpty())
        assertTrue(m.update(listOf(det("dog")), frameIndex = 13).isEmpty())
        assertEquals(1, m.update(listOf(det("dog")), frameIndex = 14).size)
    }

    @Test
    fun lowConfidenceAndUnmappedLabelsIgnored() {
        val m = rm()
        repeat(10) { assertTrue(m.update(listOf(det("dog", 0.39f), det("person", 0.99f), det("car", 0.99f))).isEmpty()) }
    }

    @Test
    fun perTypeCooldown() {
        val m = rm()
        repeat(3) { m.update(listOf(det("dog"))) }
        now += 10
        repeat(20) { assertTrue(m.update(listOf(det("dog"))).isEmpty()) }
        now += 51 // 61 s after the first event
        var got = 0
        repeat(3) { got += m.update(listOf(det("dog"))).size }
        assertEquals(1, got)
    }

    @Test
    fun firstEventEmittedAfterThirdFrame() {
        val m = rm()
        val out = (1..3).flatMap { m.update(listOf(det("dog"))) }
        assertEquals(1, out.size)
    }

    @Test
    fun defaultGlobalCooldownMatchesTheMacroAndCountsWhatItHoldsBack() {
        assertEquals(60.0, ReportConfig().globalCooldownS, 0.0)   // the macro: one report a minute in total
        val m = rm(ReportConfig(minHits = 1))
        assertEquals(1, m.update(listOf(det("pothole", 0.7f))).size)
        repeat(5) { assertTrue(m.update(listOf(det("cone", 0.7f))).isEmpty()) }
        assertEquals(1, m.heldBack)                               // once, not once per frame
        now += 61
        assertEquals(1, m.update(listOf(det("cone", 0.7f))).size)
        assertEquals(1, m.heldBack)
    }

    @Test
    fun globalCooldownBetweenDifferentTypes() {
        val m = rm(ReportConfig(globalCooldownS = 5.0))
        val out = (1..3).flatMap { m.update(listOf(det("dog"), det("pothole", 0.7f))) }
        // both qualify on frame 3, but only one event per 5 s globally
        assertEquals(1, out.size)
        assertEquals("HAZARD_SHOULDER_ANIMALS", out[0].hazardType)
        now += 2
        assertTrue(m.update(listOf(det("pothole", 0.7f))).isEmpty())
        now += 3.5
        val later = m.update(listOf(det("pothole", 0.7f)))
        assertEquals(listOf("HAZARD_ON_ROAD_POTHOLE"), later.map { it.hazardType })
    }

    @Test
    fun typesTakeTurnsForTheGlobalCooldown() {
        // a work zone that qualifies every minute must not hold back a pothole (or a police car) for good
        val m = rm(ReportConfig(minHits = 1))
        assertEquals(listOf("HAZARD_ON_ROAD_CONSTRUCTION"), m.update(listOf(det("cone", 0.7f))).map { it.hazardType })
        repeat(3) { assertTrue(m.update(listOf(det("cone", 0.7f), det("pothole", 0.7f))).isEmpty()) }
        now += 61
        assertEquals(listOf("HAZARD_ON_ROAD_POTHOLE"), m.update(listOf(det("cone", 0.7f), det("pothole", 0.7f))).map { it.hazardType })
        now += 61
        assertEquals(listOf("HAZARD_ON_ROAD_CONSTRUCTION"), m.update(listOf(det("cone", 0.7f), det("pothole", 0.7f))).map { it.hazardType })
    }

    @Test
    fun customCooldownSetting() {
        val m = rm(ReportConfig(cooldownS = 1.0, globalCooldownS = 0.0))
        assertEquals(1, (1..3).flatMap { m.update(listOf(det("dog"))) }.size)
        now += 1.5
        assertEquals(1, (1..3).flatMap { m.update(listOf(det("dog"))) }.size)
    }

    @Test
    fun aVehicleAloneIsNeverReported() {
        val box = BBox(0.8f, 0.66f, 0.09f, 0.11f)
        val m = rm(ReportConfig(globalCooldownS = 0.0, minHits = 1))
        assertTrue((1..5).flatMap { m.update(listOf(det("car", 0.9f, box), det("truck", 0.9f, box))) }.isEmpty())
        // a vehicle becomes Car on shoulder only through ShoulderCars, whose label is the one mapped
        assertEquals(listOf("HAZARD_SHOULDER_CAR_STOPPED"),
            m.update(listOf(Detection("scene_car_on_shoulder", 0.8f, box, "scene"))).map { it.hazardType })
    }

    @Test
    fun eventJsonMatchesSchemaShape() {
        val ev = HazardEvent("HAZARD_ON_ROAD_POTHOLE", 0.873, "phone", 1762345678.25, 42, BBox(0.5f, 0.25f, 0.1f, 0.2f), "pothole")
        val json = ev.toJson()
        assertTrue(json.startsWith("{\"hazard_type\":\"HAZARD_ON_ROAD_POTHOLE\",\"confidence\":0.873,\"source\":\"phone\",\"ts\":1762345678.25,"))
        val o = JSONObject(json)
        assertEquals("Hazard", o.getString("waze_category"))
        assertEquals("Pothole", o.getString("waze_subcategory"))
        assertTrue(o.isNull("lat"))
        assertEquals(1, o.getInt("schema"))
        val back = HazardEvent.fromJson(json)
        assertEquals(ev, back)

        val extras = ev.intentExtras()
        assertEquals("0.873", extras["confidence"])
        assertEquals("1762345678.250", extras["ts"])
        assertEquals(listOf("hazard_type", "confidence", "ts", "source", "waze_category", "waze_subcategory"), extras.keys.toList())
    }

    @Test
    fun parsesPythonJsonLine() {
        // what HazardEvent.to_json() in schema.py produces
        val line = "{\"hazard_type\":\"POLICE\",\"confidence\":0.61,\"source\":\"pi\",\"ts\":1762345678.123," +
            "\"frame_index\":null,\"bbox\":null,\"label\":null,\"lat\":null,\"lon\":null,\"schema\":1," +
            "\"waze_category\":\"Police\",\"waze_subcategory\":\"\"}"
        val ev = HazardEvent.fromJson(line)
        assertEquals("POLICE", ev.hazardType)
        assertEquals("pi", ev.source)
        assertNull(ev.bbox)
        assertEquals("", ev.intentExtras()["waze_subcategory"])
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsUnknownHazard() {
        HazardEvent.fromJson("{\"hazard_type\":\"NOPE\",\"confidence\":0.5}")
    }

    @Test
    fun hoodZoneIgnored() {
        val m = rm(ReportConfig(minHits = 1))
        // bottom edge at 0.93: inside the lowest 10 % of the frame (bonnet reflection)
        assertTrue(m.update(listOf(det("pothole", 0.9f, BBox(0.49f, 0.88f, 0.15f, 0.10f)))).isEmpty())
        assertEquals(1, m.update(listOf(det("pothole", 0.9f, BBox(0.49f, 0.80f, 0.15f, 0.10f)))).size)
        val off = rm(ReportConfig(minHits = 1, hoodFrac = 0f))
        assertEquals(1, off.update(listOf(det("pothole", 0.9f, BBox(0.49f, 0.88f, 0.15f, 0.10f)))).size)
    }

    @Test
    fun hoodZoneKeepsCloseVehicles() {
        // a police car beside us reaches the bottom edge of the frame: still a police car
        val m = rm(ReportConfig(minHits = 1, minHitsByHazard = emptyMap()))
        assertEquals(1, m.update(listOf(Detection("police_vehicle", 0.95f, BBox(0.7f, 0.78f, 0.4f, 0.43f), "vehicle"))).size)
        // a vehicle box wholly inside the hood zone is our own bonnet
        val m2 = rm(ReportConfig(minHits = 1))
        assertTrue(m2.update(listOf(Detection("police_vehicle", 0.95f, BBox(0.5f, 0.96f, 0.4f, 0.05f), "vehicle"))).isEmpty())
    }

    @Test
    fun dogOnAWalkIsNotAnAnimalOnTheRoad() {
        // Argoverse 3f9796e9: a man walking a dog on the pavement, person and dog at the same ground line
        val person = det("person", 0.9f, BBox(0.88f, 0.645f, 0.08f, 0.25f))
        val dog = det("dog", 0.75f, BBox(0.976f, 0.733f, 0.048f, 0.07f))
        val m = rm()
        repeat(5) { assertTrue(m.update(listOf(dog, person)).isEmpty()) }
        // the same dog alone, or a person far off on another ground line, is reported
        val alone = rm()
        assertEquals(listOf("HAZARD_SHOULDER_ANIMALS"), (1..3).flatMap { alone.update(listOf(dog)) }.map { it.hazardType })
        val far = det("person", 0.9f, BBox(0.3f, 0.45f, 0.03f, 0.09f))
        val other = rm()
        assertEquals(listOf("HAZARD_SHOULDER_ANIMALS"), (1..3).flatMap { other.update(listOf(dog, far)) }.map { it.hazardType })
    }

    @Test
    fun debrisMustLieOnTheRoad() {
        // Argoverse 2583a8ee: a vent on a building front; 5bc5e7b0: the trouser legs of a man crossing
        val vent = det("debris", 0.8f, BBox(0.93f, 0.21f, 0.1f, 0.09f))
        val legs = det("debris", 0.8f, BBox(0.48f, 0.82f, 0.05f, 0.05f))
        val walker = det("person", 0.9f, BBox(0.48f, 0.75f, 0.06f, 0.2f))
        val m = rm()
        repeat(5) { assertTrue(m.update(listOf(vent, legs, walker)).isEmpty()) }
        // the same box on the road with nobody standing in it is reported
        val clear = rm()
        assertEquals(listOf("HAZARD_ON_ROAD_OBJECT"), (1..3).flatMap { clear.update(listOf(legs)) }.map { it.hazardType })
    }

    @Test
    fun settingsPutTheRoadLineBelowTheHorizon() {
        assertEquals(0.35f, Settings().reportConfig().roadTop, 1e-6f)
        assertEquals(0.38f, Settings(cameraGeometry = "47.2,1.44,0.53").reportConfig().roadTop, 1e-6f)
    }

    @Test
    fun policeNeedsTwoHitsByDefault() {
        // same rule as DEFAULT_MIN_HITS_BY_HAZARD in report_manager.py
        assertEquals(mapOf("POLICE" to 2), ReportConfig().minHitsByHazard)
        val m = rm()
        val cop = Detection("police_vehicle", 0.9f, BBox(0.5f, 0.5f, 0.2f, 0.2f), "vehicle")
        assertTrue(m.update(listOf(cop, det("cone", 0.9f))).isEmpty())
        // the cone still needs its third hit
        assertEquals(listOf("POLICE"), m.update(listOf(cop, det("cone", 0.9f))).map { it.hazardType })
    }

    @Test
    fun barricadeOnAVanIsLivery() {
        val van = Detection("truck", 0.6f, BBox(0.26f, 0.52f, 0.19f, 0.26f), "coco")
        val chevrons = Detection("barricade", 0.6f, BBox(0.215f, 0.53f, 0.10f, 0.17f), "hazard")
        val m = rm(ReportConfig(minHits = 1))
        assertTrue(m.update(listOf(van, chevrons)).isEmpty())
        // the same barricade on its own, or only partly behind a car, is on the road
        assertEquals(1, m.update(listOf(chevrons)).size)
        val car = Detection("car", 0.6f, BBox(0.40f, 0.53f, 0.19f, 0.20f), "coco")
        assertEquals(1, rm(ReportConfig(minHits = 1)).update(listOf(car, chevrons)).size)
    }

    @Test
    fun trackingRejectsSpatiallyInconsistentHits() {
        val m = rm(ReportConfig(trackIou = 0.3f, globalCooldownS = 0.0))
        val spots = listOf(0.1f to 0.1f, 0.9f to 0.1f, 0.5f to 0.8f)
        var events = 0
        for ((i, s) in spots.withIndex()) {
            events += m.update(listOf(det("pothole", 0.9f, BBox(s.first, s.second, 0.08f, 0.08f))), frameIndex = i).size
            now += 0.1
        }
        assertEquals(0, events)
        // the untracked manager reports after three hits anywhere
        val plain = rm(ReportConfig(globalCooldownS = 0.0))
        var plainEvents = 0
        for ((i, s) in spots.withIndex()) {
            plainEvents += plain.update(listOf(det("pothole", 0.9f, BBox(s.first, s.second, 0.08f, 0.08f))), frameIndex = i).size
        }
        assertEquals(1, plainEvents)
    }

    @Test
    fun trackingAcceptsAnApproachingObject() {
        val m = rm(ReportConfig(trackIou = 0.3f, globalCooldownS = 0.0))
        val steps = listOf(0.55f to 0.05f, 0.60f to 0.06f, 0.66f to 0.075f)
        var ev: List<HazardEvent> = emptyList()
        for ((i, s) in steps.withIndex()) {
            ev = m.update(listOf(det("pothole", 0.8f, BBox(0.5f, s.first, s.second, s.second))), frameIndex = i)
            now += 0.1
        }
        assertEquals(1, ev.size)
        assertEquals("HAZARD_ON_ROAD_POTHOLE", ev[0].hazardType)
    }

    @Test
    fun trackingKeepsSeparateObjectsApart() {
        val m = rm(ReportConfig(trackIou = 0.3f, globalCooldownS = 0.0))
        for (i in 0 until 2) {
            assertTrue(m.update(listOf(det("cone", 0.8f, BBox(0.2f, 0.5f, 0.1f, 0.1f)),
                det("cone", 0.8f, BBox(0.8f, 0.5f, 0.1f, 0.1f))), frameIndex = i).isEmpty())
        }
        assertEquals(1, m.update(listOf(det("cone", 0.8f, BBox(0.21f, 0.5f, 0.1f, 0.1f))), frameIndex = 2).size)
    }

    @Test
    fun perLabelFloorOverridesMinConfidence() {
        val m = rm(ReportConfig(minConfidenceByLabel = mapOf("cone" to 0.9f), globalCooldownS = 0.0))
        for (i in 0 until 3) assertTrue(m.update(listOf(det("cone", 0.8f)), frameIndex = i).isEmpty())
        var ev: List<HazardEvent> = emptyList()
        for (i in 3 until 6) ev = m.update(listOf(det("construction_sign", 0.5f)), frameIndex = i)
        assertEquals(1, ev.size)
    }

    @Test
    fun perLabelFloorNeverLowersMinConfidence() {
        val m = rm(ReportConfig(minConfidence = 0.6f, minConfidenceByLabel = mapOf("pothole" to 0.45f), globalCooldownS = 0.0))
        for (i in 0 until 6) assertTrue(m.update(listOf(det("pothole", 0.5f)), frameIndex = i).isEmpty())
        var ev: List<HazardEvent> = emptyList()
        for (i in 6 until 9) ev = m.update(listOf(det("pothole", 0.65f)), frameIndex = i)
        assertEquals(1, ev.size)
    }

    // ------------------------------------------------------------ Waze check (test_waze_reader.py)

    @Test
    fun managerTurnsKnownReportIntoConfirmation() {
        now = 0.0
        val w = WazeAlerts(clock = { now })
        w.update(WazeScreen("com.waze", listOf(WazeAlert("POLICE", "Police · 0.2 mi", 320.0))))
        val m = ReportManager(ReportConfig(), "phone", waze = w) { now }
        val police = Detection("police_vehicle", 0.9f, BBox(0.6f, 0.5f, 0.1f, 0.1f), "vehicle")
        val events = ArrayList<HazardEvent>()
        for (i in 0 until 5) {
            now = i * 0.1
            events += m.update(listOf(police), frameIndex = i)
        }
        assertTrue(events.isEmpty())
        assertEquals(1, m.alreadyReported)
        assertEquals("POLICE", m.confirmations[0].waze.hazardType)
        assertEquals("POLICE", JSONObject(m.confirmations[0].toJson()).getJSONObject("waze").getString("hazard_type"))
        // no report went out, so a different hazard may still be sent straight away
        val cone = Detection("cone", 0.9f, BBox(0.5f, 0.5f, 0.05f, 0.1f))
        for (i in 5 until 9) {
            now = i * 0.1
            events += m.update(listOf(cone), frameIndex = i)
        }
        assertEquals(listOf("HAZARD_ON_ROAD_CONSTRUCTION"), events.map { it.hazardType })
    }

    @Test
    fun managerWithoutReaderReports() {
        now = 0.0
        val m = ReportManager(ReportConfig(), "phone") { now }
        val police = Detection("police_vehicle", 0.9f, BBox(0.6f, 0.5f, 0.1f, 0.1f), "vehicle")
        val events = ArrayList<HazardEvent>()
        for (i in 0 until 4) {
            now = i * 0.1
            events += m.update(listOf(police), frameIndex = i)
        }
        assertEquals(listOf("POLICE"), events.map { it.hazardType })
        assertEquals(0, m.alreadyReported)
    }

    private fun policeRun(m: ReportManager, start: Int = 0): List<HazardEvent> {
        val police = Detection("police_vehicle", 0.9f, BBox(0.6f, 0.5f, 0.1f, 0.1f), "vehicle")
        val events = ArrayList<HazardEvent>()
        for (i in start until start + 5) {
            now += 0.1
            events += m.update(listOf(police), frameIndex = i)
        }
        return events
    }

    @Test
    fun wazeSkipDistanceAndAgeAreSettings() {
        now = 0.0
        val w = WazeAlerts(clock = { now })
        w.update(WazeScreen("com.waze", listOf(WazeAlert("POLICE", "Police · 0.5 mi", 805.0))))
        val near = ReportManager(ReportConfig(wazeSkipM = 1000.0), "phone", waze = w) { now }
        assertTrue(policeRun(near).isEmpty())
        assertEquals(1, near.alreadyReported)
        val strict = ReportManager(ReportConfig(wazeSkipM = 500.0), "phone", waze = w) { now }
        assertEquals(listOf("POLICE"), policeRun(strict).map { it.hazardType })
        now = 200.0                                             // the card left the screen over three minutes ago
        val longMemory = ReportManager(ReportConfig(wazeSkipS = 300.0), "phone", waze = w) { now }
        assertTrue(policeRun(longMemory).isEmpty())
        val default = ReportManager(ReportConfig(), "phone", waze = w) { now }
        assertEquals(listOf("POLICE"), policeRun(default).map { it.hazardType })
    }

    @Test
    fun pinSkipIsASetting() {
        // twin of test_pin_skip_is_a_setting
        now = 0.0
        val w = WazeAlerts(clock = { now }, pinKeys = mapOf("police" to "POLICE"))
        w.updatePins(listOf(WazePin(300, 900, 46, "blue", 110, 200, 200, "police", null, null, 1.0)), 1080)
        val off = ReportManager(ReportConfig(), "phone", waze = w) { now }
        assertEquals(listOf("POLICE"), policeRun(off).map { it.hazardType })
        val on = ReportManager(ReportConfig(wazePinSkip = true), "phone", waze = w) { now }
        assertTrue(policeRun(on).isEmpty())
        assertEquals("pin", on.confirmations[0].waze.kind)
    }

    @Test
    fun stillTherePromptCoversWithoutADistance() {
        now = 0.0
        val w = WazeAlerts(clock = { now })
        w.update(WazeScreen("com.waze", WazeText.parseCards(listOf(listOf("Police reported ahead", "Are they still there?", "Not there")), 0.0)))
        val m = ReportManager(ReportConfig(wazeSkipM = 100.0), "phone", waze = w) { now }
        assertTrue(policeRun(m).isEmpty())
        assertEquals("still_there", m.confirmations[0].waze.kind)
    }

    @Test
    fun heldBackCountsByReason() {
        now = 0.0
        val w = WazeAlerts(clock = { now })
        w.update(WazeScreen("com.waze", listOf(WazeAlert("POLICE", "Police · 0.2 mi", 320.0))))
        val m = ReportManager(ReportConfig(), "phone", waze = w) { now }
        val events = ArrayList(policeRun(m))
        val cone = Detection("cone", 0.9f, BBox(0.5f, 0.5f, 0.05f, 0.1f))
        val pothole = Detection("pothole", 0.9f, BBox(0.5f, 0.6f, 0.05f, 0.05f))
        for (i in 10 until 14) { now += 0.1; events += m.update(listOf(cone), frameIndex = i) }
        for (i in 14 until 18) { now += 0.1; events += m.update(listOf(pothole), frameIndex = i) }
        assertEquals(listOf("HAZARD_ON_ROAD_CONSTRUCTION"), events.map { it.hazardType })
        assertEquals(mapOf("cooldown" to 1, "waze" to 1), m.heldBackByReason)
    }

    @Test
    fun cooldownByHazardOverridesThePerTypeCooldown() {
        assertEquals(900.0, ReportConfig().cooldownByHazard["TRAFFIC_HEAVY"]!!, 0.0)
        assertEquals(SCENE_COOLDOWNS, ReportConfig().cooldownByHazard)
        val m = rm(ReportConfig(globalCooldownS = 0.0))
        // whole-frame scene label: its box touches the bottom edge, the hood zone must not drop it
        val jam = Detection("scene_traffic_heavy", 0.9f, BBox(0.5f, 0.5f, 1f, 1f), "scene")
        assertEquals(1, (1..3).flatMap { m.update(listOf(jam)) }.size)
        now += 61   // past the 60 s default, still inside the 900 s of TRAFFIC_HEAVY
        assertTrue((1..5).flatMap { m.update(listOf(jam)) }.isEmpty())
        // a type without an override keeps the plain 60 s
        assertEquals(1, (1..3).flatMap { m.update(listOf(det("dog"))) }.size)
        now += 900
        assertEquals(listOf("TRAFFIC_HEAVY"), (1..3).flatMap { m.update(listOf(jam)) }.map { it.hazardType })
    }

    @Test
    fun hoodZoneStillAppliesToNonSceneModels() {
        val m = rm(ReportConfig(minHits = 1))
        val full = BBox(0.5f, 0.5f, 1f, 1f)
        assertTrue(m.update(listOf(Detection("scene_fog", 0.9f, full, "hazard"))).isEmpty())
        assertEquals(1, m.update(listOf(Detection("scene_fog", 0.9f, full, "scene"))).size)
    }

    @Test
    fun settingsShipTheReportManagerFloors() {
        // the app builds its ReportConfig from Settings: its default string must carry every shipped floor
        assertEquals(ReportConfig().minConfidenceByLabel, Settings().reportConfig().minConfidenceByLabel)
    }

    @Test
    fun defaultPotholeFloorIs055() {
        assertEquals(mapOf("pothole" to 0.55f, "police_vehicle" to 0.85f, "worker" to 0.6f, "debris" to 0.5f), ReportConfig().minConfidenceByLabel)
        val m = rm(ReportConfig(globalCooldownS = 0.0))
        for (i in 0 until 3) assertTrue(m.update(listOf(det("pothole", 0.52f)), frameIndex = i).isEmpty())  // above 0.40, under the floor
        var ev: List<HazardEvent> = emptyList()
        for (i in 3 until 6) ev = m.update(listOf(det("pothole", 0.56f)), frameIndex = i)
        assertEquals(1, ev.size)
    }

    // ------------------------------------------------------------ admit: events from the Pi (test_report_manager.py)

    private fun piEvent(hazard: String, ts: Double = 5.0) = HazardEvent(hazard, 0.8, source = "pi", ts = ts, label = "cone")

    @Test
    fun admitSendsThenSharesTheGlobalCooldownWithThePhone() {
        val m = rm(ReportConfig(minHits = 1))
        assertEquals(Admit.SENT, m.admit(piEvent("HAZARD_ON_ROAD_CONSTRUCTION")))
        // the phone's own pothole now waits for the same minute, and is counted once
        repeat(3) { assertTrue(m.update(listOf(det("pothole", 0.7f))).isEmpty()) }
        assertEquals(1, m.heldBack)
        now += 61
        assertEquals(1, m.update(listOf(det("pothole", 0.7f))).size)
    }

    @Test
    fun admitIsHeldBackByThePhonesReportAndCountedOnce() {
        val m = rm(ReportConfig(minHits = 1))
        assertEquals(1, m.update(listOf(det("pothole", 0.7f))).size)
        assertEquals(Admit.HELD_BACK, m.admit(piEvent("HAZARD_ON_ROAD_CONSTRUCTION")))
        assertEquals(Admit.HELD_BACK, m.admit(piEvent("HAZARD_ON_ROAD_CONSTRUCTION")))
        assertEquals(1, m.heldBack)
        // a held-back event is not queued: after the window the Pi's next one goes out
        now += 61
        assertEquals(Admit.SENT, m.admit(piEvent("HAZARD_ON_ROAD_CONSTRUCTION")))
        assertEquals(1, m.heldBack)
    }

    @Test
    fun admitKeepsThePerTypeCooldownOnThisClock() {
        val m = rm(ReportConfig(globalCooldownS = 0.0))
        assertEquals(Admit.SENT, m.admit(piEvent("POLICE", ts = 0.0)))
        now += 30
        // the sender's ts does not move the cooldown, the phone's clock does
        assertEquals(Admit.COOLDOWN, m.admit(piEvent("POLICE", ts = 1e9)))
        assertEquals(0, m.heldBack)
        now += 31
        assertEquals(Admit.SENT, m.admit(piEvent("POLICE")))
        // and the phone's own police detections respect the Pi's report
        val police = Detection("police_vehicle", 0.9f, BBox(0.6f, 0.5f, 0.1f, 0.1f), "vehicle")
        repeat(5) { assertTrue(m.update(listOf(police)).isEmpty()) }
        assertEquals(Admit.SENT, m.admit(piEvent("HAZARD_SHOULDER_ANIMALS")))
    }

    @Test
    fun admitTurnsAKnownReportIntoAConfirmationWithoutSpendingTheMinute() {
        now = 0.0
        val w = WazeAlerts(clock = { now })
        w.update(WazeScreen("com.waze", listOf(WazeAlert("POLICE", "Police · 0.2 mi", 320.0))))
        val m = ReportManager(ReportConfig(), "phone", waze = w) { now }
        assertEquals(Admit.CONFIRMED, m.admit(piEvent("POLICE")))
        assertEquals(1, m.alreadyReported)
        assertEquals("POLICE", m.confirmations[0].hazardType)
        assertEquals(Admit.COOLDOWN, m.admit(piEvent("POLICE")))
        assertEquals(1, m.alreadyReported)
        assertEquals(Admit.SENT, m.admit(piEvent("HAZARD_ON_ROAD_CONSTRUCTION")))
    }

    @Test
    fun admitRecordsWhatItHoldsBackOnceLikeUpdate() {
        now = 0.0
        val w = WazeAlerts(clock = { now })
        w.update(WazeScreen("com.waze", listOf(WazeAlert("POLICE", "Police · 0.2 mi", 320.0))))
        val m = ReportManager(ReportConfig(minHits = 1), "phone", waze = w) { now }
        assertEquals(1, m.update(listOf(det("pothole", 0.7f))).size)         // the phone's pothole takes the minute
        val cone = piEvent("HAZARD_ON_ROAD_CONSTRUCTION")
        assertEquals(Admit.HELD_BACK, m.admit(cone))
        // the sender's own event is what the drive log keeps (source, ts and offset fields from the Pi)
        assertEquals(listOf(HeldBack(cone, "cooldown")), m.lastHeldBack)
        assertEquals(Admit.HELD_BACK, m.admit(piEvent("HAZARD_ON_ROAD_CONSTRUCTION")))
        assertTrue(m.lastHeldBack.isEmpty())                                 // counted once per type per window
        assertEquals(Admit.CONFIRMED, m.admit(piEvent("POLICE")))
        assertEquals(listOf("waze" to "POLICE"), m.lastHeldBack.map { it.reason to it.waze?.hazardType })
        // the per-type cooldown refuses the same report again: not qualified, nothing to log
        assertEquals(Admit.COOLDOWN, m.admit(piEvent("POLICE")))
        assertTrue(m.lastHeldBack.isEmpty())
        now += 61
        assertEquals(Admit.SENT, m.admit(piEvent("HAZARD_SHOULDER_ANIMALS")))
        assertTrue(m.lastHeldBack.isEmpty())
        assertEquals(mapOf("cooldown" to 1, "waze" to 1), m.heldBackByReason)
    }

    @Test
    fun onlyHazardBoxesThatCountAreShown() {
        // twin of test_only_hazard_boxes_that_count_are_shown: a pothole under its floor is not drawn
        val m = rm()
        val weak = Detection("pothole", 0.48f, BBox(0.5f, 0.6f, 0.1f, 0.05f), "hazard")
        val strong = Detection("pothole", 0.60f, BBox(0.3f, 0.6f, 0.1f, 0.05f), "hazard")
        val hood = Detection("cone", 0.90f, BBox(0.5f, 0.97f, 0.1f, 0.05f), "hazard")
        val car = Detection("car", 0.30f, BBox(0.7f, 0.5f, 0.2f, 0.1f), "coco")
        val scene = Detection("scene_fog", 0.30f, BBox(0.5f, 0.5f, 1f, 1f), "scene")
        val dets = listOf(weak, strong, hood, car, scene)
        m.update(dets)
        assertEquals(listOf(strong), m.lastHits)
        assertEquals(listOf(strong, car, scene), m.shown(dets))
        // an equal box that was not fed is not a hit: hits go by identity
        assertTrue(m.shown(listOf(Detection("pothole", 0.60f, BBox(0.3f, 0.6f, 0.1f, 0.05f), "hazard"))).isEmpty())
        m.update(emptyList())
        assertTrue(m.lastHits.isEmpty())
        assertEquals(listOf(car, scene), m.shown(dets))
    }
}
