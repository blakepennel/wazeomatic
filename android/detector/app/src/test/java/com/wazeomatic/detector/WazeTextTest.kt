package com.wazeomatic.detector

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Mirrors tests/test_waze_reader.py (the XML cases go through parseNodes with the same nodes). */
class WazeTextTest {
    private var now = 0.0

    @Test
    fun distances() {
        assertEquals(482.8, WazeText.parseDistance("Police · 0.3 mi")!!, 0.5)
        assertEquals(152.4, WazeText.parseDistance("500 ft ahead")!!, 0.1)
        assertEquals(1200.0, WazeText.parseDistance("1,2 km")!!, 1e-9)
        assertEquals(200.0, WazeText.parseDistance("200 m")!!, 1e-9)
        assertNull(WazeText.parseDistance("Reported 5 min ago"))
    }

    @Test
    fun classifyKnownWording() {
        assertEquals("POLICE", WazeText.classifyText("Police reported ahead"))
        assertEquals("POLICE_OTHER_SIDE", WazeText.classifyText("Police on the other side"))
        assertEquals("CRASH", WazeText.classifyText("Crash reported"))
        assertEquals("HAZARD_SHOULDER_CAR_STOPPED", WazeText.classifyText("Car stopped on shoulder"))
        assertEquals("HAZARD_ON_ROAD_POTHOLE", WazeText.classifyText("Pothole"))
        assertEquals("TRAFFIC_HEAVY", WazeText.classifyText("Heavy traffic"))
        assertEquals("WEATHER_FOG", WazeText.classifyText("Fog"))
        assertEquals("BLOCKED_LANE_RIGHT", WazeText.classifyText("Right lane closed"))
        assertNull(WazeText.classifyText("Where to?"))
        for ((_, key) in WazeText.ALERT_PATTERNS) assertTrue(key, key in Schema.HAZARD_TYPES)
    }

    @Test
    fun wordingSeenInTheRealApp() {
        // phrases quoted in press reports of the real app (2024-2026), not only the mock
        assertEquals("HAZARD_SHOULDER_CAR_STOPPED", WazeText.classifyText("Car on shoulder reported ahead"))
        val alerts = WazeText.parseCards(
            listOf(listOf("Police reported ahead", "0.3 mi", "Are they still there?", "Not there")), now = 0.0
        )
        assertEquals("POLICE", alerts[0].hazardType)
        assertEquals("still_there", alerts[0].kind)
    }

    @Test
    fun cardsNeedAlertContext() {
        // a report-sheet tile named Police is not an alert; an alert card is
        val alerts = WazeText.parseCards(listOf(listOf("Police"), listOf("Police", "0.4 mi", "Reported 3 min ago")), now = 10.0)
        assertEquals(1, alerts.size)
        assertEquals("POLICE", alerts[0].hazardType)
        assertEquals(643.7, alerts[0].distanceM!!, 1.0)
    }

    @Test
    fun stillTherePromptAndUnknownWordingKept() {
        val alerts = WazeText.parseCards(
            listOf(listOf("Pothole", "Still there?", "Yes", "No"), listOf("Sinkhole reported", "200 ft")), now = 0.0
        )
        assertEquals("still_there", alerts[0].kind)
        assertEquals("HAZARD_ON_ROAD_POTHOLE", alerts[0].hazardType)
        assertNull(alerts[1].hazardType)              // kept, so the log shows wording to add
    }

    @Test
    fun speedometerIsNotAnAlert() {
        assertTrue(WazeText.parseCards(listOf(listOf("35", "km/h"), listOf("0.5 mi", "Turn right")), now = 0.0).isEmpty())
    }

    @Test
    fun groupingByVerticalGap() {
        val nodes = listOf(
            TextNode("Police", 0, 100, 300, 140), TextNode("0.4 mi", 0, 150, 200, 180), TextNode("Where to?", 0, 900, 400, 950)
        )
        assertEquals(listOf(listOf("Police", "0.4 mi"), listOf("Where to?")), WazeText.groupCards(nodes))
    }

    private val mockNodes = listOf(
        TextNode("Police", 100, 300, 600, 360),
        TextNode("0.3 mi", 100, 370, 300, 410),
        TextNode("Reported 2 min ago", 100, 420, 700, 460),
        TextNode("Where to?", 100, 2600, 900, 2700),
    )

    @Test
    fun screenOfTheMock() {
        val screen = WazeText.parseNodes("com.wazeomatic.mockwaze", mockNodes, now = 5.0)
        assertEquals(listOf("POLICE"), screen.alerts.map { it.hazardType })
        assertEquals(482.8, screen.alerts[0].distanceM!!, 0.5)
        assertFalse(screen.reportSheetOpen)
    }

    @Test
    fun reportSheetSuppressesAlerts() {
        val nodes = mockNodes.map { if (it.text == "Where to?") it.copy(text = "What do you see?") else it }
        val screen = WazeText.parseNodes("com.wazeomatic.mockwaze", nodes, now = 0.0)
        assertTrue(screen.reportSheetOpen)
        assertTrue(screen.alerts.isEmpty())
    }

    @Test
    fun reportButtonIsNotAnOpenSheet() {
        val nodes = mockNodes.map { if (it.text == "Where to?") it.copy(text = "Report button") else it }
        val screen = WazeText.parseNodes("com.wazeomatic.mockwaze", nodes, now = 0.0)
        assertFalse(screen.reportSheetOpen)
        assertEquals(listOf("POLICE"), screen.alerts.map { it.hazardType })
        for (title in listOf("What do you see?", "Report a hazard", "Report police", "Report bad weather")) {
            val sheet = mockNodes.map { if (it.text == "Where to?") it.copy(text = title) else it }
            assertTrue(title, WazeText.parseNodes("com.wazeomatic.mockwaze", sheet, now = 0.0).reportSheetOpen)
        }
    }

    @Test
    fun fullScreenNodeDoesNotMergeCards() {
        // the map container with a description, as the first node of the dump
        val nodes = listOf(TextNode("Map", 0, 0, 1280, 2856)) +
            mockNodes.map { if (it.text == "Where to?") it.copy(text = "35 MPH") else it }
        val alerts = WazeText.parseNodes("com.wazeomatic.mockwaze", nodes, now = 0.0).alerts
        assertEquals(1, alerts.size)
        assertFalse(alerts[0].text.contains("MPH"))
        assertFalse(alerts[0].text.contains("Map"))
    }

    @Test
    fun alertsExpireAndCoverByCategory() {
        val w = WazeAlerts(ttlS = 60.0, maxDistanceM = 1000.0, clock = { now })
        val new = w.update(WazeScreen("com.waze", listOf(WazeAlert("TRAFFIC_HEAVY", "Heavy traffic · 0.5 mi", 800.0))))
        assertEquals(1, new.size)
        assertTrue(w.update(WazeScreen("com.waze", listOf(WazeAlert("TRAFFIC_HEAVY", "Heavy traffic · 0.5 mi", 700.0)))).isEmpty())
        assertNotNull(w.covering("TRAFFIC_STANDSTILL"))   // any traffic alert covers a traffic report
        assertNull(w.covering("HAZARD_ON_ROAD_POTHOLE"))
        now = 61.0
        assertNull(w.covering("TRAFFIC_HEAVY"))
    }

    private fun pin(x: Int, y: Int, fill: String = "yellow", kind: String? = "hazard", icon: String? = "dark") =
        WazePin(x, y, 46, fill, 24, 255, 255, kind, icon, null, 1.0)

    @Test
    fun pinsAreNewOnlyWhenNotInTheLastScreenshot() {
        // twin of test_pins_are_new_only_when_not_in_the_last_screenshot
        now = 5.0
        val w = WazeAlerts(clock = { now })
        val a = pin(300, 900)
        assertEquals(listOf(a), w.updatePins(listOf(a), 1080))
        assertEquals(5.0, w.pinsSeenAt, 0.0)
        val moved = pin(400, 950)                 // the map moved 112 px, within 15 % of the short side: the same pin
        val other = pin(400, 950, "orange", "closure", null)
        val far = pin(400, 1400)                  // 450 px further down: another pin
        assertEquals(listOf(other, far), w.updatePins(listOf(moved, other, far), 1080))
        assertTrue(w.updatePins(emptyList(), 1080).isEmpty())
        assertEquals(listOf(far), w.updatePins(listOf(far), 1080))   // only the last screenshot counts
    }

    @Test
    fun pinsCoverOnlyWhenAskedAndMapped() {
        // twin of test_pins_cover_only_when_asked_and_mapped
        now = 0.0
        val w = WazeAlerts(clock = { now }, pinKeys = mapOf("police" to "POLICE"))
        w.updatePins(listOf(pin(300, 900, "blue", "police", null), pin(700, 900)), 1080)
        assertNull(w.covering("POLICE"))                                 // pins only when asked
        val a = w.covering("POLICE_OTHER_SIDE", pins = true)!!
        assertEquals(listOf<Any?>("POLICE", "map pin: police", null, "pin"), listOf(a.hazardType, a.text, a.distanceM, a.kind))
        assertNull(w.covering("HAZARD_ON_ROAD_POTHOLE", pins = true))    // a hazard pin names no hazard
        now = 121.0
        assertNull(w.covering("POLICE", pins = true))                    // older than the skip window
        val closure = WazeAlerts(clock = { now })
        closure.updatePins(listOf(pin(500, 1400, "orange", "closure", null)), 1080)
        assertTrue(Schema.HAZARD_TYPES.keys.all { closure.covering(it, pins = true) == null })   // a closure is no hazard
    }

    @Test
    fun farAlertDoesNotCover() {
        val w = WazeAlerts(maxDistanceM = 500.0, clock = { now })
        w.update(WazeScreen("com.waze", listOf(WazeAlert("POLICE", "Police · 2 mi", 3218.0))))
        assertNull(w.covering("POLICE"))
        assertTrue(w.summary().contains("Police"))
        assertEquals("Waze ahead: Police 3,218 m", w.summary())
    }

    @Test
    fun hazardSubtypesDoNotCoverEachOther() {
        val w = WazeAlerts(clock = { now })
        w.update(WazeScreen("com.waze", listOf(WazeAlert("HAZARD_ON_ROAD_POTHOLE", "Pothole · 300 ft", 91.0))))
        assertNotNull(w.covering("HAZARD_ON_ROAD_POTHOLE"))
        assertNull(w.covering("HAZARD_ON_ROAD_CONSTRUCTION"))
    }

    @Test
    fun policeCoversEitherSide() {
        val w = WazeAlerts(clock = { now })
        w.update(WazeScreen("com.waze", listOf(WazeAlert("POLICE", "Police · 0.2 mi", 320.0))))
        assertNotNull(w.covering("POLICE_OTHER_SIDE"))
        assertNull(w.covering("CRASH"))
    }

    @Test
    fun aheadIsNearestFirstAndAlertJsonHasThePythonKeys() {
        val w = WazeAlerts(clock = { now })
        w.update(WazeScreen("com.waze", listOf(
            WazeAlert(null, "Sinkhole reported", null),
            WazeAlert("WEATHER_FOG", "Fog · 0.5 mi", 804.7),
            WazeAlert("POLICE", "Police · 0.2 mi", 321.9),
        )))
        assertEquals(listOf("POLICE", "WEATHER_FOG", null), w.ahead().map { it.hazardType })
        assertEquals("Waze ahead: Police 322 m, Bad weather Fog 805 m, ?", w.summary())
        val o = JSONObject(w.ahead()[0].toJson())
        assertEquals(listOf("category", "distance_m", "hazard_type", "kind", "text", "ts"), o.keys().asSequence().toList().sorted())
        assertEquals("Police", o.getString("category"))
        assertEquals(321.9, o.getDouble("distance_m"), 1e-9)
        assertTrue(JSONObject(w.ahead()[2].toJson()).isNull("hazard_type"))
    }

    @Test
    fun unknownAlertWordingIsListedNotUsed() {
        val (alerts, unknown) = WazeText.parseCardsAndUnknown(
            listOf(listOf("Speed camera ahead", "0.2 mi"), listOf("0.5 mi", "Turn right"), listOf("Police", "0.4 mi")), 0.0
        )
        assertEquals(listOf("POLICE"), alerts.map { it.hazardType })
        assertEquals(listOf("Speed camera ahead · 0.2 mi"), unknown)
    }

    @Test
    fun unknownCardsReachTheScreenButNotWithTheSheetOpen() {
        val nodes = listOf(
            TextNode("Police", 100, 300, 600, 360), TextNode("0.3 mi", 100, 370, 300, 410),
            TextNode("Speed camera ahead", 100, 2600, 900, 2700),
        )
        val screen = WazeText.parseNodes("com.waze", nodes, 0.0)
        assertEquals(listOf("Speed camera ahead"), screen.unknown)
        val sheet = WazeText.parseNodes("com.waze", nodes + TextNode("What do you see?", 0, 1200, 900, 1260), 0.0)
        assertTrue(sheet.reportSheetOpen)
        assertTrue(sheet.unknown.isEmpty())
    }

    @Test
    fun coveringTakesTheCallersDistanceAndAge() {
        now = 0.0
        val w = WazeAlerts(clock = { now })
        w.update(WazeScreen("com.waze", listOf(WazeAlert("POLICE", "Police · 0.5 mi", 805.0))))
        assertNotNull(w.covering("POLICE"))
        assertNull(w.covering("POLICE", maxDistance = 500.0))
        now = 200.0
        assertNull(w.covering("POLICE"))                       // default window is two minutes
        assertTrue(w.ahead().isEmpty())
        assertNotNull(w.covering("POLICE", maxAge = 300.0))    // still remembered (ttl 600 s)
        now = 700.0
        assertNull(w.covering("POLICE", maxAge = 1000.0))
    }

    /**
     * Real Waze's alert panel: texts with com.waze:id/genTakeOver* ids (street, age, reporter invented). No Line4
     * node when [line4] is null.
     */
    private fun takeover(line1: String, line4: String?, street: String = "Sample St", user: String = "2 days ago by Tester") = listOfNotNull(
        TextNode("1:05 h", 60, 200, 300, 250, "com.waze:id/navBarEta"),
        line4?.let { TextNode(it, 60, 1700, 1000, 1750, "com.waze:id/genTakeOverLine4") },
        TextNode(line1, 60, 1500, 1000, 1550, "com.waze:id/genTakeOverLine1"),
        TextNode("0.4 mi away", 60, 1560, 1000, 1610, "com.waze:id/genTakeOverLine2"),
        TextNode(street, 60, 1620, 1000, 1670, "com.waze:id/genTakeOverLine3"),
        TextNode(user, 60, 1800, 1000, 1850, "com.waze:id/genTakeOverUser"),
        TextNode("12", 900, 1500, 1000, 1550, "com.waze:id/genTakeOverRight1ButtonText"),
        TextNode("Not there", 60, 1900, 1000, 1950, "com.waze:id/genTakeOverRight3ButtonText"),
    )

    @Test
    fun takeoverCardOrdersLinesAndDropsButtons() {
        // the street (Line3) and the reporter's name are left out, the age is kept; so is any other panel id
        val icon = TextNode("Pothole icon", 60, 1500, 160, 1600, "com.waze:id/genTakeOverHazardIcon")
        assertEquals(listOf("Pothole", "0.4 mi away", "Pothole Detected", "2 days ago"),
            WazeText.takeoverCard(takeover("Pothole", "Pothole Detected") + icon))
    }

    @Test
    fun takeoverAgeDropsTheReporter() {
        // twin of test_takeover_age_drops_the_reporter
        assertEquals("2 days ago", WazeText.takeoverAge("2 days ago by Tester"))
        assertEquals("Reported 5 min ago", WazeText.takeoverAge("Reported 5 min ago BY A. Driver"))
        assertEquals("1 hour ago", WazeText.takeoverAge("1 hour ago by\nTester"))
        assertEquals("2 days ago", WazeText.takeoverAge("2 days ago by Bobby"))
        assertEquals("3 min ago", WazeText.takeoverAge("3 min ago"))
        assertEquals("", WazeText.takeoverAge("by Tester"))
    }

    @Test
    fun takeoverPanelOfRealWazeIsOneAlert() {
        val screen = WazeText.parseNodes("com.waze", takeover("Pothole", "Pothole Detected"), now = 0.0)
        assertEquals(listOf("HAZARD_ON_ROAD_POTHOLE"), screen.alerts.map { it.hazardType })
        assertEquals(643.7, screen.alerts[0].distanceM!!, 1.0)
        assertEquals("Pothole · 0.4 mi away · Pothole Detected · 2 days ago", screen.alerts[0].text)
        assertTrue(screen.unknown.isEmpty())
    }

    @Test
    fun streetAndReporterNameNeverSetTheTypeOrReachTheLog() {
        // twin of test_street_and_reporter_name_never_set_the_type_or_reach_the_log: a street named "Police Plaza"
        // is no police alert, and a reporter named like a crash is no crash; neither is in the text that is logged
        val unknown = WazeText.parseNodes("com.waze",
            takeover("Speed camera", null, street = "Police Plaza", user = "2 days ago by Crash Tester"), now = 0.0)
        assertTrue(unknown.alerts.isEmpty())
        assertEquals(listOf("Speed camera · 0.4 mi away · 2 days ago"), unknown.unknown)
        val hazard = WazeText.parseNodes("com.waze",
            takeover("Hazard", "Object on road", street = "Police Plaza", user = "1 hour ago by Crash Tester"), now = 0.0)
        assertEquals(listOf("HAZARD_ON_ROAD_OBJECT" to "Hazard · 0.4 mi away · Object on road · 1 hour ago"),
            hazard.alerts.map { it.hazardType to it.text })
    }

    @Test
    fun closureCardIsNotAHazard() {
        val screen = WazeText.parseNodes("com.waze", takeover("Closed turn", "Construction - Please report when open"), now = 0.0)
        assertTrue(screen.alerts.isEmpty())
        assertTrue(screen.unknown.isEmpty())
    }

    @Test
    fun blockedLaneCardsAreNotClosures() {
        // twin of test_blocked_lane_cards_are_not_closures: "Left lane closed" is a Blocked lane report, which the app makes
        for (side in listOf("Left", "Center", "Right")) {
            val alerts = WazeText.parseCards(listOf(listOf("$side lane closed", "0.3 mi", "Reported 2 min ago")), now = 0.0)
            assertEquals(side, listOf("BLOCKED_LANE_${side.uppercase()}"), alerts.map { it.hazardType })
        }
        for (title in listOf("Closed turn", "Road closed", "Street closed", "Turn closed", "Closure")) {
            val (alerts, unknown) = WazeText.parseCardsAndUnknown(listOf(listOf(title, "0.3 mi", "Reported 2 min ago")), 0.0)
            assertTrue(title, alerts.isEmpty() && unknown.isEmpty())
        }
    }

    @Test
    fun aLaneCardConfirmsTheBlockedLaneReport() {
        // twin of test_a_lane_card_confirms_the_blocked_lane_report: the card on screen holds back the same report from the Pi
        now = 0.0
        val nodes = mockNodes.map { if (it.text == "Police") it.copy(text = "Left lane closed") else it }
        val screen = WazeText.parseNodes("com.wazeomatic.mockwaze", nodes, now = 0.0)
        assertEquals(listOf("BLOCKED_LANE_LEFT"), screen.alerts.map { it.hazardType })
        val w = WazeAlerts(clock = { now })
        w.update(screen)
        val m = ReportManager(ReportConfig(), "phone", waze = w) { now }
        assertEquals(Admit.CONFIRMED, m.admit(HazardEvent("BLOCKED_LANE_LEFT", 0.9, source = "pi")))
        assertEquals("BLOCKED_LANE_LEFT", m.confirmations[0].waze.hazardType)
        assertEquals(Admit.SENT, ReportManager(ReportConfig(), "phone") { now }.admit(HazardEvent("BLOCKED_LANE_LEFT", 0.9)))
    }
}
