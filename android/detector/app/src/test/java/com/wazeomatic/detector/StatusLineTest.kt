package com.wazeomatic.detector

import com.wazeomatic.detector.StatusLine.Kind
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class StatusLineTest {
    // what the service posts on the N10 with the debug build, a video run with a hazard counted
    private val running = "hazard: 640x384 rect 7 cls xnnpack | coco: 640x384 rect 80 cls xnnpack | auto hood | " +
        "zoom crop 0.25,0.35,0.75,0.75 on hazard (coco not zoomed) | vehicle: 224px 4 cls | weather: 224px 5 cls | " +
        "surface: missing | scene traffic,crash,lanes,signals,weather | video uk006.mp4 | " +
        "qualified 2 = broadcast 1 (dry run) + held back 1 (cooldown 1) | ego moving | battery: unrestricted"

    /** What the main screen lists before a start (StatusLine.idle). */
    private val idle = listOf("models: hazard, coco, vehicle, weather", "surface missing", "battery: unrestricted")

    @Test
    fun splitKeepsTheServicesOrder() {
        val parts = StatusLine.split(running)
        assertEquals(12, parts.size)
        assertEquals("hazard: 640x384 rect 7 cls xnnpack", parts.first())
        assertEquals("battery: unrestricted", parts.last())
        assertEquals(listOf("a", "b"), StatusLine.split(" a |  | b "))
        assertEquals(emptyList<String>(), StatusLine.split(""))
    }

    @Test
    fun whatNeedsAHandComesFirst() {
        val line = "hazard: 640x384 rect 7 cls xnnpack | auto hood | camera permission missing | stalled 12s | " +
            "ego stationary | battery: restricted"
        val parts = StatusLine.parts(line)
        assertEquals(listOf("camera permission missing", "stalled 12s", "battery: restricted", "ego stationary",
            "hazard: 640x384 rect 7 cls xnnpack", "auto hood"), parts.map { it.text })
        assertEquals(listOf(Kind.ALERT, Kind.ALERT, Kind.ALERT, Kind.NOW, Kind.SETUP, Kind.SETUP), parts.map { it.kind })
    }

    @Test
    fun theCountsAndTheRunAreWhatIsGoingOn() {
        val now = StatusLine.parts(running).filter { it.kind == Kind.NOW }.map { it.text }
        assertEquals(listOf("video uk006.mp4", "qualified 2 = broadcast 1 (dry run) + held back 1 (cooldown 1)", "ego moving"), now)
        for (p in listOf("loading models...", "tcp only, listening on 8765, no token", "video finished (1200 frames)",
            "Dark: pothole, crash, signal, traffic, shoulder reports paused", "Waze ahead: Police 483 m",
            // held back by the cooldown or for a report already on Waze: the run works as meant
            "qualified 1 = broadcast 1 (dry run) + held back 0", "qualified 4 = broadcast 0 + held back 4 (cooldown 2, on Waze 2)",
            // a clip's name is any word: only the player's failures (with their colon) are alerts
            "video error_case.mp4", "video not found_clip.mp4", "video load failed.mp4")) {
            assertEquals(p, Kind.NOW, StatusLine.kindOf(p))
        }
    }

    @Test
    fun aSendErrorPutsTheCountsWithTheAlerts() {
        val failed = "qualified 3 = broadcast 1 (dry run) + held back 2 (cooldown 1, send error 1)"
        val c = StatusLine.card(running.replace("qualified 2 = broadcast 1 (dry run) + held back 1 (cooldown 1)", failed),
            running = true, idle = idle, counting = true)
        assertEquals(listOf(failed), c.alerts)
        // something has qualified: no "nothing qualified yet" under the alert
        assertEquals(listOf("video uk006.mp4", "ego moving"), c.now)
    }

    @Test
    fun alertsAreTheOnesTheDocsCallAmber() {
        for (p in listOf("battery: restricted", "gps speed: no location permission", "stalled 6s",
            "portrait frames 720x1280 (model is trained on landscape)", "camera permission missing",
            "camera error: CAMERA_DISABLED", "video not found: /sdcard/x.mp4", "video error: decoder died",
            "no video track in x.mp4", "tcp: could not listen on 8765 (Address already in use)",
            "init failed: out of memory", "model missing", "hazard: missing", "coco: missing",
            "vehicle: load failed (bad model)", "could not start foreground service: not allowed",
            // a broadcast that failed never reaches the macro (DriveTally lists a reason only above 0)
            "qualified 3 = broadcast 1 (dry run) + held back 2 (send error 2)",
            "qualified 14 = broadcast 2 + held back 12 (cooldown 1, on Waze 1, send error 10)",
            "stopped: Android's time limit for a background video/tcp run was reached (about 6 h a day), press Start to run again")) {
            assertEquals(p, Kind.ALERT, StatusLine.kindOf(p))
        }
    }

    @Test
    fun anOptionalModelLeftOutIsSetupNotAnAlert() {
        // surface: missing is expected (no surface model ships yet); the docs say so
        for (p in listOf("surface: missing", "vehicle: missing", "weather: missing", "vehicle 2: missing",
            "battery: unrestricted", "gps speed", "tcp:8765 no token", "tcp:8765 token", "vehicle: off (no coco)",
            "scene off", "scene lights only", "fusion wbf iou 0.55", "track 0.3", "surface missing",
            "models: hazard, coco, vehicle, weather")) {
            assertEquals(p, Kind.SETUP, StatusLine.kindOf(p))
        }
    }

    @Test
    fun aRunningCardPutsTheCountsAboveTheModels() {
        val c = StatusLine.card(running, running = true, idle = idle, counting = true)
        assertEquals(emptyList<String>(), c.alerts)
        assertEquals(listOf("video uk006.mp4", "qualified 2 = broadcast 1 (dry run) + held back 1 (cooldown 1)", "ego moving"), c.now)
        assertEquals("hazard: 640x384 rect 7 cls xnnpack", c.setup.first())
        assertEquals("battery: unrestricted", c.setup.last())
        // the screen's own summary is for a stopped detector only
        assertTrue(idle.none { it in c.setup && it != "battery: unrestricted" })
    }

    @Test
    fun noCountsYetSaysSoOnlyWhileTheRunLooksForHazards() {
        val line = "hazard: 640x384 rect 7 cls xnnpack | coco: 640x384 rect 80 cls xnnpack | battery: unrestricted"
        assertEquals(listOf(StatusLine.NOTHING_YET), StatusLine.card(line, running = true, idle = idle, counting = true).now)
        // starting, or kept from detecting (the camera refused): no placeholder under the alert
        val refused = StatusLine.card("$line | camera permission missing", running = true, idle = idle, counting = false)
        assertEquals(listOf("camera permission missing"), refused.alerts)
        assertEquals(emptyList<String>(), refused.now)
        assertEquals(listOf("loading models..."), StatusLine.card("loading models...", running = true, idle = idle).now)
    }

    @Test
    fun aStoppedCardShowsTheBuildAndKeepsTheAlertTheStopLeft() {
        val plain = StatusLine.card("stopped", running = false, idle = idle)
        assertEquals(emptyList<String>(), plain.alerts)
        assertEquals(emptyList<String>(), plain.now)
        assertEquals(idle, plain.setup)
        val limit = "stopped: Android's time limit for a background video/tcp run was reached (about 6 h a day), press Start to run again"
        assertEquals(listOf(limit), StatusLine.card(limit, running = false, idle = idle).alerts)
        val refused = StatusLine.card("could not start foreground service: not allowed", running = false,
            idle = listOf("model missing", "battery: restricted"))
        assertEquals(listOf("could not start foreground service: not allowed", "model missing", "battery: restricted"), refused.alerts)
        assertEquals(emptyList<String>(), refused.setup)
        // a stopped run's counts and models are not shown as if it still ran
        assertEquals(idle, StatusLine.card(running, running = false, idle = idle).setup)
        assertEquals(emptyList<String>(), StatusLine.card(running, running = false, idle = idle).now)
    }

    @Test
    fun beforeAStartTheCardSaysWhatTheBuildCarries() {
        val all = setOf("hazard.onnx", "coco.onnx", "vehicle_cls.onnx", "weather_cls.onnx", "surface_cls.onnx")
        assertEquals(listOf("models: hazard, coco, vehicle, weather, surface", "battery: unrestricted"),
            StatusLine.idle({ it in all }, batteryUnrestricted = true))
        // the N10's usual build: no road surface model
        assertEquals(idle, StatusLine.idle({ it in all - "surface_cls.onnx" }, batteryUnrestricted = true))
        // classifiers only: the card used to list "models: vehicle, weather" with nothing in amber
        val noDetector = StatusLine.idle({ it == "vehicle_cls.onnx" || it == "weather_cls.onnx" }, batteryUnrestricted = false)
        assertEquals(listOf("model missing", "models: vehicle, weather", "surface missing", "battery: restricted"), noDetector)
        assertEquals(listOf("model missing", "battery: restricted"), StatusLine.card("stopped", running = false, idle = noDetector).alerts)
        // no model at all: the same words as after Start and on the picture, as the docs give them
        assertEquals(listOf("model missing", "vehicle, weather, surface missing", "battery: unrestricted"),
            StatusLine.idle({ false }, batteryUnrestricted = true))
        assertEquals(listOf("model missing"),
            StatusLine.card("stopped", running = false, idle = StatusLine.idle({ false }, batteryUnrestricted = true)).alerts)
    }

    @Test
    fun theSetupLinesBreakAfterTheDotNotBeforeIt() {
        val text = StatusLine.setupText(listOf("auto hood", "zoom crop 0.25,0.35,0.75,0.75 on hazard", "battery: unrestricted"))
        assertEquals("auto hood\u00A0\u00A0·  zoom crop 0.25,0.35,0.75,0.75 on hazard\u00A0\u00A0·  battery: unrestricted", text)
        // only no-break spaces before each dot: a line never starts with it
        assertTrue(Regex(" ·").find(text) == null)
        assertTrue(Regex("\u00A0·").containsMatchIn(text))
        assertEquals("", StatusLine.setupText(emptyList()))
    }
}
