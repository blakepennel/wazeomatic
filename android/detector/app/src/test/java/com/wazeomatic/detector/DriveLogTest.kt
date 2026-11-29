package com.wazeomatic.detector

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

/** Loss accounting, the report offset and the drive log; twin of tests/test_drive_log.py. */
class DriveLogTest {
    private var now = 0.0
    private fun pothole(conf: Float = 0.9f) = Detection("pothole", conf, BBox(0.5f, 0.6f, 0.05f, 0.05f))

    // ---------------------------------------------------------------------------------------------- odometer
    @Test
    fun odometerTakesGpsThenCameraThenNothing() {
        val o = Odometer()
        var r = o.update(0.0, 10.0, listOf(9.0, null))
        assertEquals(EgoReading(0.0, 10.0, "gps", 0.0, 0), r)
        r = o.update(0.5, 10.0, listOf(10.0, null))           // the motion module holds the GPS value
        assertEquals("gps", r.speedSource); assertEquals(5.0, r.odometerM!!, 1e-9)
        r = o.update(1.0, null, listOf(10.0, null))           // GPS gone, no new road fit: unknown
        assertEquals(EgoReading(1.0, null, null, 5.0, 1), r)
        r = o.update(1.5, null, listOf(8.0, null))            // a road fit
        assertEquals(EgoReading(1.5, 8.0, "camera", 9.0, 1), r)
        r = o.update(4.5, null, listOf(8.0, null))            // a sample stands for 3 s
        assertEquals("camera", r.speedSource); assertEquals(33.0, r.odometerM!!, 1e-9)
        r = o.update(4.75, null, listOf(8.0, null))
        assertNull(r.speedMps); assertEquals(2, r.gaps)
        r = o.update(5.0, null, listOf(null, 7.0))            // the shoulder rule's sample counts the same way
        assertEquals(EgoReading(5.0, 7.0, "camera", 34.75, 2), r)
        assertEquals(4.25, o.knownS, 1e-9); assertEquals(5.0, o.totalS, 1e-9)
        assertEquals(0.0, o.update(5.5, -0.25).speedMps!!, 0.0)    // GPS noise at a standstill
    }

    @Test
    fun odometerJumpBackIsAGap() {
        val o = Odometer()
        o.update(10.0, 5.0)
        val r = o.update(2.0, 5.0)                            // a looping clip starts again
        assertEquals(0.0, r.odometerM!!, 0.0); assertEquals(1, r.gaps)
        assertEquals(2.5, o.update(2.5, 5.0).odometerM!!, 1e-9)
        assertEquals(1, o.update(2.5, null).gaps)             // no time passed: no gap
    }

    @Test
    fun offsetFields() {
        val a = EgoReading(10.0, 5.0, "gps", 100.0, 2)
        val b = EgoReading(12.5, 6.25, "gps", 112.0, 2)
        assertEquals(ReportOffset(2.5, 6.25, "gps", 12.0), ReportOffset.of(a, b))
        assertEquals(ReportOffset(2.5, null, null, null), ReportOffset.of(a, EgoReading(12.5, null, null, 112.0, 3)))
        assertNull(ReportOffset.of(EgoReading(5.0), EgoReading(7.25)).travelledM)        // no odometer, no distance
        assertNull(ReportOffset.of(b, a).sinceFirstSeenS); assertNull(ReportOffset.of(b, a).travelledM)
    }

    // ------------------------------------------------------------------------------- report manager offsets
    @Test
    fun eventOffsetRunsFromTheFirstSighting() {
        now = 1000.0
        val rm = ReportManager(ReportConfig(window = 10, minHits = 3), "phone") { now }
        val o = Odometer()
        val events = ArrayList<HazardEvent>()
        for (i in 0 until 5) {
            now += 0.2
            val r = o.update(100.0 + 0.2 * i, 20.0)
            events += rm.update(if (i >= 2) listOf(pothole()) else emptyList(), ego = r)
        }
        assertEquals(1, events.size)
        val ev = events[0]
        assertEquals(0.4, ev.sinceFirstSeenS!!, 0.0)
        assertEquals(20.0, ev.speedMps!!, 0.0)
        assertEquals("gps", ev.speedSource)
        assertEquals(8.0, ev.travelledM!!, 0.0)
        assertNull(ev.lat); assertNull(ev.lon)
    }

    @Test
    fun aFullWindowWithoutHitsStartsANewSighting() {
        fun run(rm: ReportManager, frames: Set<Int>): List<HazardEvent> {
            val out = ArrayList<HazardEvent>()
            for (i in 1 until 15) {
                now = i * 0.5
                out += rm.update(if (i in frames) listOf(pothole()) else emptyList(), frameIndex = i)
            }
            return out
        }
        val a = run(ReportManager(ReportConfig(window = 10, minHits = 3), "phone") { now }, setOf(1, 12, 13, 14))
        assertEquals(1, a.size); assertEquals(1.0, a[0].sinceFirstSeenS!!, 0.0)        // frames 12 to 14
        val b = run(ReportManager(ReportConfig(window = 10, minHits = 3), "phone") { now }, setOf(1, 5, 6))
        assertEquals(1, b.size); assertEquals(2.5, b[0].sinceFirstSeenS!!, 0.0)        // one run from frame 1
        // no ego reading: timed on the clock, no speed and no distance
        assertNull(b[0].speedMps); assertNull(b[0].speedSource); assertNull(b[0].travelledM)
    }

    @Test
    fun spatialTrackingTimesTheTrackletThatReports() {
        val rm = ReportManager(ReportConfig(window = 10, minHits = 3, trackIou = 0.3f), "phone") { now }
        val left = BBox(0.2f, 0.6f, 0.05f, 0.05f)
        val right = BBox(0.8f, 0.6f, 0.05f, 0.05f)
        val events = ArrayList<HazardEvent>()
        for (i in 1 until 8) {
            now = i * 0.25
            val dets = ArrayList<Detection>()
            if (i == 1 || i == 3) dets.add(Detection("pothole", 0.9f, left))          // never three hits
            if (i >= 5) dets.add(Detection("pothole", 0.9f, right))
            events += rm.update(dets, frameIndex = i)
        }
        assertEquals(1, events.size)
        assertEquals(right, events[0].bbox)
        assertEquals(0.5, events[0].sinceFirstSeenS!!, 0.0)                           // frames 5 to 7, not 1
    }

    @Test
    fun heldBackRecordsMatchTheCounters() {
        now = 0.0
        val w = WazeAlerts(clock = { now })
        w.update(WazeScreen("com.waze", listOf(WazeAlert("POLICE", "Police · 0.2 mi", 320.0))))
        val m = ReportManager(ReportConfig(), "phone", waze = w) { now }
        val police = Detection("police_vehicle", 0.9f, BBox(0.6f, 0.5f, 0.1f, 0.1f), "vehicle")
        val cone = Detection("cone", 0.9f, BBox(0.5f, 0.5f, 0.05f, 0.1f))
        val held = ArrayList<HeldBack>()
        val events = ArrayList<HazardEvent>()
        for ((i, d) in (List(5) { police } + List(4) { cone } + List(6) { pothole() }).withIndex()) {
            now += 0.1
            events += m.update(listOf(d), frameIndex = i)
            held += m.lastHeldBack
        }
        assertEquals(listOf("HAZARD_ON_ROAD_CONSTRUCTION"), events.map { it.hazardType })
        assertEquals(listOf("waze" to "POLICE", "cooldown" to "HAZARD_ON_ROAD_POTHOLE"),
            held.map { it.reason to it.event.hazardType })
        assertEquals(mapOf("cooldown" to 1, "waze" to 1), m.heldBackByReason)
        assertEquals("POLICE", held[0].waze!!.hazardType); assertNull(held[1].waze)
        assertEquals(0.1, held[0].event.sinceFirstSeenS!!, 0.0)                         // police: frames 0 and 1
        assertEquals(0.2, held[1].event.sinceFirstSeenS!!, 0.0)                         // pothole: frames 9 to 11
        assertTrue(m.update(emptyList()).isEmpty() && m.lastHeldBack.isEmpty())         // cleared every frame
    }

    // -------------------------------------------------------------------------------------------- event JSON
    @Test
    fun eventJsonHasTheOffsetFieldsAndOldJsonStillParses() {
        val ev = HazardEvent("HAZARD_ON_ROAD_POTHOLE", 0.873, "phone", 1762345678.25, 42, BBox(0.5f, 0.25f, 0.1f, 0.2f),
            "pothole", sinceFirstSeenS = 1.25, speedMps = 13.4, speedSource = "camera", travelledM = 16.8)
        val o = JSONObject(ev.toJson())
        assertEquals(listOf("hazard_type", "confidence", "source", "ts", "frame_index", "bbox", "label", "lat", "lon",
            "since_first_seen_s", "speed_mps", "speed_source", "travelled_m", "schema", "waze_category", "waze_subcategory"),
            keyOrder(ev.toJson()))
        assertEquals(1.25, o.getDouble("since_first_seen_s"), 0.0)
        assertEquals("camera", o.getString("speed_source"))
        assertEquals(ev, HazardEvent.fromJson(ev.toJson()))
        // the broadcast extras are unchanged
        assertEquals(listOf("hazard_type", "confidence", "ts", "source", "waze_category", "waze_subcategory"),
            ev.intentExtras().keys.toList())
        val old = HazardEvent.fromJson("{\"hazard_type\":\"POLICE\",\"confidence\":0.9,\"source\":\"pi\",\"ts\":5.0," +
            "\"frame_index\":3,\"bbox\":null,\"label\":\"police_vehicle\",\"lat\":null,\"lon\":null,\"schema\":1,\"extra\":7}")
        assertEquals(3, old.frameIndex); assertEquals("police_vehicle", old.label)
        assertNull(old.sinceFirstSeenS); assertNull(old.speedMps); assertNull(old.speedSource); assertNull(old.travelledM)
        val bare = HazardEvent.fromJson("{\"hazard_type\":\"CRASH\"}")
        assertEquals("pi", bare.source); assertEquals(1.0, bare.confidence, 0.0); assertEquals(1, bare.schema)
        // null offset fields are written as null
        assertTrue(JSONObject(HazardEvent("POLICE", 0.9).toJson()).isNull("travelled_m"))
    }

    // --------------------------------------------------------------------------------------- tally and log
    @Test
    fun tallyStatusText() {
        val t = DriveTally()
        assertNull(t.statusText())
        t.add("broadcast")
        assertEquals("qualified 1 = broadcast 1 + held back 0", t.statusText())
        t.add("broadcast")
        for (r in listOf("cooldown", "waze", "send_error")) t.add("held_back", r)
        assertEquals("qualified 5 = broadcast 2 (dry run) + held back 3 (cooldown 1, on Waze 1, send error 1)",
            t.statusText(dryRun = true))
        t.add("held_back", "low_light")                       // a hold point added later shows up as it comes
        assertEquals(mapOf("cooldown" to 1, "waze" to 1, "send_error" to 1, "low_light" to 1), t.heldBackByReason)
        assertTrue(t.statusText()!!.endsWith("held back 4 (cooldown 1, on Waze 1, send error 1, low light 1)"))
        assertEquals(t.qualified, t.broadcast + t.heldBack)
    }

    @Test
    fun driveLogLines() {
        val dir = Files.createTempDirectory("drive").toFile()
        val started = 1764331503.0
        val f = DriveLog.newFile(dir, started)
        assertEquals(DriveLog.fileName(started), f.name)
        assertTrue(f.name.startsWith("drive_") && f.name.endsWith(".jsonl"))
        val log = DriveLog(f, "video:clip.mp4", dryRun = true, clock = { started })
        log.event(HazardEvent("HAZARD_ON_ROAD_CONSTRUCTION", 0.8, ts = started + 3, sinceFirstSeenS = 0.75),
            DriveTally.BROADCAST, t = 12.0)
        log.event(HazardEvent("POLICE", 0.9, ts = started + 4), DriveTally.HELD_BACK, "waze", 13.0,
            WazeAlert("POLICE", "Police · 0.2 mi", 320.0))
        val o = Odometer()
        o.update(0.0, 10.0); o.update(2.0, 10.0)
        log.summary("stopped", 20, o)
        log.close()
        log.event(HazardEvent("POLICE", 0.9), DriveTally.BROADCAST)          // after close: not written
        val recs = f.readLines().map { JSONObject(it) }
        assertEquals(listOf("start", "event", "event", "summary"), recs.map { it.getString("record") })
        val st = recs[0]
        assertEquals(1, st.getInt("log")); assertEquals(started, st.getDouble("ts"), 0.0)
        assertEquals("video:clip.mp4", st.getString("source")); assertTrue(st.getBoolean("dry_run"))
        assertTrue(st.isNull("target_package")); assertEquals(false, st.getBoolean("gps_speed"))
        assertEquals(listOf("record", "log", "ts", "source", "dry_run", "target_package", "gps_speed", "waze_reader"),
            keyOrder(f.readLines()[0]))
        assertEquals(false, st.getBoolean("waze_reader"))
        assertEquals(listOf("record", "t", "outcome", "reason", "event"), keyOrder(f.readLines()[1]))
        assertEquals("broadcast", recs[1].getString("outcome")); assertTrue(recs[1].isNull("reason"))
        assertEquals(12.0, recs[1].getDouble("t"), 0.0)
        assertEquals(0.75, recs[1].getJSONObject("event").getDouble("since_first_seen_s"), 0.0)
        assertEquals("waze", recs[2].getString("reason"))
        assertEquals("POLICE", recs[2].getJSONObject("waze").getString("hazard_type"))
        val s = recs[3]
        assertEquals(2, s.getInt("qualified")); assertEquals(1, s.getInt("broadcast"))
        assertTrue(f.readLines()[3].contains("\"held_back_by_reason\":{\"cooldown\":0,\"waze\":1,\"send_error\":0}"))
        assertEquals(20, s.getInt("frames")); assertEquals("stopped", s.getString("ended"))
        assertEquals(20.0, s.getDouble("travelled_m"), 0.0)
        assertEquals(2.0, s.getDouble("speed_known_s"), 0.0); assertEquals(2.0, s.getDouble("frame_time_s"), 0.0)
        // a second run in the same second gets its own file
        assertEquals(f.name.removeSuffix(".jsonl") + "_2.jsonl", DriveLog.newFile(dir, started).name)
        dir.deleteRecursively()
    }

    @Test
    fun aTcpEventLineSaysViaTcp() {
        val f = Files.createTempFile("drive", ".jsonl").toFile()
        val log = DriveLog(f, "tcp", dryRun = null)
        log.event(HazardEvent("POLICE", 0.9, source = "pi", ts = 5.0, sinceFirstSeenS = 0.4), DriveTally.BROADCAST,
            via = "tcp")
        log.event(HazardEvent("CRASH", 0.9, source = "pi"), DriveTally.HELD_BACK, "cooldown", via = "tcp")
        log.close()
        val lines = f.readLines()
        // "via" sits after the reason, so a camera line keeps the keys and the order it had
        assertEquals(listOf("record", "t", "outcome", "reason", "via", "event"), keyOrder(lines[1]))
        val e = JSONObject(lines[1])
        assertTrue(e.isNull("t")); assertEquals("tcp", e.getString("via"))
        assertEquals(0.4, e.getJSONObject("event").getDouble("since_first_seen_s"), 0.0)
        assertEquals("cooldown", JSONObject(lines[2]).getString("reason"))
        assertEquals("tcp", JSONObject(lines[2]).getString("via"))
        assertEquals(2, log.tally.qualified); assertEquals(1, log.tally.broadcast)
        assertEquals(mapOf("cooldown" to 1, "waze" to 0, "send_error" to 0), log.tally.heldBackByReason)
        f.delete()
    }

    @Test
    fun aWazePinLine() {
        // twin of test_a_waze_pin_line: a pin the reader found, in screen pixels; drive_report reads past it
        val f = Files.createTempFile("drive", ".jsonl").toFile()
        val log = DriveLog(f, "camera", dryRun = true, clock = { 100.0 })
        log.wazePin(WazePin(301, 901, 46, "yellow", 24, 255, 255, "hazard", "dark", 0.0, 1.0), 1080, 2400)
        log.close()
        log.wazePin(WazePin(1, 1, 40, "orange", 9, 194, 250), 1080, 2400)        // after close: dropped
        val lines = f.readLines()
        assertEquals(2, lines.size)
        val o = JSONObject(lines[1])
        assertEquals(listOf("record", "ts", "kind", "fill", "icon", "x", "y", "r", "w", "h"), keyOrder(lines[1]))
        assertEquals("waze_pin", o.getString("record"))
        assertEquals(100.0, o.getDouble("ts"), 0.0)
        assertEquals(listOf("hazard", "yellow", "dark"), listOf(o.getString("kind"), o.getString("fill"), o.getString("icon")))
        assertEquals(listOf(301, 901, 46, 1080, 2400), listOf("x", "y", "r", "w", "h").map { o.getInt(it) })
        f.delete()
    }

    @Test
    fun aLateEventAfterCloseIsNeitherWrittenNorCounted() {
        // a TCP line of a run that has stopped: the summary and the tally still agree. Twin of
        // test_a_late_event_after_close_is_neither_written_nor_counted
        val f = Files.createTempFile("drive", ".jsonl").toFile()
        val log = DriveLog(f, "tcp", dryRun = true)
        log.event(HazardEvent("POLICE", 0.9, source = "pi"), DriveTally.BROADCAST, via = "tcp")
        val summary = log.summary("stopped", 0)
        log.close()
        log.event(HazardEvent("CRASH", 0.9, source = "pi"), DriveTally.HELD_BACK, "cooldown", via = "tcp")
        log.summary("stopped", 0)
        log.close()
        assertEquals(listOf("start", "event", "summary"), f.readLines().map { JSONObject(it).getString("record") })
        assertEquals(1, log.tally.qualified); assertEquals(0, log.tally.heldBack)
        assertEquals(summary, f.readLines().last())
        f.delete()
    }

    @Test
    fun aPositionIsNeverWritten() {
        // whatever the event holds (a sender over TCP may fill lat / lon): twin of test_a_position_is_never_written
        val f = Files.createTempFile("drive", ".jsonl").toFile()
        val log = DriveLog(f, "tcp", dryRun = null)
        val ev = HazardEvent("POLICE", 0.9, source = "pi", ts = 5.0, lat = 12.3456, lon = -45.6789)
        log.event(ev, DriveTally.BROADCAST, via = "tcp")
        log.event(ev, DriveTally.HELD_BACK, "cooldown", via = "tcp")
        log.close()
        val events = f.readLines().drop(1).map { JSONObject(it).getJSONObject("event") }
        assertEquals(2, events.size)
        assertTrue(events.all { it.isNull("lat") && it.isNull("lon") && it.getString("hazard_type") == "POLICE" })
        assertFalse(f.readText().contains("12.34") || f.readText().contains("45.67"))
        assertEquals(12.3456, ev.lat!!, 0.0)        // the caller's event is left as it was
        f.delete()
    }

    /** Top-level keys of a JSON object line in the order written (org.json does not keep the order). */
    private fun keyOrder(line: String): List<String> {
        val o = JSONObject(line)
        val keys = o.keys().asSequence().toList()
        return keys.sortedBy { line.indexOf("\"$it\":") }
    }
}
