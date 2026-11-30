package com.wazeomatic.detector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.tan

/** Twin of tests/test_shoulder.py. */
class ShoulderCarsTest {
    private val w = 1280
    private val h = 720
    private val aspect = w.toDouble() / h
    private val fy = 0.5 / tan(Math.toRadians(35.0)) * aspect

    /** A car box meeting a flat road [ahead] m ahead and [side] m to the right (hfov 70, 1.3 m, horizon 0.5). */
    private fun at(ahead: Double, side: Double, height: Double? = null, shape: Double = 1.2): BBox {
        val dv = fy * 1.3 / ahead
        val cx = 0.5 + side * dv / (1.3 * aspect)
        val bh = height ?: (1.5 * dv / 1.3)
        val bw = bh * shape / aspect
        return BBox(cx.toFloat(), (0.5 + dv - bh / 2).toFloat(), bw.toFloat(), bh.toFloat())
    }

    private fun car(b: BBox, conf: Float = 0.8f, label: String = "car") = Detection(label, conf, b, "coco")

    private fun drive(sc: ShoulderCars, closing: Double, side: Double = 4.0, start: Double = 60.0, n: Int = 40,
                      gps: Double? = null, shape: Double = 1.2, label: String = "car", t0: Double = 0.0): Int {
        var fired = 0
        for (k in 0 until n) {
            val t = t0 + k / 6.0
            val ahead = start - closing * (t - t0)
            if (ahead < 6.5) break
            if (sc.update(t, w, h, listOf(car(at(ahead, side, shape = shape), label = label)), gps).isNotEmpty()) fired++
        }
        return fired
    }

    @Test
    fun groundPointOnAFlatRoad() {
        val g = ShoulderCars().groundPoint(at(20.0, 4.0), aspect)!!
        assertEquals(20.0, g.first, 1e-4)
        assertEquals(4.0, g.second, 1e-4)
        assertNull(ShoulderCars().groundPoint(BBox(0.5f, 0.4f, 0.1f, 0.1f), aspect))
        assertEquals(4.0, ShoulderCars(driveSide = "left").groundPoint(at(20.0, -4.0), aspect)!!.second, 1e-4)
    }

    @Test
    fun aCarStandingOnTheShoulderWhileWeDriveFast() {
        val sc = ShoulderCars()
        var first: Detection? = null
        var fired = 0
        for (k in 0 until 40) {
            val t = k / 6.0
            val ahead = 60.0 - 30.0 * t
            if (ahead < 6.5) break
            val out = sc.update(t, w, h, listOf(car(at(ahead, 4.0))))
            if (out.isNotEmpty()) { fired++; if (first == null) first = out[0] }
        }
        assertTrue(fired >= 5)
        assertEquals(ShoulderCars.LABEL, first!!.label)
        assertEquals("scene", first!!.model)
        val r = sc.lastTracks[0]
        assertTrue(r.standing)
        assertEquals(30.0, r.closing, 0.5)
        assertEquals(30.0, r.growth, 1.0)
    }

    @Test
    fun slowClosingIsACarDrivingOurWayOrTownDriving() {
        assertEquals(0, drive(ShoulderCars(), 12.0))
        assertEquals(0, drive(ShoulderCars(), 22.0))
        assertEquals(0, drive(ShoulderCars(), -3.0, start = 20.0))
    }

    @Test
    fun onlyBesideTheRoadOnOurSide() {
        assertEquals(0, drive(ShoulderCars(), 30.0, side = 0.0))
        assertEquals(0, drive(ShoulderCars(), 30.0, side = -4.0))
        assertEquals(0, drive(ShoulderCars(), 30.0, side = 12.0))
        assertTrue(drive(ShoulderCars(driveSide = "left"), 30.0, side = -4.0) >= 5)
    }

    @Test
    fun aVehicleSeenFromTheSideIsNotOnTheShoulder() {
        assertEquals(0, drive(ShoulderCars(), 30.0, shape = 3.0))
        assertTrue(drive(ShoulderCars(), 30.0, label = "truck") >= 5)
        assertEquals(0, drive(ShoulderCars(), 30.0, label = "person"))
    }

    @Test
    fun smallFaintAndHoodBoxesAreLeftOut() {
        val faint = ShoulderCars().also { it.update(0.0, w, h, listOf(car(at(20.0, 4.0), conf = 0.2f))) }
        assertTrue(faint.lastTracks.isEmpty())
        val tiny = ShoulderCars().also { it.update(0.0, w, h, listOf(car(at(20.0, 4.0, height = 0.02)))) }
        assertTrue(tiny.lastTracks.isEmpty())
        val ok = ShoulderCars().also { it.update(0.0, w, h, listOf(car(at(20.0, 4.0)))) }
        assertEquals(1, ok.lastTracks.size)
        val low = car(at(7.0, 2.0))                                     // bottom edge at 0.74
        assertTrue(ShoulderCars().also { it.update(0.0, w, h, listOf(low), hoodFrac = 0.3) }.lastTracks.isEmpty())
        assertEquals(1, ShoulderCars().also { it.update(0.0, w, h, listOf(low)) }.lastTracks.size)
    }

    @Test
    fun shortTracksDoNotCount() {
        assertEquals(0, drive(ShoulderCars(ShoulderConfig(minSpanS = 1.0)), 30.0, n = 5))
    }

    @Test
    fun twoCarsKeepTheirOwnTracks() {
        val sc = ShoulderCars()
        var hits = 0
        for (k in 0 until 30) {
            val t = k / 6.0
            val merging = at(30.0 - 3.0 * t, 3.0)
            val dets = mutableListOf(car(merging))
            if (60.0 - 30.0 * t > 6.5) dets.add(car(at(60.0 - 30.0 * t, 4.0)))
            val out = sc.update(t, w, h, dets)
            assertTrue(out.all { abs(it.bbox.cx - merging.cx) > 1e-6 })
            hits += out.size
        }
        assertTrue(hits >= 5)
    }

    private fun gpsRun(speeds: List<Double>, dt: Double = 0.5): ShoulderCars {
        val sc = ShoulderCars()
        for ((k, v) in speeds.withIndex()) sc.update(k * dt, w, h, emptyList(), v)
        return sc
    }

    @Test
    fun fastRoadNeedsSustainedGpsSpeed() {
        assertTrue(gpsRun(List(32) { 28.0 }).highway)
        assertFalse(gpsRun(List(10) { 28.0 }).highway)
        assertFalse(gpsRun(List(32) { 22.0 }).highway)
        assertFalse(gpsRun(List(20) { 28.0 } + List(12) { 8.0 }).highway)
        assertTrue(gpsRun(List(29) { 28.0 } + List(3) { 12.0 }).highway)
    }

    @Test
    fun withGpsTheClosingSpeedMustMatchIt() {
        fun run(gps: Double, closing: Double) = drive(gpsRun(List(32) { gps }), closing, gps = gps, t0 = 16.0)
        assertTrue(run(30.0, 30.0) >= 5)
        assertEquals(0, run(30.0, 44.0))
        assertEquals(0, run(40.0, 26.0))
        assertTrue(run(27.0, 21.0) >= 5)
        assertEquals(0, drive(ShoulderCars(), 21.0))
        assertEquals(0, drive(ShoulderCars(), 30.0, gps = 30.0))
    }

    @Test
    fun theTwoClosingSpeedsMustAgree() {
        fun run(grow: Double): Int {
            val sc = ShoulderCars()
            var n = 0
            for (k in 0 until 40) {
                val t = k / 6.0
                val ahead = 60.0 - 30.0 * t
                if (ahead < 6.5) break
                val hgt = at(ahead, 4.0).h.toDouble() * Math.pow(60.0 / ahead, grow)
                if (sc.update(t, w, h, listOf(car(at(ahead, 4.0, height = hgt)))).isNotEmpty()) n++
            }
            return n
        }
        assertTrue(run(0.0) >= 5)
        assertEquals(0, run(0.5))
    }

    @Test
    fun offByDefaultAndReportedThroughTheSceneLayer() {
        val img = RgbImage(w, h, IntArray(w * h))
        assertNull(SceneAnalyzer(SceneConfig()).shoulder)
        assertTrue(SceneAnalyzer(SceneConfig()).shoulderCars(0.0, img, listOf(car(at(20.0, 4.0)))).isEmpty())
        val scene = SceneAnalyzer(SceneConfig(shoulderCars = true))
        var now = 0.0
        val rm = ReportManager(ReportConfig(), "phone") { now }
        val events = mutableListOf<HazardEvent>()
        for (k in 0 until 11) {
            now = k / 6.0
            events += rm.update(scene.shoulderCars(now, img, listOf(car(at(60.0 - 30.0 * now, 4.0)))))
        }
        assertEquals(listOf("HAZARD_SHOULDER_CAR_STOPPED"), events.map { it.hazardType })
    }

    @Test
    fun aPoliceCarIsThePoliceRules() {
        // the vehicle classifier keeps the COCO box beside its police box: a sure police box takes the car out
        fun run(label: String, conf: Float, shift: Double = 0.0): Int {
            val sc = ShoulderCars()
            var n = 0
            for (k in 0 until 40) {
                val t = k / 6.0
                val ahead = 60.0 - 30.0 * t
                if (ahead < 6.5) break
                val b = at(ahead, 4.0)
                val p = BBox((b.cx + shift * b.w).toFloat(), b.cy, b.w, b.h)
                if (sc.update(t, w, h, listOf(car(b), Detection(label, conf, p, "vehicle"))).isNotEmpty()) n++
            }
            return n
        }
        assertEquals(0, run("police_vehicle", 0.95f))
        assertEquals(0, run("police_vehicle_pending", 0.95f))     // not yet read as standing
        assertEquals(0, run("police_vehicle_moving", 0.90f))
        assertTrue(run("police_vehicle", 0.07f) >= 5)             // a civilian car's police score
        assertTrue(run("police_vehicle", 0.95f, shift = 1.0) >= 5) // a police box on another car
        assertTrue(run("ambulance", 0.95f) >= 5)
    }

    @Test
    fun aPoliceCarOnTheShoulderGivesNoCarOnShoulderReport() {
        val img = RgbImage(w, h, IntArray(w * h))
        val scene = SceneAnalyzer(SceneConfig(shoulderCars = true))
        var now = 0.0
        val rm = ReportManager(ReportConfig(), "phone") { now }
        val events = mutableListOf<HazardEvent>()
        for (k in 0 until 11) {
            now = k / 6.0
            val b = at(60.0 - 30.0 * now, 4.0)
            events += rm.update(scene.shoulderCars(now, img, listOf(car(b), Detection("police_vehicle", 0.95f, b, "vehicle"))))
        }
        assertFalse(events.any { it.hazardType == "HAZARD_SHOULDER_CAR_STOPPED" })
    }
}
