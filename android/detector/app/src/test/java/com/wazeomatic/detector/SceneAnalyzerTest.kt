package com.wazeomatic.detector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random
import kotlin.math.pow

/**
 * Mirrors tests/test_scene.py. Python builds BGR images; these are RGB, so a Python (255, 40, 0) bar is
 * RGB (0, 40, 255) here (blue) and (0, 0, 255) is RGB (255, 0, 0) (red).
 */
class SceneAnalyzerTest {
    private val car = BBox(0.5f, 0.5f, 0.3f, 0.3f)
    private val blue = intArrayOf(0, 40, 255)
    private val red = intArrayOf(255, 0, 0)

    private fun frameWithBar(rgb: IntArray? = null, h: Int = 360, w: Int = 640): RgbImage {
        val img = RgbImage.filled(w, h, 90, 90, 90)
        if (rgb != null) {           // a light bar across the top of the car box
            val y1 = ((0.5 - 0.15) * h).toInt()
            val x1 = ((0.5 - 0.15) * w).toInt()
            img.fill(x1, y1, x1 + (0.3 * w).toInt(), y1 + 12, rgb[0], rgb[1], rgb[2])
        }
        return img
    }

    private val textureBase: IntArray by lazy {
        // random 4 x 4 blocks over a 180 x 640 strip, as texture() in the Python test
        val h = 180
        val w2 = 640
        val rng = Random(0)
        val blocks = Array((h + 3) / 4) { IntArray((w2 + 3) / 4) { rng.nextInt(256) } }
        IntArray(h * w2) { i -> blocks[(i / w2) / 4][(i % w2) / 4] }
    }

    private fun texture(shift: Int, h: Int = 180, w: Int = 320): RgbImage {
        val base = textureBase
        val out = IntArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            val g = base[y * 640 + x + shift]
            out[y * w + x] = RgbImage.pack(g, g, g)
        }
        return RgbImage(w, h, out)
    }

    @Test
    fun everySceneLabelMapsToAHazard() {
        for ((label, key) in Schema.DEFAULT_CLASS_TO_HAZARD) assertTrue(label, key in Schema.HAZARD_TYPES)
        for (rule in defaultWeatherRules().values) assertTrue(rule.label, rule.label in Schema.DEFAULT_CLASS_TO_HAZARD)
        for (l in listOf("scene_traffic_standstill", "scene_traffic_heavy", "scene_crash", "scene_crash_other_side",
            "scene_police_other_side", "scene_lane_left", "scene_lane_center", "scene_lane_right", "scene_dark_signal",
            "scene_car_on_shoulder", "police_vehicle")) {
            assertTrue(l, l in Schema.DEFAULT_CLASS_TO_HAZARD)
        }
    }

    @Test
    fun lampFractionsColours() {
        var f = Lamps.fractions(frameWithBar(blue), car, topFrac = 0.6)
        assertTrue(f.blue > 0.02)
        assertEquals(0.0, f.red, 0.0)
        f = Lamps.fractions(frameWithBar(red), car, topFrac = 0.6)
        assertTrue(f.red > 0.02)
        assertEquals(0.0, f.blue, 0.0)
    }

    @Test
    fun alternations() {
        assertEquals(5, Lamps.alternations(listOf(0.0, 1.0, 0.0, 1.0, 0.0, 1.0), 0.5))
        assertEquals(0, Lamps.alternations(listOf(1.0, 1.0, 1.0, 1.0, 1.0), 0.1))
        assertEquals(1, Lamps.alternations(listOf(0.0, 0.0, 1.0, 1.0, 1.0, 1.0), 0.5))   // brake lights coming on once
    }

    @Test
    fun lightBarFlashingIsDetectedAndBrakeLightsAreNot() {
        val cars = listOf(Detection("car", 0.9f, car))
        val lights = EmergencyLights()
        val hits = ArrayList<Detection>()
        for (i in 0 until 20) hits += lights.update(i * 0.1, frameWithBar(if (i % 2 == 1) blue else red), cars)
        assertTrue(hits.isNotEmpty())
        assertEquals("emergency_lights", hits.last().label)
        val steady = EmergencyLights()
        val none = ArrayList<Detection>()
        for (i in 0 until 20) none += steady.update(i * 0.1, frameWithBar(red), cars)
        assertTrue(none.isEmpty())
    }

    @Test
    fun egoMotionStationaryVsMoving() {
        val still = EgoMotion()
        val moving = EgoMotion()
        for (i in 0 until 10) {
            still.update(i * 0.1, texture(0), emptyList())
            moving.update(i * 0.1, texture(i * 6), emptyList())
        }
        assertEquals("stationary", still.state(1.0))
        assertNotEquals("stationary", moving.state(1.0))
        val gps = EgoMotion()
        gps.setGpsSpeed(20.0, 0.0)
        assertEquals("moving", gps.state(1.0))
        assertEquals("stationary", gps.state(6.0))      // stale GPS: back to the image (no frames: flow 0)
    }

    /** Flat grey (overcast sky, smooth asphalt) over all but the bottom 40 %, which has 8 px stripes moved by [shift] px. */
    private fun roadBand(shift: Int, h: Int = 180, w: Int = 320): RgbImage {
        val out = IntArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            val g = if (y < h * 3 / 5) 120 else if (((x + shift) / 8) % 2 == 0) 60 else 200
            out[y * w + x] = RgbImage.pack(g, g, g)
        }
        return RgbImage(w, h, out)
    }

    @Test
    fun texturedEgoMotionCountsOnlyTexturedPixels() {
        // test_textured_ego_motion_counts_only_textured_pixels: most of the frame is flat and never changes, at any
        // speed (the default reads stationary); over the textured pixels the change is large. Same number as the Python.
        val plain = EgoMotion()
        val moving = EgoMotion(textured = true)
        val still = EgoMotion(textured = true)
        for (i in 0 until 10) {
            plain.update(i * 0.1, roadBand(i * 6), emptyList())
            moving.update(i * 0.1, roadBand(i * 6), emptyList())
            still.update(i * 0.1, roadBand(0), emptyList())
        }
        assertEquals(0.0, plain.flow, 0.0)
        assertEquals("stationary", plain.state(1.0))
        assertEquals(1.48488, moving.flow, 1e-4)
        assertEquals("moving", moving.state(1.0))
        assertEquals(0.0, still.flow, 0.0)
        assertEquals("stationary", still.state(1.0))
    }

    @Test
    fun texturedEgoMotionScalesALongFrameGapByAPower() {
        // test_textured_ego_motion_scales_a_long_frame_gap_by_a_power: the same change per frame at 2 fps instead of 10
        val ego = EgoMotion(textured = true)
        for (i in 0 until 10) ego.update(i * 0.5, roadBand(i * 6), emptyList())
        assertEquals(1.48488 * 0.2.pow(0.8), ego.flow, 1e-4)
        assertEquals("moving", ego.state(5.0))
    }

    @Test
    fun texturedEgoMotionIgnoresTheTopOfTheFrame() {
        // test_textured_ego_motion_ignores_the_top_of_the_frame: texture moving only in the top third is not the car moving
        val ego = EgoMotion(textured = true)
        for (i in 0 until 10) {
            val img = roadBand(0)
            val moved = texture(i * 6)
            for (y in 0 until 60) for (x in 0 until 320) img.argb[y * 320 + x] = moved.argb[y * 320 + x]
            ego.update(i * 0.1, img, emptyList())
        }
        assertEquals("stationary", ego.state(1.0))
    }

    /** (first frame, second frame) gradient of each 16 px column segment in [mixedBand]; MIXED_ROWS in the Python. */
    private val mixedRows: Map<Int, List<Pair<Int, Int>>> = mapOf(
        24 to List(6) { 130 to 130 } + List(8) { 100 to 90 } + List(5) { 4 to 1 },
        25 to List(9) { 20 to 14 } + listOf(2 to -2, 2 to -2, 3 to -1, 1 to -1),
    )

    /** Flat grey except rows 24-25 of 45: each 16 px segment a square wave of 8 px bars of that segment's gradient. */
    private fun mixedBand(second: Int, h: Int = 180, w: Int = 320): RgbImage {
        val out = IntArray(w * h) { RgbImage.pack(120, 120, 120) }
        for ((r, segs) in mixedRows) for (x in 0 until minOf(w, 16 * segs.size)) {
            val amp = if (second == 0) segs[x / 16].first else segs[x / 16].second
            val g = 120 + amp * ((x / 8) % 2)
            for (y in 4 * r until 4 * r + 4) out[y * w + x] = RgbImage.pack(g, g, g)
        }
        return RgbImage(w, h, out)
    }

    @Test
    fun texturedEgoMotionFloorAndMedian() {
        // test_textured_ego_motion_floor_and_median: relative changes 0, 0.1, 0.3 and 0.75 (gradient exactly 4) with a
        // median of 0.2; moving gradients of 1-3 are under the floor. Same number as the Python.
        val ego = EgoMotion(textured = true)
        for (i in 0 until 10) ego.update(i * 0.1, mixedBand(i % 2), emptyList())
        assertEquals(0.2 * (1 - 0.6.pow(9)), ego.flow, 1e-5)
        assertEquals("slow", ego.state(1.0))
    }

    @Test
    fun texturedEgoMotionIsOptInWithItsOwnThresholds() {
        // test_textured_ego_motion_is_opt_in_with_its_own_thresholds, and the ego_textured setting reaches it
        val plain = SceneAnalyzer().ego
        assertFalse(plain.textured)
        assertEquals(0.6, plain.stationaryThr, 0.0)
        assertEquals(2.5, plain.slowThr, 0.0)
        val ego = SceneAnalyzer(SceneConfig(egoTextured = true)).ego
        assertTrue(ego.textured)
        assertEquals(0.15, ego.stationaryThr, 0.0)
        assertEquals(0.35, ego.slowThr, 0.0)
        assertEquals(0.1, EgoMotion(textured = true, stationaryThr = 0.1).stationaryThr, 0.0)
        assertFalse(Settings().sceneConfigOrNull()!!.egoTextured)
        assertTrue(Settings(egoTextured = true).sceneConfigOrNull()!!.egoTextured)
    }

    @Test
    fun egoMasksVehicleBoxes() {
        // only the part under a car changes: masked, so the view reads as stationary
        val ego = EgoMotion()
        val box = listOf(Detection("car", 0.9f, BBox(0.5f, 0.4f, 0.5f, 0.6f)))
        for (i in 0 until 10) {
            val img = texture(0)
            val moved = texture(i * 6)
            for (y in (0.1 * 180).toInt() until (0.7 * 180).toInt()) for (x in (0.25 * 320).toInt() until (0.75 * 320).toInt()) {
                img.argb[y * 320 + x] = moved.argb[y * 320 + x]
            }
            ego.update(i * 0.1, img, box)
        }
        assertEquals("stationary", ego.state(1.0))
    }

    private fun runScene(
        cfg: SceneConfig, frames: Int, dets: (Double) -> List<Detection>,
        weather: ((Double) -> Map<String, Float>)? = null, dt: Double = 0.5, image: RgbImage? = null,
    ): List<Set<String>> {
        val sa = SceneAnalyzer(cfg)
        val img = image ?: texture(0)
        return (0 until frames).map { i ->
            val t = i * dt
            sa.update(t, img, dets(t), weather?.invoke(t)).map { it.label }.toSet()
        }
    }

    private fun queueAhead(@Suppress("UNUSED_PARAMETER") t: Double) = listOf(
        Detection("car", 0.9f, BBox(0.5f, 0.55f, 0.25f, 0.2f)),
        Detection("car", 0.8f, BBox(0.2f, 0.55f, 0.1f, 0.1f)),
        Detection("car", 0.8f, BBox(0.8f, 0.55f, 0.1f, 0.1f)),
    )

    /** Traffic rules on a scripted speed (the GPS hook sets the ego state); queueAhead in every frame. */
    private fun runSpeeds(seconds: Double, dt: Double = 0.5, speed: (Int, Double) -> Double): List<Set<String>> {
        val sa = SceneAnalyzer(SceneConfig(enabled = setOf("traffic")))
        val img = texture(0)
        return (0 until (seconds / dt).toInt()).map { i ->
            val t = i * dt
            sa.ego.setGpsSpeed(speed(i, t), t)
            sa.update(t, img, queueAhead(t)).map { it.label }.toSet()
        }
    }

    @Test
    fun standstillSurvivesAFewSlowReadings() {
        val labels = runSpeeds(85.0) { i, _ -> if (i % 12 == 0) 2.0 else 0.0 }
        assertTrue("scene_traffic_standstill" in labels.last())
        val creeping = runSpeeds(85.0) { i, _ -> if (i % 4 == 0) 2.0 else 0.0 }
        assertFalse(creeping.any { "scene_traffic_standstill" in it })
    }

    @Test
    fun freeDrivingThatReadsSlowIsNotHeavyTraffic() {
        val pattern = List(14) { 3.0 } + List(5) { 10.0 } + listOf(0.0)
        val labels = runSpeeds(170.0) { i, _ -> pattern[i % pattern.size] }
        assertFalse(labels.any { "scene_traffic_heavy" in it })
    }

    @Test
    fun stopAndGoIsHeavyTraffic() {
        val labels = runSpeeds(170.0) { _, t -> if (t % 40 < 20) 0.0 else 3.0 }
        assertTrue("scene_traffic_heavy" in labels.last())
        assertFalse(labels.any { "scene_traffic_standstill" in it })
    }

    @Test
    fun standstillAfterLongStop() {
        val labels = runScene(SceneConfig(enabled = setOf("traffic")), 170, ::queueAhead)
        assertFalse("scene_traffic_standstill" in labels[100])      // 50 s: could be a red light
        assertTrue("scene_traffic_standstill" in labels.last())    // 85 s stopped behind a car
    }

    @Test
    fun redLightVetoesStandstill() {
        val sa = SceneAnalyzer(SceneConfig(enabled = setOf("traffic")))
        val img = texture(0)
        val h = img.height
        val w = img.width
        img.fill((0.485 * w).toInt(), (0.14 * h).toInt(), (0.515 * w).toInt(), (0.18 * h).toInt(), 255, 0, 0)   // lit red lamp
        var last = emptySet<String>()
        for (i in 0 until 170) {
            val t = i * 0.5
            last = sa.update(t, img, queueAhead(t) + Detection("traffic light", 0.9f, BBox(0.5f, 0.2f, 0.04f, 0.14f)))
                .map { it.label }.toSet()
        }
        assertFalse("scene_traffic_standstill" in last)
    }

    @Test
    fun darkSignalsNeedTwoHeadsAndNoLitOne() {
        val twoDark = { _: Double ->
            listOf(Detection("traffic light", 0.9f, BBox(0.4f, 0.2f, 0.04f, 0.14f)),
                Detection("traffic light", 0.9f, BBox(0.6f, 0.2f, 0.04f, 0.14f)))
        }
        val grey = RgbImage.filled(320, 180, 60, 60, 60)            // unlit housings
        val cfg = SceneConfig(enabled = setOf("signals"))
        val labels = runScene(cfg, 12, twoDark, image = grey)
        assertTrue("scene_dark_signal" in labels.last())
        assertFalse("scene_dark_signal" in labels[3])
        assertTrue(runScene(cfg, 12, { t -> twoDark(t).take(1) }, image = grey).none { "scene_dark_signal" in it })
        val lit = grey.copy().fill((0.585 * 320).toInt(), (0.14 * 180).toInt(), (0.615 * 320).toInt(), (0.18 * 180).toInt(), 0, 200, 0)
        assertTrue(runScene(cfg, 12, twoDark, image = lit).none { "scene_dark_signal" in it })
    }

    @Test
    fun blockedLaneSide() {
        fun cones(vararg xs: Double) = { _: Double -> xs.map { Detection("cone", 0.8f, BBox(it.toFloat(), 0.7f, 0.03f, 0.06f)) } }
        val cfg = SceneConfig(enabled = setOf("lanes"))
        assertTrue("scene_lane_right" in runScene(cfg, 4, cones(0.55, 0.62, 0.7, 0.78)).last())
        assertTrue("scene_lane_left" in runScene(cfg, 4, cones(0.22, 0.3, 0.38, 0.46)).last())
        assertTrue(runScene(cfg, 4, cones(0.85, 0.9, 0.95)).all { s -> s.none { it.startsWith("scene_lane") } })
    }

    @Test
    fun blockedLaneIgnoresDistantCurbsideCones() {
        val far = { _: Double -> listOf(0.58, 0.6, 0.62, 0.64).map { Detection("cone", 0.8f, BBox(it.toFloat(), 0.52f, 0.01f, 0.03f)) } }
        val labels = runScene(SceneConfig(enabled = setOf("lanes")), 8, far)
        assertTrue(labels.all { s -> s.none { it.startsWith("scene_lane") } })
    }

    @Test
    fun groundPointInvertsTheCameraModel() {
        val sa = SceneAnalyzer(SceneConfig(camHeightM = 1.3, horizonY = 0.5, hfovDeg = 70.0))
        val aspect = 16.0 / 9.0
        val fy = 0.5 / kotlin.math.tan(Math.toRadians(35.0)) * aspect
        val gy = 0.5 + fy * 1.3 / 10.0
        val cx = 0.5 + 1.8 * (gy - 0.5) / (1.3 * aspect)
        val b = BBox(cx.toFloat(), (gy - 0.02).toFloat(), 0.02f, 0.04f)
        val g = sa.groundPoint(b, aspect)!!
        assertEquals(10.0, g.first, 1e-3)
        assertEquals(1.8, g.second, 1e-3)
        assertEquals(1.0, sa.laneOffset(b, aspect)!!, 1e-3)
        assertNull(sa.laneOffset(BBox(0.5f, 0.49f, 0.02f, 0.02f), aspect))
    }

    @Test
    fun blockedLaneNeedsOneSideHeld() {
        val cfg = SceneConfig(enabled = setOf("lanes"))
        val flip = { t: Double ->
            listOf(0.55, 0.62, 0.7).map { x ->
                Detection("cone", 0.8f, BBox((if (t.toInt() % 2 == 1) x else 1 - x).toFloat(), 0.7f, 0.03f, 0.06f))
            }
        }
        assertTrue(runScene(cfg, 24, flip, dt = 0.25).all { s -> s.none { it.startsWith("scene_lane") } })
        val one = { _: Double -> listOf(0.55, 0.62, 0.7).map { Detection("cone", 0.8f, BBox(it.toFloat(), 0.7f, 0.03f, 0.06f)) } }
        val labels = runScene(cfg, 4, one)
        assertTrue(labels[2].none { it.startsWith("scene_lane") })
        assertTrue("scene_lane_right" in labels[3])
    }

    @Test
    fun weatherNeedsHoldTime() {
        val cfg = SceneConfig(enabled = setOf("weather"))
        val labels = runScene(cfg, 60, { emptyList() }, { mapOf("clear" to 0.05f, "fog" to 0.95f) })
        assertFalse("scene_fog" in labels[20])
        assertTrue("scene_fog" in labels.last())
        val brief = { t: Double -> mapOf("fog" to if (t < 5) 0.95f else 0f, "clear" to if (t < 5) 0.05f else 1f) }
        assertTrue(runScene(cfg, 60, { emptyList() }, brief).none { "scene_fog" in it })
    }

    private class StubLights : EmergencyLights() {
        override fun update(t: Double, img: RgbImage, dets: List<Detection>): List<Detection> =
            dets.filter { it.label != "car" }.map { Detection("emergency_lights", 0.8f, it.bbox, "lights") }
    }

    @Test
    fun crashNeedsRespondersOnScene() {
        fun responders(t: Double): List<Detection> {
            val grow = (1 + t * 0.2).toFloat()
            return listOf(Detection("ambulance", 0.9f, BBox(0.6f, 0.5f, 0.1f * grow, 0.1f * grow), "vehicle"),
                Detection("police_vehicle", 0.9f, BBox(0.7f, 0.5f, 0.08f * grow, 0.08f * grow), "vehicle"))
        }
        val sa = SceneAnalyzer(SceneConfig(enabled = setOf("crash"))).apply { lights = StubLights() }
        var out = emptySet<String>()
        for (i in 0 until 12) out = sa.update(i * 0.5, texture(i * 6), responders(i * 0.5)).map { it.label }.toSet()
        assertTrue("scene_crash" in out)
        // police alone at the roadside is a traffic stop: Police, not Crash
        val sb = SceneAnalyzer(SceneConfig(enabled = setOf("crash"))).apply { lights = StubLights() }
        out = emptySet()
        for (i in 0 until 12) out = sb.update(i * 0.5, texture(i * 6), responders(i * 0.5).drop(1)).map { it.label }.toSet()
        assertFalse("scene_crash" in out)
    }

    @Test
    fun crashNotForRespondersPassingAWaitingCar() {
        class AllLit : EmergencyLights() {
            override fun update(t: Double, img: RgbImage, dets: List<Detection>): List<Detection> =
                dets.map { Detection("emergency_lights", 0.8f, it.bbox, "lights") }
        }
        fun run(boxes: (Double) -> List<Detection>): Boolean {
            val sa = SceneAnalyzer(SceneConfig(enabled = setOf("crash"))).apply { lights = AllLit() }
            var fired = false
            for (i in 0 until 16) {
                val t = i * 0.5
                fired = fired || sa.update(t, texture(0), boxes(t)).any { it.label == "scene_crash" }
            }
            return fired
        }
        // we wait at a light; an ambulance and a police car drive across the frame
        assertFalse(run { t -> listOf(
            Detection("ambulance", 0.9f, BBox((0.1 + 0.1 * t).toFloat(), 0.5f, 0.12f, 0.12f), "vehicle"),
            Detection("police_vehicle", 0.9f, BBox((0.05 + 0.1 * t).toFloat(), 0.5f, 0.1f, 0.1f), "vehicle")) })
        // the same two parked at the scene ahead of us
        assertTrue(run { t -> listOf(
            Detection("ambulance", 0.9f, BBox((0.6 + 0.002 * kotlin.math.sin(t)).toFloat(), 0.5f, 0.12f, 0.12f), "vehicle"),
            Detection("police_vehicle", 0.9f, BBox(0.75f, 0.5f, 0.1f, 0.1f), "vehicle")) })
    }

    @Test
    fun crashKeepsTheOrderOfTheRespondersInAFrame() {
        // test_crash_keeps_the_order_of_the_responders_in_a_frame: the rule compares the first and the last third
        // of what it saw, so the order of two responders inside each frame changes the answer
        class AllLit : EmergencyLights() {
            override fun update(t: Double, img: RgbImage, dets: List<Detection>): List<Detection> =
                dets.map { Detection("emergency_lights", 0.8f, it.bbox, "lights") }
        }
        val big = Detection("ambulance", 0.9f, BBox(0.3f, 0.6f, 0.25f, 0.25f), "vehicle")
        val small = Detection("police_vehicle", 0.9f, BBox(0.7f, 0.6f, 0.05f, 0.05f), "vehicle")
        fun run(order: List<Detection>): List<Boolean> {
            val sa = SceneAnalyzer(SceneConfig(enabled = setOf("crash"))).apply { lights = AllLit() }
            return (0 until 24).map { i -> sa.update(i * 0.5, texture(i * 12), order).any { it.label == "scene_crash" } }
        }
        // while we drive, the small box first and the big one last reads as approaching on some frames
        assertTrue(run(listOf(small, big)).any { it })
        assertFalse(run(listOf(big, small)).any { it })
    }

    @Test
    fun crashNeedsLightsOnTheRespondersAndEndsWithThem() {
        val amb = Detection("ambulance", 0.9f, BBox(0.6f, 0.5f, 0.12f, 0.12f), "vehicle")
        val pol = Detection("police_vehicle", 0.9f, BBox(0.75f, 0.5f, 0.1f, 0.1f), "vehicle")
        val car = Detection("car", 0.9f, BBox(0.3f, 0.5f, 0.1f, 0.1f), "coco")
        class LitOn(val label: String) : EmergencyLights() {
            override fun update(t: Double, img: RgbImage, dets: List<Detection>): List<Detection> =
                dets.filter { it.label == label }.map { Detection("emergency_lights", 0.8f, it.bbox, "lights") }
        }
        fun run(litLabel: String, present: (Double) -> Boolean = { true }): List<Boolean> {
            val sa = SceneAnalyzer(SceneConfig(enabled = setOf("crash"))).apply { lights = LitOn(litLabel) }
            return (0 until 24).map { i ->
                val t = i * 0.5
                sa.update(t, texture(0), if (present(t)) listOf(amb, pol, car) else listOf(car)).any { it.label == "scene_crash" }
            }
        }
        // parked responders, but the flashing light is on a work truck next to them
        assertFalse(run("car").any { it })
        // lights on the responders: a crash, which stops once they are out of view
        val fired = run("ambulance") { it < 7.0 }
        assertTrue(fired.take(14).any { it })
        assertFalse(fired.drop(16).any { it })
    }

    @Test
    fun slipperyNeedsRainAndWetRoad() {
        val both = { _: Double -> mapOf("rain" to 0.9f, "clear" to 0.1f, "surface_wet" to 0.7f, "surface_dry" to 0.3f) }
        val rainOnly = { _: Double -> mapOf("rain" to 0.9f, "clear" to 0.1f, "surface_dry" to 0.95f, "surface_wet" to 0.05f) }
        val wetOnly = { _: Double -> mapOf("clear" to 0.95f, "rain" to 0.05f, "surface_wet" to 0.9f) }
        val cfg = SceneConfig(enabled = setOf("weather"))
        assertTrue("scene_slippery" in runScene(cfg, 140, { emptyList() }, both).last())
        for (fn in listOf(rainOnly, wetOnly)) assertTrue(runScene(cfg, 140, { emptyList() }, fn).none { "scene_slippery" in it })
        // no road-surface model loaded: rain alone, held, is Slippery road; the surface-only rules stay silent
        val noSurface = runScene(cfg, 140, { emptyList() }, { _: Double -> mapOf("rain" to 0.9f, "clear" to 0.1f) })
        assertTrue("scene_slippery" in noSurface.last())
        assertTrue(noSurface.none { "scene_flood" in it })
        assertTrue(runScene(cfg, 140, { emptyList() }, { _: Double -> mapOf("clear" to 0.95f, "rain" to 0.05f) })
            .none { "scene_slippery" in it })
    }

    @Test
    fun otherSideFromTheGroundPoint() {
        // test_other_side_from_the_ground_point
        val aspect = 16.0 / 9.0
        val sa = SceneAnalyzer(SceneConfig(horizonY = 0.5, hfovDeg = 70.0, camHeightM = 1.3))
        val dv = 0.5 / kotlin.math.tan(Math.toRadians(35.0)) * aspect * 1.3 / 25.0   // the box meets the road 25 m ahead
        fun at(lateral: Double) =                                                    // ... lateral m to the right
            BBox((0.5 + lateral * dv / (1.3 * aspect)).toFloat(), (0.5 + dv - 0.04).toFloat(), 0.06f, 0.08f)
        assertTrue(sa.otherSide(at(-5.0), aspect))                       // oncoming lane
        assertFalse(sa.otherSide(at(-1.0), aspect))                      // ahead in our lane
        assertFalse(sa.otherSide(at(4.0), aspect))                       // our side
        assertTrue(sa.otherSide(at(-4.1), aspect))                       // the 4 m line
        assertFalse(sa.otherSide(at(-3.9), aspect))
        assertFalse(sa.otherSide(BBox(0.1f, 0.3f, 0.05f, 0.05f), aspect))  // above the horizon: no ground point
        // left-hand traffic: mirrored
        val lht = SceneAnalyzer(SceneConfig(horizonY = 0.5, hfovDeg = 70.0, camHeightM = 1.3, driveSide = "left"))
        assertTrue(lht.otherSide(at(5.0), aspect))
        assertFalse(lht.otherSide(at(-5.0), aspect))
    }

    @Test
    fun crashOnTheOtherSideOfTheRoad() {
        // test_crash_on_the_other_side_of_the_road: lit responders stand ahead while we wait; Crash > Other side needs
        // every one of them to meet the road 4 m or more across the centre line
        class AllLit : EmergencyLights() {
            override fun update(t: Double, img: RgbImage, dets: List<Detection>): List<Detection> =
                dets.map { Detection("emergency_lights", 0.8f, it.bbox, "lights") }
        }
        fun labels(cfg: SceneConfig, ambX: Float, polX: Float): Set<String> {
            val sa = SceneAnalyzer(cfg).apply { lights = AllLit() }
            val boxes = listOf(Detection("ambulance", 0.9f, BBox(ambX, 0.5f, 0.12f, 0.12f), "vehicle"),
                Detection("police_vehicle", 0.9f, BBox(polX, 0.5f, 0.1f, 0.1f), "vehicle"))
            val out = HashSet<String>()
            for (i in 0 until 16) sa.update(i * 0.5, texture(0), boxes).mapTo(out) { it.label }
            return out.intersect(setOf("scene_crash", "scene_crash_other_side"))
        }
        val rht = SceneConfig(enabled = setOf("crash"))
        val lht = SceneConfig(enabled = setOf("crash"), driveSide = "left")
        // the ambulance meets the road 27 m ahead: 3.9 m right at x 0.6, 9.6 m left / right at x 0.25 / 0.75; the
        // police car 33 m ahead: 11.6 m right at x 0.75, 16.2 m left / right at x 0.15 / 0.85
        assertEquals(setOf("scene_crash"), labels(rht, 0.6f, 0.75f))                 // beside our lane
        assertEquals(setOf("scene_crash_other_side"), labels(rht, 0.25f, 0.15f))     // both across the road
        assertEquals(setOf("scene_crash"), labels(rht, 0.25f, 0.75f))                // one of them on our side
        assertEquals(setOf("scene_crash"), labels(lht, 0.25f, 0.15f))                // left-hand traffic: the left is ours
        assertEquals(setOf("scene_crash_other_side"), labels(lht, 0.75f, 0.85f))
    }

    @Test
    fun policeOtherSideIsOptIn() {
        // test_police_other_side_is_opt_in; the box meets the road 18 m to the left
        val far = { _: Double -> listOf(Detection("police_vehicle", 0.8f, BBox(0.1f, 0.5f, 0.1f, 0.1f), "vehicle")) }
        assertTrue(runScene(SceneConfig(enabled = emptySet()), 2, far).all { "scene_police_other_side" !in it })
        assertTrue("scene_police_other_side" in runScene(SceneConfig(enabled = emptySet(), policeOtherSide = true), 2, far).last())
        // left-hand traffic: the far side is the right
        assertTrue(runScene(SceneConfig(enabled = emptySet(), policeOtherSide = true, driveSide = "left"), 2, far)
            .all { "scene_police_other_side" !in it })
    }

    @Test
    fun featureListParsing() {
        assertEquals(setOf("traffic", "weather"), SceneConfig.parseFeatures(" Traffic, weather ,bogus"))
        assertTrue(SceneConfig.parseFeatures("none").isEmpty())
        assertEquals(SceneLabels.FEATURES.toSet(), SceneConfig().enabled)
    }
}
