package com.wazeomatic.detector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class HoodEstimatorTest {
    private val w = 160
    private val h = 90

    /** Scrolling noise texture (road) with an optional static band at the bottom. */
    private fun frames(n: Int, dashFrac: Float, still: Boolean = false): Sequence<FloatArray> {
        val rnd = Random(0)
        val texture = FloatArray(h * 3 * w) { rnd.nextInt(0, 255).toFloat() }
        val dash = FloatArray(h * w) { rnd.nextInt(60, 120).toFloat() }
        val cut = (h * (1 - dashFrac)).toInt()
        return (0 until n).asSequence().map { i ->
            val off = if (still) 0 else (i * 7) % (h * 2)
            val img = texture.copyOfRange(off * w, (off + h) * w)
            if (dashFrac > 0f) for (y in cut until h) for (x in 0 until w) img[y * w + x] = dash[y * w + x]
            img
        }
    }

    @Test
    fun findsStaticDashboardBand() {
        val est = HoodEstimator()
        var frac = 0f
        for (f in frames(60, 0.25f)) frac = est.update(f)
        assertTrue("got $frac", frac in 0.20f..0.30f)
    }

    @Test
    fun clampsToMinimumAndMaximum() {
        val est = HoodEstimator()
        var frac = 0f
        for (f in frames(60, 0f)) frac = est.update(f)
        assertEquals(0.10f, frac, 1e-6f)
        val est2 = HoodEstimator(maxFrac = 0.30f)
        for (f in frames(60, 0.4f)) frac = est2.update(f)
        assertEquals(0.30f, frac, 1e-6f)
    }

    /** A fixed frame from integers only, synth() in tests/test_hood.py (RGB here, BGR there). */
    private fun synth(w: Int, h: Int) = RgbImage(w, h, IntArray(w * h) { i ->
        val x = (i % w).toLong()
        val y = (i / w).toLong()
        val r = (x * 7 + y * 3 + ((x * 31 + y * 17) * (x + 7 * y)) % 61) % 256
        val g = (x * x / 9 + y * 5 + ((x * 13 + y * 29) * (3 * x + y)) % 53) % 256
        val b = (255 - (x + 2 * y) % 256 + (x * x + y * y) % 47) % 256
        RgbImage.pack(r.toInt(), g.toInt(), b.toInt())
    })

    /** Sum of the absolute steps between neighbours, across and down: what a noisy shrink inflates. */
    private fun variation(g: FloatArray): Double {
        var s = 0.0
        for (y in 0 until h) for (x in 0 until w) {
            if (x + 1 < w) s += abs(g[y * w + x + 1] - g[y * w + x])
            if (y + 1 < h) s += abs(g[(y + 1) * w + x] - g[y * w + x])
        }
        return s
    }

    @Test
    fun reductionMatchesHoodPy() {
        // HoodEstimator()._reduce of wazeomatic/hood.py on the same frames (test_hood.py pins it there): 1280x720
        // takes the whole-number-ratio path of the area average, 640x480 the weighted one. A bilinear shrink
        // (the old Canvas path) is about twice the variation on these frames.
        val samples = intArrayOf(0, 159, 7280, 14240, 14399, 1234, 7777, 1603, 9750, 5313)
        val golden = mapOf(
            1280 to Triple(1835881.5312, 503317.2344, doubleArrayOf(56.54688, 118.40625, 143.23438, 97.14062,
                129.20312, 133.67188, 124.20312, 126.18750, 175.64062, 141.60938)),
            640 to Triple(1836066.9375, 500679.9844, doubleArrayOf(44.21875, 141.06250, 149.15625, 127.98438,
                109.90625, 106.34375, 147.39062, 67.90625, 95.01562, 110.70312)),
        )
        for ((fw, fh) in listOf(1280 to 720, 640 to 480)) {
            val (sum, tv, values) = golden.getValue(fw)
            val g = HoodEstimator().reduce(synth(fw, fh))
            assertEquals(w * h, g.size)
            assertEquals("${fw}x$fh sum", sum, g.sumOf { it.toDouble() }, 1.0)
            assertEquals("${fw}x$fh variation", tv, variation(g), 1.0)
            for ((k, i) in samples.withIndex()) assertEquals("${fw}x$fh pixel $i", values[k], g[i].toDouble(), 1e-3)
        }
    }

    private fun hash32(a: Long): Long = (a * 2654435761L) and 0xffffffffL

    /**
     * drive_frame() of test_hood.py: scrolling road (texture 0..255, or 0..15 with road = 28), a smooth dashboard over
     * the bottom quarter, +-24 sensor noise; optionally faint still stripes over the near road just above the dash or
     * a still mount texture in the outermost 40 px column from 200 px down. With stillSides the side blocks of the
     * middle third (rows 120-240 px, x 40-200 and 440-600 px) stand still, with busy the middle third has a texture of
     * 0..255 ushr busy, and dim divides every pixel (dusk).
     */
    private fun driveFrame(i: Int, fw: Int = 640, fh: Int = 360, road: Int = 24, pillar: Boolean = false,
                           stripes: Int = 0, stillSides: Boolean = false, busy: Int = 0, dim: Int = 1): RgbImage {
        val drift = (i * 7) % (fh * 2)
        return RgbImage(fw, fh, IntArray(fw * fh) { k ->
            val x = (k % fw).toLong()
            val y = (k / fw).toLong()
            val mid = y >= 120 && y < 240
            val off = if (stillSides && mid && ((x >= 40 && x < 200) || (x >= 440 && x < 600))) 0 else drift
            val shift = if (busy != 0 && mid) busy else road
            var g = if (y >= 270) 60 + (hash32((x / 4) * 31 + (y / 4) * 1009 + 5) ushr 24) % 12
            else hash32((x / 4) * 7919 + ((y + off) / 4) * 104729) ushr shift
            if (stripes != 0 && y >= 170 && y < 270 && (x / 8) % 2 == 0L) g += stripes
            if (pillar && x < 40 && y >= 200) g = hash32((x / 4) * 131 + (y / 4) * 7 + 11) ushr 24
            val noise = (hash32(x * 73 + y * 151 + i * 997L + 1) ushr 16) % 49 - 24
            val v = (g + noise).coerceIn(0L, 255L).toInt() / dim
            RgbImage.pack(v, v, v)
        })
    }

    private fun drive(est: HoodEstimator, road: Int = 24, pillar: Boolean = false, stripes: Int = 0,
                      stillSides: Boolean = false, busy: Int = 0, dim: Int = 1): Float {
        var frac = 0f
        for (i in 0 until 60) frac = est.update(driveFrame(i, road = road, pillar = pillar, stripes = stripes,
            stillSides = stillSides, busy = busy, dim = dim))
        return frac
    }

    @Test
    fun noisyDashboardGrowsTheZoneAsOnTheDesktop() {
        val est = HoodEstimator()
        var frac = 0f
        for (i in 0 until 60) frac = est.update(driveFrame(i))
        assertEquals(4f / 18, frac, 1e-6f)
        // hood.py's band ratios on the same frames; the Sobel borders differ a little (skipped here, reflected there)
        val expected = floatArrayOf(0.0783f, 0.0769f, 0.0793f, 0.0771f, 0.0788f, 0.0778f, 0.0778f, 0.0789f, 0.0775f,
            0.0787f, 0.0779f, 0.0779f, 0.0791f, 0.3556f, 0.8168f, 0.8089f, 0.8076f, 0.8109f)
        val got = est.ratios()
        for (r in expected.indices) assertEquals("band $r", expected[r], got[r], 0.01f)
    }

    @Test
    fun sideRuleFindsTheDashboardAndItsRim() {
        // the dash covers bands 14-17 and half of band 13 (its rim): five still bands plus half a band of margin
        val est = HoodEstimator(sides = true)
        assertEquals(5.5f / 18, drive(est, road = 28), 1e-6f)
        // hood.py's ratios on the same frames (side blocks, floored; borders reflected on both sides)
        val expected = floatArrayOf(0.0703f, 0.0676f, 0.0714f, 0.0683f, 0.0680f, 0.0707f, 0.0675f, 0.0706f, 0.0691f,
            0.0686f, 0.0697f, 0.0708f, 0.0703f, 0.8627f, 0.6249f, 0.6306f, 0.6215f, 0.6015f)
        val got = est.ratios()
        for (r in expected.indices) assertEquals("band $r", expected[r], got[r], 1e-3f)
    }

    @Test
    fun sideRuleLeavesAStillPillarAtTheEdgeOut() {
        // the mount in the outermost 40 px stands as still as the dash from 200 px down: read over the whole width it
        // takes the line to the 40 % maximum, the side rule does not read the outermost block
        assertEquals(0.40f, drive(HoodEstimator(), road = 28, pillar = true), 1e-6f)
        assertEquals(5.5f / 18, drive(HoodEstimator(sides = true), road = 28, pillar = true), 1e-6f)
    }

    @Test
    fun sideRuleFloorKeepsFaintStillStripesOut() {
        // a reflection in the glass 4 grey levels deep over the near road: the floor keeps it out, without the floor
        // it takes the line to the maximum
        assertEquals(5.5f / 18, drive(HoodEstimator(sides = true), road = 28, stripes = 4), 1e-6f)
        assertEquals(0.40f, drive(HoodEstimator(sides = true, floor = 0f), road = 28, stripes = 4), 1e-6f)
    }

    @Test
    fun sideRuleTakesADashboardMuchSmootherThanTheSceneForRoad() {
        // the price of the floor: beside a busy road (texture 0..255) the same dash has under a tenth of the scene's
        // edges and the line stays at the minimum, where the whole-width rule finds four bands
        assertEquals(0.10f, drive(HoodEstimator(sides = true)), 1e-6f)
    }

    @Test
    fun waitsForMinFramesAndIgnoresStandstill() {
        val est = HoodEstimator()
        for (f in frames(20, 0.25f)) assertEquals(0.10f, est.update(f), 1e-6f)
        val est2 = HoodEstimator()
        var frac = 0f
        for (f in frames(60, 0.25f, still = true)) frac = est2.update(f)
        assertEquals(0.10f, frac, 1e-6f)
    }

    @Test
    fun sideRuleIgnoresAStandingCar() {
        // the hold of the default rule, on the side rule too: standing still, nothing in the picture moves, every band
        // looks like car and without the hold the zone would go to the 40 % maximum at every red light
        val est = HoodEstimator(sides = true)
        var frac = 0f
        for (f in frames(60, 0.25f, still = true)) frac = est.update(f)
        assertEquals(0.10f, frac, 1e-6f)
    }

    @Test
    fun sideRuleLearnsNothingInTheDark() {
        // the same drive at a sixteenth of the light: too little edge energy to judge, the zone stays at the minimum
        assertEquals(0.10f, drive(HoodEstimator(sides = true), road = 28, dim = 16), 1e-6f)
    }

    @Test
    fun sideRuleTakesStandstillFromTheWholeWidth() {
        // still side blocks over the middle third while the middle of the picture streams past: the whole width says
        // we are moving and the line is read; judged on the side blocks alone it would be held at the minimum
        assertEquals(5.5f / 18, drive(HoodEstimator(sides = true), road = 28, stillSides = true), 1e-6f)
    }

    @Test
    fun sideRuleTakesTheFloorFromTheMiddleThird() {
        // a busier road ahead (texture 0..63 over the middle third) lifts the floor above the smooth dash, which then
        // counts as road; a floor from the whole frame, two thirds of it smooth, would find the dash
        assertEquals(0.10f, drive(HoodEstimator(sides = true), road = 28, busy = 26), 1e-6f)
    }

    @Test
    fun sideRuleRidesOutABurstOfStillStripes() {
        // ten frames of strong still stripes over the near road after 150 frames of driving: the upper quartile of the
        // last 300 counts keeps the line on the dash, the highest count would hold the 40 % maximum for 30 s
        val est = HoodEstimator(sides = true)
        var frac = 0f
        for (i in 0 until 260) {
            frac = est.update(driveFrame(i, road = 28, stripes = if (i in 150 until 160) 40 else 0))
            assertTrue("frame $i: $frac", frac < 5.5f / 18 + 1e-6f)
        }
        assertEquals(5.5f / 18, frac, 1e-6f)
    }
}
