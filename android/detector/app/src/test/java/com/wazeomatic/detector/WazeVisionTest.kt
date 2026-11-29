package com.wazeomatic.detector

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Mirrors tests/test_waze_vision.py: the same pins drawn with the same integer maths (colours given here as
 * RGB, the Python file's BGR reversed), the same expected numbers.
 */
class WazeVisionTest {
    private val white = Triple(255, 255, 255)
    private val yellow = Triple(255, 200, 0)
    private val orange = Triple(250, 120, 60)
    private val map = Triple(35, 40, 45)
    private val darkIcon = Triple(60, 40, 30)
    private val redIcon = Triple(230, 40, 40)
    private val closureIcon = Triple(120, 30, 40)

    private fun canvas(w: Int, h: Int) = RgbImage.filled(w, h, map.first, map.second, map.third)

    private fun paint(img: RgbImage, c: Triple<Int, Int, Int>, inside: (Int, Int) -> Boolean) {
        val p = RgbImage.pack(c.first, c.second, c.third)
        for (y in 0 until img.height) for (x in 0 until img.width) if (inside(x, y)) img.argb[y * img.width + x] = p
    }

    private fun d2(x: Int, y: Int, cx: Int, cy: Int) = (x - cx) * (x - cx) + (y - cy) * (y - cy)

    private fun disc(img: RgbImage, cx: Int, cy: Int, r: Int, c: Triple<Int, Int, Int>) =
        paint(img, c) { x, y -> d2(x, y, cx, cy) <= r * r }

    /** About three pixels wide. */
    private fun ring(img: RgbImage, cx: Int, cy: Int, r: Int, c: Triple<Int, Int, Int>) =
        paint(img, c) { x, y -> d2(x, y, cx, cy) > (r - 2) * (r - 2) && d2(x, y, cx, cy) <= (r + 1) * (r + 1) }

    private fun triangle(img: RgbImage, a: Pair<Int, Int>, b: Pair<Int, Int>, c: Pair<Int, Int>, col: Triple<Int, Int, Int>) {
        fun side(p: Pair<Int, Int>, q: Pair<Int, Int>, x: Int, y: Int) =
            (q.first - p.first) * (y - p.second) - (q.second - p.second) * (x - p.first)
        paint(img, col) { x, y ->
            val s1 = side(a, b, x, y); val s2 = side(b, c, x, y); val s3 = side(c, a, x, y)
            (s1 >= 0 && s2 >= 0 && s3 >= 0) || (s1 <= 0 && s2 <= 0 && s3 <= 0)
        }
    }

    private fun rect(img: RgbImage, x0: Int, y0: Int, x1: Int, y1: Int, c: Triple<Int, Int, Int>) =
        paint(img, c) { x, y -> x in x0..x1 && y in y0..y1 }

    /** A drawn stand-in for a Waze report pin: white rim, speech-bubble tail, coloured disc, optional icon. */
    private fun pin(img: RgbImage, x: Int, y: Int, fill: Triple<Int, Int, Int>, r: Int = 45, icon: Triple<Int, Int, Int>? = null) {
        disc(img, x, y, r + 3, white)
        triangle(img, (x + r / 2) to (y + r - 5), (x + r) to (y + r + 15), (x + r - 5) to (y + r / 2), white)
        disc(img, x, y, r, fill)
        if (icon != null) rect(img, x - r / 3, y - r / 4, x + r / 3, y + r / 4, icon)
    }

    private fun mapWithPins(): RgbImage {
        val img = canvas(1080, 2400)
        pin(img, 300, 900, yellow, icon = darkIcon)           // dark icon, as the pothole pin
        pin(img, 700, 900, yellow, icon = redIcon)            // red vehicle icon
        pin(img, 500, 1400, orange, icon = closureIcon)       // closure
        disc(img, 800, 1600, 40, Triple(40, 120, 200))        // another driver's avatar: no white rim
        ring(img, 200, 1700, 120, white)                      // a big white ring: too large for a pin
        return img
    }

    private data class Got(val x: Int, val y: Int, val r: Int, val fill: String, val hsv: List<Int>, val kind: String?, val icon: String?)

    private fun got(pins: List<WazePin>) = pins.map { Got(it.x, it.y, it.r, it.fill, listOf(it.h, it.s, it.v), it.kind, it.icon) }

    private fun screen(img: RgbImage, top: Int? = null, bottom: Int? = null) =
        WazeVision.screenPins(img.argb, img.width, img.height, top, bottom)

    @Test
    fun fillFamily() {
        assertEquals("yellow", WazeVision.fillFamily(23, 255, 255))
        assertEquals("orange", WazeVision.fillFamily(9, 179, 253))
        assertEquals("red", WazeVision.fillFamily(0, 200, 200))
        assertEquals("grey", WazeVision.fillFamily(100, 40, 200))
    }

    @Test
    fun reportPinsFoundAndAvatarIgnored() {
        val pins = WazeVision.findPins(mapWithPins(), top = 540, bottom = 1980)
        assertEquals(listOf(
            Got(300, 900, 46, "yellow", listOf(24, 255, 255), "hazard", "dark"),
            Got(700, 900, 46, "yellow", listOf(24, 255, 255), "hazard", "vehicle"),
            Got(500, 1400, 46, "orange", listOf(9, 194, 250), "closure", null),
        ), got(pins))
        assertEquals(listOf(0.0, 0.253, 0.253), pins.map { Math.round(it.iconRed!! * 1000) / 1000.0 })
    }

    @Test
    fun theHalfSizeSearchFindsTheSamePins() {
        assertEquals(listOf(
            Got(301, 901, 46, "yellow", listOf(24, 255, 255), "hazard", "dark"),
            Got(701, 901, 46, "yellow", listOf(24, 255, 255), "hazard", "vehicle"),
            Got(501, 1401, 46, "orange", listOf(9, 194, 250), "closure", null),
        ), got(screen(mapWithPins(), top = 540, bottom = 1980)))
    }

    @Test
    fun pinsOutsideTheMapBandAreSkipped() {
        val img = canvas(1080, 2400)
        pin(img, 500, 300, yellow)
        assertEquals(emptyList<WazePin>(), WazeVision.findPins(img, top = 540, bottom = 1980))
        assertEquals(1, WazeVision.findPins(img).size)
        assertEquals(emptyList<WazePin>(), screen(img, top = 540))
        assertEquals(1, screen(img).size)          // below the status bar
    }

    @Test
    fun scalesWithScreenWidth() {
        val img = RgbImage.filled(720, 1600, map.first, map.second, map.third)
        pin(img, 360, 800, yellow, r = 30)
        assertEquals(listOf(Got(360, 800, 31, "yellow", listOf(24, 255, 255), "hazard", "dark")), got(WazeVision.findPins(img)))
        assertEquals(listOf(Got(361, 801, 32, "yellow", listOf(24, 255, 255), "hazard", "dark")), got(screen(img)))
    }

    /** The pins of [mapWithPins] on a landscape screen (2400 x 1080), x and y swapped. */
    private fun landscapeMapWithPins(): RgbImage {
        val img = canvas(2400, 1080)
        pin(img, 900, 300, yellow, icon = darkIcon)
        pin(img, 900, 700, yellow, icon = redIcon)
        pin(img, 1400, 500, orange, icon = closureIcon)
        disc(img, 1600, 800, 40, Triple(40, 120, 200))
        ring(img, 1900, 500, 120, white)
        return img
    }

    @Test
    fun landscapeScalesWithTheShortSide() {
        // twin of test_landscape_scales_with_the_short_side: Waze draws a pin at the same size in either orientation,
        // so the radius window follows the short side; scaled by the width (2400 / 1080) these pins were all missed
        val img = landscapeMapWithPins()
        val pins = WazeVision.findPins(img)
        assertEquals(listOf(
            Got(900, 300, 46, "yellow", listOf(24, 255, 255), "hazard", "dark"),
            Got(1400, 500, 46, "orange", listOf(9, 194, 250), "closure", null),
            Got(900, 700, 46, "yellow", listOf(24, 255, 255), "hazard", "vehicle"),
        ), got(pins))
        assertEquals(listOf(0.0, 0.253, 0.253), pins.map { Math.round(it.iconRed!! * 1000) / 1000.0 })
        assertEquals(listOf(
            Got(901, 301, 46, "yellow", listOf(24, 255, 255), "hazard", "dark"),
            Got(1401, 501, 46, "orange", listOf(9, 194, 250), "closure", null),
            Got(901, 701, 46, "yellow", listOf(24, 255, 255), "hazard", "vehicle"),
        ), got(screen(img)))
    }

    @Test
    fun pinIntervalIsOffForZeroNegativeOrNotANumber() {
        // twin of test_pins_interval_is_off_for_zero_negative_or_not_a_number: a NaN would post the loop with no delay
        assertEquals(3000L, WazeVision.pinIntervalMs(3f))
        assertEquals(1000L, WazeVision.pinIntervalMs(0.2f))     // the platform refuses two screenshots closer than a second
        assertEquals(60000L, WazeVision.pinIntervalMs(120f))
        for (off in listOf(0f, -1f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            assertEquals("$off", 0L, WazeVision.pinIntervalMs(off))
        }
    }

    @Test
    fun redDiscHueWrapsAroundZero() {
        val img = canvas(1080, 2400)
        pin(img, 500, 1000, Triple(255, 10, 0))                     // hue 1
        paint(img, Triple(255, 0, 12)) { x, y -> d2(x, y, 500, 1000) <= 45 * 45 && x % 2 == 0 }   // hue 178
        assertEquals(listOf(Got(500, 1000, 46, "red", listOf(1, 255, 255), null, null)), got(WazeVision.findPins(img)))
        assertEquals(listOf(Got(501, 1001, 46, "red", listOf(0, 250, 255), null, null)), got(screen(img)))
    }

    @Test
    fun aGreyDiscOrABrokenRimIsNotAPin() {
        val img = canvas(1080, 2400)
        pin(img, 300, 900, Triple(150, 150, 150))                   // grey marker with a white rim
        disc(img, 700, 900, 48, white)
        rect(img, 640, 900, 760, 960, map)                           // rim gone on the lower half
        disc(img, 700, 900, 45, yellow)
        rect(img, 462, 1362, 538, 1438, white)
        rect(img, 465, 1365, 535, 1435, yellow)                      // a square with a white edge: a sign, not a pin
        assertEquals(emptyList<WazePin>(), WazeVision.findPins(img))
        assertEquals(emptyList<WazePin>(), screen(img))
    }

    @Test
    fun downscaleRoundsHalfUpAndKeepsThinWhite() {
        fun p(r: Int, g: Int, b: Int) = RgbImage.pack(r, g, b)
        val argb = intArrayOf(p(3, 2, 1), p(4, 3, 2), p(255, 255, 255), p(0, 0, 0),
                              p(5, 4, 3), p(7, 5, 4), p(0, 0, 0), p(30, 20, 10))
        val (small, mask) = WazeVision.downscale(argb, 4, 2)
        assertEquals(listOf(p(5, 4, 3), p(71, 69, 66)), small.argb.toList())
        assertEquals(listOf(false, true), mask.toList())
    }

    @Test
    fun pinJsonHasThePythonKeys() {
        val pin = WazeVision.findPins(mapWithPins(), top = 540, bottom = 1980).first()
        val o = JSONObject(pin.toJson())
        assertEquals(listOf("x", "y", "r", "fill", "hsv", "kind", "score", "icon_red", "icon").sorted(), o.keys().asSequence().toList().sorted())
        assertEquals("dark", o.getString("icon"))
        assertTrue(o.getJSONArray("hsv").length() == 3)
    }
}
