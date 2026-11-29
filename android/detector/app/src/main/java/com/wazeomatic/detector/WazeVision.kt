package com.wazeomatic.detector

import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

// Twin of wazeomatic/waze_vision.py: Waze's report pins found in a screenshot of the real app. Waze draws its map
// and the pins on a GL surface, so the accessibility tree has no node for a pin; the screenshot shows the pin
// itself, a coloured disc with a thin white rim and a speech-bubble tail, the category icon inside. Same steps,
// thresholds and rounding as the Python file (change both together); WazeVisionTest draws the same synthetic pins
// as tests/test_waze_vision.py and expects the same numbers. Pure Kotlin (no Android imports) so the JVM tests run
// it; WazeWatcherService feeds it the screenshot. Read only: it looks at pixels and keeps none of them.

/** One pin: centre and radius in the pixels of the image searched, disc colour family, median HSV of the disc. */
data class WazePin(
    val x: Int,
    val y: Int,
    val r: Int,
    val fill: String,
    val h: Int,
    val s: Int,
    val v: Int,
    /** Category once classified ([WazeVision.FILL_KIND]), null if the colour is not confirmed by a card. */
    val kind: String? = null,
    /** "dark" or "vehicle" inside a yellow disc, else null. */
    val icon: String? = null,
    /** Share of red pixels in the middle of the disc, null when it was not measured. */
    val iconRed: Double? = null,
    val score: Double = 0.0,
) {
    fun scaled(factor: Int): WazePin = copy(x = x * factor + factor / 2, y = y * factor + factor / 2, r = r * factor)

    /** Same keys as Pin.to_dict() in waze_vision.py (hsv as a list; icon / icon_red only when measured). */
    fun toJson(): String = "{\"x\":$x,\"y\":$y,\"r\":$r,\"fill\":${WazeText.quote(fill)},\"hsv\":[$h,$s,$v]," +
        "\"kind\":${kind?.let { WazeText.quote(it) } ?: "null"},\"score\":${String.format(Locale.US, "%.3f", score)}" +
        (iconRed?.let { ",\"icon_red\":" + String.format(Locale.US, "%.3f", it) } ?: "") +
        (icon?.let { ",\"icon\":" + WazeText.quote(it) } ?: "") + "}"
}

object WazeVision {
    /** A rim pixel: every channel at least this. */
    const val WHITE_MIN = 236
    /**
     * Disc radius in px on a screen whose short side is 1080 px; scaled by the short side / 1080, so a landscape
     * screenshot (2400 x 1080) gets the same window as a portrait one: Waze draws a pin at a fixed size in dp.
     */
    const val MIN_R = 18
    const val MAX_R = 80
    /** Disc area / circle area: a disc, not a letter or a road gap. */
    const val MIN_FILL = 0.72
    /** Share of a thin ring just outside the disc that is white. */
    const val MIN_RIM = 0.55
    /** Median HSV saturation of the disc: a coloured fill, not grey map. */
    const val MIN_SAT = 90
    /** Share of red pixels in the middle of a yellow disc: a red vehicle icon. */
    const val ICON_RED = 0.12
    /** Coloured pixels needed in the band just inside the rim. */
    const val MIN_BAND_PX = 20
    /** [screenPins] skips this share of the rows at the top: the status bar. */
    const val TOP_FRAC = 0.04
    /** [screenPins] searches a copy this many times smaller in each direction. */
    const val FACTOR = 2
    /**
     * Seconds between two pin screenshots (waze_pins_s): Android refuses two less than about a second apart
     * (ERROR_TAKE_SCREENSHOT_INTERVAL_TIME_SHORT), and the setting stops at 60.
     */
    const val MIN_PINS_S = 1f
    const val MAX_PINS_S = 60f

    /**
     * Milliseconds between two pin screenshots for a waze_pins_s value: 0 (off) for 0, a negative value or one
     * that is not a finite number (a NaN would post the loop with no delay), else the value kept within
     * [MIN_PINS_S]..[MAX_PINS_S] seconds. Twin of waze_vision.pins_interval_s.
     */
    fun pinIntervalMs(pinsS: Float): Long =
        if (!pinsS.isFinite() || pinsS <= 0f) 0L else (pinsS.coerceIn(MIN_PINS_S, MAX_PINS_S) * 1000f).toLong()

    /** Disc colour to category, only what real cards confirmed (waze_vision.FILL_KIND). */
    val FILL_KIND: Map<String, String> = mapOf("orange" to "closure", "yellow" to "hazard")

    /**
     * Pin category to the hazard key it stands for when waze_pin_skip is on (waze_vision.PIN_KEY): only a category
     * one Waze alert covers whole (police, crash, traffic, bad weather, [WazeText.sameReport]) and whose colour
     * cards confirmed. A hazard pin does not say which hazard, and a closure is not one.
     */
    val PIN_KEY: Map<String, String> = emptyMap()

    /** OpenCV hue (0..179) to a colour family name. */
    fun fillFamily(h: Int, s: Int, v: Int): String = when {
        s < MIN_SAT -> "grey"
        h < 8 || h >= 170 -> "red"
        h < 18 -> "orange"
        h < 35 -> "yellow"
        h < 85 -> "green"
        h < 130 -> "blue"
        h < 150 -> "purple"
        else -> "pink"
    }

    /** Every channel of a packed 0xAARRGGBB pixel at least [WHITE_MIN]. */
    fun isWhite(p: Int): Boolean =
        ((p shr 16) and 0xff) >= WHITE_MIN && ((p shr 8) and 0xff) >= WHITE_MIN && (p and 0xff) >= WHITE_MIN

    /**
     * Pins in [img], rows [top, bottom). [white] is the rim mask, row major like the image (every channel at
     * least [WHITE_MIN] when null). Radii scale with the image's short side over 1080 (its width in portrait,
     * its height in landscape). See find_pins in waze_vision.py.
     */
    fun findPins(img: RgbImage, top: Int = 0, bottom: Int = img.height, white: BooleanArray? = null): List<WazePin> {
        val w = img.width
        val t = max(top, 0)
        val b = min(bottom, img.height)
        val bh = b - t
        if (bh < 3 || w < 3) return emptyList()
        val n = w * bh
        // the band's own arrays: rim mask and pixels, so every index below is band-relative
        val wb = BooleanArray(n) { white?.get(t * w + it) ?: isWhite(img.argb[t * w + it]) }
        val px = IntArray(n) { img.argb[t * w + it] }
        val scale = min(w, img.height) / 1080.0
        val lo = MIN_R * scale
        val hi = MAX_R * scale
        val labels = IntArray(n)
        val queue = IntArray(n)
        val pins = ArrayList<WazePin>()
        var next = 1
        for (start in 0 until n) {
            if (wb[start] || labels[start] != 0) continue
            // one 4-connected patch of non-white pixels, breadth first; queue[0 until tail] holds its pixels
            val lab = next++
            var head = 0
            var tail = 0
            queue[tail++] = start
            labels[start] = lab
            var x0 = w; var y0 = bh; var x1 = -1; var y1 = -1
            while (head < tail) {
                val p = queue[head++]
                val x = p % w
                val y = p / w
                if (x < x0) x0 = x
                if (x > x1) x1 = x
                if (y < y0) y0 = y
                if (y > y1) y1 = y
                if (x > 0 && !wb[p - 1] && labels[p - 1] == 0) { labels[p - 1] = lab; queue[tail++] = p - 1 }
                if (x < w - 1 && !wb[p + 1] && labels[p + 1] == 0) { labels[p + 1] = lab; queue[tail++] = p + 1 }
                if (y > 0 && !wb[p - w] && labels[p - w] == 0) { labels[p - w] = lab; queue[tail++] = p - w }
                if (y < bh - 1 && !wb[p + w] && labels[p + w] == 0) { labels[p + w] = lab; queue[tail++] = p + w }
            }
            // touches the band's edge: the map around the pins, or a pin cut off
            if (x0 == 0 || y0 == 0 || x1 == w - 1 || y1 == bh - 1) continue
            val side = max(x1 - x0 + 1, y1 - y0 + 1)
            if (side > 2 * hi || side < lo) continue
            val pin = candidate(queue, tail, w, x0 - 1, y0 - 1, x1 - x0 + 3, y1 - y0 + 3, wb, px, bh, scale, lo, hi)
            if (pin != null) pins.add(pin.copy(y = pin.y + t))
        }
        return dedupe(pins)
    }

    /** One patch tested as a pin: [cw] x [ch] crop with a one-pixel margin whose corner is at [ox], [oy]. */
    private fun candidate(queue: IntArray, count: Int, w: Int, ox: Int, oy: Int, cw: Int, ch: Int, wb: BooleanArray,
                          px: IntArray, bh: Int, scale: Double, lo: Double, hi: Double): WazePin? {
        val comp = BooleanArray(cw * ch)
        for (i in 0 until count) {
            val p = queue[i]
            comp[(p / w - oy) * cw + (p % w - ox)] = true
        }
        // outside: what the crop's margin reaches without crossing the patch (8-connected, the twin of 4 for it)
        val outside = BooleanArray(cw * ch)
        val stack = IntArray(cw * ch)
        var sp = 0
        outside[0] = true
        stack[sp++] = 0
        while (sp > 0) {
            val k = stack[--sp]
            val x = k % cw
            val y = k / cw
            for (dy in -1..1) for (dx in -1..1) {
                if (dx == 0 && dy == 0) continue
                val nx = x + dx
                val ny = y + dy
                if (nx < 0 || ny < 0 || nx >= cw || ny >= ch) continue
                val q = ny * cw + nx
                if (comp[q] || outside[q]) continue
                outside[q] = true
                stack[sp++] = q
            }
        }
        var nf = 0
        var sx = 0L
        var sy = 0L
        for (y in 0 until ch) for (x in 0 until cw) {
            if (!outside[y * cw + x]) { nf++; sx += x; sy += y }
        }
        if (nf == 0) return null
        val cx = (sx + nf.toLong() * ox).toDouble() / nf
        val cy = (sy + nf.toLong() * oy).toDouble() / nf
        // the white pixels next to the patch and outside it: the inner edge of the rim
        var ne = 0
        var r2 = 0.0
        for (y in 0 until ch) for (x in 0 until cw) {
            val k = y * cw + x
            if (!outside[k]) continue
            val near = (y > 0 && comp[k - cw]) || (y < ch - 1 && comp[k + cw]) || (x > 0 && comp[k - 1]) || (x < cw - 1 && comp[k + 1])
            if (!near) continue
            ne++
            val dx = (x + ox) - cx
            val dy = (y + oy) - cy
            val d = dx * dx + dy * dy
            if (d > r2) r2 = d
        }
        if (ne == 0) return null
        val r = sqrt(r2)
        if (r < lo || r > hi) return null
        if ((nf + ne / 2.0 - 1) / (Math.PI * r2) < MIN_FILL) return null
        val ix = Math.rint(cx).toInt()
        val iy = Math.rint(cy).toInt()
        val rIn = max(Math.rint(r - scale).toInt(), 1)
        val rOut = Math.rint(r + 3 * scale).toInt()
        val rA = max(Math.rint(r - 2 * scale).toInt(), 1)
        val rB = max(Math.rint(r * 0.8).toInt(), 1)
        val rC = max(Math.rint(r * 0.65).toInt(), 1)
        val yA = max(iy - rOut, 0)
        val yZ = min(iy + rOut + 1, bh)
        val xA = max(ix - rOut, 0)
        val xZ = min(ix + rOut + 1, w)
        if (yA >= yZ || xA >= xZ) return null
        var nRing = 0
        var wRing = 0
        val hHist = IntArray(256)
        val sHist = IntArray(256)
        val vHist = IntArray(256)
        val shifted = IntArray(256)
        var nBand = 0
        var low = 0
        var high = 0
        var nCentre = 0
        var red = 0
        for (y in yA until yZ) for (x in xA until xZ) {
            val d2 = (x - ix) * (x - ix) + (y - iy) * (y - iy)
            val k = y * w + x
            val white = wb[k]
            // the rim is a thin (about 3 px) pure-white band right at the edge of the disc
            if (d2 > rIn * rIn && d2 <= rOut * rOut) {
                nRing++
                if (white) wRing++
            }
            val inBand = d2 > rB * rB && d2 <= rA * rA && !white
            val inCentre = d2 <= rC * rC
            if (!inBand && !inCentre) continue
            val hsv = ImageOps.hsv(px[k])
            val hh = (hsv shr 16) and 0xff
            val ss = (hsv shr 8) and 0xff
            val vv = hsv and 0xff
            // the fill colour shows in a band just inside the rim; the icon sits in the middle
            if (inBand) {
                nBand++
                hHist[hh]++; sHist[ss]++; vHist[vv]++
                shifted[(hh + 90) % 180]++
                if (hh < 10) low++
                if (hh > 165) high++
            }
            if (inCentre) {
                nCentre++
                if ((hh < 8 || hh >= 170) && ss >= 120 && vv >= 120) red++
            }
        }
        if (nRing == 0 || wRing.toDouble() / nRing < MIN_RIM) return null
        if (nBand < MIN_BAND_PX) return null
        var hm = median(hHist, nBand).toInt()
        val sm = median(sHist, nBand).toInt()
        val vm = median(vHist, nBand).toInt()
        // hue is circular: reds sit at both ends, so take the median of the shifted hue when it straddles 0
        if (5 * low > nBand && 5 * high > nBand) hm = Math.floorMod((median(shifted, nBand) - 90).toInt(), 180)
        val fam = fillFamily(hm, sm, vm)
        if (fam == "grey") return null
        val kind = FILL_KIND[fam]
        if (nCentre == 0) return WazePin(ix, iy, Math.rint(r).toInt(), fam, hm, sm, vm, kind)
        val share = red.toDouble() / nCentre
        return if (fam == "yellow") {
            val icon = if (share >= ICON_RED) "vehicle" else "dark"
            WazePin(ix, iy, Math.rint(r).toInt(), fam, hm, sm, vm, kind, icon, share, if (icon == "dark") 1.0 else 0.5)
        } else {
            WazePin(ix, iy, Math.rint(r).toInt(), fam, hm, sm, vm, kind, null, share, if (kind != null) 1.0 else 0.0)
        }
    }

    /** np.median of the values counted in [hist]: the middle one, or the mean of the two middle ones. */
    private fun median(hist: IntArray, n: Int): Double {
        fun at(rank: Int): Int {
            var c = 0
            for (v in hist.indices) {
                c += hist[v]
                if (c > rank) return v
            }
            return hist.size - 1
        }
        return if (n % 2 == 1) at(n / 2).toDouble() else (at(n / 2 - 1) + at(n / 2)) / 2.0
    }

    /** The larger of two overlapping finds, then reading order. */
    private fun dedupe(pins: List<WazePin>): List<WazePin> {
        val out = ArrayList<WazePin>()
        for (p in pins.sortedWith(compareBy<WazePin>({ -it.r }, { it.y }, { it.x }))) {
            if (out.all { q -> (p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y) > max(p.r, q.r) * max(p.r, q.r) }) out.add(p)
        }
        return out.sortedWith(compareBy<WazePin>({ it.y }, { it.x }))
    }

    /**
     * The image [factor] times smaller and its rim mask: a block's colour is its mean rounded half up (what
     * cv2.INTER_AREA gives at exactly 2x), and a block is white when any of its pixels is.
     */
    fun downscale(argb: IntArray, width: Int, height: Int, factor: Int = FACTOR): Pair<RgbImage, BooleanArray> {
        val ws = width / factor
        val hs = height / factor
        val out = IntArray(ws * hs)
        val white = BooleanArray(ws * hs)
        val ff = factor * factor
        val half = ff / 2
        for (ys in 0 until hs) for (xs in 0 until ws) {
            var r = 0; var g = 0; var b = 0
            var wh = false
            for (dy in 0 until factor) {
                val row = (ys * factor + dy) * width + xs * factor
                for (dx in 0 until factor) {
                    val p = argb[row + dx]
                    val pr = (p shr 16) and 0xff
                    val pg = (p shr 8) and 0xff
                    val pb = p and 0xff
                    r += pr; g += pg; b += pb
                    if (pr >= WHITE_MIN && pg >= WHITE_MIN && pb >= WHITE_MIN) wh = true
                }
            }
            out[ys * ws + xs] = RgbImage.pack((r + half) / ff, (g + half) / ff, (b + half) / ff)
            white[ys * ws + xs] = wh
        }
        return RgbImage(ws, hs, out) to white
    }

    /**
     * Pins on a whole screenshot ([argb], row major, [width] x [height]), in screen pixels. The search runs on a
     * copy [factor] times smaller ([downscale]); [top] defaults to the status bar's height ([TOP_FRAC]),
     * [bottom] to the screen's. Twin of screen_pins.
     */
    fun screenPins(argb: IntArray, width: Int, height: Int, top: Int? = null, bottom: Int? = null,
                   factor: Int = FACTOR): List<WazePin> {
        if (width <= 0 || height <= 0 || factor < 1) return emptyList()
        val t = top ?: Math.rint(height * TOP_FRAC).toInt()
        val b = bottom ?: height
        val (small, white) = downscale(argb, width, height, factor)
        return findPins(small, (t + factor - 1) / factor, b / factor, white).map { it.scaled(factor) }
    }
}
