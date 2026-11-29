package com.wazeomatic.detector

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Port of wazeomatic/hood.py: learns how much of the bottom of the frame is the car itself
 * (dashboard, hood, wiper rest) from persistent structure. A running average of the frames keeps
 * the dashboard's edges sharp while the road blurs away; the ratio of edge energy in the averaged
 * image to the mean instantaneous edge energy is close to 1 for the car and low for the scene.
 * Bands are scanned from the bottom while the ratio is >= [persist].
 *
 * Default: the ratio per row band over the whole width, and the line is the count of still bands.
 * With [sides] (`hood_sides`, off by default) the line is read from the side quarters of the width
 * without the outermost block, each cell of [rows] bands by [cols] blocks gets a floor of [floor]
 * times the scene's median cell (middle third of the frame) on its instantaneous edges, and the
 * line is the upper quartile of the last [window] counts plus [margin] bands. Both are clamped to
 * [minFrac]..[maxFrac].
 *
 * Works on a small grey image ([width] x [height] floats, row-major, top row first) so it can be
 * unit tested without Android bitmaps; [reduce] makes it from the camera frame's pixels.
 */
class HoodEstimator(
    val minFrac: Float = 0.10f,
    val maxFrac: Float = 0.40f,
    val width: Int = 160,
    val height: Int = 90,
    val rows: Int = 18,
    private val alpha: Float = 0.05f,
    private val persist: Float = 0.45f,
    private val minFrames: Int = 30,
    private val minEdge: Float = 2.0f,
    val sides: Boolean = false,
    val cols: Int = 16,
    private val floor: Float = 0.25f,
    private val margin: Float = 0.5f,
    private val window: Int = 300,
) {
    init {
        require(!sides || (height % rows == 0 && width % cols == 0)) {
            "${width}x$height does not split into $cols x $rows cells"
        }
    }

    var hoodFrac: Float = minFrac
        private set
    var frames = 0
        private set
    private val band = height / rows
    private val block = width / cols
    private val allBlocks = IntArray(cols) { it }
    private val sideBlocks = ((1..cols / 4) + ((cols - 1 - cols / 4) until cols - 1)).toIntArray()
    private var ema: FloatArray? = null
    private val edgeSum = FloatArray(if (sides) rows * cols else rows) // per band, or per cell with [sides]
    private val scratch = FloatArray(edgeSum.size)
    private val cells = FloatArray(if (sides) rows * cols else 0)
    private val den = FloatArray(if (sides) rows * cols else 0)
    private val counts = IntArray(if (sides) window else 0)
    private var countsSeen = 0

    /** Feed one camera frame ([reduce]d first); returns the current hood fraction. hood.py update(frame). */
    fun update(frame: RgbImage): Float = update(reduce(frame))

    /** The frame as this estimator's grey image: 8-bit grey, area-averaged to [width] x [height] (hood.py _reduce). */
    fun reduce(frame: RgbImage): FloatArray = ImageOps.greySmall(frame, width, height)

    /** Feed one reduced grey frame ([width] x [height]); returns the current hood fraction. */
    fun update(grey: FloatArray): Float {
        require(grey.size == width * height) { "expected ${width}x$height grey values" }
        if (sides) cellEdges(grey, scratch) else rowEdges(grey, scratch)
        val e = ema
        if (e == null) {
            ema = grey.copyOf()
        } else {
            for (i in e.indices) e[i] = (1 - alpha) * e[i] + alpha * grey[i]
        }
        for (i in edgeSum.indices) edgeSum[i] += scratch[i]
        frames++
        if (frames >= minFrames) hoodFrac = if (sides) estimateSides() else estimate()
        return hoodFrac
    }

    /**
     * Per band, top to bottom: the persistent-edge ratio the line is read from (whole width; with [sides] the
     * side blocks, floored). Diagnostics.
     */
    fun ratios(): FloatArray {
        val out = FloatArray(rows)
        val e = ema ?: return out
        if (sides) {
            parts(e)
            for (r in 0 until rows) out[r] = ratio(r, sideBlocks)
            return out
        }
        rowEdges(e, out)
        for (r in 0 until rows) out[r] = out[r] / (edgeSum[r] / max(frames, 1) + 1e-6f)
        return out
    }

    private fun estimate(): Float {
        var meanInst = 0f
        for (r in 0 until rows) meanInst += edgeSum[r] / max(frames, 1)
        meanInst /= rows
        if (meanInst < minEdge) return hoodFrac
        val r = ratios()
        val mid = r.copyOfRange(rows / 3, (2 * rows) / 3).sorted()
        val median = if (mid.size % 2 == 1) mid[mid.size / 2] else (mid[mid.size / 2 - 1] + mid[mid.size / 2]) / 2
        if (median >= persist) return hoodFrac
        var staticRows = 0
        for (i in rows - 1 downTo 0) {
            if (r[i] < persist) break
            staticRows++
        }
        return min(maxFrac, max(minFrac, staticRows.toFloat() / rows))
    }

    private fun estimateSides(): Float {
        val e = ema ?: return hoodFrac
        val n = max(frames, 1)
        var meanInst = 0f
        for (v in edgeSum) meanInst += v / n
        meanInst /= edgeSum.size
        if (meanInst < minEdge) return hoodFrac // dark or featureless: nothing to learn from
        parts(e)
        val whole = FloatArray((2 * rows) / 3 - rows / 3) { k -> ratio(rows / 3 + k, allBlocks) }
        if (median(whole) >= persist) return hoodFrac // the scene itself is not moving (standing still)
        var staticRows = 0
        for (r in rows - 1 downTo 0) { // bottom band first
            if (ratio(r, sideBlocks) < persist) break
            staticRows++
        }
        counts[countsSeen % window] = staticRows
        countsSeen++
        val kept = counts.copyOf(min(countsSeen, window))
        kept.sort()
        val q = kept[(3 * (kept.size - 1)) / 4] // upper quartile: a few busy frames cannot let the car in
        return min(maxFrac, max(minFrac, (q + margin) / rows))
    }

    /** [sides]: edges of the averaged image per cell into [cells]; mean instantaneous edges plus the floor into [den]. */
    private fun parts(e: FloatArray) {
        cellEdges(e, cells)
        val n = max(frames, 1)
        for (i in den.indices) den[i] = edgeSum[i] / n
        val add = floor * median(den.copyOfRange((rows / 3) * cols, ((2 * rows) / 3) * cols))
        for (i in den.indices) den[i] += add
    }

    private fun ratio(r: Int, blocks: IntArray): Float {
        var num = 0f
        var d = 0f
        for (c in blocks) {
            num += cells[r * cols + c]
            d += den[r * cols + c]
        }
        return num / (d + 1e-6f)
    }

    private fun median(values: FloatArray): Float {
        values.sort()
        val m = values.size / 2
        return if (values.size % 2 == 1) values[m] else (values[m - 1] + values[m]) / 2
    }

    /** Mean |Sobel x| + |Sobel y| per row band (3x3 kernels, borders skipped). */
    private fun rowEdges(img: FloatArray, out: FloatArray) {
        java.util.Arrays.fill(out, 0f)
        val w = width
        for (y in 1 until height - 1) {
            var acc = 0f
            for (x in 1 until w - 1) {
                val i = y * w + x
                val gx = (img[i - w + 1] + 2 * img[i + 1] + img[i + w + 1]) - (img[i - w - 1] + 2 * img[i - 1] + img[i + w - 1])
                val gy = (img[i + w - 1] + 2 * img[i + w] + img[i + w + 1]) - (img[i - w - 1] + 2 * img[i - w] + img[i - w + 1])
                acc += abs(gx) + abs(gy)
            }
            out[min(rows - 1, y / band)] += acc / (w - 2)
        }
        for (r in 0 until rows) out[r] /= band
    }

    /** [sides]: mean |Sobel x| + |Sobel y| per cell (3x3 kernels, borders reflected as OpenCV does), top left first. */
    private fun cellEdges(img: FloatArray, out: FloatArray) {
        java.util.Arrays.fill(out, 0f)
        val w = width
        for (y in 0 until height) {
            val up = (if (y == 0) 1 else y - 1) * w
            val dn = (if (y == height - 1) height - 2 else y + 1) * w
            val row = y * w
            val cellRow = (y / band) * cols
            for (x in 0 until w) {
                val l = if (x == 0) 1 else x - 1
                val r = if (x == w - 1) w - 2 else x + 1
                val gx = (img[up + r] + 2 * img[row + r] + img[dn + r]) - (img[up + l] + 2 * img[row + l] + img[dn + l])
                val gy = (img[dn + l] + 2 * img[dn + x] + img[dn + r]) - (img[up + l] + 2 * img[up + x] + img[up + r])
                out[cellRow + x / block] += abs(gx) + abs(gy)
            }
        }
        val n = (band * block).toFloat()
        for (i in out.indices) out[i] /= n
    }
}
