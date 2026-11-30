package com.wazeomatic.detector

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Port of wazeomatic/light_guard.py: holds back, in the dark, the reports that are not trusted there.
 *
 * Held by default ([DEFAULT_DARK_HAZARDS]; docs/waze-coverage.md, "Night and bad weather"): Pothole, which fires
 * on lane paint and drain grates in the headlights five times as often on clear nights as on clear days on the
 * same BDD100K cameras, Crash, Broken traffic light and Traffic, whose evidence is light itself and which have
 * no night video to be measured on, and Car on shoulder (opt in), measured on daylight highway video only.
 * Construction, Blocked lane, Object, Animal, Police and
 * the weather reports are not held: none of them fires more often at night on the same stills.
 *
 * The light level is the median luma (0.299 R + 0.587 G + 0.114 B, 0-255) of a grid of [gridX] x [gridY] points
 * over [region] (fractions of the frame: the upper part, sky, buildings and trees, which the headlights do not
 * light), after the camera's own exposure. It is smoothed with a time constant of [smoothS] seconds; the state
 * turns dark when the smoothed level stays below [darkBelow] for [holdS] seconds and light again when it stays
 * above [lightAbove] for [holdS], so dusk or a tunnel switches it once, not on every frame. The first frame sets
 * the state at once.
 *
 * While dark, a type in [darkHazards] that qualifies in the [ReportManager] is not sent and is counted as held
 * back with the reason "dark" ([ReportManager.heldBackByReason]). Same defaults as the Python file.
 */
class LightGuard(
    val region: DoubleArray = doubleArrayOf(0.0, 0.0, 1.0, 0.45),
    val gridX: Int = 32,
    val gridY: Int = 12,
    val darkBelow: Double = 40.0,
    val lightAbove: Double = 55.0,
    val smoothS: Double = 2.0,
    val holdS: Double = 3.0,
    val darkHazards: Set<String> = DEFAULT_DARK_HAZARDS,
) : ReportGuard {
    override val reasons: List<String> = listOf(DARK)

    /** Smoothed light level; null before the first frame. */
    @Volatile var level: Double? = null
        private set
    @Volatile var dark = false
        private set
    /** State changes after the first frame (flicker would show here). */
    var changes = 0
        private set
    private var lastTs: Double? = null
    private var since: Double? = null
    private var cols = IntArray(0)
    private var rows = IntArray(0)
    private var gridW = -1
    private var gridH = -1
    private var samples = DoubleArray(0)
    private val statusLine: String? = statusText(darkHazards)

    /** Feed one frame as a pixel reader ([pixel] returns ARGB at x, y); returns whether the dark state is on. */
    fun update(ts: Double, width: Int, height: Int, pixel: (Int, Int) -> Int): Boolean =
        updateLevel(ts, lightLevel(width, height, pixel))

    /** Median luma of the grid points for a [width] x [height] frame (reuses its buffers between frames). */
    fun lightLevel(width: Int, height: Int, pixel: (Int, Int) -> Int): Double {
        if (width != gridW || height != gridH) {
            val (xs, ys) = gridPoints(width, height, region, gridX, gridY)
            cols = xs
            rows = ys
            gridW = width
            gridH = height
            samples = DoubleArray(xs.size * ys.size)
        }
        var k = 0
        for (y in rows) for (x in cols) samples[k++] = luma(pixel(x, y))
        return median(samples)
    }

    /** Feed one frame's light level ([lightLevel]); returns whether the dark state is on. */
    fun updateLevel(ts: Double, raw: Double): Boolean {
        val lv = level
        val last = lastTs
        if (lv == null || last == null) {
            level = raw
            dark = raw < darkBelow
            lastTs = ts
            return dark
        }
        val dt = min(max(ts - last, 0.0), 10.0)
        lastTs = ts
        val a = if (smoothS > 0) 1.0 - exp(-dt / smoothS) else 1.0
        val now = lv + a * (raw - lv)
        level = now
        val past = if (dark) now > lightAbove else now < darkBelow
        if (!past) since = null else if (since == null) since = ts
        val s = since
        if (s != null && ts - s >= holdS) {
            dark = !dark
            changes++
            since = null
        }
        return dark
    }

    /** "dark" when this hazard type is held back now, else null (the ReportManager guard hook). */
    override fun heldReason(hazardType: String): String? = if (dark && hazardType in darkHazards) DARK else null

    /** The status-line note while reports are held back, else null. */
    fun status(): String? = if (dark) statusLine else null

    companion object {
        const val DARK = "dark"

        /** Same list as DEFAULT_DARK_HAZARDS in light_guard.py. */
        val DEFAULT_DARK_HAZARDS: Set<String> = linkedSetOf(
            "HAZARD_ON_ROAD_POTHOLE",
            "CRASH",
            "CRASH_OTHER_SIDE",
            "HAZARD_ON_ROAD_TRAFFIC_LIGHT",
            "TRAFFIC_HEAVY",
            "TRAFFIC_STANDSTILL",
            "HAZARD_SHOULDER_CAR_STOPPED",
        )

        /** What the status line calls each held type; same map as SHORT_NAMES in light_guard.py. */
        val SHORT_NAMES: Map<String, String> = linkedMapOf(
            "HAZARD_ON_ROAD_POTHOLE" to "pothole",
            "HAZARD_ON_ROAD_CONSTRUCTION" to "construction",
            "HAZARD_ON_ROAD_OBJECT" to "object",
            "CRASH" to "crash",
            "CRASH_OTHER_SIDE" to "crash",
            "HAZARD_ON_ROAD_TRAFFIC_LIGHT" to "signal",
            "TRAFFIC_HEAVY" to "traffic",
            "TRAFFIC_STANDSTILL" to "traffic",
            "HAZARD_SHOULDER_CAR_STOPPED" to "shoulder",
            "POLICE" to "police",
            "POLICE_OTHER_SIDE" to "police",
        )

        /** "Dark: pothole, crash, ... reports paused" for these held types; null when nothing is held. */
        fun statusText(darkHazards: Collection<String>): String? {
            val names = LinkedHashSet<String>()
            for (t in darkHazards) names.add(SHORT_NAMES[t] ?: t.lowercase())
            return if (names.isEmpty()) null else "Dark: ${names.joinToString(", ")} reports paused"
        }

        /** Pixel columns and rows of the sample grid: the centres of the grid cells over [region], as in Python. */
        fun gridPoints(width: Int, height: Int, region: DoubleArray, gridX: Int, gridY: Int): Pair<IntArray, IntArray> {
            // doubles in the same order of operations as Python, so both sides pick the same pixels
            val (x1, y1, x2, y2) = region
            val xs = IntArray(gridX) { i -> ((x1 + (i + 0.5) * (x2 - x1) / gridX) * width).toInt().coerceIn(0, width - 1) }
            val ys = IntArray(gridY) { j -> ((y1 + (j + 0.5) * (y2 - y1) / gridY) * height).toInt().coerceIn(0, height - 1) }
            return xs to ys
        }

        fun luma(argb: Int): Double =
            0.299 * ((argb shr 16) and 0xFF) + 0.587 * ((argb shr 8) and 0xFF) + 0.114 * (argb and 0xFF)

        /** Median like numpy's: the mean of the two middle values for an even count. Sorts [v] in place. */
        fun median(v: DoubleArray): Double {
            if (v.isEmpty()) return 0.0
            v.sort()
            val n = v.size
            return if (n % 2 == 1) v[n / 2] else (v[n / 2 - 1] + v[n / 2]) / 2
        }
    }
}
