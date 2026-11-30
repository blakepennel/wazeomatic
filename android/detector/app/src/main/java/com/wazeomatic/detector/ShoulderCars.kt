package com.wazeomatic.detector

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.tan

// Twin of wazeomatic/shoulder.py: Hazard > Car on shoulder, a vehicle standing beside the road on our side while
// we drive fast. Ground plane only (no optical flow, no road fit): each car, truck or bus box is placed on a flat
// road and boxes are linked into tracks on that plane. A track's closing speed is read twice: from its ground
// points (minus the least-squares slope of distance over time) and from its box's growth (a box's height goes as
// one over its distance), which does not move when the road pitches. A standing vehicle comes nearer at
// our own speed, so without GPS both reading minClosingMps (90 km/h) or more says both that it stands and that we
// drive fast; with a fresh GPS speed, the GPS speed must have held highwayMps over most of the last highwayHoldS
// and both readings must lie within gpsRatio of it. The two readings must agree within maxDisagree. A box much wider than tall (a vehicle seen from the side) does not count,
// nor one a police box of policeConf or more covers (the vehicle classifier keeps the COCO box beside its police box;
// that car is the Police rule's).

/** Defaults are shoulder.ShoulderConfig's. */
data class ShoulderConfig(
    val minConf: Double = 0.35,
    val minBoxPx: Int = 28,
    val minDistM: Double = 8.0,
    val maxDistM: Double = 60.0,
    val minOffsetM: Double = 3.5,
    val maxOffsetM: Double = 8.0,
    val trackDistM: Pair<Double, Double> = 6.0 to 70.0,
    val trackOffsetM: Pair<Double, Double> = 1.5 to 10.0,
    val maxGapS: Double = 0.6,
    val sideGateM: Double = 1.5,
    val slackM: Double = 4.0,
    val maxClosingMps: Double = 45.0,
    val window: Int = 12,
    val minBoxes: Int = 4,
    val minSpanS: Double = 0.5,
    val minClosingMps: Double = 25.0,
    val maxDisagree: Double = 1.25,
    val maxAspect: Double = 2.2,
    val gpsRatio: Pair<Double, Double> = 0.7 to 1.4,
    val highwayMps: Double = 25.0,
    val highwayHoldS: Double = 15.0,
    val highwayFrac: Double = 0.8,
    /** A vehicle box a police box covers is the Police rule's; policeConf is the report manager's Police floor. */
    val policeConf: Double = 0.85,
    val policeIou: Double = 0.9,
)

/** One vehicle followed on the road plane. */
class ShoulderTrack internal constructor(t: Double, p: DoubleArray, keep: Int) {
    /** (t, metres ahead, metres to the drive side, box width / height in pixels, box height in pixels), newest last. */
    val pts = ArrayDeque<DoubleArray>()
    var lastT = t
        private set

    init { add(t, p, keep) }

    /** [p]: metres ahead, metres to the drive side, box width / height in pixels, box height in pixels. */
    internal fun add(t: Double, p: DoubleArray, keep: Int) {
        pts.addLast(doubleArrayOf(t, p[0], p[1], p[2], p[3]))
        while (pts.size > keep) pts.removeFirst()
        lastT = t
    }

    /** How fast the track comes nearer by its ground points (m/s): minus the slope of distance over time. */
    fun closing(): Double = -slope(pts.map { it[0] }, pts.map { it[1] })

    /**
     * How fast the track comes nearer by its box's growth (m/s): minus the slope over time of K / box height, K the
     * mean of distance times box height (a box's height goes as one over its distance).
     */
    fun growthClosing(): Double {
        val k = pts.sumOf { it[1] * it[4] } / pts.size
        return -slope(pts.map { it[0] }, pts.map { k / max(1.0, it[4]) })
    }

    companion object {
        /** Least-squares slope of [ys] over [xs]; 0 when the xs do not spread. */
        fun slope(xs: List<Double>, ys: List<Double>): Double {
            val xm = xs.sum() / xs.size
            val ym = ys.sum() / ys.size
            var num = 0.0
            var den = 0.0
            for (i in xs.indices) {
                num += (xs[i] - xm) * (ys[i] - ym)
                den += (xs[i] - xm) * (xs[i] - xm)
            }
            return if (den <= 0) 0.0 else num / den
        }
    }
}

/** One track's reading in a frame: closing speed by ground point and by growth (m/s), and whether it stands. */
data class ShoulderReading(val track: ShoulderTrack, val closing: Double, val growth: Double, val standing: Boolean)

class ShoulderCars(
    val cfg: ShoulderConfig = ShoulderConfig(),
    val horizonY: Double = 0.5,
    val hfovDeg: Double = 70.0,
    val camHeightM: Double = 1.3,
    val driveSide: String = "right",
) {
    /** A vehicle box in the tracking zone; [p] = metres ahead, to the drive side, width / height, height in px. */
    private class Placed(val det: Detection, val p: DoubleArray)
    private class Link(val cost: Double, val i: Int, val j: Int)

    private var tracks = mutableListOf<ShoulderTrack>()
    private val gps = ArrayDeque<DoubleArray>()        // (t, m/s)
    /** The GPS condition (a fast road), for the status line. */
    var highway = false
        private set
    /** This frame's tracks, for tools and tests. */
    var lastTracks: List<ShoulderReading> = emptyList()
        private set

    /** (metres ahead, metres to the drive side) where the box meets a flat road; null at or above the horizon. */
    fun groundPoint(b: BBox, aspect: Double): Pair<Double, Double>? {
        val dv = b.cy + b.h / 2.0 - horizonY
        if (dv <= 1e-3) return null
        val fy = 0.5 / tan(Math.toRadians(hfovDeg) / 2) * aspect
        val side = (b.cx - 0.5) * camHeightM * aspect / dv
        return fy * camHeightM / dv to (if (driveSide == "right") side else -side)
    }

    private fun placed(dets: List<Detection>, w: Int, h: Int, hoodFrac: Double): List<Placed> {
        val police = dets.filter { it.label in POLICE_LABELS && it.confidence >= cfg.policeConf }.map { it.bbox }
        val out = mutableListOf<Placed>()
        for (d in dets) {
            val b = d.bbox
            if (d.label !in VEHICLES || d.confidence < cfg.minConf || min(b.w * w, b.h * h) < cfg.minBoxPx) continue
            if (hoodFrac > 0 && b.cy + b.h / 2.0 > 1.0 - hoodFrac) continue   // bottom edge on the bonnet
            if (police.any { iou(b, it) >= cfg.policeIou }) continue          // a police car: the Police rule's
            val g = groundPoint(b, w.toDouble() / h) ?: continue
            if (g.first in cfg.trackDistM.first..cfg.trackDistM.second &&
                g.second in cfg.trackOffsetM.first..cfg.trackOffsetM.second
            ) {
                val hp = b.h.toDouble() * h
                out.add(Placed(d, doubleArrayOf(g.first, g.second, b.w.toDouble() * w / max(1e-6, hp), hp)))
            }
        }
        return out
    }

    private fun updateGps(t: Double, gpsMps: Double?) {
        if (gpsMps != null) gps.addLast(doubleArrayOf(t, gpsMps))
        while (gps.isNotEmpty() && t - gps.first()[0] > cfg.highwayHoldS) gps.removeFirst()
        val n = gps.size
        val fast = gps.count { it[1] >= cfg.highwayMps }
        // the samples must reach back over most of the hold, or a fresh start would count as a fast road
        val span = if (n > 0) gps.last()[0] - gps.first()[0] else 0.0
        highway = n > 0 && span >= cfg.highwayFrac * cfg.highwayHoldS && fast >= cfg.highwayFrac * n
    }

    private fun link(t: Double, placed: List<Placed>): List<ShoulderTrack> {
        tracks = tracks.filterTo(mutableListOf()) { t - it.lastT <= cfg.maxGapS }
        val pairs = mutableListOf<Link>()
        for ((i, tr) in tracks.withIndex()) {
            val last = tr.pts.last()
            val dt = t - last[0]
            if (dt <= 0) continue
            val la = last[1]
            val c = if (tr.pts.size >= 2) max(0.0, tr.closing()) else 0.0
            for ((j, pl) in placed.withIndex()) {
                val ahead = pl.p[0]
                val ds = abs(pl.p[1] - last[2])
                if (ds > cfg.sideGateM || ahead < la - cfg.maxClosingMps * dt - cfg.slackM || ahead > la + cfg.slackM) continue
                val miss = min(abs(ahead - (la - c * dt)), abs(ahead - la))
                pairs.add(Link(ds + miss / max(5.0, 0.2 * la), i, j))
            }
        }
        val out = arrayOfNulls<ShoulderTrack>(placed.size)
        val used = mutableSetOf<Int>()
        for (l in pairs.sortedWith(compareBy<Link>({ it.cost }, { it.i }, { it.j }))) {
            if (l.i in used || out[l.j] != null) continue
            used.add(l.i)
            tracks[l.i].add(t, placed[l.j].p, cfg.window)
            out[l.j] = tracks[l.i]
        }
        for ((j, pl) in placed.withIndex()) {
            if (out[j] == null) {
                val tr = ShoulderTrack(t, pl.p, cfg.window)
                tracks.add(tr)
                out[j] = tr
            }
        }
        return out.map { it!! }
    }

    /** The track's reading: both closing speeds and whether it reads as a vehicle standing while we drive fast. */
    fun standing(tr: ShoulderTrack, gpsMps: Double?): ShoulderReading {
        val c = tr.closing()
        val g = tr.growthClosing()
        if (tr.pts.size < cfg.minBoxes || tr.pts.last()[0] - tr.pts.first()[0] < cfg.minSpanS - 1e-6) {
            return ShoulderReading(tr, c, g, false)
        }
        if (median(tr.pts.map { it[3] }) > cfg.maxAspect) return ShoulderReading(tr, c, g, false)
        if (min(c, g) <= 0 || max(c, g) > cfg.maxDisagree * min(c, g)) return ShoulderReading(tr, c, g, false)
        if (gpsMps == null) return ShoulderReading(tr, c, g, min(c, g) >= cfg.minClosingMps)
        val lo = cfg.gpsRatio.first * gpsMps
        val hi = cfg.gpsRatio.second * gpsMps
        return ShoulderReading(tr, c, g, highway && c in lo..hi && g in lo..hi)
    }

    /**
     * One frame ([w] x [h] pixels): scene_car_on_shoulder boxes of vehicles read as standing beside the road.
     * [gpsMps]: a fresh GPS speed, or null. [hoodFrac]: the bottom share of the frame the bonnet covers.
     */
    fun update(t: Double, w: Int, h: Int, dets: List<Detection>, gpsMps: Double? = null,
               hoodFrac: Double = 0.0): List<Detection> {
        updateGps(t, gpsMps)
        val placed = placed(dets, w, h, hoodFrac)
        val trs = link(t, placed)
        val out = mutableListOf<Detection>()
        val seen = mutableListOf<ShoulderReading>()
        for ((pl, tr) in placed.zip(trs)) {
            val r = standing(tr, gpsMps)
            seen.add(r)
            val ahead = pl.p[0]
            val side = pl.p[1]
            if (r.standing && ahead >= cfg.minDistM && ahead <= cfg.maxDistM && side >= cfg.minOffsetM &&
                side <= cfg.maxOffsetM
            ) out.add(Detection(LABEL, pl.det.confidence, pl.det.bbox, "scene"))
        }
        lastTracks = seen
        return out
    }

    companion object {
        const val LABEL = "scene_car_on_shoulder"
        val VEHICLES = setOf("car", "truck", "bus")
        val POLICE_LABELS = setOf("police_vehicle", "police_vehicle_pending", "police_vehicle_moving")

        /** Intersection over union of two boxes. */
        fun iou(a: BBox, b: BBox): Double {
            val ix = min(a.cx + a.w / 2.0, b.cx + b.w / 2.0) - max(a.cx - a.w / 2.0, b.cx - b.w / 2.0)
            val iy = min(a.cy + a.h / 2.0, b.cy + b.h / 2.0) - max(a.cy - a.h / 2.0, b.cy - b.h / 2.0)
            if (ix <= 0 || iy <= 0) return 0.0
            val inter = ix * iy
            val union = a.w.toDouble() * a.h + b.w.toDouble() * b.h - inter
            return if (union <= 0) 0.0 else inter / union
        }

        private fun median(v: List<Double>): Double {
            val s = v.sorted()
            val n = s.size
            return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2
        }
    }
}
