package com.wazeomatic.detector

// Our speed and the distance driven, frame by frame, for the report offset of each event (docs/sprint2.md). Twin
// of wazeomatic/odometer.py. The speed is the GPS speed when there is a fresh one (use_gps_speed), else the camera's
// own speed from the road fit (PoliceMotion about once a second), else unknown. The road fit reads about 0.87 of
// the true speed on Argoverse city driving and much less on faster roads (docs/waze-coverage.md, Car on shoulder),
// and is not made while the car stands, so a stop leaves the speed unknown once the last sample is older than
// cameraHoldS. The distance is the speed times the frame interval,
// summed; an interval without a speed counts as a gap, and a distance across a gap is left unknown. Positions are
// never used.

/**
 * Our motion at one frame. [odometerM] and [gaps] only mean something relative to another reading of the same
 * [Odometer]; a reading made without one ([odometerM] null) has no distance.
 */
data class EgoReading(
    val t: Double,                       // frame time in seconds
    val speedMps: Double? = null,
    val speedSource: String? = null,     // "gps" | "camera" | null
    val odometerM: Double? = null,       // distance driven since the Odometer started
    val gaps: Int = 0,                   // frame intervals so far without a speed (or with time running backwards)
)

/** The report-offset fields of [HazardEvent] for an event at [now] whose track was first seen at [first]. */
data class ReportOffset(
    val sinceFirstSeenS: Double?,
    val speedMps: Double?,
    val speedSource: String?,
    val travelledM: Double?,
) {
    companion object {
        fun of(first: EgoReading, now: EgoReading): ReportOffset {
            val since = now.t - first.t
            val a = first.odometerM
            val b = now.odometerM
            val travelled = if (since >= 0 && a != null && b != null && now.gaps == first.gaps)
                round(maxOf(0.0, b - a), 1) else null
            return ReportOffset(
                sinceFirstSeenS = if (since >= 0) round(since, 3) else null,
                speedMps = now.speedMps?.let { round(it, 2) },
                speedSource = now.speedSource,
                travelledM = travelled,
            )
        }

        private fun round(v: Double, digits: Int): Double {
            val f = Math.pow(10.0, digits.toDouble())
            return Math.round(v * f) / f
        }
    }
}

class Odometer(val cameraHoldS: Double = CAMERA_HOLD_S) {
    var odometerM = 0.0
        private set
    var gaps = 0
        private set
    /** Frame time with a speed, and frame time in all (forward intervals). */
    var knownS = 0.0
        private set
    var totalS = 0.0
        private set
    var last: EgoReading? = null
        private set
    private var lastT: Double? = null
    private var seen: Array<Double?> = arrayOf()   // the value each camera input had last frame
    private var camV: Double? = null
    private var camT = -1e9

    /**
     * One frame. [gpsMps]: a fresh GPS speed or null. [camera]: the latest camera speed sample of each source
     * (PoliceMotion.speed); a sample is new when its value changes. While the GPS is fresh those
     * sources hold the GPS value, so nothing they show then is taken as a camera sample.
     */
    fun update(t: Double, gpsMps: Double? = null, camera: List<Double?> = emptyList()): EgoReading {
        if (seen.size != camera.size) seen = arrayOfNulls(camera.size)
        for ((i, v) in camera.withIndex()) {
            if (v != null && v != seen[i] && gpsMps == null) {
                camV = v
                camT = t
            }
            seen[i] = v
        }
        val cv = camV
        val v: Double?
        val src: String?
        when {
            gpsMps != null -> { v = maxOf(0.0, gpsMps); src = "gps" }
            cv != null && t - camT in 0.0..cameraHoldS -> { v = maxOf(0.0, cv); src = "camera" }
            else -> { v = null; src = null }
        }
        val prev = lastT
        if (prev != null) {
            val dt = t - prev
            if (dt < 0 || (dt > 0 && v == null)) {
                gaps++                    // unknown speed, or a jump back (a looping clip): no distance across it
            } else if (dt > 0 && v != null) {
                odometerM += v * dt
                knownS += dt
            }
            if (dt > 0) totalS += dt
        }
        lastT = t
        return EgoReading(t, v, src, odometerM, gaps).also { last = it }
    }

    companion object {
        /** A camera sample stands for our speed this long (MotionConfig.speedHoldS). */
        const val CAMERA_HOLD_S = 3.0
    }
}
