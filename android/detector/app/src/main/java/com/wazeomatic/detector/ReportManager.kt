package com.wazeomatic.detector

import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

// Port of wazeomatic/report_manager.py: persistence window, per-type cooldown, global
// cooldown, per-label confidence floors and the
// optional spatial tracking (hits must chain through overlapping boxes), the longer cooldowns of
// scene conditions and the Waze check (a hazard Waze already shows is counted, not sent). Same defaults.

data class ReportConfig(
    val window: Int = 10,
    val minHits: Int = 3,
    /** Per-type overrides of [minHits]; Police needs two hits (see DEFAULT_MIN_HITS_BY_HAZARD). */
    val minHitsByHazard: Map<String, Int> = DEFAULT_MIN_HITS_BY_HAZARD,
    val minConfidence: Float = 0.40f,
    /** Per-label overrides of [minConfidence]; potholes ship at 0.55 (see DEFAULT_LABEL_FLOORS). */
    val minConfidenceByLabel: Map<String, Float> = DEFAULT_LABEL_FLOORS,
    /**
     * > 0: the hits behind a report must come from boxes that overlap frame to frame (grown by
     * [trackGrow]) or whose centres lie within [trackGrow] box sizes; 0 = any box of the type counts.
     */
    val trackIou: Float = 0f,
    val trackGrow: Float = 1.5f,
    // ignore boxes whose bottom edge is in the lowest 10 % of the frame: the car's own bonnet reflection
    val hoodFrac: Float = 0.10f,
    val cooldownS: Double = 60.0,
    /** Longer per-type cooldowns for conditions that last minutes: one report per traffic jam or fog
     *  bank, not one a minute for as long as it lasts. Overrides [cooldownS] for these types. */
    val cooldownByHazard: Map<String, Double> = SCENE_COOLDOWNS,
    /** Between any two events. The macro files at most one report a minute in total, so a sooner
     *  event would be dropped there unseen; holding it back here keeps the loss visible ([ReportManager.heldBack]). */
    val globalCooldownS: Double = 60.0,
    /** A hazard is not sent while Waze shows the same report at most [wazeSkipM] ahead, on screen within the
     *  last [wazeSkipS] seconds (needs the Waze reader). Same defaults as waze_skip_m / waze_skip_s. */
    val wazeSkipM: Double = 1200.0,
    val wazeSkipS: Double = 120.0,
    /** A report pin found in a Waze screenshot ([WazeVision]) may stand for the report too, by category only
     *  ([WazeVision.PIN_KEY]). Off by default: a pin carries no distance. Same default as waze_pin_skip. */
    val wazePinSkip: Boolean = false,
    val classToHazard: Map<String, String> = Schema.DEFAULT_CLASS_TO_HAZARD,
    val vehicleLabels: Set<String> = setOf("car", "truck", "bus"),
    // red-and-white chevrons on the back of a works van look like a barricade; a box of these labels that lies
    // almost wholly inside a vehicle box is the vehicle's livery, not a barrier on the road
    val liveryLabels: Set<String> = setOf("barricade"),
    val liveryInside: Float = 0.8f,
    // a dog or cat beside a person standing on the same ground is a pet being walked on the pavement, not an
    // animal loose on the road
    val petLabels: Set<String> = setOf("dog", "cat"),
    /** Horizontal gap to the person's box, in person heights. */
    val petReach: Float = 0.75f,
    // an object lying on the road touches the road: a box of these labels whose bottom edge is above roadTop
    // (a vent on a building front) is not on the road, nor is one mostly inside a person or a vehicle
    val roadLabels: Set<String> = setOf("debris"),
    /** The horizon row (0.5 on a level mount) less 0.15 for tilt; Settings derives it from cameraGeometry. */
    val roadTop: Float = 0.35f,
    val onObjectInside: Float = 0.5f,
)

/** Same value as DEFAULT_LABEL_FLOORS in wazeomatic/report_manager.py. */
val DEFAULT_LABEL_FLOORS: Map<String, Float> = mapOf("pothole" to 0.55f, "police_vehicle" to 0.85f, "worker" to 0.6f, "debris" to 0.5f)

/** Same value as DEFAULT_MIN_HITS_BY_HAZARD in wazeomatic/report_manager.py: two classifier hits above the
 *  police floor in ten frames (measured with the classifiers at their trained 160 px input). */
val DEFAULT_MIN_HITS_BY_HAZARD: Map<String, Int> = mapOf("POLICE" to 2)

/** Same values as SCENE_COOLDOWNS in wazeomatic/scene.py (seconds). */
val SCENE_COOLDOWNS: Map<String, Double> = mapOf(
    "TRAFFIC_HEAVY" to 900.0, "TRAFFIC_STANDSTILL" to 900.0,
    "WEATHER_FOG" to 1800.0, "WEATHER_FLOOD" to 900.0, "WEATHER_SLIPPERY" to 1800.0, "WEATHER_ICE" to 1800.0,
    "WEATHER_UNPLOWED" to 1800.0, "CRASH" to 300.0, "CRASH_OTHER_SIDE" to 300.0,
    "BLOCKED_LANE_LEFT" to 300.0, "BLOCKED_LANE_CENTER" to 300.0, "BLOCKED_LANE_RIGHT" to 300.0,
    "HAZARD_ON_ROAD_TRAFFIC_LIGHT" to 600.0,
)

/** What [ReportManager.admit] decided about an event from another pipeline; TcpEventServer answers "ok <outcome>".
 *  Same words as ADMIT_* in report_manager.py. */
object Admit {
    /** Send it: it took this minute's report. */
    const val SENT = "sent"
    /** The same hazard type was reported (or confirmed) within its cooldown. */
    const val COOLDOWN = "cooldown"
    /** Another report holds the global cooldown; counted in heldBack. */
    const val HELD_BACK = "held_back"
    /** Waze already shows it nearby; counted in alreadyReported. */
    const val CONFIRMED = "confirmed"
    /** Not an [ReportManager.admit] outcome: the phone admitted it (sent) and its broadcast failed
     *  ([TcpEventServer.admitEvent]). */
    const val SEND_ERROR = "send_error"
}

/** A hazard that qualified while Waze already showed the same report nearby: counted, not sent. */
data class Confirmation(
    val hazardType: String,
    val confidence: Double,
    val label: String,
    val ts: Double,
    val frameIndex: Int,
    val waze: WazeAlert,
) {
    /** Same keys as the confirmation dicts of report_manager.py. */
    fun toJson(): String = "{" +
        "\"hazard_type\":" + WazeText.quote(hazardType) + "," +
        "\"confidence\":" + String.format(java.util.Locale.US, "%.3f", confidence) + "," +
        "\"label\":" + WazeText.quote(label) + "," +
        "\"ts\":" + String.format(java.util.Locale.US, "%.3f", ts) + "," +
        "\"frame_index\":" + frameIndex + "," +
        "\"waze\":" + waze.toJson() +
        "}"
}

/** A hazard that qualified and was not sent ([ReportManager.lastHeldBack]): the event it would have been, and why.
 *  [waze]: the Waze alert that already showed it (reason "waze"). Twin of report_manager.HeldBack. */
data class HeldBack(val event: HazardEvent, val reason: String, val waze: WazeAlert? = null)

/**
 * Holds hazard types back for as long as it says so ([LightGuard]: in the dark). [reasons] are the names it can
 * give, shown in [ReportManager.heldBackByReason] with 0 while nothing is held.
 */
interface ReportGuard {
    val reasons: List<String>
    /** The reason [hazardType] is held back now, or null when it may be reported. */
    fun heldReason(hazardType: String): String?
}

class ReportManager(
    val cfg: ReportConfig = ReportConfig(),
    val source: String = "phone",
    /** Read-only view of the Waze screen: a hazard Waze already shows nearby is a confirmation, not a new report. */
    private val waze: WazeAlerts? = null,
    /** Holds types back while it says so (light_guard.py / [LightGuard]); a held type is counted once per its cooldown.
     *  Only [update] asks it: events from TCP ([admit]) come from another camera, with its own light. A Pipeline
     *  sets its guard here when it is handed a manager without one. */
    @Volatile var guard: ReportGuard? = null,
    // last, so tests can pass the clock as a trailing lambda
    private val clock: () -> Double = ::nowSeconds,
) {
    private class Hit(val frame: Int, val conf: Float, val bbox: BBox, val label: String)

    private class Tracklet(var bbox: BBox, val first: EgoReading?) {
        val hits = ArrayDeque<Hit>()
    }

    private class Track {
        val hits = ArrayDeque<Hit>()
        var lastEmittedTs = -1e9
        val tracklets = ArrayList<Tracklet>()
        var first: EgoReading? = null     // where the current run of hits began
    }

    private val tracks = LinkedHashMap<String, Track>()
    private var lastGlobalTs = -1e9
    private var frame = 0

    /** Hazards that qualified while another type's report held the global cooldown, counted once
     *  per hazard type per cooldown window. */
    var heldBack = 0
        private set
    private val held = HashSet<String>()
    private var hoodFracDynamic = 0f

    /** Events not sent because Waze already showed them ([confirmations] has the details). */
    @Volatile var alreadyReported = 0
        private set
    private val confirmationList = ArrayList<Confirmation>()
    val confirmations: List<Confirmation> get() = confirmationList

    private val guarded = LinkedHashMap<String, Int>()
    private val guardedAt = HashMap<String, Double>()

    /** Everything that qualified and was not sent, by reason: the global cooldown, Waze already had it, or the
     *  guard held the type back (its reasons, e.g. "dark", show with 0 while it holds nothing). */
    val heldBackByReason: Map<String, Int>
        get() = linkedMapOf("cooldown" to heldBack, "waze" to alreadyReported).apply {
            guard?.reasons?.forEach { put(it, 0) }
            synchronized(guarded) { putAll(guarded) }
        }

    /** What the last [update] or [admit] held back, one record per count above (the drive log writes them out);
     *  read it under the same lock as the call. */
    val lastHeldBack: List<HeldBack> get() = heldNow
    private var heldNow = ArrayList<HeldBack>()

    /** The hazard boxes of the last [update] that counted as hits (passed the floors and the rules); the screen draws
     *  only these of the hazard labels ([shown]). Twin of last_hits in report_manager.py. */
    val lastHits: List<Detection> get() = hitsList
    private var hitsList: List<Detection> = emptyList()

    /**
     * What the picture shows of [detections] after [update] saw them: every box of a label that is not a hazard (cars,
     * people: context) and every scene tag, and of the hazard labels only the boxes that counted as hits. A pothole
     * at 0.48 is under its 0.55 floor and never counts, so it is not drawn either. Twin of ReportManager.shown in
     * report_manager.py. Hits are matched by identity: two equal boxes are still two boxes.
     */
    fun shown(detections: List<Detection>): List<Detection> {
        val hits = java.util.Collections.newSetFromMap(java.util.IdentityHashMap<Detection, Boolean>())
        hits.addAll(hitsList)
        return detections.filter { it in hits || it.model == "scene" || hazardFor(it) == null }
    }

    /** Active hood zone: the configured minimum or a larger value learnt by [HoodEstimator]. */
    val hoodFrac: Float get() = maxOf(cfg.hoodFrac, hoodFracDynamic)

    fun setHoodFrac(frac: Float) {
        hoodFracDynamic = frac
    }

    /**
     * Feed one inference frame; returns zero or more events to report. [ego]: our motion at this frame ([Odometer])
     * for the report-offset fields; without it the offset is timed on the clock alone.
     */
    fun update(
        detections: Iterable<Detection>,
        frameIndex: Int? = null,
        lat: Double? = null,
        lon: Double? = null,
        ego: EgoReading? = null,
    ): List<HazardEvent> {
        frame = frameIndex ?: (frame + 1)
        val now = clock()
        val egoNow = ego ?: EgoReading(t = now)
        heldNow = ArrayList()
        val hitsNow = ArrayList<Detection>()
        val best = LinkedHashMap<String, Detection>()
        val accepted = LinkedHashMap<String, ArrayList<Detection>>()
        val all = detections.toList()
        val vehicles = all.filter { it.label in cfg.vehicleLabels }.map { it.bbox }
        val people = all.filter { it.label == "person" }.map { it.bbox }
        for (d in all) {
            val hazard = hazardFor(d) ?: continue
            if (d.confidence < minConf(d.label)) continue
            // scene labels are whole-frame boxes, the hood zone does not apply to them
            if (d.model != "scene" && inHoodZone(d)) continue
            if (d.label in cfg.liveryLabels && vehicles.any { inside(d.bbox, it) >= cfg.liveryInside }) continue
            if (d.label in cfg.petLabels && people.any { beside(d.bbox, it, cfg.petReach) }) continue
            if (d.label in cfg.roadLabels && (d.bbox.cy + d.bbox.h / 2f < cfg.roadTop ||
                    (people + vehicles).any { inside(d.bbox, it) >= cfg.onObjectInside })) continue
            accepted.getOrPut(hazard) { ArrayList() }.add(d)
            hitsNow.add(d)
            val prev = best[hazard]
            if (prev == null || d.confidence > prev.confidence) best[hazard] = d
        }
        hitsList = hitsNow
        // one hit per hazard per frame, then trim the window
        for ((hazard, d) in best) {
            val tr = tracks.getOrPut(hazard) { Track() }
            // a new run of hits: the first sighting for the report offset
            if (tr.hits.isEmpty() || tr.hits.last().frame <= frame - cfg.window) tr.first = egoNow
            tr.hits.addLast(Hit(frame, d.confidence, d.bbox, d.label))
        }
        for (tr in tracks.values) {
            while (tr.hits.isNotEmpty() && tr.hits.first().frame <= frame - cfg.window) tr.hits.removeFirst()
        }
        if (cfg.trackIou > 0f) updateTracklets(accepted, egoNow)

        val events = ArrayList<HazardEvent>()
        // the type reported longest ago goes first when the global cooldown frees, so a work zone that keeps
        // qualifying does not hold back a police car every minute (sortedBy is stable: ties keep first-seen order)
        for ((hazard, tr) in tracks.entries.sortedBy { it.value.lastEmittedTs }) {
            val (hits, first) = qualifyingHits(tr, cfg.minHitsByHazard[hazard] ?: cfg.minHits) ?: continue
            val cooldown = cfg.cooldownByHazard[hazard] ?: cfg.cooldownS
            if (now - tr.lastEmittedTs < cooldown) continue
            val reason = guard?.heldReason(hazard)
            if (reason != null) {
                // not trusted in this light: no report and no Waze confirmation; counted once per type cooldown
                // (and only that one is a qualified hazard in the drive log). The hits go too, so evidence
                // gathered in the dark does not report the moment it lifts
                if (now - (guardedAt[hazard] ?: -1e9) >= cooldown) {
                    guardedAt[hazard] = now
                    synchronized(guarded) { guarded[reason] = (guarded[reason] ?: 0) + 1 }
                    event(hazard, hits, first, now, egoNow, lat, lon)?.let { hold(reason, it) }
                }
                tr.hits.clear()
                tr.tracklets.clear()
                continue
            }
            val cover = waze?.covering(hazard, cfg.wazeSkipM, cfg.wazeSkipS, cfg.wazePinSkip)
            if (cover != null) {
                // Waze already shows it: count the agreement, mute the type for a cooldown, send nothing.
                // The global cooldown is left alone because no report goes out.
                val top = hits.maxByOrNull { it.conf } ?: continue
                alreadyReported++
                confirmationList.add(Confirmation(hazard, top.conf.toString().toDouble(), top.label, now, frame, cover))
                hold("waze", event(hazard, hits, first, now, egoNow, lat, lon) ?: continue, cover)
                tr.lastEmittedTs = now
                tr.hits.clear()
                tr.tracklets.clear()
                continue
            }
            if (now - lastGlobalTs < cfg.globalCooldownS) {
                if (held.add(hazard)) {
                    heldBack++
                    event(hazard, hits, first, now, egoNow, lat, lon)?.let { hold("cooldown", it) }
                }
                continue
            }
            events.add(event(hazard, hits, first, now, egoNow, lat, lon) ?: continue)
            tr.lastEmittedTs = now
            lastGlobalTs = now
            held.clear()
            tr.hits.clear()
            tr.tracklets.clear()
        }
        return events
    }

    /** The event these hits make: the most confident hit, with the report offset from [first] to [ego]. */
    private fun event(hazard: String, hits: Collection<Hit>, first: EgoReading?, now: Double, ego: EgoReading,
                      lat: Double?, lon: Double?): HazardEvent? {
        val top = hits.maxByOrNull { it.conf } ?: return null
        val off = ReportOffset.of(first ?: ego, ego)
        return HazardEvent(
            hazardType = hazard,
            confidence = top.conf.toString().toDouble(),
            source = source,
            ts = now,
            frameIndex = frame,
            bbox = top.bbox,
            label = top.label,
            lat = lat,
            lon = lon,
            sinceFirstSeenS = off.sinceFirstSeenS,
            speedMps = off.speedMps,
            speedSource = off.speedSource,
            travelledM = off.travelledM,
        )
    }

    /** Records one qualified hazard that is not sent, for the drive log ([lastHeldBack]). Every hold point calls it
     *  next to its own counter, so the log and the counters agree. */
    private fun hold(reason: String, ev: HazardEvent, waze: WazeAlert? = null) {
        heldNow.add(HeldBack(ev, reason, waze))
    }

    /**
     * An event another pipeline already trusts (the Pi over TCP, after its own persistence rule) against this
     * manager's budget: the per-type cooldown, the Waze check and the global cooldown of [update], in that order,
     * on this manager's clock (the sender's ts is not used for timing), with a hazard held back here counted in
     * [heldBack] once per type per window like one of our own. Returns [Admit.SENT] when the caller should send
     * [ev]; then the event holds the type's and the global cooldown, so the phone's own detections and the Pi's
     * share one report a minute. A held-back event is not kept for later: the sender has already spent its own
     * cooldown on it. Twin of ReportManager.admit in report_manager.py.
     *
     * For the loss accounting the event is a qualified hazard like one of [update]'s: a confirmation and a counted
     * global-cooldown hold go into [lastHeldBack] (reasons "waze" and "cooldown", with the sender's event), and a
     * sent one is the caller's to log. An event refused by the per-type cooldown is not qualified, as in [update],
     * where that check comes before a hazard counts: it is the same report again (the Pi's next copy, or a resend
     * of one already taken), so it is answered "ok cooldown" and nothing more. The light guard is never asked:
     * the event comes from another camera, with its own light.
     */
    fun admit(ev: HazardEvent): String {
        val now = clock()
        heldNow = ArrayList()
        val hazard = ev.hazardType
        val tr = tracks.getOrPut(hazard) { Track() }
        if (now - tr.lastEmittedTs < (cfg.cooldownByHazard[hazard] ?: cfg.cooldownS)) return Admit.COOLDOWN
        val cover = waze?.covering(hazard, cfg.wazeSkipM, cfg.wazeSkipS, cfg.wazePinSkip)
        if (cover != null) {
            alreadyReported++
            confirmationList.add(Confirmation(hazard, ev.confidence, ev.label ?: "", now, frame, cover))
            hold("waze", ev, cover)
            tr.lastEmittedTs = now
            tr.hits.clear()
            tr.tracklets.clear()
            return Admit.CONFIRMED
        }
        if (now - lastGlobalTs < cfg.globalCooldownS) {
            if (held.add(hazard)) {
                heldBack++
                hold("cooldown", ev)
            }
            return Admit.HELD_BACK
        }
        tr.lastEmittedTs = now
        lastGlobalTs = now
        held.clear()
        tr.hits.clear()
        tr.tracklets.clear()
        return Admit.SENT
    }

    fun hazardFor(d: Detection): String? {
        // car / truck / bus are not mapped: a vehicle alone is no hazard (Car on shoulder was removed)
        return cfg.classToHazard[d.label]
    }

    /** A per-label floor can only raise the bar above minConfidence, never lower it. */
    private fun minConf(label: String): Float =
        maxOf(cfg.minConfidence, cfg.minConfidenceByLabel[label] ?: 0f)

    /** Fraction of box [a] that lies inside box [b]. */
    /** [pet] stands next to [person]: a horizontal gap of at most [reach] person heights, and the bottoms of
     *  the two boxes (where they touch the ground) within half a person height. Twin of report_manager._beside. */
    private fun beside(pet: BBox, person: BBox, reach: Float): Boolean {
        val gap = maxOf(0f, kotlin.math.abs(pet.cx - person.cx) - (pet.w + person.w) / 2)
        val ground = kotlin.math.abs((pet.cy + pet.h / 2) - (person.cy + person.h / 2))
        return gap <= reach * person.h && ground <= 0.5f * person.h
    }

    private fun inside(a: BBox, b: BBox): Float {
        val ix = maxOf(0f, minOf(a.cx + a.w / 2, b.cx + b.w / 2) - maxOf(a.cx - a.w / 2, b.cx - b.w / 2))
        val iy = maxOf(0f, minOf(a.cy + a.h / 2, b.cy + b.h / 2) - maxOf(a.cy - a.h / 2, b.cy - b.h / 2))
        return ix * iy / maxOf(a.w * a.h, 1e-9f)
    }

    private fun inHoodZone(d: Detection): Boolean {
        val hood = hoodFrac
        if (hood <= 0f) return false
        // a police car or ambulance close by reaches the bottom of the frame; only a vehicle box that lies
        // entirely in the hood zone is the car itself
        if (d.model == "vehicle") return (d.bbox.cy - d.bbox.h / 2f) > (1f - hood)
        return (d.bbox.cy + d.bbox.h / 2f) > (1f - hood)
    }

    // ------------------------------------------------------------------ spatial tracking

    /** Greedy association of this frame's accepted boxes to per-hazard tracklets. */
    private fun updateTracklets(accepted: Map<String, List<Detection>>, ego: EgoReading? = null) {
        for ((hazard, dets) in accepted) {
            val tr = tracks.getOrPut(hazard) { Track() }
            val used = HashSet<Int>()
            for (d in dets.sortedByDescending { it.confidence }) {
                var bestI = -1
                var bestIou = -1f
                for ((i, tl) in tr.tracklets.withIndex()) {
                    if (i in used || !associated(tl.bbox, d.bbox)) continue
                    val v = grownIou(tl.bbox, d.bbox, cfg.trackGrow)
                    if (v > bestIou) { bestI = i; bestIou = v }
                }
                val hit = Hit(frame, d.confidence, d.bbox, d.label)
                if (bestI < 0) {
                    tr.tracklets.add(Tracklet(d.bbox, ego).also { it.hits.addLast(hit) })
                    used.add(tr.tracklets.size - 1)
                } else {
                    val tl = tr.tracklets[bestI]
                    tl.bbox = d.bbox
                    tl.hits.addLast(hit)
                    used.add(bestI)
                }
            }
        }
        for (tr in tracks.values) {
            for (tl in tr.tracklets) {
                while (tl.hits.isNotEmpty() && tl.hits.first().frame <= frame - cfg.window) tl.hits.removeFirst()
            }
            tr.tracklets.removeAll { it.hits.isEmpty() }
        }
    }

    /** (The hits that justify a report now, at least [need] in the window; where their run began), or null. */
    private fun qualifyingHits(tr: Track, need: Int): Pair<Collection<Hit>, EgoReading?>? {
        if (cfg.trackIou <= 0f) return if (tr.hits.size >= need) Pair(tr.hits, tr.first) else null
        val ready = tr.tracklets.filter { it.hits.size >= need }
        if (ready.isEmpty()) return null
        val tl = ready.maxByOrNull { tl -> tl.hits.maxOf { it.conf } }!!
        return Pair(tl.hits, tl.first)
    }

    private fun associated(a: BBox, b: BBox): Boolean {
        if (grownIou(a, b, cfg.trackGrow) >= cfg.trackIou) return true
        val dx = a.cx - b.cx
        val dy = a.cy - b.cy
        return sqrt(dx * dx + dy * dy) <= cfg.trackGrow * maxOf(a.w, a.h, b.w, b.h)
    }

    companion object {
        /** IoU of two boxes after scaling both by [grow] around their centres. */
        fun grownIou(a: BBox, b: BBox, grow: Float): Float {
            val ax1 = a.cx - a.w * grow / 2; val ay1 = a.cy - a.h * grow / 2
            val ax2 = a.cx + a.w * grow / 2; val ay2 = a.cy + a.h * grow / 2
            val bx1 = b.cx - b.w * grow / 2; val by1 = b.cy - b.h * grow / 2
            val bx2 = b.cx + b.w * grow / 2; val by2 = b.cy + b.h * grow / 2
            val iw = max(0f, min(ax2, bx2) - max(ax1, bx1))
            val ih = max(0f, min(ay2, by2) - max(ay1, by1))
            val inter = iw * ih
            val union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
            return if (union > 0f) inter / union else 0f
        }
    }
}
