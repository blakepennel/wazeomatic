package com.wazeomatic.detector

import android.util.Log
import java.io.File
import java.math.BigDecimal
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

// Loss accounting and the drive log; twin of wazeomatic/drive_log.py (same records, same keys). Every hazard that
// qualifies in the ReportManager ends as exactly one of: "broadcast" (handed to the macro, dry run or not), or
// "held_back" with a reason: "cooldown" (another report held the global cooldown), "waze" (Waze already showed it
// nearby), "dark" (the light guard held the type back, once per type cooldown; LightGuard.kt) or "send_error"
// (sendBroadcast threw). So qualified = broadcast + held back, reason by reason. Events from the Pi over TCP count
// the same way when the phone's ReportManager admits them (ReportManager.admit, TcpEventServer.admitEvent; their
// lines carry "via":"tcp" and no frame time); one its per-type cooldown refuses is not qualified.
//
// One file per run in the app's external files dir (no permission needed), drive_<start time>.jsonl:
//   {"record":"start","log":1,"ts":..,"source":..,"dry_run":..,"target_package":..,"gps_speed":..,"waze_reader":..}
//   {"record":"event","t":<frame time>,"outcome":"broadcast"|"held_back","reason":null|..,"via":"tcp" (TCP only),
//    "event":{..},"waze":{..}}
//   {"record":"summary","ts":..,"ended":..,"frames":..,"qualified":..,"broadcast":..,"held_back_by_reason":{..},
//    "travelled_m":..,"speed_known_s":..,"frame_time_s":..}
//   {"record":"waze_pin","ts":..,"kind":..,"fill":..,"icon":..,"x":..,"y":..,"r":..,"w":..,"h":..}: a report pin the
//    Waze reader found in a screenshot (WazeWatcherService), in screen pixels of a w x h screen
// tools/drive_report.py turns them into a table. No positions are written: an event's lat / lon are written empty
// whatever it holds (and the TCP listener drops a sender's before the event gets here).

/** Counts of qualified hazards by outcome. A reason not in [REASONS] (a new hold point) is added as it comes. */
class DriveTally {
    var qualified = 0
        private set
    var broadcast = 0
        private set
    private val byReason = LinkedHashMap<String, Int>().apply { for (r in REASONS) put(r, 0) }

    val heldBackByReason: Map<String, Int> @Synchronized get() = LinkedHashMap(byReason)
    val heldBack: Int @Synchronized get() = byReason.values.sum()

    /** Lists [reason] with 0 until it is counted (a guard's reasons while the guard is on). */
    @Synchronized
    fun declare(reason: String) {
        if (reason !in byReason) byReason[reason] = 0
    }

    @Synchronized
    fun add(outcome: String, reason: String? = null) {
        qualified++
        if (outcome == BROADCAST) broadcast++
        else {
            val key = reason ?: "unknown"
            byReason[key] = (byReason[key] ?: 0) + 1
        }
    }

    /** "qualified 5 = broadcast 3 (dry run) + held back 2 (cooldown 1, on Waze 1)", null before the first. */
    @Synchronized
    fun statusText(dryRun: Boolean = false): String? {
        if (qualified == 0) return null
        val parts = byReason.filter { it.value > 0 }.entries.joinToString(", ") { "${reasonText(it.key)} ${it.value}" }
        return "qualified $qualified = broadcast $broadcast" + (if (dryRun) " (dry run)" else "") +
            " + held back ${byReason.values.sum()}" + (if (parts.isNotEmpty()) " ($parts)" else "")
    }

    companion object {
        const val BROADCAST = "broadcast"
        const val HELD_BACK = "held_back"
        /** Always present in heldBackByReason, in this order. */
        val REASONS = listOf("cooldown", "waze", "send_error")

        fun reasonText(reason: String): String = when (reason) {
            "cooldown" -> "cooldown"
            "waze" -> "on Waze"
            "send_error" -> "send error"
            else -> reason.replace('_', ' ')
        }
    }
}

/**
 * Appends the drive log of one run to [file] and keeps its [tally]. Safe to call from several threads (frames,
 * TCP events, the stop path); lines after [close] are dropped.
 */
class DriveLog(
    val file: File,
    source: String,
    val dryRun: Boolean?,
    gpsSpeed: Boolean = false,
    wazeReader: Boolean = false,
    targetPackage: String? = null,
    private val clock: () -> Double = ::nowSeconds,
) {
    val tally = DriveTally()
    val started: Double = clock()
    private var closed = false

    init {
        file.parentFile?.mkdirs()
        write("{\"record\":\"start\",\"log\":$LOG_VERSION,\"ts\":${num(started, 3)},\"source\":${WazeText.quote(source)}," +
            "\"dry_run\":${dryRun ?: "null"},\"target_package\":${targetPackage?.trim()?.ifEmpty { null }?.let { WazeText.quote(it) } ?: "null"}," +
            "\"gps_speed\":$gpsSpeed,\"waze_reader\":$wazeReader}")
    }

    /**
     * One qualified hazard: [DriveTally.BROADCAST], or [DriveTally.HELD_BACK] with its reason. [t]: the frame time.
     * [via]: "tcp" for an event that came over TCP (written only when given). After [close] (a late TCP line of a
     * run that has stopped) the event is neither written nor counted, so the tally keeps matching the summary.
     */
    @Synchronized
    fun event(ev: HazardEvent, outcome: String, reason: String? = null, t: Double? = null, waze: WazeAlert? = null,
              via: String? = null) {
        if (closed) return
        tally.add(outcome, reason)
        val r = if (outcome == DriveTally.BROADCAST) null else reason
        write("{\"record\":\"event\",\"t\":${t?.let { num(it, 3) } ?: "null"},\"outcome\":${WazeText.quote(outcome)}," +
            "\"reason\":${r?.let { WazeText.quote(it) } ?: "null"}," +
            (if (via.isNullOrEmpty()) "" else "\"via\":${WazeText.quote(via)},") + "\"event\":${ev.withoutPosition().toJson()}" +
            (waze?.let { ",\"waze\":" + it.toJson() } ?: "") + "}")
    }

    /** A report pin the Waze reader found in a screenshot [w] x [h] pixels (WazeVision); not a qualified hazard. */
    @Synchronized
    fun wazePin(pin: WazePin, w: Int, h: Int) {
        if (closed) return
        write("{\"record\":\"waze_pin\",\"ts\":${num(clock(), 3)},\"kind\":${pin.kind?.let { WazeText.quote(it) } ?: "null"}," +
            "\"fill\":${WazeText.quote(pin.fill)},\"icon\":${pin.icon?.let { WazeText.quote(it) } ?: "null"}," +
            "\"x\":${pin.x},\"y\":${pin.y},\"r\":${pin.r},\"w\":$w,\"h\":$h}")
    }

    /** The summary line; returns it. */
    @Synchronized
    fun summary(ended: String, frames: Int, odometer: Odometer? = null): String {
        val held = tally.heldBackByReason.entries.joinToString(",") { "${WazeText.quote(it.key)}:${it.value}" }
        val line = "{\"record\":\"summary\",\"ts\":${num(clock(), 3)},\"ended\":${WazeText.quote(ended)},\"frames\":$frames," +
            "\"qualified\":${tally.qualified},\"broadcast\":${tally.broadcast},\"held_back_by_reason\":{$held}," +
            "\"travelled_m\":${odometer?.let { num(it.odometerM, 1) } ?: "null"}," +
            "\"speed_known_s\":${odometer?.let { num(it.knownS, 1) } ?: "null"}," +
            "\"frame_time_s\":${odometer?.let { num(it.totalS, 1) } ?: "null"}}"
        write(line)
        return line
    }

    @Synchronized
    fun close() {
        closed = true
    }

    private fun write(line: String) {
        if (closed) return
        try {
            file.appendText(line + "\n")
        } catch (e: Exception) {
            Log.e(TAG, "could not append to $file", e)
        }
    }

    companion object {
        const val LOG_VERSION = 1
        private const val TAG = "Wazeomatic"

        /** The log of the run in progress, if any (DetectorService sets it), for the Waze reader's waze_pin lines. */
        @Volatile var current: DriveLog? = null

        /** drive_20261128_141503.jsonl: one file per run, named by its start time (local). */
        fun fileName(epochS: Double): String =
            "drive_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date((epochS * 1000).toLong())) + ".jsonl"

        /** A new file in [dir] for a run starting at [epochS] (_2, _3 ... when one started in the same second). */
        fun newFile(dir: File, epochS: Double): File {
            val base = fileName(epochS)
            var f = File(dir, base)
            var n = 2
            while (f.exists()) f = File(dir, base.removeSuffix(".jsonl") + "_${n++}.jsonl")
            return f
        }

        private fun num(v: Double, digits: Int): String {
            if (v.isNaN() || v.isInfinite()) return "null"
            return BigDecimal(v.toString()).setScale(digits, java.math.RoundingMode.HALF_UP).stripTrailingZeros()
                .toPlainString().let { if ('.' in it) it else "$it.0" }
        }
    }
}
