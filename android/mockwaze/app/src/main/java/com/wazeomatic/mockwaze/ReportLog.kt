package com.wazeomatic.mockwaze

import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.File

/**
 * reports.jsonl      - one line per report that reached the confirm sheet (send or cancel)
 * macro_events.jsonl - one line per HAZARD_DETECTED broadcast and what the auto macro did with it
 * alerts.jsonl       - one line per alert card shown, dismissed or cleared (SHOW_ALERT / CLEAR_ALERTS)
 * All three live in /sdcard/Android/data/com.wazeomatic.mockwaze/files/ so adb pull can read them.
 */
object ReportLog {
    const val TAG = "MockWazeReport"
    const val MACRO_TAG = "MockWazeMacro"
    const val ALERT_TAG = "MockWazeAlert"

    fun reportsFile(ctx: Context) = File(ctx.getExternalFilesDir(null), "reports.jsonl")
    fun macroFile(ctx: Context) = File(ctx.getExternalFilesDir(null), "macro_events.jsonl")
    fun alertsFile(ctx: Context) = File(ctx.getExternalFilesDir(null), "alerts.jsonl")

    private val lock = Any()

    private fun append(file: File, obj: JSONObject) {
        synchronized(lock) {
            try {
                file.parentFile?.mkdirs()
                file.appendText(obj.toString() + "\n")
            } catch (e: Exception) {
                Log.e(TAG, "could not write ${file.path}", e)
            }
        }
    }

    fun now(): Double = System.currentTimeMillis() / 1000.0

    /**
     * action is "send" (dry_run=false) or "cancel" (dry_run=true, nothing was reported).
     * trigger says what ended the confirm sheet: "button" (Report/Cancel tapped), "timeout"
     * (Waze-style auto send after auto_send_ms) or "close" (X / back / scrim).
     * menuTs and sheetTs are when the report menu and the confirm sheet opened (Unix seconds, 0 =
     * unknown), so a log reader can time each step: menu to sheet, and sheet to ts (the end).
     */
    fun report(ctx: Context, path: MenuPath, action: String, via: String, job: MacroJob?, trigger: String = "button",
               menuTs: Double = 0.0, sheetTs: Double = 0.0) {
        val obj = JSONObject()
            .put("category", path.category)
            .put("subcategory", path.subcategory)
            .put("ts", now())
            .put("dry_run", action != "send")
            .put("via", via)
            .put("action", action)
            .put("trigger", trigger)
        if (menuTs > 0) obj.put("menu_ts", menuTs)
        if (sheetTs > 0) obj.put("sheet_ts", sheetTs)
        if (job != null) {
            obj.put("hazard_type", job.hazardType)
                .put("confidence", job.confidence)
                .put("source", job.source)
                .put("event_ts", job.eventTs)
        }
        append(reportsFile(ctx), obj)
        Log.i(TAG, obj.toString())
    }

    fun macro(ctx: Context, outcome: String, job: MacroJob?, rawHazardType: String? = null, detail: String = "") {
        val obj = JSONObject()
            .put("ts", now())
            .put("outcome", outcome)
            .put("hazard_type", job?.hazardType ?: rawHazardType ?: "")
        if (job != null) {
            obj.put("category", job.path.category)
                .put("subcategory", job.path.subcategory)
                .put("dry_run", job.dryRun)
                .put("confidence", job.confidence)
                .put("source", job.source)
                .put("event_ts", job.eventTs)
        }
        if (detail.isNotEmpty()) obj.put("detail", detail)
        append(macroFile(ctx), obj)
        Log.i(MACRO_TAG, obj.toString())
    }

    /** action is "shown", "dismissed" (Yes / No / timeout) or "cleared" (CLEAR_ALERTS). */
    fun alert(ctx: Context, action: String, alert: AlertSpec?, detail: String = "") {
        val obj = JSONObject().put("ts", now()).put("action", action)
        if (alert != null) {
            obj.put("alert_type", alert.alertType)
                .put("title", alert.title)
                .put("distance", alert.distance)
                .put("minutes_ago", alert.minutesAgo)
                .put("still_there", alert.stillThere)
                .put("duration_ms", alert.durationMs)
        }
        if (detail.isNotEmpty()) obj.put("detail", detail)
        append(alertsFile(ctx), obj)
        Log.i(ALERT_TAG, obj.toString())
    }

    fun clear(ctx: Context) {
        synchronized(lock) {
            reportsFile(ctx).delete()
            macroFile(ctx).delete()
            alertsFile(ctx).delete()
        }
        Log.i(TAG, "reports cleared")
    }
}
