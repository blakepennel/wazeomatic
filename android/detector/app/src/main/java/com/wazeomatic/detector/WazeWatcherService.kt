package com.wazeomatic.detector

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.AccessibilityService.ScreenshotResult
import android.accessibilityservice.AccessibilityService.TakeScreenshotCallback
import android.content.ComponentName
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import android.view.Display
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import androidx.annotation.RequiresApi
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Reads what Waze (or mock Waze) shows on screen, so the detector does not send a report Waze already
 * has. Strictly read only: the service config (res/xml/waze_watcher.xml) asks for window content and
 * nothing else, no gestures and no key events, and this class never performs an action on a node.
 *
 * On a window change of a Waze package it walks the window tree (at most [MIN_READ_INTERVAL_MS] apart,
 * with one trailing read so the last state of a burst of changes is seen), collects the visible texts
 * with their bounds, parses them with [WazeText] and merges them into [WazeAlerts.shared], which the
 * pipeline's ReportManager consults before it sends an event. New alerts go to logcat as
 * `WAZE_ALERT {json}` under tag [TAG].
 *
 * Report pins are drawn on Waze's map surface and are not in the tree. On Android 11 and later, during a detector
 * run ([DriveLog.current] set), while real Waze is the active window, the screen is on and the reader is on, the
 * service takes a screenshot every "waze_pins_s" seconds (0 = off; 1 to 60, [WazeVision.pinIntervalMs]: the
 * platform refuses two closer than about a second), searches a half-size copy for pins ([WazeVision]) and drops
 * it: no screenshot is stored, the buffer is closed and the bitmaps recycled. A screenshot holds the whole
 * screen (status bar, notifications, anything beside or over Waze), which is why the loop runs only during a run.
 * New pins go to [WazeAlerts.shared], to logcat as `WAZE_PIN {json}` and to the run's drive log; one `WAZE_SHOT`
 * debug line per screenshot gives its cost. Older Android versions find no pins.
 *
 * The user switches it on under Settings > Accessibility; the "waze_reader" setting turns the check off
 * without touching the system setting.
 */
class WazeWatcherService : AccessibilityService() {
    private val handler = Handler(Looper.getMainLooper())
    private var lastReadAt = 0L
    private var readScheduled = false
    private var enabledCache = true
    private var enabledCheckedAt = 0L
    private val unknownLogged = LinkedHashSet<String>()
    private val readRunnable = Runnable {
        readScheduled = false
        readNow()
    }
    private var pinsS = 0f
    private var pinLoopPosted = false
    private val shotBusy = AtomicBoolean(false)
    private var shotExecutor: ExecutorService? = null
    /** One screenshot's pixels, reused while Waze stays in front and dropped when it leaves. */
    @Volatile private var pixels: IntArray? = null
    private val pinRunnable = Runnable {
        pinLoopPosted = false
        pinTick()
    }

    override fun onServiceConnected() {
        super.onServiceConnected()
        connected = true
        Log.i(TAG, "Waze reader connected (read only)")
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val pkg = event?.packageName?.toString() ?: return
        if (pkg !in WazeText.WAZE_PACKAGES) return
        if (!readerEnabled()) return
        if (pkg == WazeText.WAZE_PACKAGES[0]) startPins()
        val now = SystemClock.uptimeMillis()
        val wait = lastReadAt + MIN_READ_INTERVAL_MS - now
        if (wait <= 0 && !readScheduled) {
            readNow()
        } else if (!readScheduled) {
            readScheduled = true
            handler.postDelayed(readRunnable, maxOf(wait, 0L))
        }
    }

    /** The settings are re-read once every few seconds, not on every event. */
    private fun readerEnabled(): Boolean {
        val now = SystemClock.uptimeMillis()
        if (now - enabledCheckedAt > 5000L) {
            enabledCheckedAt = now
            val s = try { Settings.load(this) } catch (e: Exception) { null }
            enabledCache = s?.wazeReader ?: true
            pinsS = s?.wazePinsS ?: 0f
        }
        return enabledCache
    }

    /**
     * Starts the screenshot loop if it is not running and a detector run is going; it stops itself when Waze is no
     * longer in front or the run ends.
     */
    private fun startPins() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R || pinLoopPosted) return
        val every = WazeVision.pinIntervalMs(pinsS)
        if (every <= 0L || DriveLog.current == null) return
        pinLoopPosted = true
        handler.postDelayed(pinRunnable, every)
    }

    private fun pinTick() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return
        val on = readerEnabled()                  // also re-reads waze_pins_s
        val every = WazeVision.pinIntervalMs(pinsS)
        if (!on || every <= 0L || DriveLog.current == null || !wazeInFront()) {
            pixels = null
            return
        }
        val interactive = try { (getSystemService(Context.POWER_SERVICE) as PowerManager).isInteractive } catch (e: Exception) { true }
        if (interactive && shotBusy.compareAndSet(false, true)) shoot()
        pinLoopPosted = true
        handler.postDelayed(pinRunnable, every)
    }

    /** Real Waze, not the mock: the active window's package. */
    private fun wazeInFront(): Boolean {
        val root = try { rootInActiveWindow } catch (e: Exception) { null } ?: return false
        return root.packageName?.toString() == WazeText.WAZE_PACKAGES[0]
    }

    @RequiresApi(Build.VERSION_CODES.R)
    private fun shoot() {
        val ex = shotExecutor ?: Executors.newSingleThreadExecutor().also { shotExecutor = it }
        val asked = SystemClock.elapsedRealtimeNanos()
        try {
            takeScreenshot(Display.DEFAULT_DISPLAY, ex, object : TakeScreenshotCallback {
                override fun onSuccess(result: ScreenshotResult) {
                    try {
                        search(result, asked)
                    } catch (e: Throwable) {
                        Log.w(TAG, "pin search failed", e)
                    } finally {
                        shotBusy.set(false)
                    }
                }

                override fun onFailure(errorCode: Int) {
                    shotBusy.set(false)
                    shotErrors++
                    if (shotErrors <= 5 || shotErrors % 100 == 0) Log.w(TAG, "screenshot refused ($errorCode), $shotErrors so far")
                }
            })
        } catch (e: Exception) {
            shotBusy.set(false)
            shotErrors++
            Log.w(TAG, "screenshot not possible", e)
        }
    }

    /** Searches one screenshot for pins and drops it: buffer closed, bitmaps recycled, nothing stored. */
    @RequiresApi(Build.VERSION_CODES.R)
    private fun search(result: ScreenshotResult, asked: Long) {
        val got = SystemClock.elapsedRealtimeNanos()
        val buffer = result.hardwareBuffer
        var hw: Bitmap? = null
        var sw: Bitmap? = null
        try {
            hw = Bitmap.wrapHardwareBuffer(buffer, result.colorSpace) ?: return
            sw = hw.copy(Bitmap.Config.ARGB_8888, false) ?: return
            val w = sw.width
            val h = sw.height
            val px = pixels?.takeIf { it.size == w * h } ?: IntArray(w * h).also { pixels = it }
            sw.getPixels(px, 0, w, 0, 0, w, h)
            sw.recycle(); sw = null
            hw.recycle(); hw = null
            val copied = SystemClock.elapsedRealtimeNanos()
            val pins = WazeVision.screenPins(px, w, h)
            val searched = SystemClock.elapsedRealtimeNanos()
            shots++
            for (p in WazeAlerts.shared.updatePins(pins, minOf(w, h))) {
                Log.i(TAG, "WAZE_PIN ${p.toJson()}")
                DriveLog.current?.wazePin(p, w, h)
            }
            Log.d(TAG, "WAZE_SHOT {\"capture_ms\":${ms(got - asked)},\"copy_ms\":${ms(copied - got)}," +
                "\"search_ms\":${ms(searched - copied)},\"w\":$w,\"h\":$h,\"pins\":[" +
                pins.joinToString(",") { "[${it.x},${it.y},${it.r},${WazeText.quote(it.fill)},${it.icon?.let { i -> WazeText.quote(i) } ?: "null"}]" } + "]}")
        } finally {
            sw?.recycle()
            hw?.recycle()
            buffer.close()
        }
    }

    private fun ms(ns: Long): String = String.format(java.util.Locale.US, "%.1f", ns / 1e6)

    private fun readNow() {
        lastReadAt = SystemClock.uptimeMillis()
        val root = try { rootInActiveWindow } catch (e: Exception) { null } ?: return
        val pkg = root.packageName?.toString() ?: ""
        if (pkg !in WazeText.WAZE_PACKAGES) return
        val nodes = ArrayList<TextNode>()
        collect(root, nodes, 0)
        val screen = WazeText.parseNodes(pkg, nodes)
        reads++
        for (a in WazeAlerts.shared.update(screen)) Log.i(TAG, "WAZE_ALERT ${a.toJson()}")
        // once per wording: a card that reads like an alert of a type we do not know, so a drive's log shows
        // the patterns to add (the counters say how often the reader saw anything at all)
        for (u in screen.unknown) {
            if (unknownLogged.add(u)) Log.i(TAG, "WAZE_UNKNOWN ${WazeText.quote(u)}")
            if (unknownLogged.size > MAX_UNKNOWN) unknownLogged.remove(unknownLogged.first())
        }
        if (screen.alerts.isNotEmpty()) alertReads++
    }

    /** Depth-first walk; only reads text, content description and bounds. */
    private fun collect(node: AccessibilityNodeInfo, out: MutableList<TextNode>, depth: Int) {
        if (depth > MAX_DEPTH || out.size >= MAX_NODES) return
        if (node.isVisibleToUser) {
            val text = node.text?.toString()?.trim().orEmpty().ifEmpty { node.contentDescription?.toString()?.trim().orEmpty() }
            if (text.isNotEmpty()) {
                val r = Rect()
                node.getBoundsInScreen(r)
                out.add(TextNode(text, r.left, r.top, r.right, r.bottom, node.viewIdResourceName.orEmpty()))
            }
        }
        for (i in 0 until node.childCount) {
            val child = try { node.getChild(i) } catch (e: Exception) { null } ?: continue
            collect(child, out, depth + 1)
        }
    }

    override fun onInterrupt() {}

    override fun onDestroy() {
        handler.removeCallbacks(readRunnable)
        handler.removeCallbacks(pinRunnable)
        shotExecutor?.shutdown()
        pixels = null
        connected = false
        Log.i(TAG, "Waze reader disconnected")
        super.onDestroy()
    }

    companion object {
        /** Logcat tag of the reader lines (WAZE_ALERT / CONFIRMED), next to WazeomaticEvent. */
        const val TAG = "WazeomaticWaze"
        private const val MIN_READ_INTERVAL_MS = 500L
        private const val MAX_DEPTH = 40
        private const val MAX_NODES = 1500
        private const val MAX_UNKNOWN = 200

        @Volatile var connected = false
            private set
        @Volatile var reads = 0
            private set
        /** Reads that found at least one alert card. */
        @Volatile var alertReads = 0
            private set
        /** Screenshots searched for pins, and screenshots the platform refused. */
        @Volatile var shots = 0
            private set
        @Volatile var shotErrors = 0
            private set

        /** Is the service switched on in the system accessibility settings? */
        fun isEnabled(ctx: Context): Boolean {
            val list = android.provider.Settings.Secure.getString(
                ctx.contentResolver, android.provider.Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES
            ) ?: return false
            val me = ComponentName(ctx, WazeWatcherService::class.java)
            return list.split(':').any { ComponentName.unflattenFromString(it.trim()) == me }
        }
    }
}
