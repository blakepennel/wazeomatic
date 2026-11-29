package com.wazeomatic.detector

import android.Manifest
import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.graphics.drawable.Icon
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import androidx.annotation.RequiresApi
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleService
import java.io.File

/**
 * Foreground service that owns the whole pipeline so detection keeps running while Waze is
 * in front. Started and stopped from MainActivity; reads its config from Settings.
 *
 * Holds a partial wake lock while the pipeline runs, and the status line / notification say
 * whether battery optimisation is on for the app and whether frames have stopped arriving.
 */
class DetectorService : LifecycleService() {
    @Volatile private var pipeline: Pipeline? = null
    private var camera: CameraSource? = null
    private var video: VideoSource? = null
    private var tcp: TcpEventServer? = null

    /**
     * What one run's TCP events go through, bound when the run starts. [rm] is made before the pipeline exists:
     * TCP events use it while the models load and with the tcp source; the pipeline starts with the same one, so
     * the phone and the Pi share one report a minute (and once the pipeline is in, its replacement after
     * inject(reset = true)). [rep] is the run's Reporter, with the run's drive log. A line still in flight while
     * the run stops reaches only this run's, never the next run's; one after [ended] gets "error detector not running".
     */
    private class TcpRun(val rm: ReportManager, val rep: Reporter) {
        @Volatile var pipeline: Pipeline? = null
        @Volatile var ended = false
        val reports: ReportManager get() = pipeline?.reports ?: rm
    }
    @Volatile private var tcpRun: TcpRun? = null
    private var reporter: Reporter? = null
    /** This run's drive log (DriveLog.kt): every qualified hazard, broadcast or held back; its tally feeds the status line. */
    @Volatile private var driveLog: DriveLog? = null
    private var worker: HandlerThread? = null
    /**
     * Bumped by every stop. The model loading runs on [worker], and stopPipeline waits only 5 s for it: an init that
     * finishes later sees a newer number, closes the pipeline it built and installs nothing. [pipeline] and [video]
     * are installed and taken out under [runLock], so a stop and a late init cannot cross.
     */
    @Volatile private var generation = 0
    private val runLock = Any()
    private var wakeLock: PowerManager.WakeLock? = null

    // status line = main text | frame warning | stalled Ns | dark | Waze reader | scene | battery state (guarded by statusLock)
    private val statusLock = Any()
    private var statusMain = ""
    private var frameWarning: String? = null
    private var stallNote: String? = null
    private var wazeNote: String? = null
    private var sceneNote: String? = null
    /** "Dark: pothole, ... reports paused" while the light guard holds reports back (LightGuard). */
    private var lightNote: String? = null
    /** "tcp: could not listen on 8765 (...)" when the TCP port did not open. */
    private var tcpError: String? = null
    /** GPS speed into the ego-motion estimate (setting use_gps_speed, camera source only). */
    private var locationListener: LocationListener? = null
    private var batteryNote: String? = null
    private var notifBase = ""
    /** The run's source, for the notification's "not detecting" (a TCP port that did not open only stops "tcp"). */
    private var runSource = ""
    /** The notification's title and text as last posted. */
    private var lastNotif = RunHealth.WATCHING to ""
    private var stopReason: String? = null

    /** Frames are expected (camera or video is running) since this elapsedRealtime; 0 = not watching. */
    @Volatile private var watchSinceMs = 0L
    private val mainHandler by lazy { Handler(mainLooper) }
    private val heartbeat = object : Runnable {
        override fun run() {
            val since = watchSinceMs
            val note = if (since == 0L) null else
                RunHealth.stallNote(SystemClock.elapsedRealtime(), maxOf(since, PipelineBus.lastFrameAtMs))
            val waze = wazeStatus()
            val scene = pipeline?.sceneStatus()
            val light = pipeline?.lightStatus()
            val changed = synchronized(statusLock) {
                val was = stallNote
                stallNote = note
                if (was == null && note != null) Log.w(TAG, "no frame processed for ${RunHealth.STALL_AFTER_MS / 1000} s")
                if (was != null && note == null) Log.i(TAG, "frames are arriving again (was $was)")
                if (light != lightNote) Log.i(TAG, light ?: "light again: paused reports resume")
                val wazeChanged = waze != wazeNote || scene != sceneNote || light != lightNote
                wazeNote = waze
                sceneNote = scene
                lightNote = light
                was != note || wazeChanged
            }
            if (changed) publishStatus()
            mainHandler.postDelayed(this, HEARTBEAT_MS)
        }
    }

    override fun onBind(intent: Intent): IBinder? {
        super.onBind(intent)
        return null
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        if (intent?.action == ACTION_STOP) {
            // the notification's Stop button: the same stop as the main screen's, without opening the app
            Log.i(TAG, "stop from the notification")
            PipelineBus.runSettings = null
            stopSelf()
            return START_NOT_STICKY
        }
        val s = Settings.load(this)
        val camOk = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        val useCamera = s.source == "camera" && camOk
        val useGps = useCamera && s.useGpsSpeed && locationGranted()
        stopReason = null
        val unrestricted = try {
            getSystemService(PowerManager::class.java).isIgnoringBatteryOptimizations(packageName)
        } catch (e: Exception) {
            false
        }
        synchronized(statusLock) {
            batteryNote = RunHealth.batteryNote(unrestricted)
            notifBase = "source: ${s.source}" + if (s.dryRun) " (dry run)" else ""
            runSource = s.source
            // the last run's status is not this one's: nothing stops detection before the models load
            lastNotif = notification(status = "")
        }
        if (unrestricted) Log.i(TAG, "battery: unrestricted")
        else Log.w(TAG, "battery: restricted (battery optimisation is on for this app, the system may stop it in the background)")
        try {
            goForeground(useCamera, useGps)
        } catch (e: Exception) {
            Log.e(TAG, "startForeground failed", e)
            stopReason = "could not start foreground service: ${e.message}"
            PipelineBus.postStatus(stopReason!!)
            stopSelf()
            return START_NOT_STICKY
        }
        stopPipeline("restarted")
        startPipeline(s, camOk, useGps)
        return START_NOT_STICKY
    }

    private fun locationGranted() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED

    /** GPS speed (m/s) into the pipeline once a second; positions are not kept or sent anywhere. */
    @SuppressLint("MissingPermission")
    private fun startGpsSpeed(p: Pipeline) {
        if (p.scene == null) return
        val lm = getSystemService(LocationManager::class.java) ?: return
        if (!lm.allProviders.contains(LocationManager.GPS_PROVIDER)) {
            Log.w(TAG, "gps speed: no GPS provider on this device")
            return
        }
        // every method spelled out: on Android 10 the provider callbacks are not default methods yet
        val l = object : LocationListener {
            override fun onLocationChanged(loc: Location) {
                val ts = loc.elapsedRealtimeNanos / 1e9      // same clock as the camera frames
                p.setGpsSpeed(if (loc.hasSpeed()) loc.speed.toDouble() else null, ts)
            }
            override fun onProviderEnabled(provider: String) {}
            override fun onProviderDisabled(provider: String) {}
            @Deprecated("Deprecated in Java")
            override fun onStatusChanged(provider: String?, status: Int, extras: android.os.Bundle?) {}
        }
        try {
            lm.requestLocationUpdates(LocationManager.GPS_PROVIDER, 1000L, 0f, l, mainLooper)
            locationListener = l
            Log.i(TAG, "gps speed: on (speed only, used on the phone)")
        } catch (e: Exception) {
            Log.w(TAG, "gps speed: could not request updates: ${e.message}")
        }
    }

    private fun stopGpsSpeed() {
        val l = locationListener ?: return
        locationListener = null
        try { getSystemService(LocationManager::class.java)?.removeUpdates(l) } catch (_: Exception) {}
    }

    private fun buildNotification(title: String, text: String): Notification {
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stop = PendingIntent.getService(
            this, 1, Intent(this, DetectorService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return Notification.Builder(this, CHANNEL)
            .setContentTitle(title)
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentIntent(open)
            .addAction(Notification.Action.Builder(Icon.createWithResource(this, R.drawable.ic_stop), "Stop", stop).build())
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .build()
    }

    private fun goForeground(useCamera: Boolean, useGps: Boolean) {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CHANNEL, "Detector", NotificationManager.IMPORTANCE_LOW))
        val (title, text) = synchronized(statusLock) { lastNotif }
        val n = buildNotification(title, text)
        var type = if (useCamera) ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA else ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        // location in the background (Waze in front) needs the location type; only with the permission granted
        if (useGps) type = type or ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION
        ServiceCompat.startForeground(this, NOTIF_ID, n, type)
    }

    /** Caller holds statusLock. Title and text; [status] is the part of the status line that can stop detection. */
    private fun notification(status: String = listOfNotNull(statusMain, tcpError).joinToString(" | ")): Pair<String, String> =
        RunHealth.notification(status, runSource, notifBase, listOf(frameWarning?.let { "portrait frames" }, stallNote, lightNote, batteryNote))

    private fun setStatus(main: String) {
        synchronized(statusLock) { statusMain = main }
        publishStatus()
    }

    /** Posts the composed status line and refreshes the notification when its text changed. */
    private fun publishStatus() {
        val notif: Pair<String, String>?
        synchronized(statusLock) {
            PipelineBus.postStatus(listOfNotNull(statusMain, tcpError, frameWarning, stallNote, lightNote, wazeNote, sceneNote, batteryNote).joinToString(" | "))
            val t = notification()
            notif = if (t != lastNotif) t else null
            if (notif != null) lastNotif = t
        }
        if (notif != null && PipelineBus.running) {
            try {
                getSystemService(NotificationManager::class.java).notify(NOTIF_ID, buildNotification(notif.first, notif.second))
            } catch (e: Exception) {
                Log.w(TAG, "notification update failed: ${e.message}")
            }
        }
    }

    /**
     * "Waze ahead: Police 483 m | qualified 4 = broadcast 2 (dry run) + held back 2 (cooldown 1, dark 1)", null
     * when there is nothing to say. The counts are the drive log's (DriveTally): every hazard that qualified, as
     * broadcast to the macro or held back by reason (cooldown, on Waze, dark, send error), TCP events included;
     * they show with the reader off too.
     */
    private fun wazeStatus(): String? {
        val log = driveLog
        return listOfNotNull(
            if (wazeReaderOn) WazeAlerts.shared.summary().ifEmpty { null } else null,
            log?.tally?.statusText(log.dryRun == true),
        ).joinToString(" | ").ifEmpty { null }
    }

    /**
     * Test hook, registered in debug builds only: am broadcast -a com.wazeomatic.detector.INJECT_DETECTION
     * --es label police_vehicle --ef confidence 0.9 --ei count 5 [--ez reset true] [--ez clear_waze true]
     */
    private val injectReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            val p = pipeline
            if (p == null) {
                Log.w(TAG, "inject: no pipeline running")
                return
            }
            @Suppress("DEPRECATION")
            fun str(k: String): String? = intent.extras?.get(k)?.toString()
            val label = str("label") ?: return
            val conf = str("confidence")?.toFloatOrNull() ?: 0.9f
            val count = str("count")?.toFloatOrNull()?.toInt() ?: 5
            fun flag(k: String) = str(k)?.let { it.equals("true", true) || it == "1" } ?: false
            val reset = flag("reset")
            val clearWaze = flag("clear_waze")
            // off the main thread, like real frames
            Thread({ p.inject(label, conf, count.coerceIn(0, 100), reset, clearWaze) }, "inject").start()
        }
    }
    private var injectRegistered = false
    @Volatile private var wazeReaderOn = false

    /** Camera or video is about to deliver frames: start counting towards "stalled". */
    private fun watchFrames(on: Boolean) {
        watchSinceMs = if (on) SystemClock.elapsedRealtime() else 0L
    }

    @SuppressLint("WakelockTimeout")
    private fun acquireWakeLock() {
        try {
            val wl = wakeLock ?: getSystemService(PowerManager::class.java)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKE_TAG).apply { setReferenceCounted(false) }
            wakeLock = wl
            if (!wl.isHeld) wl.acquire()
        } catch (e: Exception) {
            Log.e(TAG, "could not take the wake lock", e)
        }
    }

    private fun releaseWakeLock() {
        try {
            wakeLock?.let { if (it.isHeld) it.release() }
        } catch (e: Exception) {
            Log.w(TAG, "wake lock release failed: ${e.message}")
        }
    }

    private fun startPipeline(s: Settings, camOk: Boolean, useGps: Boolean) {
        PipelineBus.running = true
        // what this run runs; the screens restart it when the saved settings move away from these
        PipelineBus.runSettings = s
        PipelineBus.requestedSettings = null
        val gen = generation
        wazeReaderOn = s.wazeReader
        acquireWakeLock()
        if (BuildConfig.DEBUG && !injectRegistered) {
            ContextCompat.registerReceiver(this, injectReceiver, IntentFilter(ACTION_INJECT), ContextCompat.RECEIVER_EXPORTED)
            injectRegistered = true
            Log.i(TAG, "debug build: $ACTION_INJECT accepted")
        }
        mainHandler.postDelayed(heartbeat, HEARTBEAT_MS)
        // one drive log per run, in the app's own external files dir (no permission), next to events.jsonl
        val log = DriveLog(DriveLog.newFile(getExternalFilesDir(null) ?: filesDir, nowSeconds()),
            source = if (s.source == "video") "video:" + File(s.video).name else s.source, dryRun = s.dryRun,
            gpsSpeed = useGps, wazeReader = s.wazeReader, targetPackage = s.targetPackage)
        driveLog = log
        DriveLog.current = log
        Log.i(TAG, "drive log: ${log.file}")
        val rep = Reporter(this, s.dryRun, s.targetPackage, log)
        reporter = rep
        val rm = Pipeline.newReportManager(s)
        val run = TcpRun(rm, rep)
        tcpRun = run
        // the tcp source listens whatever the tcp switch says (the switch adds the listener to camera and video)
        val listen = s.tcpEnabled || s.source == "tcp"
        val tcpNote = if (s.tcpToken.isEmpty()) "tcp:${s.tcpPort} no token" else "tcp:${s.tcpPort} token"
        if (listen) {
            tcp = TcpEventServer(s.tcpPort, token = s.tcpToken, onError = { msg ->
                synchronized(statusLock) { tcpError = "tcp: $msg" }
                publishStatus()
            }) { ev -> forward(ev, run) }.also { it.start() }
        }
        if (s.source == "tcp") {
            setStatus("tcp only, listening on ${s.tcpPort}" + if (s.tcpToken.isEmpty()) ", no token" else ", token required")
            return
        }
        setStatus("loading models...")
        // model loading can take a second, keep it off the main thread
        val ht = HandlerThread("pipeline-init").also { it.start() }
        worker = ht
        Handler(ht.looper).post {
            val p = try {
                Pipeline(this, s, rep, rm)
            } catch (e: Throwable) {
                Log.e(TAG, "pipeline init failed", e)
                if (gen == generation) setStatus("init failed: ${e.message}")
                return@post
            }
            val installed = synchronized(runLock) {
                (gen == generation).also { if (it) { pipeline = p; run.pipeline = p } }
            }
            if (!installed) {
                // stopped (or restarted) while the models loaded: this run is over, do not let its pipeline in
                Log.w(TAG, "pipeline init finished after its run was stopped: closed")
                p.close()
                return@post
            }
            val gpsNote = when {
                !s.useGpsSpeed || s.source != "camera" -> ""
                useGps -> " | gps speed"
                else -> " | gps speed: no location permission"
            }
            val base = p.modelStatus + (if (listen) " | $tcpNote" else "") + gpsNote
            setStatus(base)
            when (s.source) {
                "video" -> {
                    val dir = getExternalFilesDir(null) ?: filesDir
                    val f = if (s.video.startsWith("/")) File(s.video) else File(dir, s.video)
                    val v = VideoSource(f, s.frameStep, s.loop, { bmp, ts, due -> p.process(bmp, ts, due) }, { st ->
                        // only a playing video is expected to deliver frames ("video <name>")
                        if (st != "video ${f.name}") watchFrames(false)
                        setStatus("$base | $st")
                    }, realtime = s.realtime, maxFps = s.maxFps)
                    // a stop since the pipeline went in takes it out and closes it; then the clip does not start
                    synchronized(runLock) {
                        if (gen != generation) return@post
                        watchFrames(true)
                        video = v
                        v.start()
                    }
                }
                else -> {
                    if (!camOk) {
                        if (gen == generation) setStatus("$base | camera permission missing")
                        return@post
                    }
                    Handler(mainLooper).post {
                        if (gen != generation || pipeline !== p) return@post
                        watchFrames(true)
                        if (useGps) startGpsSpeed(p)
                        val onWarning = { w: String? ->
                            synchronized(statusLock) { frameWarning = w }
                            publishStatus()
                        }
                        camera = CameraSource(this, this, s.maxFps, s.orientation, onWarning) { bmp, captured -> p.process(bmp, capturedNs = captured) }.also {
                            it.start { err ->
                                watchFrames(false)
                                setStatus("$base | $err")
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * One event from the TCP listener through its run's ReportManager ([TcpRun.reports]: the pipeline's once it
     * runs, which starts as the run's own): the same cooldowns, Waze check and held-back count as the phone's own
     * events, so the Pi cannot add reports on top of the phone's one a minute, and the same drive log and
     * status-line counts (lines with "via":"tcp"). The light guard does not apply: the Pi's camera has its own
     * light. Returns the outcome for the sender's reply.
     */
    private fun forward(ev: HazardEvent, run: TcpRun): String {
        check(!run.ended) { "detector not running" }
        val rm = run.reports
        val rep = run.rep
        val via = TcpEventServer.VIA
        val outcome = TcpEventServer.admitEvent(rm, ev, { rep.heldBack(it, via = via) }) { rep.report(it, via = via) }
        Log.i(TAG, "tcp event ${ev.hazardType} from ${ev.source}: $outcome")
        return outcome
    }

    /**
     * Safe to call more than once; every stop path (restart, timeout, destroy) goes through here. [ended] goes into
     * the drive log's summary line.
     */
    private fun stopPipeline(ended: String = "stopped") {
        // first: an init still loading models from here on closes what it builds instead of installing it
        synchronized(runLock) { generation++ }
        mainHandler.removeCallbacks(heartbeat)
        watchFrames(false)
        worker?.quitSafely()
        worker?.join(5000)
        worker = null
        stopGpsSpeed()
        camera?.stop(); camera = null
        val (v, p) = synchronized(runLock) {
            (video to pipeline).also { video = null; pipeline = null }
        }
        v?.stop()
        // a TCP line from here on is refused; one being handled finishes first (stop waits for it), so it is in
        // the summary below
        tcpRun?.ended = true
        tcp?.stop(); tcp = null
        p?.close()
        driveLog?.let { log ->
            log.summary(ended, p?.framesFed ?: 0, p?.odometer)
            log.close()
            Log.i(TAG, "drive log closed ($ended): ${log.tally.statusText(log.dryRun == true) ?: "nothing qualified"}")
        }
        driveLog = null
        DriveLog.current = null
        tcpRun = null
        reporter = null
        synchronized(statusLock) { frameWarning = null; stallNote = null; sceneNote = null; lightNote = null; tcpError = null }
        releaseWakeLock()
    }

    /**
     * Android 15: a dataSync foreground service (video / tcp source, the camera type has no
     * limit) may run about 6 hours in 24, then the system calls this and expects the service to
     * stop within a few seconds. Stop cleanly and say why; the user starts it again by hand.
     */
    @RequiresApi(35)
    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(TAG, "foreground service time limit reached (type $fgsType), stopping")
        stopReason = "stopped: Android's time limit for a background video/tcp run was reached (about 6 h a day), press Start to run again"
        PipelineBus.running = false
        PipelineBus.runSettings = null
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopPipeline("time_limit")
        PipelineBus.postStatus(stopReason!!)
        stopSelf()
    }

    override fun onDestroy() {
        if (injectRegistered) {
            try { unregisterReceiver(injectReceiver) } catch (_: Exception) {}
            injectRegistered = false
        }
        stopPipeline()
        PipelineBus.running = false
        PipelineBus.runSettings = null
        PipelineBus.requestedSettings = null
        PipelineBus.postStatus(stopReason ?: "stopped")
        super.onDestroy()
    }

    companion object {
        private const val TAG = "Wazeomatic"
        private const val CHANNEL = "detector"
        private const val NOTIF_ID = 1
        private const val WAKE_TAG = "wazeomatic:detector"
        private const val HEARTBEAT_MS = 1000L
        const val ACTION_INJECT = "com.wazeomatic.detector.INJECT_DETECTION"
        /** The notification's Stop button (only this app can send it: the service is not exported). */
        const val ACTION_STOP = "com.wazeomatic.detector.STOP"

        /** Starts the detector, or restarts a running one, with the saved settings (onStartCommand reads them). */
        fun start(ctx: Context) {
            PipelineBus.requestedSettings = Settings.load(ctx)
            try {
                ContextCompat.startForegroundService(ctx, Intent(ctx, DetectorService::class.java))
            } catch (e: RuntimeException) {
                PipelineBus.requestedSettings = null     // nothing is on its way: a screen may ask again
                throw e
            }
        }

        fun stop(ctx: Context) {
            // a stopping detector is not restarted for settings it no longer runs (ScreenRules.shouldRestart)
            PipelineBus.runSettings = null
            ctx.stopService(Intent(ctx, DetectorService::class.java))
        }

        /**
         * Restarts a running detector whose settings are no longer the saved ones, unless that restart is already on
         * its way; true when it asked for one. Asks for no permission: the main screen uses its own start for that.
         */
        fun restartIfStale(ctx: Context): Boolean {
            val saved = Settings.load(ctx)
            if (!ScreenRules.shouldRestart(PipelineBus.running, PipelineBus.runSettings, saved, PipelineBus.requestedSettings)) return false
            start(ctx)
            return true
        }
    }
}
