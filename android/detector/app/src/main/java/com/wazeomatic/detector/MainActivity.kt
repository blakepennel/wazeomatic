package com.wazeomatic.detector

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.net.Uri
import android.os.Bundle
import android.os.PowerManager
import android.graphics.Typeface
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.TextPaint
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import android.util.Log
import android.util.TypedValue
import android.view.View
import android.view.WindowManager
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.IntentCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.accessibility.AccessibilityNodeInfoCompat
import androidx.core.widget.TextViewCompat
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.wazeomatic.detector.ScreenRules.RunState
import java.util.Locale

/**
 * Main screen: the analysed frames with their boxes, the state, the last report, the status (what needs a hand,
 * what the run is doing, the models), a big start / stop button, the source and clip, the dry-run toggle and the
 * recent reports.
 *
 * Launch extras (see README) update the settings and, when "source" or autostart=true is given, start the detector
 * service straight away so adb scripts can drive the app without taps. A video shared to the app or opened with it
 * is copied into the clips folder and selected.
 */
class MainActivity : AppCompatActivity(), PipelineBus.Listener {
    private lateinit var overlay: OverlayView
    private lateinit var statePill: TextView
    private lateinit var fpsPill: TextView
    private lateinit var modePill: TextView
    private lateinit var btnDryRun: MaterialButton
    private lateinit var btnStartStop: MaterialButton
    private lateinit var sourceGroup: MaterialButtonToggleGroup
    private lateinit var clipCard: View
    private lateinit var clipName: TextView
    private lateinit var clipInfo: TextView
    private lateinit var lastReport: View
    private lateinit var lastReportText: TextView
    private lateinit var lastReportSub: TextView
    private lateinit var lastReportTime: TextView
    private lateinit var healthLabel: TextView
    private lateinit var healthText: TextView
    private lateinit var setupRow: View
    private lateinit var setupText: TextView
    private lateinit var setupToggle: MaterialButton
    private lateinit var cameraHint: View
    private lateinit var batteryHint: View
    private lateinit var wazeHint: View
    private lateinit var reportsEmpty: TextView
    private lateinit var reportsCount: TextView
    private val reports = ReportsAdapter()
    private var updatingUi = false
    private var sawFrame = false
    /** The picture keeps the reason the run cannot detect (frames still come without a model, for the light check). */
    private var holdPicture = false
    /** The models and setup lines opened past their two lines (Show all). */
    private var setupOpen = false

    private val clipPicker = ClipPicker(this) { name -> chooseClip(name) }

    /** A permission prompt is up; its answer starts the detector with whatever is saved by then. */
    private var askingPermissions = false

    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        askingPermissions = false
        // notifications and location are optional; the service reports a missing camera permission itself
        DetectorService.start(this)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)
        bindViews()
        PipelineBus.addListener(this)
        if (savedInstanceState == null) {
            DeviceProfiles.applyBuildDefault(this)
            installBundledClips()
        }
        // a recreated activity (rotation) must not apply the launch extras again: they would restart the detector;
        // nor a launch from Recents, which hands back the first intent (an old dry_run=false or autostart)
        if (ScreenRules.appliesLaunch(intent.flags, restored = savedInstanceState != null)) handleLaunch(intent)
        refreshAll()
    }

    /** Copies the clips a -PbundleClips build carries into the clips folder; selects one if none is chosen yet. */
    private fun installBundledClips() {
        val app = applicationContext
        Thread({
            val copied = Clips.installBundled(app)
            if (copied.isEmpty()) return@Thread
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                val s = Settings.load(this)
                if (!Clips.resolve(this, s.video).isFile) s.copy(video = copied.first()).save(this)
                refreshAll()
            }
        }, "bundled-clips").start()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (ScreenRules.appliesLaunch(intent.flags, restored = false)) handleLaunch(intent)
        refreshAll()
    }

    override fun onResume() {
        super.onResume()
        refreshAll()
        // back from Settings by any route (back, or Home and then the launcher or the notification, which clears
        // it without a result), or after launch extras: the running detector must run what is saved now
        if (restartIfStale("Restarting with the new settings")) return
        // back from App info with the camera allowed: the run that had no camera starts again (not when the
        // permission prompt's answer has just started it)
        if (ScreenRules.restartForCamera(PipelineBus.running, PipelineBus.status, Settings.load(this).source, cameraGranted(),
                PipelineBus.requestedSettings)) {
            Toast.makeText(this, "Camera allowed: starting", Toast.LENGTH_SHORT).show()
            requestStart()
        }
    }

    override fun onDestroy() {
        PipelineBus.removeListener(this)
        super.onDestroy()
    }

    private fun bindViews() {
        val root = findViewById<View>(R.id.root)
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val b = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.setPadding(b.left, b.top, b.right, b.bottom)
            WindowInsetsCompat.CONSUMED
        }
        overlay = findViewById(R.id.overlay)
        statePill = findViewById(R.id.statePill)
        fpsPill = findViewById(R.id.fpsPill)
        modePill = findViewById(R.id.modePill)
        btnDryRun = findViewById(R.id.btnDryRun)
        btnStartStop = findViewById(R.id.btnStartStop)
        sourceGroup = findViewById(R.id.sourceGroup)
        clipCard = findViewById(R.id.clipCard)
        clipName = findViewById(R.id.clipName)
        clipInfo = findViewById(R.id.clipInfo)
        lastReport = findViewById(R.id.lastReport)
        // TalkBack: one stop for the label, time, title and detail, read as a sentence like a report row
        ViewCompat.setScreenReaderFocusable(lastReport, true)
        lastReportText = findViewById(R.id.lastReportText)
        lastReportSub = findViewById(R.id.lastReportSub)
        lastReportTime = findViewById(R.id.lastReportTime)
        healthLabel = findViewById(R.id.healthLabel)
        healthText = findViewById(R.id.healthText)
        setupRow = findViewById(R.id.setupRow)
        setupText = findViewById(R.id.setupText)
        setupToggle = findViewById(R.id.setupToggle)
        cameraHint = findViewById(R.id.cameraHint)
        batteryHint = findViewById(R.id.batteryHint)
        wazeHint = findViewById(R.id.wazeHint)
        reportsEmpty = findViewById(R.id.reportsEmpty)
        reportsCount = findViewById(R.id.reportsCount)

        findViewById<RecyclerView>(R.id.reportsList).apply {
            layoutManager = LinearLayoutManager(this@MainActivity)
            adapter = reports
        }
        btnStartStop.setOnClickListener {
            if (PipelineBus.running) DetectorService.stop(this) else requestStart()
        }
        findViewById<View>(R.id.btnSettings).setOnClickListener {
            startActivity(Intent(this, SettingsActivity::class.java))
        }
        btnDryRun.setOnClickListener { toggleDryRun() }
        modePill.setOnClickListener { toggleDryRun() }
        sourceGroup.addOnButtonCheckedListener { _, id, checked ->
            if (!checked || updatingUi) return@addOnButtonCheckedListener
            val src = when (id) {
                R.id.btnVideo -> "video"
                R.id.btnTcp -> "tcp"
                else -> "camera"
            }
            changeSource(src)
        }
        fitSourceButtons()
        val title = findViewById<TextView>(R.id.appTitle)
        // its room changes with the Dry run button's words (Dry run / LIVE)
        title.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> fitTitle(title) }
        val openClips = View.OnClickListener { clipPicker.show(Settings.load(this).video) }
        clipCard.setOnClickListener(openClips)
        findViewById<View>(R.id.btnChooseClip).setOnClickListener(openClips)
        val openSetup = View.OnClickListener {
            setupOpen = !setupOpen
            refreshHealth()
        }
        setupToggle.setOnClickListener(openSetup)
        setupText.setOnClickListener(openSetup)

        setupHint(cameraHint, R.drawable.ic_camera,
            "Camera not allowed: Wazeomatic needs it to see the road. Allow it under Permissions in App info", "App info") {
            openAppInfo()
        }
        setupHint(batteryHint, R.drawable.ic_battery,
            "Battery is restricted: set it to Unrestricted so detection keeps running behind Waze", "Fix") {
            openSystemScreen(android.provider.Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS, "battery settings")
        }
        setupHint(wazeHint, R.drawable.ic_eye,
            "Waze reader is off: turn on \"Wazeomatic Waze reader\" in Accessibility to skip alerts Waze already has", "Open") {
            openSystemScreen(android.provider.Settings.ACTION_ACCESSIBILITY_SETTINGS, "accessibility settings")
        }
    }

    private fun setupHint(card: View, icon: Int, text: String, button: String, onClick: () -> Unit) {
        card.findViewById<android.widget.ImageView>(R.id.hintIcon).setImageResource(icon)
        card.findViewById<TextView>(R.id.hintText).text = text
        card.findViewById<MaterialButton>(R.id.hintButton).apply {
            this.text = button
            setOnClickListener { onClick() }
        }
    }

    private fun openSystemScreen(action: String, what: String) {
        try {
            startActivity(Intent(action))
        } catch (e: Exception) {
            Toast.makeText(this, "Could not open the $what: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    /** The system's App info screen for this app, where Permissions lets the camera back in. */
    private fun openAppInfo() {
        try {
            startActivity(Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", packageName, null)))
        } catch (e: Exception) {
            Toast.makeText(this, "Could not open App info: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun cameraGranted() = checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    // ---- actions ----

    private fun save(change: (Settings) -> Settings) {
        change(Settings.load(this)).save(this)
    }

    private fun restartIfRunning(note: String) {
        if (!PipelineBus.running) return
        Toast.makeText(this, note, Toast.LENGTH_SHORT).show()
        requestStart()
    }

    /**
     * Restarts a running detector whose settings are not the saved ones (asking for permissions the new ones need);
     * true when it asked for the restart.
     */
    private fun restartIfStale(note: String): Boolean {
        val saved = Settings.load(this)
        if (!ScreenRules.shouldRestart(PipelineBus.running, PipelineBus.runSettings, saved, PipelineBus.requestedSettings)) return false
        Toast.makeText(this, note, Toast.LENGTH_SHORT).show()
        requestStart()
        return true
    }

    private fun changeSource(src: String) {
        val s = Settings.load(this)
        if (s.source == src) return
        save { it.copy(source = src) }
        refreshAll()
        if (src == "video" && !Clips.resolve(this, s.video).isFile) {
            clipPicker.show(s.video)
            return
        }
        restartIfRunning("Restarting with the ${sourceLabel(src)}")
    }

    private fun chooseClip(name: String) {
        save { it.copy(source = "video", video = name) }
        refreshAll()
        restartIfRunning("Restarting with $name")
    }

    /** Dry run on is one tap; going live (real Waze reports) asks first. */
    private fun toggleDryRun() {
        val s = Settings.load(this)
        if (!s.dryRun) {
            save { it.copy(dryRun = true) }
            refreshAll()
            restartIfRunning("Dry run on: restarting")
            return
        }
        MaterialAlertDialogBuilder(this)
            .setTitle("Send real reports to Waze?")
            .setMessage("With dry run off, the macro submits every report in Waze for real, where other drivers see it.")
            .setNegativeButton("Keep dry run", null)
            .setPositiveButton("Go live") { _, _ ->
                save { it.copy(dryRun = false) }
                refreshAll()
                restartIfRunning("Live reports: restarting")
            }
            .show()
    }

    private fun handleLaunch(i: Intent?) {
        if (i == null) return
        val extras = i.extras
        if (extras?.getBoolean("stop", false) == true) {
            DetectorService.stop(this)
            return
        }
        // before anything is imported or saved: a refused launch changes nothing (a stop above still stops)
        @Suppress("DEPRECATION")
        Settings.launchRefusal(extras?.get("tcp_token")?.toString())?.let { why ->
            Log.w(LOG_TAG, why)
            Toast.makeText(this, why, Toast.LENGTH_LONG).show()
            return
        }
        importFromIntent(i)
        if (extras == null) return
        if (extras.getBoolean("reset_settings", false)) Settings.reset(this)
        val touched = extras.keySet().any { it in Settings.KNOWN_KEYS }
        if (touched) Settings.load(this).withExtras(extras).save(this)
        if (extras.containsKey("source") || extras.getBoolean("autostart", false)) requestStart()
    }

    /** "Share" or "Open with" on a video: copy it into the clips folder and select it. */
    private fun importFromIntent(i: Intent) {
        val uri: Uri? = when (i.action) {
            Intent.ACTION_VIEW -> i.data
            Intent.ACTION_SEND -> IntentCompat.getParcelableExtra(i, Intent.EXTRA_STREAM, Uri::class.java)
            else -> null
        }
        if (uri != null) clipPicker.import(uri)
    }

    private fun requestStart() {
        if (askingPermissions) return
        val s = Settings.load(this)
        val needed = ArrayList<String>()
        if (s.source == "camera" && checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            needed.add(Manifest.permission.CAMERA)
        }
        if (android.os.Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            needed.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        // location only when the user switched on "use GPS speed" (camera source; the speed stays on the phone)
        if (s.useGpsSpeed && s.source == "camera" &&
            checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED
        ) {
            needed.add(Manifest.permission.ACCESS_FINE_LOCATION)
            needed.add(Manifest.permission.ACCESS_COARSE_LOCATION)
        }
        if (needed.isEmpty()) {
            DetectorService.start(this)
        } else {
            askingPermissions = true
            permissions.launch(needed.toTypedArray())
        }
    }

    // ---- what the screen shows ----

    private fun sourceLabel(src: String) = when (src) {
        "video" -> "video clip"
        "tcp" -> "TCP events"
        else -> "camera"
    }

    private fun refreshAll() {
        val s = Settings.load(this)
        updatingUi = true
        sourceGroup.check(
            when (s.source) {
                "video" -> R.id.btnVideo
                "tcp" -> R.id.btnTcp
                else -> R.id.btnCamera
            }
        )
        updatingUi = false
        refreshClip(s)
        refreshDryRun(s)
        refreshState(s)
        refreshHealth()
        refreshHints(s)
        refreshReports()
    }

    private fun refreshClip(s: Settings) {
        clipCard.visibility = if (s.source == "video") View.VISIBLE else View.GONE
        if (s.source != "video") return
        val f = Clips.resolve(this, s.video)
        clipName.text = s.video
        if (!f.isFile) {
            clipInfo.text = "Not in the app's folder: tap to choose a clip"
            clipInfo.setTextColor(getColor(R.color.state_warn))
            return
        }
        clipInfo.setTextColor(getColor(R.color.md_on_surface_variant))
        // the narrow landscape column: the picture size on a line of its own, not wrapped as "· 1280×1098"
        val twoLines = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        clipInfo.text = Clips.describe(f, Clips.cachedInfo(f), twoLines)
        if (Clips.cachedInfo(f) == null) Thread({
            val info = Clips.info(f)
            runOnUiThread { if (!isDestroyed && clipName.text == s.video) clipInfo.text = Clips.describe(f, info, twoLines) }
        }, "clip-info").start()
    }

    private fun refreshDryRun(s: Settings) {
        val (fg, bg) = if (s.dryRun) R.color.state_warn to R.color.state_warn_container
        else R.color.state_error to R.color.state_error_container
        btnDryRun.text = if (s.dryRun) "Dry run" else "LIVE"
        btnDryRun.setIconResource(if (s.dryRun) R.drawable.ic_shield else R.drawable.ic_send)
        btnDryRun.setTextColor(getColor(fg))
        btnDryRun.iconTint = ColorStateList.valueOf(getColor(fg))
        btnDryRun.backgroundTintList = ColorStateList.valueOf(getColor(bg))
        btnDryRun.contentDescription = if (s.dryRun) "Dry run is on. Tap to send real reports" else "Live: real reports. Tap for dry run"
        modePill.text = if (s.dryRun) "DRY RUN" else "LIVE REPORTS"
        modePill.setTextColor(getColor(fg))
        modePill.contentDescription = btnDryRun.contentDescription
    }

    private fun stateColor(st: RunState): Int = when (st) {
        RunState.STOPPED -> R.color.state_idle
        RunState.STARTING, RunState.FINISHED -> R.color.state_warn
        RunState.RUNNING, RunState.LISTENING -> R.color.state_running
        RunState.STALLED, RunState.PROBLEM -> R.color.state_error
    }

    /**
     * Three across in the landscape column (about 84 dp each on the N10), "Camera" with its icon read "Cam…": the
     * words at full size without the icons whenever one of them would be cut. With a large font setting "Camera"
     * alone is wider than its button (74 dp at 1.3 in 68 dp): then all three words get the same smaller size.
     */
    private fun fitSourceButtons() {
        val buttons = listOf(R.id.btnCamera, R.id.btnVideo, R.id.btnTcp).map { findViewById<MaterialButton>(it) }
        sourceGroup.post {
            fun room(b: MaterialButton) = b.width - b.paddingLeft - b.paddingRight
            fun word(b: MaterialButton) = b.paint.measureText(b.text.toString())
            val cut = buttons.any { b -> room(b) > 0 && word(b) + b.iconSize + b.iconPadding > room(b) }
            if (!cut) return@post
            buttons.forEach { it.icon = null }
            val fit = buttons.filter { room(it) > 0 }.minOfOrNull { room(it) / word(it) } ?: return@post
            if (fit < 1f) {
                val px = buttons[0].textSize * fit * 0.97f
                buttons.forEach { it.setTextSize(TypedValue.COMPLEX_UNIT_PX, px) }
            }
        }
    }

    /**
     * The title shrinks down to 12sp to fit beside Dry run in the landscape column. With a large font setting even
     * that is cut ("Wazeo…"): then the title is left out and Dry run keeps its words.
     */
    private fun fitTitle(title: TextView) {
        val room = title.width - title.totalPaddingLeft - title.totalPaddingRight
        if (room <= 0) return
        val floor = TextViewCompat.getAutoSizeMinTextSize(title).takeIf { it > 0 }?.toFloat() ?: title.textSize
        val fits = TextPaint(title.paint).apply { textSize = floor }.measureText(title.text.toString()) <= room
        title.visibility = if (fits) View.VISIBLE else View.INVISIBLE
    }

    private fun currentState(s: Settings): RunState = ScreenRules.runState(PipelineBus.running, PipelineBus.status, s.source, sawFrame)

    private fun refreshState(s: Settings) {
        val running = PipelineBus.running
        val state = currentState(s)
        statePill.text = state.label
        TextViewCompat.setCompoundDrawableTintList(statePill, ColorStateList.valueOf(getColor(stateColor(state))))
        if (!running) {
            sawFrame = false
            fpsPill.visibility = View.GONE
        }
        btnStartStop.text = if (running) "Stop" else "Start"
        btnStartStop.setIconResource(if (running) R.drawable.ic_stop else R.drawable.ic_play)
        btnStartStop.backgroundTintList = ColorStateList.valueOf(getColor(if (running) R.color.stop_button else R.color.start_button))
        btnStartStop.setTextColor(getColor(R.color.on_action_button))
        btnStartStop.iconTint = ColorStateList.valueOf(getColor(R.color.on_action_button))

        val hasModel = Pipeline.assetExists(this, "hazard.onnx") || Pipeline.assetExists(this, "coco.onnx")
        holdPicture = (!hasModel && s.source != "tcp") || state == RunState.PROBLEM
        if (holdPicture) {
            // no stale picture or frame rate over the reason (a camera or clip that failed after its first frames)
            overlay.clear()
            fpsPill.visibility = View.GONE
        }
        when {
            !hasModel && s.source != "tcp" -> { overlay.message = "Model missing"; overlay.hint = "Build with the models in models/ (see README)" }
            state == RunState.PROBLEM -> {
                val (message, hint) = ScreenRules.problemText(PipelineBus.status)
                overlay.message = message
                overlay.hint = hint
            }
            !running -> {
                overlay.clear()
                overlay.message = "Press Start"
                overlay.hint = when (s.source) {
                    "video" -> "Video clip: ${s.video}"
                    "tcp" -> "TCP events on port ${s.tcpPort}"
                    else -> "Camera, ${s.maxFps.toString().removeSuffix(".0")} fps cap"
                }
            }
            s.source == "tcp" -> { overlay.message = "Listening for TCP events"; overlay.hint = "Port ${s.tcpPort}, no detector runs" }
            else -> {
                overlay.message = "Starting…"
                overlay.hint = if (PipelineBus.status.startsWith("loading models")) "Loading the models" else "Waiting for the first frame"
            }
        }
    }

    /**
     * The service's status line sorted (StatusLine.card): what needs a hand in amber, then what the run is doing, one
     * per line; the models and setup below, two lines until opened. Before a start: what the build carries.
     */
    private fun refreshHealth() {
        val running = PipelineBus.running
        val state = currentState(Settings.load(this))
        val card = StatusLine.card(PipelineBus.status, running, if (running) emptyList() else modelSummary(), ScreenRules.counting(state))
        val b = SpannableStringBuilder()
        fun line(text: String, color: Int?, bold: Boolean) {
            if (b.isNotEmpty()) b.append('\n')
            val start = b.length
            b.append(text)
            color?.let { b.setSpan(ForegroundColorSpan(it), start, b.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE) }
            if (bold) b.setSpan(StyleSpan(Typeface.BOLD), start, b.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        for (a in card.alerts) line(a, getColor(R.color.state_warn), bold = true)
        for (n in card.now) line(n, if (n == StatusLine.NOTHING_YET) getColor(R.color.md_on_surface_variant) else null, bold = false)
        healthText.text = b
        val anyNow = b.isNotEmpty()
        healthLabel.visibility = if (anyNow) View.VISIBLE else View.GONE
        healthText.visibility = if (anyNow) View.VISIBLE else View.GONE

        val setup = card.setup
        setupRow.visibility = if (setup.isEmpty()) View.GONE else View.VISIBLE
        setupText.visibility = setupRow.visibility
        setupText.text = StatusLine.setupText(setup)
        setupText.maxLines = if (setupOpen) 40 else 2
        setupToggle.text = if (setupOpen) "Show less" else "Show all"
        // the button only when there is more to show (or to fold away again); a tap on the text does the same then,
        // and only then (it used to bring up a stray "Show less" on text that was not cut), and TalkBack names it
        setupText.post {
            val l = setupText.layout
            val cut = l != null && l.lineCount > 0 && l.getEllipsisCount(l.lineCount - 1) > 0
            val canToggle = setupOpen || cut
            setupToggle.visibility = if (canToggle) View.VISIBLE else View.INVISIBLE
            setupText.isClickable = canToggle
            ViewCompat.replaceAccessibilityAction(setupText, AccessibilityNodeInfoCompat.AccessibilityActionCompat.ACTION_CLICK,
                if (canToggle) setupToggle.text else null, null)
        }
    }

    /** Before a start: which models this build carries. */
    private fun modelSummary(): List<String> = StatusLine.idle({ Pipeline.assetExists(this, it) }, batteryUnrestricted())

    private fun batteryUnrestricted(): Boolean = try {
        getSystemService(PowerManager::class.java).isIgnoringBatteryOptimizations(packageName)
    } catch (e: Exception) {
        true
    }

    private fun refreshHints(s: Settings) {
        // refused once (Android asks again), or a run that has no camera; a first Start asks before this shows
        val refused = s.source == "camera" && !cameraGranted() &&
            (shouldShowRequestPermissionRationale(Manifest.permission.CAMERA) ||
                (PipelineBus.running && "camera permission missing" in StatusLine.split(PipelineBus.status)))
        cameraHint.visibility = if (refused) View.VISIBLE else View.GONE
        batteryHint.visibility = if (batteryUnrestricted()) View.GONE else View.VISIBLE
        val readerOff = s.wazeReader && !WazeWatcherService.isEnabled(this)
        wazeHint.visibility = if (readerOff) View.VISIBLE else View.GONE
    }

    private fun refreshReports() {
        val list = PipelineBus.recentEvents.toList()
        reports.submit(list)
        reportsEmpty.visibility = if (list.isEmpty()) View.VISIBLE else View.GONE
        reportsCount.text = if (list.isEmpty()) "" else "${list.size} this session"
        val last = list.firstOrNull()
        lastReport.contentDescription = ReportFormat.spokenLast(last)
        if (last == null) {
            lastReportText.text = "None yet"
            lastReportSub.visibility = View.GONE
            lastReportTime.text = ""
            return
        }
        val (ev, dry) = last
        lastReportText.text = ReportFormat.title(ev)
        lastReportSub.visibility = View.VISIBLE
        lastReportSub.text = ReportFormat.detail(ev, withTime = false) + if (dry) "  ·  dry run" else "  ·  sent"
        lastReportTime.text = ReportFormat.time(ev)
    }

    // ---- PipelineBus ----

    override fun onFrame(r: FrameResult) {
        if (!PipelineBus.running) return
        if (!sawFrame) {
            sawFrame = true
            refreshState(Settings.load(this))
        }
        if (holdPicture) return
        overlay.show(r.bitmap, r.detections)
        val ms = r.latencyMs["infer"] ?: r.latencyMs["wall"]
        fpsPill.text = String.format(Locale.US, "%.1f fps", r.fps) + (ms?.let { String.format(Locale.US, "  ·  %.0f ms", it) } ?: "")
        fpsPill.visibility = View.VISIBLE
    }

    override fun onEvent(ev: HazardEvent, dryRun: Boolean) {
        refreshReports()
    }

    override fun onStatus(status: String) {
        val s = Settings.load(this)
        refreshState(s)
        refreshHealth()
        refreshHints(s)
    }

    private companion object {
        const val LOG_TAG = "Wazeomatic"
    }
}
