package com.wazeomatic.detector

/**
 * The service's status line (PipelineBus.status: "hazard: ... | coco: ... | stalled 12s | qualified 3 = ... |
 * battery: restricted") sorted for the main screen into what needs a hand now, what the run is doing, and what it
 * was set up with. The line itself, as the service posts and logs it, stays as it is; only the screen sorts it.
 */
object StatusLine {
    enum class Kind {
        /** Something is wrong or keeps reports from going out: shown first, in amber. */
        ALERT,
        /** What the run is doing now: the clip, the dark pause, Waze alerts, the counts, our own motion. */
        NOW,
        /** What loaded and how it is set up: the models, the zoom pass, the scene rules, the listener. */
        SETUP,
    }

    data class Part(val text: String, val kind: Kind)

    /** What the main screen's Status card shows: [alerts] in amber, then [now], then the [setup] folded away. */
    data class Card(val alerts: List<String>, val now: List<String>, val setup: List<String>)

    /** Shown while a run is on and no hazard has qualified yet (the counts appear with the first one). */
    const val NOTHING_YET = "nothing qualified yet"

    /** The parts of [status] in their own order, empty ones left out. */
    fun split(status: String): List<String> = status.split(" | ").map { it.trim() }.filter { it.isNotEmpty() }

    /** [status] split and sorted: the alerts, then what is going on, then the setup, each kind in its own order. */
    fun parts(status: String): List<Part> = split(status).map { Part(it, kindOf(it)) }.sortedBy { it.kind.ordinal }

    /** Core models; a missing optional classifier (vehicle, weather, surface) is part of the setup, not an alert. */
    private val CORE_MISSING = setOf("hazard: missing", "coco: missing", "model missing")

    /** The clip's part is "video <file name>": the player's failures are matched with their colon (ScreenRules). */
    private val ALERT_PREFIXES = listOf(
        "init failed", "camera error", "video not found:", "video error:", "no video track", "tcp: could not listen",
        "could not start foreground service", "portrait frames", "stalled ", "stopped: ",
    )
    private val ALERTS = setOf("camera permission missing", "battery: restricted", "gps speed: no location permission")
    private val NOW_PREFIXES = listOf("loading models", "tcp only, listening", "video ", "Dark:", "Waze ahead:", "qualified ", "ego ")

    /** A count of broadcasts that failed (DriveTally lists a reason only once it is above 0): those never reach the macro. */
    private val SEND_ERROR = Regex("\\bsend error [1-9]")

    fun kindOf(part: String): Kind {
        val p = part.trim()
        return when {
            p.startsWith("video ") -> if (ALERT_PREFIXES.any { p.startsWith(it) }) Kind.ALERT else Kind.NOW
            p in ALERTS || p in CORE_MISSING || "load failed" in p || ALERT_PREFIXES.any { p.startsWith(it) } -> Kind.ALERT
            p.startsWith("qualified ") && SEND_ERROR.containsMatchIn(p) -> Kind.ALERT
            NOW_PREFIXES.any { p.startsWith(it) } -> Kind.NOW
            else -> Kind.SETUP
        }
    }

    /**
     * The setup parts on the card, one after another: no line starts with the dot (no break before it, which
     * left "· zoom crop ..." at the start of a line), only after it.
     */
    fun setupText(setup: List<String>): String = setup.joinToString("\u00A0\u00A0·  ")

    /** The model files a build may carry, with the names the card uses for them. */
    private val BUNDLED = listOf(
        "hazard.onnx" to "hazard", "hazard2.onnx" to "hazard 2", "coco.onnx" to "coco",
        "vehicle_cls.onnx" to "vehicle", "vehicle_cls2.onnx" to "vehicle 2",
        "weather_cls.onnx" to "weather", "surface_cls.onnx" to "surface",
    )

    /**
     * The lines for the card before a start, from the model files the build carries ([bundled]): "model missing" (the
     * service's own words, an alert, as after Start and on the picture) when neither detector is there, the models
     * that are, the optional ones left out, and the battery setting ([batteryUnrestricted]).
     */
    fun idle(bundled: (String) -> Boolean, batteryUnrestricted: Boolean): List<String> {
        val (have, missing) = BUNDLED.partition { bundled(it.first) }
        val out = ArrayList<String>()
        if (!bundled("hazard.onnx") && !bundled("coco.onnx")) out.add("model missing")
        if (have.isNotEmpty()) out.add("models: " + have.joinToString(", ") { it.second })
        val optional = missing.filter { it.second in setOf("vehicle", "weather", "surface") }
        if (optional.isNotEmpty()) out.add(optional.joinToString(", ") { it.second } + " missing")
        out.add(if (batteryUnrestricted) "battery: unrestricted" else "battery: restricted")
        return out
    }

    /**
     * The card for the service's [status]. While it is [running], the status says it all; once it has stopped, only
     * an alert the stop left behind ("stopped: Android's time limit ...", "could not start foreground service: ...")
     * is kept, and [idle] (what the build carries, the battery state) fills in the rest. [counting]: the run looks
     * for hazards (running, listening, stalled or at the end of its clip), so no counts yet means none qualified.
     */
    fun card(status: String, running: Boolean, idle: List<String>, counting: Boolean = false): Card {
        val parts = if (running) parts(status) else
            (parts(status).filter { it.kind == Kind.ALERT } + idle.map { Part(it, kindOf(it)) }).sortedBy { it.kind.ordinal }
        val now = parts.filter { it.kind == Kind.NOW }.map { it.text }.toMutableList()
        // the counts may sit with the alerts (a send error), and then something has qualified
        if (running && counting && parts.none { it.text.startsWith("qualified ") }) now.add(NOTHING_YET)
        return Card(
            alerts = parts.filter { it.kind == Kind.ALERT }.map { it.text }.distinct(),
            now = now,
            setup = parts.filter { it.kind == Kind.SETUP }.map { it.text },
        )
    }
}
