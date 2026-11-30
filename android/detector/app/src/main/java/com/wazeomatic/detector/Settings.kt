package com.wazeomatic.detector

import android.content.Context
import android.content.SharedPreferences
import android.os.Bundle
import android.util.Log

/**
 * User settings, stored in SharedPreferences. Launch extras (am start --es/--ez/--ef/--ei)
 * override them and are saved, so the UI always shows what is actually running.
 * Pass --ez reset_settings true to go back to the defaults first.
 */
data class Settings(
    val source: String = "camera",          // camera | video | tcp
    val video: String = "test.mp4",         // file name in the app external files dir
    val frameStep: Int = 5,                 // video: run inference on every Nth decoded frame
    val loop: Boolean = true,               // video: restart at the end
    val realtime: Boolean = false,          // video: play at clip speed and skip frames like a camera (frame_step unused)
    val maxFps: Float = 6f,                 // camera: inference rate cap
    val confThreshold: Float = 0.40f,       // ReportManager min_confidence
    val detConf: Float = 0.35f,             // detector box threshold, same as --conf on the desktop
    val iou: Float = 0.5f,
    val cooldownS: Float = 60f,
    val globalCooldownS: Float = 60f,
    val minHits: Int = 3,
    val window: Int = 10,
    val dryRun: Boolean = true,
    val targetPackage: String = "",
    val tcpEnabled: Boolean = false,        // also listen for TCP events next to camera / video (the tcp source always listens)
    val tcpPort: Int = 8765,
    val tcpToken: String = "",              // shared token TCP events must carry ("token" field); "" = none required
    val classMap: String = "",              // extra "label=HAZARD_KEY,label2=HAZARD_KEY" pairs, mostly for testing
    val zoomCrop: String = "true",          // "" = off, "true" = default crop, "x1,y1,x2,y2" = second pass on that region
    val ensemble: Boolean = true,           // also run hazard2.onnx (if bundled) and fuse the two hazard models
    val fusion: String = "wbf",             // wbf | nms
    val fusionIou: Float = 0.55f,           // hazard-model boxes overlapping this much are fused (wbf and nms), like --fusion-iou
    val ensembleWeights: String = "",       // "2,1" = weight per hazard model (default equal)
    val classConf: String = "",             // per-label floors after fusion, "pothole=0.5,cone=0.4"
    val reportClassConf: String = "pothole=0.55,police_vehicle=0.85,worker=0.6,debris=0.5", // ReportManager hit floors (same default as Python)
    val trackIou: Float = 0f,               // > 0 = spatial tracking in the ReportManager
    val trackGrow: Float = 1.5f,
    val hoodFrac: Float = 0.10f,            // minimum hood / dashboard zone (fraction of the frame height)
    val autoHood: Boolean = true,           // grow the zone from the static bottom of the picture (HoodEstimator)
    val hoodSides: Boolean = false,         // read that line from the side quarters of the width (HoodEstimator sides), like --hood-sides
    val zoomCoco: Boolean = false,          // also run the zoom pass on the COCO model (same default as Python)
    val rectInput: Boolean = true,          // open-shape models run at the frame's aspect (640x384 for 16:9), like --rect
    val ortThreads: Int = 0,                // XNNPACK threads per model session; 0 = auto (see OnnxDetector.autoThreads)
    val zoomEvery: Int = 0,                 // zoom pass on every n-th frame; 0 = auto (every frame while it fits max_fps)
    val maxDet: Int = YoloDecoder.MAX_DET,  // boxes per detector pass, best first (0 = no cap), like --max-det
    val maxPerClass: Int = YoloDecoder.MAX_PER_CLASS, // of one class per pass, like --max-per-class
    val ortBackend: String = "xnnpack",     // xnnpack | nnapi | nnapi_fp16 | cpu, or per model: "hazard=nnapi,coco=xnnpack"
    val orientation: String = "auto",       // camera: auto | landscape | landscape_reverse | portrait (how the phone is mounted)
    val wazeReader: Boolean = true,         // skip events Waze already shows (needs WazeWatcherService switched on)
    val wazeSkipM: Float = 1200f,           // ... when Waze showed the alert at most this far ahead
    val wazeSkipS: Float = 120f,            // ... and at most this long ago
    val wazePinsS: Float = 3f,              // a Waze screenshot this often to find report pins; 0 = off (Android 11+)
    val wazePinSkip: Boolean = false,       // a map pin of a known category may hold back a report too
    val lightGuard: Boolean = true,         // hold back the reports not trusted in the dark (LightGuard), like --no-light-guard
    val vehicleClassifier: Boolean = true,  // police / ambulance / fire on COCO vehicles (needs vehicle_cls.onnx)
    val vehicleCrops: Int = 4,              // largest vehicles classified per frame
    val weather: Boolean = true,            // weather + road-surface classifiers (weather_cls / surface_cls.onnx)
    val sceneFeatures: String = SceneLabels.FEATURES.joinToString(","), // scene rules, like --scene-features; "none" = no scene layer
    val policeOtherSide: Boolean = false,   // report a police car far on the opposite side as Police > Other side
    val policeStoppedOnly: Boolean = true,  // Police only for a police car read as standing still (PoliceMotion)
    val shoulderCars: Boolean = false,      // Car on shoulder: a vehicle standing beside the road at 90 km/h or more (ShoulderCars)
    val driveSide: String = "right",        // right | left (which side the far carriageway is on)
    val useGpsSpeed: Boolean = false,       // feed the GPS speed into the ego-motion estimate (asks for location)
    val egoTextured: Boolean = false,       // the camera's speed state from textured ground pixels only, like --ego-textured
    val cameraGeometry: String = "70,1.3,0.5", // HFOV deg, mount height m, horizon row (fraction), like --camera-geometry
) {
    /** Camera geometry (hfov degrees, height metres, horizon fraction); the default when the string is malformed. */
    val geometry: DoubleArray get() = parseGeometry(cameraGeometry) ?: parseGeometry(Settings().cameraGeometry)!!

    /** Scene analyzer config, or null when the scene layer is off. */
    fun sceneConfigOrNull(): SceneConfig? {
        val raw = sceneFeatures.trim().lowercase()
        if (raw == "none" || raw == "off") return null
        val g = geometry
        return SceneConfig(
            enabled = SceneConfig.parseFeatures(raw),
            driveSide = if (driveSide == "left") "left" else "right",
            policeOtherSide = policeOtherSide,
            policeStoppedOnly = policeStoppedOnly,
            shoulderCars = shoulderCars,
            egoTextured = egoTextured,
            hfovDeg = g[0],
            camHeightM = g[1],
            horizonY = g[2],
        )
    }

    val classFloors: Map<String, Float> get() = BoxFusion.parseFloors(classConf)
    /** Two-pass zoom region, null when disabled or malformed (see [ZoomCrop.parse]). */
    val zoomCropOrNull: ZoomCrop? get() = ZoomCrop.parse(zoomCrop)

    /** Detector threshold never above the report threshold, otherwise lowering conf does nothing. */
    val effectiveDetConf: Float get() = minOf(detConf, confThreshold)

    fun reportConfig() = ReportConfig(
        window = window,
        minHits = minHits,
        minConfidence = confThreshold,
        minConfidenceByLabel = BoxFusion.parseFloors(reportClassConf),
        trackIou = trackIou,
        trackGrow = trackGrow,
        hoodFrac = hoodFrac,
        cooldownS = cooldownS.toDouble(),
        globalCooldownS = globalCooldownS.toDouble(),
        wazeSkipM = wazeSkipM.toDouble(),
        wazeSkipS = wazeSkipS.toDouble(),
        wazePinSkip = wazePinSkip,
        roadTop = (geometry[2] - 0.15).toFloat(),
        classToHazard = Schema.DEFAULT_CLASS_TO_HAZARD + parseClassMap(classMap),
    )

    fun save(ctx: Context) {
        prefs(ctx).edit()
            .putString("source", source)
            .putString("video", video)
            .putInt("frame_step", frameStep)
            .putBoolean("realtime", realtime)
            .putBoolean("loop", loop)
            .putFloat("max_fps", maxFps)
            .putFloat("conf", confThreshold)
            .putFloat("det_conf", detConf)
            .putFloat("iou", iou)
            .putFloat("cooldown", cooldownS)
            .putFloat("global_cooldown", globalCooldownS)
            .putInt("min_hits", minHits)
            .putInt("window", window)
            .putBoolean("dry_run", dryRun)
            .putString("target_package", targetPackage)
            .putBoolean("tcp", tcpEnabled)
            .putInt("tcp_port", tcpPort)
            .putString("tcp_token", tcpToken)
            .putString("class_map", classMap)
            .putString("zoom_crop", zoomCrop)
            .putBoolean("ensemble", ensemble)
            .putString("fusion", fusion)
            .putFloat("fusion_iou", fusionIou)
            .putString("ensemble_weights", ensembleWeights)
            .putString("class_conf", classConf)
            .putString("report_class_conf", reportClassConf)
            .putFloat("track_iou", trackIou)
            .putFloat("track_grow", trackGrow)
            .putFloat("hood_frac", hoodFrac)
            .putBoolean("auto_hood", autoHood)
            .putBoolean("hood_sides", hoodSides)
            .putBoolean("zoom_coco", zoomCoco)
            .putBoolean("rect_input", rectInput)
            .putInt("ort_threads", ortThreads)
            .putString("ort_backend", ortBackend)
            .putInt("max_det", maxDet)
            .putInt("zoom_every", zoomEvery)
            .putInt("max_per_class", maxPerClass)
            .putString("orientation", orientation)
            .putBoolean("waze_reader", wazeReader)
            .putFloat("waze_skip_m", wazeSkipM)
            .putFloat("waze_skip_s", wazeSkipS)
            .putFloat("waze_pins_s", wazePinsS)
            .putBoolean("waze_pin_skip", wazePinSkip)
            .putBoolean("light_guard", lightGuard)
            .putBoolean("vehicle_classifier", vehicleClassifier)
            .putInt("vehicle_crops", vehicleCrops)
            .putBoolean("weather", weather)
            .putString("scene_features", sceneFeatures)
            .putBoolean("police_other_side", policeOtherSide)
            .putBoolean("police_stopped_only", policeStoppedOnly)
            .putBoolean("shoulder_cars", shoulderCars)
            .putString("drive_side", driveSide)
            .putBoolean("use_gps_speed", useGpsSpeed)
            .putBoolean("ego_textured", egoTextured)
            .putString("camera_geometry", cameraGeometry)
            .putInt(VERSION_KEY, SETTINGS_VERSION)
            .apply()
    }

    /** Applies launch extras. Values are read as strings so --es conf 0.2 works as well as --ef. */
    fun withExtras(b: Bundle?): Settings {
        if (b == null) return this
        fun str(k: String): String? = if (b.containsKey(k)) {
            @Suppress("DEPRECATION")
            b.get(k)?.toString()
        } else null
        fun f(k: String, d: Float) = str(k)?.toFloatOrNull() ?: d
        fun i(k: String, d: Int) = str(k)?.toFloatOrNull()?.toInt() ?: d
        fun z(k: String, d: Boolean) = str(k)?.let { it.equals("true", true) || it == "1" } ?: d
        return copy(
            source = str("source")?.lowercase() ?: source,
            video = str("video") ?: video,
            frameStep = i("frame_step", frameStep).coerceAtLeast(1),
            realtime = z("realtime", realtime),
            loop = z("loop", loop),
            maxFps = f("max_fps", maxFps),
            confThreshold = f("conf", confThreshold),
            detConf = f("det_conf", detConf),
            iou = f("iou", iou),
            cooldownS = f("cooldown", cooldownS),
            globalCooldownS = f("global_cooldown", globalCooldownS),
            minHits = i("min_hits", minHits),
            window = i("window", window),
            dryRun = z("dry_run", dryRun),
            targetPackage = str("target_package") ?: targetPackage,
            tcpEnabled = z("tcp", tcpEnabled),
            tcpPort = i("tcp_port", tcpPort),
            tcpToken = str("tcp_token")?.let { acceptedToken(it, tcpToken) } ?: tcpToken,
            classMap = str("class_map") ?: classMap,
            zoomCrop = str("zoom_crop") ?: zoomCrop,
            ensemble = z("ensemble", ensemble),
            fusion = str("fusion")?.lowercase() ?: fusion,
            fusionIou = f("fusion_iou", fusionIou),
            ensembleWeights = str("ensemble_weights") ?: ensembleWeights,
            classConf = str("class_conf") ?: classConf,
            reportClassConf = str("report_class_conf") ?: reportClassConf,
            trackIou = f("track_iou", trackIou),
            trackGrow = f("track_grow", trackGrow),
            hoodFrac = f("hood_frac", hoodFrac),
            autoHood = z("auto_hood", autoHood),
            hoodSides = z("hood_sides", hoodSides),
            zoomCoco = z("zoom_coco", zoomCoco),
            rectInput = z("rect_input", rectInput),
            ortThreads = i("ort_threads", ortThreads).coerceIn(0, 8),
            ortBackend = str("ort_backend")?.trim()?.lowercase() ?: ortBackend,
            maxDet = i("max_det", maxDet).coerceIn(0, 1000),
            zoomEvery = i("zoom_every", zoomEvery).coerceIn(0, 30),
            maxPerClass = i("max_per_class", maxPerClass).coerceIn(0, 1000),
            orientation = str("orientation")?.trim()?.lowercase() ?: orientation,
            wazeReader = z("waze_reader", wazeReader),
            wazeSkipM = f("waze_skip_m", wazeSkipM),
            wazeSkipS = f("waze_skip_s", wazeSkipS),
            wazePinsS = acceptedPinsS(f("waze_pins_s", wazePinsS), wazePinsS),
            wazePinSkip = z("waze_pin_skip", wazePinSkip),
            lightGuard = z("light_guard", lightGuard),
            vehicleClassifier = z("vehicle_classifier", vehicleClassifier),
            vehicleCrops = i("vehicle_crops", vehicleCrops).coerceIn(0, 16),
            weather = z("weather", weather),
            sceneFeatures = str("scene_features") ?: sceneFeatures,
            policeOtherSide = z("police_other_side", policeOtherSide),
            policeStoppedOnly = z("police_stopped_only", policeStoppedOnly),
            shoulderCars = z("shoulder_cars", shoulderCars),
            driveSide = str("drive_side")?.trim()?.lowercase() ?: driveSide,
            useGpsSpeed = z("use_gps_speed", useGpsSpeed),
            egoTextured = z("ego_textured", egoTextured),
            cameraGeometry = str("camera_geometry")?.trim() ?: cameraGeometry,
        )
    }

    /** The execution provider for model [name] out of [ortBackend] ("nnapi" or "hazard=nnapi,coco=xnnpack"). */
    fun backendFor(name: String): String {
        val parts = ortBackend.split(',').map { it.trim() }.filter { it.isNotEmpty() }
        for (p in parts) {
            val kv = p.split('=', limit = 2)
            if (kv.size == 2 && kv[0].trim() == name) return kv[1].trim()
        }
        return parts.firstOrNull { '=' !in it } ?: "xnnpack"
    }

    companion object {
        val KNOWN_KEYS = setOf(
            "source", "video", "frame_step", "realtime", "loop", "max_fps", "conf", "det_conf", "iou", "cooldown",
            "global_cooldown", "min_hits", "window", "dry_run", "target_package",
            "tcp", "tcp_port", "tcp_token", "class_map", "zoom_crop", "ensemble", "fusion", "fusion_iou", "ensemble_weights",
            "class_conf", "report_class_conf", "track_iou", "track_grow", "hood_frac", "auto_hood",
            "zoom_coco", "rect_input", "ort_threads", "ort_backend", "max_det", "max_per_class", "zoom_every", "orientation", "waze_reader", "waze_skip_m", "waze_skip_s", "waze_pins_s", "waze_pin_skip", "light_guard", "vehicle_classifier", "vehicle_crops", "weather",
            "scene_features", "police_other_side", "police_stopped_only", "shoulder_cars", "drive_side", "use_gps_speed", "camera_geometry",
            "hood_sides",
            "ego_textured",
        )

        private const val TAG = "Wazeomatic"

        /**
         * Why [s] cannot be the TCP token, or null when it can: empty (no token) or, once trimmed, at least 8
         * characters without spaces; the Pi sends the same string. Twin of token_error in wazeomatic/tcp_listener.py.
         */
        fun tokenError(s: String): String? {
            val t = s.trim()
            if (t.isEmpty()) return null
            if (t.any { it.isWhitespace() }) return "No spaces"
            return if (t.length >= 8) null else "At least 8 characters"
        }

        /**
         * A waze_pins_s value as kept: within 0..60 s. One that is not a finite number ("NaN", "Infinity") keeps
         * [current], like any other value that does not read as a number; a NaN would otherwise get past the
         * clamp and run the screenshot loop with no pause.
         */
        fun acceptedPinsS(value: Float, current: Float): Float =
            if (value.isFinite()) value.coerceIn(0f, WazeVision.MAX_PINS_S) else current

        /**
         * A tcp_token extra, trimmed ("" turns the token off); one [tokenError] refuses is logged and [current] kept.
         * A launch never gets this far with a bad token ([launchRefusal]); this guards any other caller.
         */
        fun acceptedToken(raw: String, current: String): String {
            val err = tokenError(raw) ?: return raw.trim()
            Log.w(TAG, "tcp_token ignored (${err.lowercase()}), the token stays as it was")
            return current
        }

        /**
         * Why a launch with this tcp_token extra is refused as a whole, or null when it may go ahead. A refused
         * launch saves and starts nothing, the way `wazeomatic.tcp_listener --token` refuses to start, so a token
         * that breaks the rule can never leave the listener running with no token at all.
         */
        fun launchRefusal(tokenExtra: String?): String? {
            val err = tokenExtra?.let { tokenError(it) } ?: return null
            return "tcp_token refused (${err.lowercase()}): nothing was saved or started"
        }

        /** "70,1.3,0.5" -> [hfov, height, horizon], or null unless all three are numbers in a sane range. */
        fun parseGeometry(s: String): DoubleArray? {
            val v = s.split(',').map { it.trim().toDoubleOrNull() ?: return null }
            if (v.size != 3) return null
            val (hfov, height, horizon) = v
            if (hfov !in 20.0..170.0 || height !in 0.3..5.0 || horizon !in 0.0..1.0) return null
            return v.toDoubleArray()
        }

        /** "car=HAZARD_ON_ROAD_OBJECT,cat=HAZARD_SHOULDER_ANIMALS" -> map; unknown hazard keys are skipped. */
        fun parseClassMap(s: String): Map<String, String> = s.split(',', ';')
            .mapNotNull { part ->
                val kv = part.split('=', ':').map { it.trim() }
                if (kv.size == 2 && kv[0].isNotEmpty() && kv[1] in Schema.HAZARD_TYPES) kv[0] to kv[1] else null
            }.toMap()

        /**
         * Schema of the stored settings, kept under [VERSION_KEY]. Raise it, with a step in [migrate], when a changed
         * default must reach installs that already stored the old value. Builds before the key count as version 0.
         */
        const val SETTINGS_VERSION = 2
        const val VERSION_KEY = "settings_version"

        /** Keys of settings that are gone; a store written before their removal still holds them. */
        val REMOVED_KEYS = setOf("shoulder_camera_speed")

        /**
         * Keys a version 1 store may hold that version 2 drops: the removed ones, and shoulder_cars, which switched on
         * the old Car on shoulder rule and must not switch on its successor (docs/waze-coverage.md, Car on shoulder).
         */
        val V1_DROPPED_KEYS = REMOVED_KEYS + "shoulder_cars"

        /**
         * The keys of [stored] to remove from settings written at schema [storedVersion], so each falls back to the
         * current default. To version 1: the TCP listener is off by default now, while older builds stored every
         * key (tcp = true among them) as soon as the settings screen opened. To version 2: the old Car on shoulder rule
         * and its two settings were removed (docs/waze-coverage.md), so their stored values go ([V1_DROPPED_KEYS]);
         * the rule that came back later under shoulder_cars starts off.
         */
        fun migrate(stored: Map<String, *>, storedVersion: Int): Set<String> {
            val drop = mutableSetOf<String>()
            if (storedVersion < 1) drop += "tcp"
            if (storedVersion < 2) drop += V1_DROPPED_KEYS
            return drop.filterTo(mutableSetOf()) { it in stored }
        }

        private fun prefs(ctx: Context) = ctx.getSharedPreferences("settings", Context.MODE_PRIVATE)

        /** The preferences, brought up to [SETTINGS_VERSION] first (see [migrate]). */
        private fun migrated(ctx: Context): SharedPreferences {
            val p = prefs(ctx)
            val v = p.getInt(VERSION_KEY, 0)
            if (v < SETTINGS_VERSION) {
                val drop = migrate(p.all, v)
                val e = p.edit()
                drop.forEach { e.remove(it) }
                e.putInt(VERSION_KEY, SETTINGS_VERSION).apply()
                if (drop.isNotEmpty()) Log.i(TAG, "settings v$v to v$SETTINGS_VERSION: $drop back to the default")
            }
            return p
        }

        fun reset(ctx: Context) = prefs(ctx).edit().clear().apply()

        fun load(ctx: Context): Settings {
            val p = migrated(ctx)
            val d = Settings()
            return Settings(
                source = p.getString("source", d.source) ?: d.source,
                video = p.getString("video", d.video) ?: d.video,
                frameStep = p.getInt("frame_step", d.frameStep),
                realtime = p.getBoolean("realtime", d.realtime),
                loop = p.getBoolean("loop", d.loop),
                maxFps = p.getFloat("max_fps", d.maxFps),
                confThreshold = p.getFloat("conf", d.confThreshold),
                detConf = p.getFloat("det_conf", d.detConf),
                iou = p.getFloat("iou", d.iou),
                cooldownS = p.getFloat("cooldown", d.cooldownS),
                globalCooldownS = p.getFloat("global_cooldown", d.globalCooldownS),
                minHits = p.getInt("min_hits", d.minHits),
                window = p.getInt("window", d.window),
                dryRun = p.getBoolean("dry_run", d.dryRun),
                targetPackage = p.getString("target_package", d.targetPackage) ?: d.targetPackage,
                tcpEnabled = p.getBoolean("tcp", d.tcpEnabled),
                tcpPort = p.getInt("tcp_port", d.tcpPort),
                tcpToken = p.getString("tcp_token", d.tcpToken) ?: d.tcpToken,
                classMap = p.getString("class_map", d.classMap) ?: d.classMap,
                zoomCrop = p.getString("zoom_crop", d.zoomCrop) ?: d.zoomCrop,
                ensemble = p.getBoolean("ensemble", d.ensemble),
                fusion = p.getString("fusion", d.fusion) ?: d.fusion,
                fusionIou = p.getFloat("fusion_iou", d.fusionIou),
                ensembleWeights = p.getString("ensemble_weights", d.ensembleWeights) ?: d.ensembleWeights,
                classConf = p.getString("class_conf", d.classConf) ?: d.classConf,
                reportClassConf = p.getString("report_class_conf", d.reportClassConf) ?: d.reportClassConf,
                trackIou = p.getFloat("track_iou", d.trackIou),
                trackGrow = p.getFloat("track_grow", d.trackGrow),
                hoodFrac = p.getFloat("hood_frac", d.hoodFrac),
                autoHood = p.getBoolean("auto_hood", d.autoHood),
                hoodSides = p.getBoolean("hood_sides", d.hoodSides),
                zoomCoco = p.getBoolean("zoom_coco", d.zoomCoco),
                rectInput = p.getBoolean("rect_input", d.rectInput),
                ortThreads = p.getInt("ort_threads", d.ortThreads),
                ortBackend = p.getString("ort_backend", d.ortBackend) ?: d.ortBackend,
                maxDet = p.getInt("max_det", d.maxDet),
                zoomEvery = p.getInt("zoom_every", d.zoomEvery),
                maxPerClass = p.getInt("max_per_class", d.maxPerClass),
                orientation = p.getString("orientation", d.orientation) ?: d.orientation,
                wazeReader = p.getBoolean("waze_reader", d.wazeReader),
                wazeSkipM = p.getFloat("waze_skip_m", d.wazeSkipM),
                wazeSkipS = p.getFloat("waze_skip_s", d.wazeSkipS),
                wazePinsS = acceptedPinsS(p.getFloat("waze_pins_s", d.wazePinsS), d.wazePinsS),
                wazePinSkip = p.getBoolean("waze_pin_skip", d.wazePinSkip),
                lightGuard = p.getBoolean("light_guard", d.lightGuard),
                vehicleClassifier = p.getBoolean("vehicle_classifier", d.vehicleClassifier),
                vehicleCrops = p.getInt("vehicle_crops", d.vehicleCrops),
                weather = p.getBoolean("weather", d.weather),
                sceneFeatures = p.getString("scene_features", d.sceneFeatures) ?: d.sceneFeatures,
                policeOtherSide = p.getBoolean("police_other_side", d.policeOtherSide),
                policeStoppedOnly = p.getBoolean("police_stopped_only", d.policeStoppedOnly),
                shoulderCars = p.getBoolean("shoulder_cars", d.shoulderCars),
                driveSide = p.getString("drive_side", d.driveSide) ?: d.driveSide,
                useGpsSpeed = p.getBoolean("use_gps_speed", d.useGpsSpeed),
                egoTextured = p.getBoolean("ego_textured", d.egoTextured),
                cameraGeometry = p.getString("camera_geometry", d.cameraGeometry) ?: d.cameraGeometry,
            )
        }
    }
}
