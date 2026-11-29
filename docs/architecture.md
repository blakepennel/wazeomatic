# Architecture

Diagram sources live in [diagrams/](diagrams/). The `.mmd` files are the diagrams; the component diagram is repeated below in full and the class diagram in a short form, so that they render on this page. The `.png`/`.svg` files next to them are older renders made with mermaid-cli (`npx -p @mermaid-js/mermaid-cli mmdc -i 01_component.mmd -o 01_component.png -b white -s 2`). They predate the 2026-11-28 edits (the Pi camera built, seven hazard classes, the light guard, the drive log, the JSON lines and HTTP sinks) and the 2026-11-29 ones (the police motion check, the phone's TCP listener, the emulator suite), so read the `.mmd` files or the diagrams on this page instead. Re-render after editing a source.

## Components

```mermaid
flowchart LR
    subgraph Capture["Frame sources"]
        direction TB
        Cam["«component»<br/>Phone camera (CameraX)"]
        Vid["«component»<br/>Test video / emulator webcam"]
        PiCam["«component»<br/>Pi camera or USB camera<br/>(built, not yet run on a Pi)"]
    end

    subgraph Pipeline["Detection pipeline (phone app, desktop sim or Pi)"]
        direction TB
        Prep["«component»<br/>Letterbox preprocessor<br/>to each model's input size"]
        Hazard["«component»<br/>Hazard model, YOLO11n ONNX<br/>640 px, seven classes<br/>full frame + zoom crop of the road ahead"]
        Fuse["«optional»<br/>Weighted Boxes Fusion<br/>only with a second hazard model"]
        Coco["«component»<br/>COCO model, YOLO11n ONNX<br/>416 px, full frame"]
        Hood["«component»<br/>Hood zone estimator<br/>learnt dashboard band, 10 % to 40 %"]
        Veh["«component»<br/>Vehicle classifier, YOLO11n-cls<br/>civilian / police / ambulance / fire<br/>on the largest car, truck, bus boxes"]
        Motion["«component»<br/>Police motion check<br/>optical flow against the road:<br/>only a police car read as standing counts"]
        Wx["«component»<br/>Weather + road-surface classifiers<br/>whole frame / road patch, 2 Hz"]
        Scene["«component»<br/>Scene analyzer<br/>ego motion, flashing lights, traffic,<br/>crash, blocked lanes, dark signals, weather,<br/>car on shoulder (off by default)"]
        RM["«component»<br/>Report Manager<br/>persistence, floors, cooldowns,<br/>already-in-Waze check, admit() for TCP"]
        Light["«component»<br/>Light guard<br/>dark picture: holds back<br/>5 types not trusted at night"]
        Log["«component»<br/>Drive log<br/>one line per qualified hazard:<br/>broadcast or held back, and why"]
        Prep --> Hazard
        Prep --> Coco
        Prep --> Wx
        Hazard --> RM
        Hazard -. second model .-> Fuse
        Fuse -.-> RM
        Coco --> RM
        Coco --> Veh
        Veh --> Motion
        Motion -->|police_vehicle| RM
        Veh --> Scene
        Coco --> Scene
        Hazard --> Scene
        Wx --> Scene
        Scene -->|scene_* labels| RM
        Hood -->|hood zone| RM
        Light -->|dark| RM
        RM --> Log
    end

    Reader["«component»<br/>Waze reader, read only<br/>accessibility service / uiautomator<br/>alert cards ahead"]

    subgraph Delivery["Event delivery"]
        direction TB
        Bcast["Broadcast Intent<br/>com.wazeomatic.HAZARD_DETECTED"]
        Tcp["Pi to phone<br/>NDJSON over TCP :8765"]
        Hook["Fallback:<br/>MacroDroid webhook"]
    end

    subgraph Phone["Phone"]
        direction TB
        TcpIn["«component»<br/>TCP listener (off by default)<br/>token, local peers only;<br/>the phone's Report Manager admits"]
        Macro["«component»<br/>MacroDroid macro<br/>hazard_type, DRY_RUN"]
    end

    Waze["«external app»<br/>Waze"]
    Mock["«test app»<br/>Mock Waze<br/>2024 report flow, auto macro,<br/>alert cards"]
    Suite["«test»<br/>Emulator suite (run_e2e.py)<br/>macro taps, clip replay,<br/>Waze reader"]

    Cam --> Prep
    Vid --> Prep
    PiCam -. Pi variant .-> Prep
    Cam --> Hood
    Vid --> Hood
    Cam --> Light
    Vid --> Light
    RM -->|HazardEvent| Bcast
    RM -. Pi variant .-> Tcp
    Tcp --> TcpIn
    TcpIn -->|admitted events| Bcast
    RM -. fallback .-> Hook
    Bcast -->|Intent Received trigger| Macro
    Hook -.-> Macro
    Macro -.->|taps report menu| Waze
    Bcast -.->|emulator: auto macro| Mock
    Suite -.->|adb| Mock
    Waze -.->|on-screen alerts| Reader
    Mock -.->|alert cards| Reader
    Reader -->|reports Waze already has| RM

    classDef component fill:#edf4fc,stroke:#35577d,color:#142a42,stroke-width:1.5px;
    classDef optional fill:#f7f7f7,stroke:#8a8a8a,color:#333333,stroke-dasharray: 4 3;
    classDef transport fill:#f5f0e6,stroke:#92754f,color:#453623;
    classDef external fill:#e9f5ef,stroke:#36755b,color:#173e2c;
    classDef test fill:#fbf3e4,stroke:#9a6b1f,color:#3d2a0c,stroke-dasharray: 4 3;
    class Cam,Vid,PiCam,Prep,Hazard,Coco,Hood,Veh,Motion,Wx,Scene,RM,Light,Log,Reader,TcpIn,Macro component;
    class Fuse optional;
    class Bcast,Tcp,Hook transport;
    class Waze,Mock external;
    class Suite test;
```

Files: [01_component.mmd](diagrams/01_component.mmd), [02_sequence.mmd](diagrams/02_sequence.mmd), [03_class.mmd](diagrams/03_class.mmd). A short form of the sequence diagram is in [pipeline-to-macro.md](pipeline-to-macro.md).

| Component | Where | Responsibility |
|-----------|-------|----------------|
| Frame source | `android/detector`, `wazeomatic/run_video.py`, `wazeomatic/sources.py` | Camera frames, an MP4 file, or the emulator webcam; on the Pi the camera module (picamera2) or a USB camera (V4L2). Samples frames at the rate inference can keep up with; a live camera always hands over its newest frame. |
| Preprocessor | `wazeomatic/detector.py` (`letterbox`, `to_input_tensor`), Kotlin mirror in the app | Aspect-preserving resize and pad to the model's input size (grey 114), BGR to RGB, scale to [0, 1], NCHW float32. The size is read from each model's input shape: 640 px for the hazard model, 416 px for the COCO model. |
| Detectors | `OnnxDetector` | Two YOLO11n ONNX models: the fine-tuned seven-class hazard model (pothole, cone, construction_sign, delineator, barricade, worker, debris) and stock COCO (vehicles, people, animals). Decodes `[1, 4+nc, N]` output, per-class NMS, returns normalised boxes. The two models run side by side on their own threads. |
| Two-pass zoom | `ZoomDetector` in `wazeomatic/detector.py`, `ZoomCrop.kt` | Runs the hazard model a second time on a crop of the road ahead (default `0.25,0.35,0.75,0.75` as frame fractions), maps the boxes back and merges both passes with per-class NMS. On by default in `run_video.py` and the app. The COCO model is not zoomed unless `--zoom-coco` / `zoom_coco` is set. |
| Fusion (optional) | `wazeomatic/fusion.py`, `EnsembleDetector`, `BoxFusion.kt` | Weighted Boxes Fusion (or NMS) across hazard models when a second one is configured (`--ensemble-model`, `-PhazardModel2` in the app build). Off by default: one hazard model ships. |
| Hood zone | `wazeomatic/hood.py`, `HoodEstimator.kt` | Learns from the picture how much of the bottom of the frame is the car's own dashboard or bonnet (never less than 10 %, never more than 40 %). The Report Manager ignores boxes whose bottom edge is inside that band. |
| Vehicle classifier | `wazeomatic/classifiers.py` (`VehicleClassifier`), `VehicleClassifier.kt` | A YOLO11n-cls model on square crops (box grown 12 %, letterboxed) of the four largest COCO cars, trucks and buses. Emits `police_vehicle`, `ambulance` and `fire_truck` detections with the vehicle's box; police goes through the police motion check to the Report Manager, the responders feed the crash rule. |
| Police motion check | `wazeomatic/motion.py` (`PoliceMotion`, called by `SceneAnalyzer.gate_police`), `PoliceMotion.kt` | Waze's Police report is for a police car that stands. Follows each police box and compares its optical flow with the flow a standing object at that place would have while we drive (measured from pairs of road points); while we stand, a box that keeps its place and size stands. Boxes of a track not read as standing are relabelled `police_vehicle_pending` or `police_vehicle_moving`, which no report maps. On by default (`--police-any-motion` turns it off). If the check fails on a frame, the app relabels every police box pending (`PoliceMotion.holdBack`); the desktop pipeline stops instead ([waze-coverage.md](waze-coverage.md#police-and-crash)). |
| Weather and surface classifiers | `SceneClassifier`, `RoadSurface` (`classifiers.py`, `SceneClassifier.kt`, `RoadSurface.kt`) | Twice a second: clear / rain / snow / fog on the whole frame, and the road surface either on the patch of road just above the hood zone (RSCD-style model) or on a bird's-eye patch 15 m ahead warped with the camera geometry (RoadSaW-style model, skipped while a vehicle covers it). No road-surface model ships yet ([waze-coverage.md](waze-coverage.md), "Road surface"). |
| Scene analyzer | `wazeomatic/scene.py`, `SceneAnalyzer.kt` | Rules over time that no single box shows: ego motion from frame differences (or GPS speed), flashing red and blue lights, traffic standstill and heavy traffic, crash (lit responders that we approach or stand by), blocked lanes from cone lines, dark traffic signals, weather and road surface held for seconds. Emits `scene_*` detections, each with its own per-type cooldown ([waze-coverage.md](waze-coverage.md)). After its rules it hands the police boxes to the police motion check and, when that is on, runs the car-on-shoulder rule. |
| Car on shoulder (optional) | `wazeomatic/shoulder.py` (`ShoulderCars`), `ShoulderCars.kt` | A car, truck or bus read as standing still whose ground point lies 8-60 m ahead and 2.5-8 m to the drive side, while we drive at 50 km/h or more. Off by default (`--shoulder-cars`): not measured on a highway ([waze-coverage.md](waze-coverage.md#other-side-and-car-on-shoulder)). |
| Light guard | `wazeomatic/light_guard.py`, `LightGuard.kt` | Median luma of a grid over the upper part of the frame, smoothed, with hysteresis: a dark state that switches once at dusk or in a long tunnel, not on every frame. While it is on, the Report Manager holds back the types not trusted in the dark (Pothole, Crash, Broken traffic light, Traffic, Car on shoulder) and counts them under `dark`; the status line says which. Setting `light_guard`, `--no-light-guard` ([waze-coverage.md](waze-coverage.md#night-and-bad-weather)). |
| Waze reader | `wazeomatic/waze_reader.py` (adb, desktop), `WazeWatcherService.kt` (accessibility, phone) | Reads Waze's alert cards, never taps. An event Waze already shows nearby is logged as a confirmation instead of being sent. During a run it also searches screenshots for Waze's report pins (`waze_vision.py`, `WazeVision.kt`); a screenshot holds the whole screen and is dropped after the search. |
| Report Manager | `wazeomatic/report_manager.py`, Kotlin mirror | Turns per-frame detections into rare events. See below. |
| Drive log | `wazeomatic/drive_log.py`, `DriveLog.kt`, `tools/drive_report.py` | One JSON line per qualified hazard, broadcast or held back with the reason, and a summary when the run stops; the report tool turns it into the table for a drive ([dry-run-drive.md](dry-run-drive.md)). |
| Hazard schema | `wazeomatic/schema.py` | Hazard keys, Waze menu mapping, model-class mapping, event JSON and Intent extras. Single source of truth. |
| Sinks | detector app (`Reporter.kt`), `run_video --sink` | Broadcast Intent (phone), TCP (Pi to phone, waits for the app's answer), stdout, JSON lines file, adb and HTTP (desktop testing). |
| TCP listener | `TcpEventServer.kt` in the app, `wazeomatic/tcp_listener.py` (the same for a desktop) | Takes JSON-lines events from the Pi on port 8765: optional shared token, local peers only, line, client and idle limits. Every event goes through the phone's Report Manager (`admit`), so the Pi and the phone's own camera share one budget; each line gets an `ok <outcome>` or `error <reason>` answer. Off by default ([raspberry-pi.md](raspberry-pi.md)). |
| MacroDroid macro | phone, see [macro guide](../android_setup/macro_setup_guide.md) | Receives the event, checks Waze is in the foreground and the one-per-minute guard, taps the report menu. |
| Mock Waze | `android/mockwaze` | Look-alike of the 2024 Waze report flow (same labels, tile order, layout and auto-send timing), logs which report was "sent". Its auto macro (`AutoMacroService.kt`, `MacroEngine.kt`) takes the broadcast on the emulator and walks the menu as the MacroDroid macro does, with the one-per-minute limit and the dry-run cancel; on request it shows Waze-style alert cards for the Waze reader. Used for automated runs. |
| Emulator suite | `tools/emulator/run_e2e.py`, [tools/emulator/README.md](../tools/emulator/README.md) | Boots a Pixel 9 Pro emulator profile, installs both apps and drives them over adb in three stages: A, mock Waze alone, tapped through its report menu and driven by broadcasts to its auto macro (send once, rate limit, dry-run cancel, unknown type ignored); B, the detector app replays a clip and every mock report must trace back to a detector event; C, the Waze reader reads a mock alert card and a hazard it shows is confirmed instead of sent. A check that could not run is a SKIP and makes the run INCOMPLETE. |

### Class view

```mermaid
classDiagram
    direction LR
    class OnnxDetector {
        +detect(frame) List~Detection~
    }
    class ZoomDetector {
        +crop = 0.25, 0.35, 0.75, 0.75
    }
    class HoodEstimator {
        +min_frac = 0.10
        +max_frac = 0.40
        +update(frame) Float
    }
    class Detection {
        +label
        +confidence
        +bbox
    }
    class PoliceMotion {
        +update(t, frame, detections, ego_state) List~Detection~
    }
    class ReportManager {
        +held_back_by_reason
        +last_held_back
        +update(detections, ego) List~HazardEvent~
        +admit(event) String
    }
    class Odometer {
        +update(t, gps_mps, camera) EgoReading
    }
    class DriveLog {
        +tally
        +event(event, outcome, reason)
        +summary(ended, frames)
    }
    class ReportConfig {
        +window = 10
        +min_hits = 3
        +min_hits_by_hazard = POLICE 2
        +min_confidence = 0.40
        +min_confidence_by_label = pothole 0.55, police_vehicle 0.85, worker 0.6, debris 0.5
        +cooldown_s = 60
        +global_cooldown_s = 60
    }
    class HazardEvent {
        +hazard_type
        +confidence
        +source
        +since_first_seen_s
        +speed_mps
        +travelled_m
        +to_json()
        +intent_extras()
    }
    class HazardType {
        +key
        +waze_category
        +waze_subcategory
    }
    class EventSink {
        <<interface>>
        +send(event)
    }
    ZoomDetector --> OnnxDetector
    OnnxDetector ..> Detection
    PoliceMotion ..> Detection : relabels police boxes
    HoodEstimator ..> ReportManager
    ReportManager --> ReportConfig
    ReportManager ..> HazardEvent
    Odometer ..> ReportManager
    DriveLog ..> HazardEvent
    HazardEvent --> HazardType
    EventSink ..> HazardEvent
```

The full class diagram (frame sources, the pipeline loop, the second stage, the Waze reader, the TCP listener and each sink) is in [03_class.mmd](diagrams/03_class.mmd).

## Data flow

1. A frame is letterboxed to each model's input size and run through both models: the hazard model at 640 px on the full frame and again on a zoom crop of the road ahead (default crop `0.25,0.35,0.75,0.75`), the COCO model at 416 px on the full frame only. The two hazard passes are merged with per-class NMS. If a second hazard model is configured, the hazard models' boxes are fused (Weighted Boxes Fusion); by default only one ships, so nothing is fused.
2. **Second stage:** the vehicle classifier labels the four largest cars, trucks and buses (`police_vehicle`, `ambulance`, `fire_truck`), the weather and road-surface classifiers run twice a second, and the scene analyzer's rules add their `scene_*` detections. Then the police motion check relabels the police boxes of every car it has not read as standing still (`police_vehicle_pending`, `police_vehicle_moving`), so only a standing police car can reach the Police report.
3. Detections above the detector threshold (0.35) are mapped to a `hazard_type` through `DEFAULT_CLASS_TO_HAZARD` and the `hazard_map` in `configs/classes.yaml`. Unmapped classes are dropped. Cars, trucks and buses are not mapped: the scene rules turn one into `scene_car_on_shoulder` (`HAZARD_SHOULDER_CAR_STOPPED`) when it stands beside the road while we drive above 50 km/h (`wazeomatic/shoulder.py`, off by default).
4. **Hood zone:** boxes whose bottom edge lies in the car's own dashboard band at the bottom of the frame are ignored. The band is learnt from the picture and is never less than 10 % nor more than 40 % of the frame height.
5. **Persistence:** a hazard type needs at least 3 hits within the last 10 inference frames (Police 2, above its 0.85 floor: docs/waze-coverage.md). A hit needs confidence >= 0.40; a per-label floor can raise that (pothole 0.55, worker 0.6, debris 0.5). The higher of the two applies, so a label floor never lowers the bar.
6. **Cooldown:** after an event, that hazard type is muted for 60 s, and no event of any type is sent for 60 s. The global cooldown matches the macro's one-report-per-minute guard. A hazard that qualifies while another report's cooldown is running is held back for `cooldown` instead of being sent and dropped by the macro; one that the Waze reader already sees on the Waze screen is held back for `waze`. When the minute is up, the type reported longest ago goes first, so a work zone that qualifies all along does not take every minute from a pothole or a police car that shows up later.
   Every event carries its report offset: the frame time from the first hit of the run that qualified (`since_first_seen_s`), our speed at the event (`speed_mps`, from GPS or the camera's road fit) and the distance driven in between (`travelled_m`), from the `Odometer` (`wazeomatic/odometer.py`, `Odometer.kt`). No positions are recorded.
7. **Light guard:** while the upper part of the picture stays dark, Pothole, Crash, Broken traffic light, Traffic and Car on shoulder are held back for `dark` (`wazeomatic/light_guard.py`, `LightGuard.kt`; on by default, `light_guard` / `--no-light-guard`). The other types are not held, and events that come over TCP never are.
8. The resulting `HazardEvent` is delivered as a broadcast Intent. From the Pi it goes as JSON over TCP; the phone app puts it through its own Report Manager (the same cooldowns, on the phone's clock) and turns the ones it admits into the same broadcast. Each qualified hazard, sent or held back, from the camera or over TCP, is one line of the run's drive log (`wazeomatic/drive_log.py`, `DriveLog.kt`); a broadcast that could not be sent is held back for `send_error`. So qualified = broadcast + held back, reason by reason: the app's status line and the `run_video` stats show these counts ([pipeline-to-macro.md](pipeline-to-macro.md#loss-accounting)).
9. The macro maps `hazard_type` to taps in Waze. It has its own one-report-per-minute guard and a Waze-foreground check.

Spatial tracking (hits must come from boxes that overlap frame to frame) is implemented in the Report Manager but off by default (`track_iou` 0).

The contract between steps 8 and 9 is specified in [pipeline-to-macro.md](pipeline-to-macro.md).

## Deployment variants

| | Phone only (sprint 1 target) | Pi camera + phone (built, not yet run on a Pi) |
|---|---|---|
| Camera | Phone rear camera in a windscreen mount | Pi camera module (picamera2) or a USB camera (V4L2) on the Pi |
| Inference | Detector app, ONNX Runtime Android, XNNPACK CPU provider | Python `wazeomatic` package (`run_video --picamera`) with ONNX Runtime CPU on the Pi, as a systemd service ([tools/pi/](../tools/pi/)) |
| Model | The open-shape int8 copies when they exist (`hazard_yolo11n_dyn.qdq.onnx`, `coco_yolo11n_dyn.qat.qdq.onnx`), else fp32; 640 px hazard, 416 px COCO, at the frame's aspect | The same files, with `--rect` |
| Delivery | In-process to broadcast | NDJSON over TCP port 8765 on the phone's hotspot (or a shared Wi-Fi), optional token; the phone app answers each line, puts the event through its own Report Manager and broadcasts what it admits |
| Waze UI | MacroDroid on the same phone | MacroDroid on the phone (unchanged) |
| Main limit | Thermal and battery while also running Waze | CPU latency on the Pi (not measured yet) |

The phone, the desktop and the Pi run the same model files and the same post-processing, so the desktop numbers, emulator runs and on-device runs all test the same thing. The Android build bundles the int8 open-shape detectors when they exist (`build.gradle.kts`); the desktop runs them with `--hazard-model ... --coco-model ... --rect`, and the Pi's service does the same. The `hazard_yolo11n_320`, `_416`, `_640`, `_640b` and `_640c` files and their `.int8` copies are older four-class models kept for comparison ([models/README.md](../models/README.md#retired-files)). Setting up the Pi: [raspberry-pi.md](raspberry-pi.md).

## Safety design

Waze has no sandbox or test server. Any report sent from the real app is visible to other drivers. So:

- **Automation never taps the final send on real Waze.** The macro has a `DRY_RUN` variable (default `true`). In dry-run it opens Waze's report menu and closes it before any tile, because a tile opens the confirm sheet and Waze sends from there by itself; only on Mock Waze does it go on to the confirm sheet and tap Cancel ([pipeline-to-macro.md](pipeline-to-macro.md#dry_run-semantics)).
- **Full end-to-end runs use the mock Waze app** on a Pixel 9 Pro emulator profile. The mock app records the report it would have sent, so tests can assert on it.
- **The pipeline cannot spam.** The Report Manager's per-type and global cooldowns are both 60 s, so the pipeline sends at most one event per minute in total, and the macro has its own one-per-minute guard. A misfiring model produces at most about one report per minute.
- **Every event carries `dry_run`, and every sender defaults it to `true`.** The detector app's dry-run setting is on by default, and the desktop adb sink sends `dry_run=true` unless `run_video.py` is started with `--adb-live`. A receiver can therefore refuse to send live even if the macro variable is wrong.
- Live reports from a real drive are a manual decision by the driver, not part of any test.

Procedures are in [simulation.md](simulation.md).
