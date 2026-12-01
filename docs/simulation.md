# Simulation and testing

We test without driving and without sending real Waze reports. There are three levels:

| Level | What runs | Waze | Good for |
|-------|-----------|------|----------|
| Desktop simulator | `wazeomatic` on a PC with a dashcam clip | none | Model and Report Manager tuning, fast iteration |
| Emulator suite | Detector app + Mock Waze on an emulator; Mock Waze's auto macro stands in for MacroDroid | Mock Waze | End-to-end automation, repeatable |
| Real phone, dry-run | Detector app + MacroDroid + real Waze | real, never sent | Checking real menu labels and tap positions |

## Why real Waze cannot be used for automated tests

Waze has no sandbox, test server or developer mode for reports. A report sent from the app is live and shown to other drivers, and repeated false reports can get an account rate-limited. So on real Waze automation stops at the report menu (dry-run): a tile would open the confirm sheet, which sends by itself a few seconds later. Anything that has to go further, up to the confirm sheet or an actual "send", goes to the mock app.

## Desktop simulator

```powershell
python tools/fetch_test_videos.py                      # downloads the two clips and converts them to 720p MP4 in assets/videos/ (needs ffmpeg)
python -m wazeomatic.run_video assets/videos/dashcam_urban_1080p.mp4 --sink stdout
```

The models are not committed; build or export them first ([models/README.md](../models/README.md)). A missing hazard model stops the run with an error, because running on with the COCO model alone would look like clean footage. Pass `--no-hazard` to run the COCO model alone on purpose. A missing COCO model only prints a warning.

| Option | Meaning |
|--------|---------|
| `--sink stdout` | Print each event as JSON (default); `--sink jsonl:<path>` appends to a file; `--sink http://<url>` POSTs the JSON to a URL |
| `--sink tcp:<host>:8765`, `--tcp-token <token>` | Send NDJSON to the phone app's TCP listener, the Pi's path (`--event-source pi`). Host `gateway` is this machine's default gateway (the phone, on its hotspot). The token is the app's `tcp_token` (default `$WAZEOMATIC_TCP_TOKEN`). Each event waits for the app's answer, and the stats get a `tcp` line (answered ok, refused, not delivered). `python -m wazeomatic.tcp_listener --token <token>` stands in for the app: same checks and answers, broadcasts nothing ([raspberry-pi.md](raspberry-pi.md)) |
| `--sink adb[:<serial>]` | Fire `am broadcast` on the connected device or emulator for each event. The broadcast carries `dry_run=true` by default; `--adb-live` sends `dry_run=false` (the macro may then file a real report if its own `DRY_RUN` is off too). `--adb-dry-run` is still accepted and changes nothing. `--adb-package` targets one app |
| `--step 3` | Infer on every 3rd frame (30 fps clip -> 10 inferences/s, the phone's budget) |
| `--conf`, `--report-conf`, `--min-hits`, `--window`, `--cooldown`, `--global-cooldown` | Detector and Report Manager thresholds. Defaults: detector 0.35, report floor 0.40, and the detector threshold is never above the report floor (the lower of `--conf` and `--report-conf` is used, as the phone does with `det_conf` and `conf`; `tools/eval_events.py` too), 3 hits in 10 frames (2 for Police: `DEFAULT_MIN_HITS_BY_HAZARD`), 60 s per hazard type, 60 s between any two events (the macro files at most one report a minute). The phone app ships the same values |
| `--vehicle-model`, `--no-vehicle`, `--vehicle-crops 4` | Second stage on the largest COCO car / truck / bus boxes: police, ambulance, fire engine (`models/vehicle_cls.onnx`, averaged with an optional `models/vehicle_cls2.onnx` when present; a comma list in `--vehicle-model` averages any set) |
| `--weather-model`, `--surface-model`, `--no-weather`, `--no-scene`, `--scene-features` | Whole-frame weather and road-surface classifiers and the scene rules on top of them (traffic, crash, blocked lane, dark signal, fog, flood, ice, unplowed, slippery); `--scene-features` limits the rules to a comma-separated list |
| `--shoulder-cars` | Report a car, truck or bus standing beside a highway as Car on shoulder (off by default; needs `--camera-geometry` measured for the clip) |
| `--police-other-side`, `--drive-side right` | Report a police car far on the opposite side as Police > Other side; which side of the road traffic drives on |
| `--ego-textured` | Judge stopped / slow / moving from the textured part of the road only (off by default, the phone's `ego_textured`): fewer cars at speed read as stopped, a crawl more often ([waze-coverage.md](waze-coverage.md#traffic-what-the-camera-can-tell-about-our-own-speed)) |
| `--camera-geometry 70,1.3,0.5` | Camera geometry for the blocked-lane rule: horizontal field of view in degrees, mount height in metres, horizon row as a fraction of the frame height. The rule places each cone on the road with a flat-road camera model, so a camera mounted much higher or lower, or a wide-angle lens, needs its own values (the Argoverse clips use `47.2,1.44,0.53`). A top-view road-surface model (RoadSaW classes) uses the same values to warp the road 15 m ahead to a bird's-eye patch; on the phone the setting is `camera_geometry` |
| `--camera-sim [--sim-res 1280x720]` | Camera-style degradation, see below |
| `--zoom-crop [x1,y1,x2,y2]`, `--no-zoom` | Two-pass inference, on by default in `run_video.py`: the hazard model(s) also run on a zoomed crop of the road ahead (default `0.25,0.35,0.75,0.75`, the middle 50 % x 35-75 % of the frame) and the passes are merged; finds small distant hazards for one extra inference per model. `--zoom-crop` with a value sets another region, `--no-zoom` turns the pass off, `--zoom-coco` extends it to the COCO model (off by default) |
| `--ensemble-model <onnx>` (repeatable) | Fuse more hazard models with `--hazard-model`: all members run in parallel threads and their boxes are merged by Weighted Boxes Fusion (`--fusion wbf`, default) or NMS (`--fusion nms`); `--ensemble-weights 2,1`, `--conf-type avg|max|box_avg`, `--fusion-iou 0.55` |
| `--class-conf pothole=0.5,cone=0.4` | Per-label confidence floor applied after fusion (detector side); `--report-class-conf` does the same for the Report Manager's hit threshold (default `pothole=0.55,police_vehicle=0.85,worker=0.6,debris=0.5`, the same floors the phone app ships with; an empty string means no floors). The higher of the floor and `--report-conf` applies, so a floor can only raise the bar |
| `--track-iou 0.3 [--track-grow 1.5]` | Spatial tracking in the Report Manager: the hits behind a report must come from boxes that overlap (or sit within 1.5 box sizes) frame to frame, so three unrelated flickers in three corners no longer add up to a report |
| `--hood-frac 0.10`, `--no-auto-hood` | Minimum hood / dashboard zone, and the switch for learning a larger one from the video: the dashboard keeps sharp edges in a running average of the frames while the road blurs away (`wazeomatic/hood.py`); on the two CC0 clips this finds their 20 % dashboard (22.2 %), and the fixed 10 % zone let an air vent at 82 % of the height through as a pothole once the zoom pass added hits. On the two UK Road DashCam clips of `assets/videos` it sits at 39-40 % for most of each drive, well above their dashboard (16 % in the middle, 22.5 % at the left edge). Police, ambulance and fire boxes are dropped only when they lie wholly inside the zone: a police car close beside us reaches the bottom of the frame |
| `--hood-sides` | Reads the learnt line from the side quarters of the width only, with a floor on the instantaneous edges and the upper quartile of the last 300 counts plus half a band (2026-11-29, off by default; the phone's `hood_sides`). Median 25 % instead of 38.9 % on those UK clips, but the near road it gives back costs false Pothole reports on worn lane paint (`uk_dashcam_002` in the clip check, 002 and 006 in the 8-drive check); numbers in [model-research.md](model-research.md#dashboard-and-hood-zone-2026-11-29). `tools/eval_events.py` takes the same flag, `tools/eval_vehicle.py clips` after `--` |
| `--no-light-guard` | Report in the dark too. By default the light guard (`wazeomatic/light_guard.py`, the phone's `light_guard` setting) holds back Pothole, Crash, Broken traffic light and Traffic while the upper part of the picture is dark (median luma under 40, smoothed over 2 s, held 3 s; light again above 55); the held reports are counted under `dark` in `held_back_by_reason`, and `dark_frames` in the stats says how much of the run was dark. `tools/eval_events.py` and `tools/eval_vehicle.py clips` apply the same guard and take the same flag. Why these types: [waze-coverage.md](waze-coverage.md#night-and-bad-weather) |
| `--prefetch 2`, `--no-parallel` | Frame decoding (and CameraSim) on a background thread, two frames ahead; hazard and COCO models run side by side unless `--no-parallel` |
| `0 --camera` | Live webcam / capture device instead of a file (`--max-frames` ends the run); see "Live camera without a webcam". On Linux a device path such as `/dev/video0` opens through V4L2 |
| `--picamera` | The Raspberry Pi camera module through picamera2, instead of a SOURCE ([raspberry-pi.md](raspberry-pi.md)) |
| `--camera-res 1280x720`, `--camera-fps 0`, `--camera-fourcc MJPG` | Capture size, frame rate (0 = the camera's default) and, for OpenCV cameras, pixel format asked of a live camera. Most USB cameras need `MJPG` for 720p at 30 fps |
| `--show`, `--record <mp4>`, `--stats-json <file>` | Live window, annotated video, latency/FPS summary |
| `--record-clean` | The shown and recorded picture with only the boxes that counted toward a report: no hood line, info line, REPORT text or context boxes (cars, people), labels sized for a scaled-down picture. `tools/make_demo.py` uses it for the README GIF |
| `--rect` | With a model exported with `--dynamic` (`models/hazard_yolo11n_dyn.onnx`, `models/coco_yolo11n_dyn.onnx`): feed each image at its own aspect (640x384 for a 16:9 frame, 640x288 for the zoom crop) instead of the padded square, as the phone app does. A square export ignores it |
| `--no-coco`, `--no-hazard`, `--threads 4` | Pick models; ORT thread count (4 approximates a phone's big cores). Without `--no-hazard` a missing hazard model file is a fatal error |

`run_video.py` runs the hazard stack and the COCO model on each sampled frame, feeds the Report Manager, and prints a `[stats]` line with mean/p50/p90 inference time (all models added up, the compute cost), the wall-clock latency of one frame (what the parallel run actually takes) and pipeline FPS, so results can go into [model-research.md](model-research.md#measured-results). The same detector flags are understood by `tools/eval_events.py`, so a configuration can be scored and then run unchanged (`wazeomatic/build.py` builds the stack for both).

The stats (the `[stats]` line and `--stats-json`) also say how the run ended:

| Field | Meaning |
|-------|---------|
| `ended` | `completed`, `interrupted` (Ctrl+C, or `q` in the `--show` window) or `error` |
| `error` | What stopped the run when `ended` is `error`, otherwise empty |
| `held_back` | Hazards that qualified while another report's cooldown was running and were therefore not sent |
| `qualified`, `broadcast`, `held_back_by_reason` | Every hazard that qualified in the Report Manager, as sent to every sink, or held back by reason: `cooldown` (the same count as `held_back`), `waze` (the Waze reader already showed it), `dark` (the light guard held it; listed only while the guard is on, see `--no-light-guard`) or `send_error` (a sink failed: a TCP sink without a connection, a failed `adb` broadcast, or the app answered `error ...`); `qualified` = `broadcast` + the sum of the reasons ([pipeline-to-macro.md](pipeline-to-macro.md#loss-accounting)) |
| `stale_frames_dropped` | Live cameras only: frames that arrived while the models were busy. A camera hands the pipeline its newest frame, not a queued one |
| `tcp` | With a `tcp` sink: events the app answered `ok`, refused (`error ...`) and could not be delivered to, with each outcome. Every `ok ...` counts as `broadcast` here, whatever the phone then did with it: the phone's own drive log has that |

`--drive-log <file or folder>` writes the same counts one hazard per line, with each event's report offset, in the format the phone app writes (a folder, made if missing, or any path not ending in `.jsonl`, gets a new `drive_<start time>.jsonl`); `python tools/drive_report.py <log>` turns it into a table. `--clip-clock` runs the Report Manager on the clip position instead of the wall clock, as `tools/eval_events.py` does, so the 60 s cooldowns mean 60 s of footage however fast the desktop runs and the event `ts` is the clip position.

When the frame source or a model fails mid-run the process exits with code 1, so a dead camera or a decoder error is not mistaken for the end of the clip. A camera source tolerates dropped frames and gives up once more than 50 reads in a row have failed.

### Camera-style degradation

The test clips come from real dashcams, but a phone behind a windscreen produces worse frames. The simulator can degrade each frame before inference with `--camera-sim` (`CameraSim` in `wazeomatic/sources.py`):

| Effect | Purpose |
|--------|---------|
| Resize to 1280x720 | Phone analysis resolution |
| Gaussian blur (sigma 0.8) and sensor noise | Vibration, focus, low light |
| JPEG re-encode at quality 70 | Compression artefacts |
| Slow random-walk exposure gain (+-12 %) | Auto-exposure hunting, tunnels, glare |

Run each clip clean and degraded. If event counts change a lot, the thresholds in `ReportConfig` are too tight.

First replay result (both CC0 clips, hazard + COCO models, every 3rd frame): one false pothole event per clip, both caused by the reflection on the car's own bonnet at the bottom of the frame. The Report Manager now has a hood exclusion zone (`hood_frac`, default 10 % of the frame height) and both clips replay with zero events, clean and degraded. Details in [model-research.md](model-research.md#video-replay).

Second finding (2026-11-06, 640 px model with the zoom pass): the dashboard of the test car reaches 22 % up the frame and its air vent, just above the 10 % zone, became a pothole report once the zoom pass contributed extra hits. The zone is now learnt per video (`HoodEstimator`, on by default in `run_video.py`, the clip evaluation and the phone app) and the clip replays are clean again; see [model-research.md](model-research.md#ensembling-zoom-and-tracking-pipeline-pass-2026-11-06).

Third finding (2026-11-29): on the two UK Road DashCam clips the learnt zone sits at 39-40 % for most of each drive, well above their dashboard. A rule that reads only the side quarters of the width finds it (`--hood-sides`), but it stays off by default: the near road it gives back holds worn lane paint that the hazard model calls a pothole, false reports in the clip check and the 8-drive check ([model-research.md](model-research.md#dashboard-and-hood-zone-2026-11-29)).

### Live camera without a webcam

The desktop camera source (`run_video.py 0 --camera`) can be fed a dashcam clip through OBS Studio's virtual camera, so the live path is tested without a real camera:

```powershell
powershell -ExecutionPolicy Bypass -File tools\camera\start_obs_camera.ps1          # loops assets\videos\dashcam_urban_1080p.mp4 as "OBS Virtual Camera"
.venv\Scripts\python -m wazeomatic.run_video 0 --camera --step 3 --max-frames 100 --stats-json runs\sim\camera_stats.json
powershell -ExecutionPolicy Bypass -File tools\camera\start_obs_camera.ps1 -Stop
```

The script writes an OBS profile and scene collection named `wazeomatic` (1280x720 at 30 fps, one looping media source) and starts OBS minimised with the virtual camera on. Measured on the desktop: 100 inference frames in 11.5 s (8.7 FPS end to end at step 3), 242 detections, zero events on the hazard-free clip.

### Event-level evaluation

`tools/eval_events.py` measures what the macro would actually receive, not just boxes: per-class AP by object size on the validation split, precision/recall of report events on short synthetic clips built from the validation images (with the same Report Manager as the apps), a `--sweep` over `min_confidence` x `min_hits`, and the false-report rate on the hazard-free clips (the `.mp4` files directly in `assets/videos/`; the `labelled/` subfolder is not scanned). By default it reads the merged v3 dataset (`<datasets>/wazeomatic_hazards_v3`, see [model-research.md](model-research.md#training-and-evaluation-procedure)) and applies the shipped report floors; the zoom pass is off there unless `--zoom-crop` is given, so older comparisons stay valid. Results land in `runs/eval/<name>/results.md`; the numbers used in [model-research.md](model-research.md#measured-results) come from it.

## Emulator suite

Details and scripts: [tools/emulator/README.md](../tools/emulator/README.md).

- AVD: Pixel 9 Pro device profile, API 35 `google_apis` x86_64 system image, hardware acceleration through WHPX on Windows.
- Installed: detector app and Mock Waze. MacroDroid is not installed: Mock Waze's auto macro (`AutoMacroService.kt`) receives the broadcast and taps its own report flow, and Stage A also rehearses the macro's taps by hand with `adb shell input tap`.
- Video into the emulator, two options:
  1. **Video-source mode (deterministic):** `adb push` an MP4 to the emulator and select it in the detector app. Same frames every run; use this for automated assertions.
  2. **Camera mode through the virtual scene:** `start_emulator.ps1 -Poster <image or mp4>` puts the clip on the wall of the emulator's virtual scene, which the back camera looks at, so the CameraX path of the detector app runs for real (`--es source camera`). The emulator on Windows does not enumerate the OBS virtual camera (it is a DirectShow device, the emulator lists Media Foundation ones), so `-Webcam` only works with a real UVC webcam. Timing varies and the emulator needs a quiet host: with a GPU training run saturating the CPU it stalls to the point of system-UI ANRs, so run camera tests when nothing else is loading the machine.
- Assertion: Mock Waze logs every report it receives (type, time). The script compares that log against the expected hazards for the clip.

Emulator latency is not representative of the phone; only use it for function.

## Mock Waze app

`android/mockwaze` copies the parts of Waze the macro touches, styled after the 2024 Android app: the idle map (menu square, speedometer, "Where to?" bar, round report button), the "What do you see?" tile grid, the "Report a hazard" sheet with Hazard preselected and the Cancel / Report buttons, with the same labels, order and approximate positions. Like Waze it sends by itself a few seconds after the confirm sheet opens (`auto_send_ms`, default 5 s), so a macro that is too slow to tap Cancel gets caught here. On real Waze a dry run never gets that far: it closes the report menu before any tile ([pipeline-to-macro.md](pipeline-to-macro.md#dry_run-semantics)), so the tiles, the waits and the Cancel step are only rehearsed here. Waze's icon artwork is not redistributable, so the tiles use hand-drawn look-alikes. It records each completed report and shows it on screen and in logcat. Because it is our app, the macro can run with `DRY_RUN` off against it and tests can check that the right item was chosen.

When Waze changes its menu, update the mock app first, then the macro, then check on a real phone in dry-run.

## Dry-run on a real phone

1. Set the MacroDroid global variable `DRY_RUN` to `true` and keep the detector app's dry-run setting on.
2. Rehearse on the mock first: install `android/mockwaze`, import [android_setup/wazeomatic_mock.macro](../android_setup/wazeomatic_mock.macro) (or point a copy of the macro at the mock, see the [macro guide](../android_setup/macro_setup_guide.md)) and run `python tools/macro_selftest.py --check-mock`. Every type must reach the right confirm sheet in the mock and be cancelled; the script reads the mock's log and prints how long each step took.
3. Then open Waze (parked, or as a passenger) and send a test event: `adb shell am broadcast -a com.wazeomatic.HAZARD_DETECTED --es hazard_type HAZARD_ON_ROAD_CONSTRUCTION --es dry_run true`.
4. Watch the macro open the report menu and close it again with Back. It must not tap a tile: in Waze a tile opens the confirm sheet, which sends the report by itself a few seconds later.
5. Repeat for each `hazard_type`; `python tools/macro_selftest.py` sends them one at a time, always with `dry_run=true`. Record the Waze version tested.

Never turn `DRY_RUN` off while testing. See [pipeline-to-macro.md](pipeline-to-macro.md#dry_run-semantics). For a dry-run drive (settings, the parked rehearsal, what to record, reading the drive log afterwards) follow [dry-run-drive.md](dry-run-drive.md).

## Test videos

| Clip | Resolution | Length | Licence |
|------|------------|--------|---------|
| [Dashcam Recording (urban).ogv](https://commons.wikimedia.org/wiki/File:Dashcam_Recording_(urban).ogv) | 1920x1080, 30 fps | 120 s | CC0 1.0 |
| [Dashcam recording example - Panorama II BlackBox Dashcam daylight.mp4.ogv](https://commons.wikimedia.org/wiki/File:Dashcam_recording_example_-_Panorama_II_BlackBox_Dashcam_daylight.mp4.ogv) | 1280x720, 30 fps | 120 s | CC0 1.0 |

Both are public domain, so they can be used, cut and shared freely. They are not committed; `tools/fetch_test_videos.py` downloads them (ffmpeg is needed for the MP4 conversion). Neither clip was filmed for this project, so they contain few potholes or cones. The other clips used for the false-report check (two UK Road DashCam clips and two Argoverse 2 logs) are listed in [assets/videos/README.md](../assets/videos/README.md). Footage that contains hazards belongs in `assets/videos/labelled/`, which the hazard-free scan skips (also not committed).
