<a name="top"></a>
[![Wazeomatic: road hazards reported to Waze by your dashcam phone](docs/banner.svg)](#top)
[![model](https://img.shields.io/badge/model-YOLO11n_%C2%B7_7_classes-B45309)](#numbers)
[![CI](https://github.com/blakepennel/wazeomatic/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/blakepennel/wazeomatic/actions/workflows/ci.yml)
[![runtime](https://img.shields.io/badge/runtime-ONNX_Runtime-005CED)](#phone)
[![python](https://img.shields.io/badge/python-3.10%2B-3776AB)](#desktop-simulator)
[![android](https://img.shields.io/badge/android-Kotlin_%C2%B7_API_29%2B-3DDC84)](#phone)
[![tests](https://img.shields.io/badge/tests-574_unit_%C2%B7_29_end--to--end-2EA043)](#development)
[![real Waze](https://img.shields.io/badge/real_Waze-dry_run_only-D73A49)](#safety)
[![cloud](https://img.shields.io/badge/cloud-none-2EA043)](#safety)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**A phone mounted like a dashcam that watches the road, decides when it has really seen a pothole or a work
zone, and taps through the Waze report menu for you. On-device detection, a report manager that wants proof
before it believes a detection, a desktop simulator with event-level evaluation, and an automated emulator test
against a pixel-matched mock of Waze.**

<p align="center"><img src="docs/images/demo_us.gif" width="640" alt="Two dashcam clips from the United States with the boxes, hood line and report text the desktop pipeline draws. First, a street in Branson, Missouri, after the 2012 tornado: a delineator post on the left of the lane is boxed and a red line reads REPORT HAZARD_ON_ROAD_CONSTRUCTION (0.58). Second, cattle walking down a road in Oregon toward the car: the cows are boxed and the report reads HAZARD_SHOULDER_ANIMALS (0.83). A bar under each picture names the hazard, the report and the clip's author and licence."></p>

<p align="center"><sub>Output of <code>run_video.py</code> with the default models and settings (no opt-in flag) on two US clips that no model,
rule, threshold or floor was trained, mined or tuned on; <code>tools/make_demo.py</code> builds it from
<code>configs/demo_segments.csv</code>. <b>1. Construction</b>, 3:08 to 3:14 of <a href="https://commons.wikimedia.org/wiki/File:Dashcam_vid_of_2012_Branson_tornado_damage.webm">Dashcam vid of 2012 Branson tornado damage</a>
(SvobodaKC, <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>, Wikimedia Commons, from the
<a href="https://www.youtube.com/watch?v=urX8qOU56h4">YouTube original</a>; Branson, Missouri, March 2012): utility crews at work, a delineator post
on the left of the lane, one Construction report at 3:10.6 (delineator 0.58). The red <code>pothole</code> boxes on the road
(0.37 to 0.42) are false and stay under the 0.55 Pothole floor; the green box over the whole picture from 3:11 to 3:13
is a false COCO <code>airplane</code> (0.53) that no rule uses. <b>2. Animal</b>, 0:00 to 0:06 of
<a href="https://commons.wikimedia.org/wiki/File:Cattle_drive_on_southern_Oregon_road_(41211547371).webm">Cattle drive on southern Oregon road</a>
(BLM Oregon &amp; Washington, public domain; off Oregon Route 140, April 2018): one Animal report at 0.5 s (cow 0.83).
The white <code>car</code> box is the car's own hood, and one cow is briefly boxed <code>person</code> (0.38); neither leads to a report.
The pipeline starts 3 s before the Construction span and at the first frame of the Animal clip, so each report is the
first one of its run; the frame a report goes out on is held for 1 s ("paused" in the bar under the picture, which
<code>make_demo.py</code> adds). The Construction span and its start were picked by hand from earlier runs. On the whole
6-minute clip (the 1080p original) the default pipeline made 9 reports: 7 true Construction, 1 false (a
signal-ahead sign read as a work-zone sign) and 1 doubtful Blocked lane, and none at 3:10.6. A run of the 480p file
started at 2:30 reports a delineator at 2:37 and nothing at 3:10.6, though the post there is boxed (0.58): which
sighting goes out depends on where the run starts. No threshold, floor or rule was changed for the demo. The GIF is a modified excerpt (scaled, cut, 128 colours, drawn over) under CC BY 3.0;
credits and licence links are in <a href="NOTICE.md">NOTICE.md</a>. The thin red line is the learnt hood zone; <code>ego</code> is the speed state from the picture
alone. Police, Car on shoulder and Hazard &gt; Object are not in the demo: no openly licensed, held-out US clip was
found on which the pipeline makes those reports (six police clips gave no Police report, five clips with objects
on the road gave no Object report, and the held-out US drives have no car stopped on the shoulder).</sub></p>

> [!NOTE]
> This is an independent course project. It is not made by, endorsed by, or affiliated with Waze or Google.
> Nothing in this repository files a report on its own: in a dry run, the default, the macro opens real Waze's
> report menu and closes it again before any tile, and the project's own rule is that testing against the real
> app stays a dry run.

## Table of Contents
- [About](#about)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [What it reports](#what-it-reports)
- [Numbers](#numbers)
- [Desktop simulator](#desktop-simulator)
- [Phone](#phone)
- [Emulator suite](#emulator-suite)
- [Training](#training)
- [Safety](#safety)
- [Layout](#layout)
- [Development](#development)
- [Documentation](#documentation)
- [License](#license)

## About

Waze reports are typed by hand, which is the one thing a driver should not be doing. The camera already sees the
cone line, the lane-closed sign and the pothole long before the driver reaches for the phone. Wazeomatic turns
that into the report:

- **Everything runs on the phone.** A YOLO11n detector in ONNX Runtime, a second pass on a zoomed crop of the road
  ahead for small distant hazards, and a hood zone that the app learns from the picture itself (the dashboard
  keeps sharp edges in a running average of the frames while the road blurs away). No server, no upload.
- **It wants proof.** A hazard has to be seen in 3 of the last 10 inference frames above a per-class confidence
  floor before it becomes an event, and at most one report goes out per minute, the same limit the macro
  enforces. A hazard that qualifies while another report holds that minute is counted as held back, not lost
  without trace: the status line reads "qualified 5 = broadcast 3 (dry run) + held back 2 (cooldown 1, on Waze
  1)", and each run leaves a drive log with one line per hazard, its outcome and how long and how far it took
  from the first sighting (`tools/drive_report.py`).
- **The report is a broadcast.** The app sends `com.wazeomatic.HAZARD_DETECTED` with the Waze category and
  subtype as extras. A MacroDroid macro picks it up and presses the same tiles a person would.
- **The desktop runs the same pipeline.** Box fusion, zoom, hood zone and the report manager exist once in Python
  and once in Kotlin with the same defaults and the same unit tests, so a threshold tuned against real dashcam
  footage on the desktop is the threshold the phone ships.
- **Measured on reports, not boxes.** The evaluation harness scores the events the report manager would emit:
  recall on synthetic clips, the false-report rate on twelve minutes of real footage, and a real lane closure
  as the positive control.

## How it works

```mermaid
flowchart LR
    subgraph phone["Phone (Pixel 9 Pro)"]
        CAM[CameraX<br/><sub>or a video file</sub>]
        DET[ONNX Runtime<br/><sub>hazard YOLO11n 640 + zoom pass<br/>COCO YOLO11n 416</sub>]
        HOOD[learnt hood zone]
        CLS[second stage<br/><sub>vehicle classifier · weather · road surface</sub>]
        SCN[scene rules<br/><sub>crash · traffic · blocked lane · dark signal · weather</sub>]
        POL[police motion check<br/><sub>only a police car that stands</sub>]
        WR[Waze reader<br/><sub>alerts already on the map</sub>]
        RM[ReportManager<br/><sub>3 of 10 frames · floors · cooldowns</sub>]
        LOG[(drive log)]
        BC[/broadcast<br/>com.wazeomatic.HAZARD_DETECTED/]
        MD[MacroDroid macro<br/><sub>DRY_RUN stops before Report</sub>]
        WZ[Waze report menu]
    end
    PI[Raspberry Pi camera<br/><sub>the Python pipeline · not yet run on a Pi</sub>]
    subgraph desk["Desktop"]
        SIM[run_video.py<br/><sub>the same pipeline in Python</sub>]
        EV[eval_events.py<br/><sub>box AP · event F1 · false reports on real clips</sub>]
        EMU[Pixel 9 Pro emulator<br/><sub>mock Waze · 29 checks</sub>]
    end
    CAM --> DET --> HOOD --> RM --> BC --> MD --> WZ
    DET --> CLS --> SCN --> RM
    CLS --> POL --> RM
    RM --> LOG
    WZ -. read only .-> WR --> RM
    PI -. events over TCP .-> RM
    SIM -. same defaults .- DET
    SIM --> EV
    BC -. adb .-> EMU
```

In the Pi variant (built, not yet run on a Pi) a Raspberry Pi sends its events to the phone, whose
ReportManager admits them against the same budget as the phone's own camera. Every component, the sequence of
one report and the class view are in [docs/architecture.md](docs/architecture.md).

## Quick start

The desktop pipeline needs Python 3.10 or newer, and ffmpeg on the PATH for the clip download. The hazard
model's weights are not published because of the terms of its training data ([NOTICE.md](NOTICE.md)), so a
fresh checkout runs the pipeline with the stock COCO model alone:

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt -r requirements-train.txt -c constraints.txt
python tools/fetch_test_videos.py                      # two CC0 dashcam clips into assets/videos/
python tools/export_onnx.py --coco                     # the stock COCO model into models/
python -m wazeomatic.run_video assets/videos/dashcam_urban_1080p.mp4 --no-hazard --sink stdout --record runs/sim/out.mp4
```

Each event is printed as a JSON line and the annotated video goes to `runs/sim/out.mp4`. Without `--no-hazard` a
missing hazard model is an error, not a silent COCO-only run; build the model with the steps under
[Training](#training). `requirements.txt` alone is enough to run the pipeline and the tests once the models
exist; the second file is needed for the export. Next: the [Desktop simulator](#desktop-simulator) flags, the
[Phone](#phone) build, and the [Emulator suite](#emulator-suite), which runs the whole loop against the mock Waze.

## What it reports

Every hazard type on the Waze report menu that a camera can see. The full table, with what fires each report,
its thresholds and how well it is measured, is [docs/waze-coverage.md](docs/waze-coverage.md).

| What the camera sees | Comes from | Waze menu |
| --- | --- | --- |
| Cones, drums, temporary signs, barricades, workers in hi-vis | hazard model | Hazard › Construction |
| A pothole in the lane ahead | hazard model | Hazard › Pothole |
| Debris lying on the road | hazard model | Hazard › Object |
| An animal on or near the road | COCO model | Hazard (no animal subtype since 2024) |
| A car stopped on the shoulder of a highway (off by default, `--shoulder-cars`) | COCO model + flat-road camera model | Hazard › Car on shoulder |
| Two or more signal heads ahead, none lit | COCO model + lamp check | Hazard › Broken traffic light |
| A police car standing still | COCO vehicle + vehicle classifier + motion check (optical flow) | Police (› Other side, off by default) |
| An ambulance or fire engine with flashing lights, at the scene | vehicle classifier + light flicker + ego motion | Crash (› Other side) |
| Stop-and-go or standing traffic for minutes | ego motion + COCO vehicles | Traffic › Heavy / Standstill |
| Fog, steady rain | weather classifier | Bad weather › Fog / Slippery road |
| Standing water, ice, snow on the road (off: no road-surface model good enough to ship yet) | road-surface classifier | Bad weather › Flood / Icy road / Unplowed road |
| Cones placed in our lane, left, centre or right | hazard model + flat-road camera model | Blocked lane › Left / Center / Right |

In the dark, Pothole, Crash, Broken traffic light and Traffic are paused and the status line says so; see
[Safety](#safety).

Before it reports, the app reads the alerts Waze already shows (an accessibility service with no rights to tap,
`WazeWatcherService.kt`; `wazeomatic/waze_reader.py` over adb on the desktop). A hazard Waze already shows
close ahead is logged as a confirmation instead of being reported twice.

The class schema and the mapping live in [configs/classes.yaml](configs/classes.yaml) and
[wazeomatic/schema.py](wazeomatic/schema.py); the event JSON and Intent contract are in
[docs/pipeline-to-macro.md](docs/pipeline-to-macro.md).

## Numbers

Measured on the same 1,201 held-out images and the same five real clips; every run is in
[docs/model-research.md](docs/model-research.md).

| | sprint-1 model | v3 nano | v3 small | v4 nano (ships) |
| --- | --- | --- | --- | --- |
| Box AP50, all classes | 0.16 | 0.39 | 0.42 | 0.38 |
| Construction event recall | 0.55 | 0.85 | 0.89 | 0.85 |
| Overall event F1 | 0.66 | 0.82 | 0.85 | 0.80 |
| False reports on 12 min of real footage | 0 | 0 | 0 | see below |
| Model time per frame, desktop CPU, zoom on | 29 ms | 25 ms | 86 ms | 25 ms (same network) |

v4 is the v3 nano trained on with Lost and Found road obstacles as a seventh class, debris, for Hazard ›
Object. On these synthetic clips it is a little behind v3 on the classes they share; on real city driving
(the held-out Argoverse clips below) it finds 85 of 86 work zones against 81 for v3, with the same three false
reports, so it ships. On the 14.6 minutes of hazard-free drives of the current harness, run with and without
the camera simulation, v4 makes 6 reports and v3 4 ([model-research.md](docs/model-research.md#hazard-v4-debris-2026-11-14)).

The v3 models were trained on 45,855 images from seven sources: StarLine road-work frames, CMU ROADWork, Argoverse
2 front-camera logs with the 3D labels projected into the image, RDD2022 and three pothole sets. The v3 small is
one build flag away for a phone that can afford it (it has no debris class).

The second stage and the scene rules are measured separately, each on data it was not tuned on unless
[docs/waze-coverage.md](docs/waze-coverage.md) says so:

| Report | Measured on | Result |
| --- | --- | --- |
| Police | 163 held-out Argoverse 2 city clips (38 min), police cars checked by eye | 12 of 13 police clips reported; no false Police report in the 150 clips without police (the earlier two-model pair: 7 of 13). With the standing-still check (Waze's Police is for a police car that stands): all 11 clips with a standing police car that the classifier finds, the one driving police car held back, still none false |
| Police, Crash | 14.6 min of dashcam drives | 0 false reports (one correct Police report: a parked police car in the work-zone log) |
| Construction | 163 held-out Argoverse 2 city clips scored against their 3D cone, drum and flagger labels | recall 0.99, precision 0.97 (two of the three false reports are, on review, work zones the labels call bollards) |
| Object on the road | Lost and Found val frames (120 with a small obstacle, 120 without) | recall 0.55, precision 0.89; no report on the 163 held-out Argoverse clips |
| Blocked lane | 100 Argoverse 2 logs scored against their 3D cone and drum labels | precision 0.77, recall 0.77, side right on 80 % of hits; no false report on 109 logs never used for tuning |
| Animal, Pothole, Object, Broken traffic light, Crash, Traffic | the same 163 held-out clips (38 min of city driving) | no report |
| Traffic (speed estimate under the rules) | 163 held-out Argoverse 2 clips with the car's true speed, chained into 150 s and 75 s windows; 22 UK dashcam drives with their GPS speed | Heavy: 0 of 500 free-flowing windows, 264 of 500 slow ones; Standstill: 128 of 500 windows of real stops with a vehicle ahead held on every frame, 9 of 500 with the vehicles the clips show (`tools/eval_ego_argoverse.py --windows 500`; the earlier replay that set the thresholds: 1 of 462, 215 of 459, 499 of 500). On the 22 UK drives a car above 6 m/s reads stopped on 41 % of frames at 10 fps (51 % on dual carriageways); `--ego-textured` takes that to 7 % but adds a false Crash and loses a true Police report (it also finds one more true Police report on the police logs sped up 2x and 3x), so it is off ([waze-coverage.md](docs/waze-coverage.md#traffic-what-the-camera-can-tell-about-our-own-speed)) |
| Pothole, Animal | one real dashcam clip each (UK street with shallow potholes; roe deer crossing a snowy road) | both missed, nothing false reported: the gaps are in the training data ([waze-coverage.md](docs/waze-coverage.md#pothole-on-a-real-dashcam)) |
| Fog / Slippery road | 2,425 held-out BDD100K frames, one frame at a time | fog threshold met on no clear frame, rain threshold on 1.5 % of clear and 70 % of rainy frames |

## Desktop simulator

The [Quick start](#quick-start) runs the whole pipeline with the stock COCO detector alone (`--no-hazard`). With
the hazard model built (see [Training](#training)), drop the `--no-hazard`, as for the demo at the top. Useful
flags:

| Flag | Meaning |
| --- | --- |
| `--sink adb` | Fire the broadcast on a connected phone or emulator. It carries `dry_run=true` unless `--adb-live` is given |
| `--sink tcp:<ip>:8765` | Feed events to the phone app over the network (the Raspberry Pi path); host `gateway` is the phone on its own hotspot, `--tcp-token` the app's TCP token |
| `--camera-sim` | Degrade frames to phone-camera quality before inference |
| `--hazard-model models/hazard_yolo11s_v3.onnx` | Run the bigger model |
| `--ensemble-model <onnx>` | Fuse another hazard model (Weighted Boxes Fusion, parallel threads) |
| `--no-zoom`, `--no-auto-hood`, `--track-iou 0.3` | Turn the zoom pass or learnt hood zone off, turn spatial tracking on |
| `--no-light-guard` | Report in the dark too (by default Pothole, Crash, Broken traffic light and Traffic are held back while it is dark) |
| `0 --camera` | Read a webcam (`tools/camera/start_obs_camera.ps1` turns a clip into one); `/dev/video0 --camera` a USB camera on Linux |
| `--picamera` | Read the Raspberry Pi camera module ([raspberry-pi.md](docs/raspberry-pi.md)) |

All of them, and the event harness, are described in [docs/simulation.md](docs/simulation.md).

## Phone

```powershell
cd android/detector
.\gradlew.bat assembleDebug                            # bundles the hazard, COCO and classifier models from models/
adb install -r app\build\outputs\apk\debug\app-debug.apk
```

![The detector in landscape, running a US work zone clip in dry run](docs/images/phone_landscape.jpg)

The main screen in landscape, the car-mount layout, on the test phone (OnePlus Nord N10) with a US work zone clip in
dry run. The analysed picture is on the left: hazard model boxes in orange (here a cone), police cars in blue, other
objects in teal. The right column holds the last report and the Status card, which puts problems first in amber,
then what the run is doing (the clip, the counts). The source and the clip sit above them, the column scrolls, and
Start / Stop stays at the bottom. [android/detector/README.md](android/detector/README.md#using-the-app) describes
each part.

Mount the phone like a dashcam and start the detector. Then install MacroDroid, follow
[android_setup/macro_setup_guide.md](android_setup/macro_setup_guide.md), and add the Intent Received trigger and the
`DRY_RUN` variable from [docs/pipeline-to-macro.md](docs/pipeline-to-macro.md). Keep `DRY_RUN` on until you have
watched the macro go through every type in Mock Waze (`tools/macro_selftest.py --check-mock`) and open and close
Waze's report menu a few times. A dry run never opens real Waze's confirm sheet, which sends by itself. For a
drive, use a release build (`.\gradlew.bat assembleRelease -PdebugSignedRelease`) and follow [docs/dry-run-drive.md](docs/dry-run-drive.md):
settings, the parked rehearsal, what to record, and how to read the drive log afterwards. No drive has been done
yet.

Build flags: `-PhazardModel=hazard_yolo11s_v3.onnx` swaps the model, `-PhazardModel2=hazard_yolo11s_v3.onnx` fuses a
second one on the device. Runtime settings (thresholds, zoom, hood zone, ensemble) are launch extras and are listed
in [android/detector/README.md](android/detector/README.md).

## Emulator suite

A Pixel 9 Pro profile (API 35, `google_apis` x86_64) with a mock Waze that copies the 2024 report flow tile for tile
and logs every tap. The real app refuses to sign in on emulators (Play Integrity), so the mock is the emulator target.

```powershell
powershell tools\emulator\create_avd.ps1               # once
python tools/emulator/run_e2e.py --install --video-seconds 60
```

Boots the emulator, installs both apps, rehearses the macro's taps, replays a clip through the detector and checks
that every mock report traces back to a detector event: 29 checks. A check that could not run is a SKIP, and a
run with a SKIP is INCOMPLETE rather than green. The default clip is a drive without hazards, so Stage B can
end with no event to compare; setup, environment variables, the work-zone clip and the option that requires a
real hazard class to cross the broadcast are in [tools/emulator/README.md](tools/emulator/README.md).

## Training

```powershell
pip install -r requirements.txt -r requirements-train.txt -c constraints.txt   # plus a CUDA build of torch to train
$env:WAZEOMATIC_DATASETS = "D:\datasets"               # where 40 GB of data may live; default <repo>/datasets
python tools/fetch_datasets.py --list                  # sources, sizes, licences, what is on disk
python tools/fetch_datasets.py                         # the six archive-based sources (about 17 GB)
python tools/fetch_rdd2022_potholes.py                 # RDD2022 potholes
python tools/fetch_argoverse_hazards.py --stage annotations
python tools/fetch_argoverse_hazards.py --stage images --logs 100 --every 4
python tools/argoverse_to_yolo.py --check 6            # project the 3D cuboids, render a few frames to look at
python tools/prepare_datasets.py --tile 1024 --tile-sources starline roadwork argoverse --tile-size roadwork=1080 --tile-size argoverse=1280
python tools/train.py --name hazard_v3n                # yolo11n, 640 px, 40 epochs
python tools/export_onnx.py --weights runs/train/hazard_v3n/weights/best.pt --name hazard_yolo11n_v3 --ship
python tools/eval_events.py --limit 120 --zoom-crop --sweep
```

`prepare_datasets.py` stops if a source is missing rather than quietly building a smaller set. `--ship` is what
makes an export the model the pipeline and the phone build load; without it only `models/<name>.onnx` is
written. Sources, licences and sizes are tabulated in [docs/model-research.md](docs/model-research.md) and
[NOTICE.md](NOTICE.md). Put the merged dataset on an SSD: from a hard disk the data loader starves the GPU.

## Safety

- **Dry run by default, on every sender.** With the macro's `DRY_RUN` variable on, the macro closes Waze's report
  menu before any tile, since a tile opens the confirm sheet, which sends by itself. The phone app and the desktop
  adb sink both send `dry_run=true` unless told otherwise, and either switch alone is enough to stop a live
  report. The mock Waze exists so that the whole loop can be tested without the real app.
- **Nothing leaves the phone.** Inference, the report manager and the broadcast are local. There is no account,
  no server and no telemetry in this repository.
- **Reports are rate limited twice, by the same rule.** One report a minute in the report manager, and the
  macro's own one-per-minute guard behind it.
- **A run that dies says so.** A dead camera, a decoder error or a missing model ends the run with an error and
  a non-zero exit instead of looking like quiet road. On the phone the status line shows a stalled pipeline and
  a battery restriction.
- **Paused in the dark where night is not trusted.** On dashcam stills from the same cameras the pothole class
  fires on lane paint and drain grates in the headlights five times as often on clear nights as on clear days, and
  Crash, Broken traffic light and Traffic have never been measured at night. While the picture is dark those
  four are held back, counted as `dark`, and the status line says "Dark: pothole, crash, signal, traffic reports
  paused" (`light_guard`, `--no-light-guard`). Construction, Object, Police
  and Animal fire no more often at night, in rain or in fog than in daylight on the same stills
  ([docs/waze-coverage.md](docs/waze-coverage.md#night-and-bad-weather)). Night and rain are measured frame by
  frame, not on video, and the pin lands where the phone is when the sheet sends, not where the hazard was.
  Both are spelled out in [docs/responsible-use.md](docs/responsible-use.md).
- **What is not handled yet.** The report manager has no notion of place: a cone in a parking garage is still a
  cone. That, and a real drive with the phone, lead the plan in [docs/sprint2.md](docs/sprint2.md).

## Layout

| Path | Contents |
| --- | --- |
| `wazeomatic/` | Desktop pipeline: schema, ONNX detectors, box fusion, hood estimator, report manager, video runner |
| `android/detector/` | Phone app: CameraX, video or TCP source; the same pipeline in Kotlin; broadcast sender |
| `android/mockwaze/` | Mock Waze with the 2024 report flow and an auto-macro service, for tests only |
| `tools/` | Dataset fetchers and builder, training, ONNX export and quantisation, benchmarks, event-level evaluation, macro self-test, drive log report |
| `tools/pi/` | systemd unit and environment file for the Raspberry Pi camera |
| `tools/emulator/` | Pixel 9 Pro emulator scripts and the end-to-end suite |
| `configs/` | Class schema and the mapping to Waze report types |
| `android_setup/` | MacroDroid macro guide |
| `models/`, `assets/videos/` | Exported models and test clips, not committed (see their READMEs) |
| `tests/` | Python unit tests; the Android tests live under each app |
| `docs/` | Architecture, model research, Waze coverage, pipeline-to-macro contract, simulation, Raspberry Pi, the dry-run drive runbook, sprint status, user stories |

## Development

```powershell
pip install -r requirements.txt -c constraints.txt
python -m pytest -q tests                                          # 279 tests
python -m unittest discover -s tools/emulator -p "test_*.py"       # 49 tests of the suite's own logic
cd android/detector; .\gradlew.bat testDebugUnitTest               # 246 tests, the Kotlin twins of the Python ones
```

The same three run in CI on every push ([.github/workflows/ci.yml](.github/workflows/ci.yml)), on Linux and
Windows, together with a debug build of both apps. The emulator suite above is the integration test and runs
on a developer machine. Everything a model decision rests on is a run folder under
`runs/eval/` with a `results.md`, and `tools/summarize_evals.py` tabulates them.

## Documentation

| Doc | Topic |
| --- | --- |
| [architecture.md](docs/architecture.md) | Components, data flow, phone vs Pi deployment, safety design |
| [model-research.md](docs/model-research.md) | Models, datasets and licences, class schema, every measured result |
| [waze-coverage.md](docs/waze-coverage.md) | Every Waze report type: what fires it, its thresholds, how well it is measured |
| [pipeline-to-macro.md](docs/pipeline-to-macro.md) | Event JSON, Intent contract, MacroDroid setup, fallbacks, loss accounting, drive log |
| [simulation.md](docs/simulation.md) | Desktop simulator flags, emulator suite, dry-run testing |
| [dry-run-drive.md](docs/dry-run-drive.md) | Runbook for the dry-run drive: before, during and after, and how to fill in the sprint 2 items |
| [raspberry-pi.md](docs/raspberry-pi.md) | The Pi camera path: hardware, install, models, hotspot, token, systemd service (not yet run on a Pi) |
| [sprint1.md](docs/sprint1.md) | Sprint 1 goals and what was delivered |
| [sprint2.md](docs/sprint2.md) | Sprint 2 goal, backlog with acceptance criteria, risks |
| [sprint-summary.md](docs/sprint-summary.md) | One page: what works end to end, what is in progress, what needs hardware, owners |
| [responsible-use.md](docs/responsible-use.md) | Dry-run rules, the Waze terms, what a wrong report costs, known limits |
| [waze-feed.md](docs/waze-feed.md) | Why the Waze live-map feed and Waze's logcat are not used to see what Waze already shows |
| [macro guide](android_setup/macro_setup_guide.md) | The MacroDroid macro, its trigger contract and the self-test |
| [NOTICE.md](NOTICE.md) | Third-party software, dataset licences, why no weights are distributed |
| [user-stories.md](docs/user-stories.md) | User stories with story points |

## License

The source code is under the [MIT licence](LICENSE). Models trained with it, the datasets and the tools it
builds on keep their own terms, some of them non-commercial or copyleft: see [NOTICE.md](NOTICE.md).

<p align="right"><a href="#top">Back to top</a></p>
