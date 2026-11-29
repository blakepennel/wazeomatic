# Dry-run drive

This is the procedure for item 4 of [sprint2.md](sprint2.md#must-have): one drive of 20 minutes or more, in
daylight, past at least one real work zone, with the detector and the MacroDroid macro running next to real Waze
in dry-run mode. The same drive gives the data for items 5 (report offset), 9 (loss accounting), 15 (Waze
reader), 16 (camera geometry) and 17 (police and crash); the last part of this page says how each of them is
read off the drive.

Nothing is reported to Waze. Two switches each stop a live report, and both stay on for the whole drive: the
detector's `dry_run` setting and the macro's `DRY_RUN` variable
([pipeline-to-macro.md](pipeline-to-macro.md#dry_run-semantics)). In a dry run the macro opens Waze's report
menu and closes it again before any tile, because in Waze a tile opens the confirm sheet and the sheet sends a
report by itself a few seconds later. So no confirm sheet opens on this drive; if one does, the passenger taps
Cancel at once. The tiles and their timing are rehearsed on Mock Waze before the drive (step 7).

Commands are PowerShell, run from the repository root, with `adb` on the PATH and the phone connected over USB
with USB debugging allowed; `python` is the project's venv. The examples use the folder `runs\drive\2026-12-05`
and the drive log `drive_20261205_101500.jsonl`; use the drive's own date and file names. `runs/` is git-ignored.

## Roles and kit

- **Driver**: drives and does not touch the phone.
- **Passenger**: does everything on this page, writes the notes, and cancels a confirm sheet by hand if one ever
  opens.
- The Pixel 9 Pro with Waze, MacroDroid and the macro, in a windscreen mount in landscape, on a charging cable.
- A laptop with this repository, the models in `models/` (they are not in git, see
  [models/README.md](../models/README.md)), the Android SDK platform tools and a USB cable to the phone. It stays
  connected during the drive to record the app's log.
- A second forward camera (a dashcam or a second phone) that films the road for the whole drive. The app keeps no
  frames, so this footage is the only way to check events by eye afterwards (items 6 and 17).
- A route of 20 minutes or more past at least one work zone, chosen beforehand.

The screen recording shows the map and so where the team drove, and the second camera shows other road users.
Keep both, and the app's log, in the drive folder; none of it is committed or posted. The results go into the
docs as tables and numbers.

## Before the drive

### 1. Build and install the release build

Drive with a release build: a debug build runs the app's own code much slower on the phone. The build copies the
models from `models/` into the app, so check first that the preferred files are there:

```powershell
Test-Path models\hazard_yolo11n_dyn.qdq.onnx, models\coco_yolo11n_dyn.qat.qdq.onnx, models\vehicle_cls.onnx, models\weather_cls.onnx
cd android\detector
.\gradlew.bat assembleRelease -PdebugSignedRelease
adb install -r -g app\build\outputs\apk\release\app-release.apk
cd ..\..
```

| In `models/` | Bundled as | When it is missing |
|---|---|---|
| `hazard_yolo11n_dyn.qdq.onnx` (int8) | `hazard.onnx` | the float `hazard_yolo11n_dyn.onnx` is used, else `hazard_yolo11n.onnx` |
| `coco_yolo11n_dyn.qat.qdq.onnx` (int8) | `coco.onnx` | the float `coco_yolo11n_dyn.onnx` is used, else `coco_yolo11n.onnx` |
| `vehicle_cls.onnx` + `vehicle_cls.labels.txt` | police, ambulance and fire classifier | no Police and no Crash reports |
| `weather_cls.onnx` + `weather_cls.labels.txt` | weather classifier | no weather reports |
| `surface_cls.onnx` + `surface_cls.labels.txt` | road-surface classifier | none ships yet: "surface missing" is expected |

The Gradle log names any optional model it left out (`syncModels: ... is left out`). The build needs `JAVA_HOME`
and the SDK ([android/detector/README.md](../android/detector/README.md#build)). `-PdebugSignedRelease` signs with
the local debug key, so the release build installs over a debug build made on the same PC. If `adb install`
refuses because the installed app was signed on another PC, pull its drive logs first
([Pull the drive logs](#pull-the-drive-logs)): uninstalling deletes the app's files folder and the logs in it.

Open the app. Before Start, the Status card under the picture lists what the build carries under **Models and
setup** (an amber `model missing` when the build has no detector):

```
models: hazard, coco, vehicle, weather  ·  surface missing  ·  battery: unrestricted
```

### 2. Permissions and battery

- `adb install -g` grants camera, notifications and location. Without it, Start asks for camera and
  notifications, and for location when **Use GPS speed** is on. Keep the phone's Location on; Waze needs it too.
- Set the battery usage of both Wazeomatic and MacroDroid to Unrestricted. While Wazeomatic's is not, the app
  shows "Battery is restricted: set it to Unrestricted so detection keeps running behind Waze" with a **Fix**
  button; the Status card says `battery: unrestricted` once it is.
- MacroDroid's accessibility service must be on for its taps
  ([pipeline-to-macro.md](pipeline-to-macro.md#macrodroid-setup)).

### 3. The Waze reader

Turn on Settings > Accessibility > "Wazeomatic Waze reader". Until it is on, the app shows "Waze reader is off:
turn on "Wazeomatic Waze reader" in Accessibility to skip alerts Waze already has" with an **Open** button. If
Android shows the switch as a restricted setting, open App info for Wazeomatic, choose "Allow restricted settings"
in its menu and try again. The reader reads the window content of Waze only and never taps
([android/detector/README.md](../android/detector/README.md#waze-reader-read-only)). During a run it also takes a
screenshot every `waze_pins_s` (3 s) while Waze is in front, to find the report pins on the map; a screenshot holds
the whole screen, notifications included, and is dropped after the search. Its setting, `waze_reader`, is
on by default; an alert counts for 1200 m (`waze_skip_m`) and 120 s (`waze_skip_s`).

The pin finder is tested in landscape on drawn pins only. With the phone in its mount in landscape and a report
pin in view on the Waze map, start a run and check the log for a `WAZE_SHOT` line with `w` larger than `h` and
that pin in its `pins` list:

```powershell
adb logcat -d -s WazeomaticWaze | Select-String 'WAZE_SHOT' | Select-Object -Last 3
```

### 4. Camera geometry (item 16)

The blocked-lane rule turns a cone's place in the picture into a distance and a lane with a flat-road camera
model. It needs three numbers for the phone in its mount, `camera_geometry` =
`<field of view>,<height>,<horizon>`: the horizontal field of view in degrees, the mount height in metres, and the
horizon row as a fraction of the picture height from the top. The default `70,1.3,0.5` is not a measurement of
this phone.

- **Field of view.** Start the app with the camera source and hold the phone level and square to a wall, at a
  measured distance D from the lens. Mark where the left and right edges of the app's picture fall on the wall and
  measure the width W between the marks: field of view = 2 · atan(W / 2D). For example, D = 1.00 m and W = 1.40 m
  give 70°. Use the app's own picture: it analyses a 1280x720 frame, and the camera app crops differently.
- **Mount height.** With the phone in the mount, measure from the road surface to the lens.
- **Horizon row.** Park on a straight, level road with the detector running and take a screenshot:

  ```powershell
  New-Item -ItemType Directory -Force runs\drive\2026-12-05 | Out-Null
  adb shell screencap -p /sdcard/Download/horizon.png
  adb pull /sdcard/Download/horizon.png runs\drive\2026-12-05\
  ```

  In the screenshot, take the top and bottom edge of the picture and the row where the road's edges meet:
  horizon = (horizon row − top) / (bottom − top). A level camera puts it near 0.5; tilted down, it is below 0.5.

Write the three values in the item 16 table below and set them in step 5. The Settings screen has them under
Scene > Camera geometry, as sliders from 40° to 120°, 0.5 m to 3 m and 30 % to 70 %.

Check too that the picture is upright with the phone in the mount. `orientation` stays `auto`, which follows the
accelerometer; if the picture is upside down or turns over on bumps, set `landscape` or `landscape_reverse` in
step 5.

### 5. Settings

One command sets the drive's settings and puts every other one back to its default. It passes no `source`, so it
does not start the detector:

```powershell
adb shell am start -n com.wazeomatic.detector/.MainActivity --ez reset_settings true --ez dry_run true --ez use_gps_speed true --es camera_geometry 70,1.30,0.50
```

Put the measured geometry in place of `70,1.30,0.50`, and add `--es orientation landscape` (or
`landscape_reverse`) only if step 4 needed it. What the drive runs with:

| Setting (key) | Value | Why |
|---|---|---|
| Dry run (`dry_run`) | on (default) | every broadcast carries `dry_run=true`. The main screen shows an amber **Dry run** button; a red **LIVE** means dry run is off, and the drive does not start like that |
| Use GPS speed (`use_gps_speed`) | on (default off) | the speed and distance for item 5. Without GPS the camera's own speed estimate covered 15 % of a test clip ([sprint2.md](sprint2.md#what-the-report-offset-is-made-of)) |
| Camera geometry (`camera_geometry`) | measured in step 4 | item 16 |
| Skip what Waze already shows (`waze_reader`) | on (default) | item 15 |
| Pause in the dark (`light_guard`) | on (default) | a daylight drive should count nothing as `dark`; a count there means the guard fired |
| TCP listener (`tcp`) | off (default) | no Pi on this drive |
| Receiving app (`target_package`) | empty (default) | any app that listens gets the broadcast. Set `com.arlosoft.macrodroid` (`--es target_package com.arlosoft.macrodroid`) only if step 7 shows MacroDroid needs it |
| Phone mount (`orientation`) | `auto` (default) | see step 4 |

Everything else stays at its default: at most 6 frames a second, 3 hits in 10 frames (Police 2), 60 s per hazard
type and 60 s between any two reports, the zoom pass on. The full list is in
[android/detector/README.md](../android/detector/README.md#install-and-launch). Do not change a setting during the
drive: a change restarts the detector and starts a new drive log.

### 6. The macro in dry-run mode

The macro is set up as in [android_setup/macro_setup_guide.md](../android_setup/macro_setup_guide.md): the Intent
Received trigger on `com.wazeomatic.HAZARD_DETECTED`, `dry_run` saved into `dry_run_extra`, the global boolean
`DRY_RUN`, and the dry-run branch, which on Waze closes the report menu before any tile (on Mock Waze it goes on
to the confirm sheet and cancels). For the drive,
`DRY_RUN` is `true` in MacroDroid's variables, and the macro keeps its constraints (Waze in the foreground, one
report a minute). Write down the versions of Waze and MacroDroid.

### 7. Parked rehearsal

First on Mock Waze, which files nothing: install it next to Waze ([android/mockwaze](../android/mockwaze/README.md)),
import [android_setup/wazeomatic_mock.macro](../android_setup/wazeomatic_mock.macro) into MacroDroid
([macro guide](../android_setup/macro_setup_guide.md#ready-macro-for-mock-waze)), turn the drive macro off and the
mock macro on, and run

```powershell
python tools/macro_selftest.py --check-mock
```

It sends all 20 types with `dry_run=true`, one every 12 s (`--pause`), and reads the mock's log after each: every
run must reach the right confirm sheet and be cancelled, with nothing sent. It also prints how long each step took
(`broadcast to menu`, `menu to sheet`, `sheet to cancel`); keep the output for item 5. Then turn the mock macro off
again. Left on, it would pull the mock in front of Waze during the drive.

Then on Waze: with the car parked, the phone in the mount, Waze in the state it will be in on the drive (navigating
to the drive's destination, so that the screen looks the same) and the drive macro on:

```powershell
python tools/macro_selftest.py --only HAZARD_ON_ROAD_CONSTRUCTION HAZARD_ON_ROAD_POTHOLE POLICE CRASH BLOCKED_LANE_RIGHT
```

Each run must open the report menu and close it again, and tap nothing else. If a confirm sheet opens, tap Cancel
at once and do not drive with this macro. If nothing happens, try again with `--package com.arlosoft.macrodroid`;
if that works, the drive needs `target_package` set (step 5). Without `--only` it goes through all 20 types,
which is item 14.

The chain from the detector to the macro can be rehearsed with a clip. A release build has no test hook, so feed
it a clip with a work zone, for example `assets/videos/uk_dashcam_006_1080p.mp4` (cones on the verge at about
1:16):

```powershell
adb push assets\videos\uk_dashcam_006_1080p.mp4 /sdcard/Android/data/com.wazeomatic.detector/files/uk006.mp4
adb shell am start -n com.wazeomatic.detector/.MainActivity --es source video --es video uk006.mp4
```

Switch to Waze at once and wait, up to about a minute, for the macro's Construction run (the report menu opening
and closing). Then stop the detector and
put the drive's settings back, which also sets the source back to the camera:

```powershell
adb shell am start -n com.wazeomatic.detector/.MainActivity --ez stop true
adb shell am start -n com.wazeomatic.detector/.MainActivity --ez reset_settings true --ez dry_run true --ez use_gps_speed true --es camera_geometry 70,1.30,0.50
```

### 8. Just before driving off

1. On the laptop, start recording the app's log into the drive folder and leave it running:

   ```powershell
   cmd /c "adb logcat -v time -s Wazeomatic WazeomaticEvent WazeomaticWaze WazeomaticVehicle WazeomaticPerf > runs\drive\2026-12-05\logcat.txt"
   ```

   The drive log on the phone does not need it, but the Waze reader's lines (`WAZE_ALERT`, `WAZE_UNKNOWN`,
   `CONFIRMED`, item 15) and the per-frame times (`WazeomaticPerf`, useful for item 3) only go to this log.
   Without a laptop in the car, set the phone's log buffer to 16 MB (Developer options > Logger buffer sizes) and
   save it straight after the drive with the same command and `-d` added after `logcat`; by then the oldest lines
   may be gone.
2. Start the second camera. Film the phone's status bar clock with it while the minute changes: that frame is
   hh:mm:00 on the phone's clock, and it lines the footage up with the drive log.
3. Start the phone's screen recording (Quick Settings > Screen record, the entire screen, no audio) and let it run
   past a change of the minute in the status bar clock as well. "Show touches" marks a person's touches; the
   macro's taps come through its accessibility service and may not be drawn.
4. In the detector, press Start and check:
   - the state pill reads RUNNING and the frame rate pill shows close to 6 fps;
   - the Status card has no amber line (`gps speed: no location permission`, `portrait frames`, `stalled`, a
     `send error` in the counts), and
     **Show all** under Models and setup shows `hazard: ... 7 cls`, `gps speed` and `battery: unrestricted`;
   - the laptop's log shows `drive log: .../files/drive_<yyyyMMdd_HHmmss>.jsonl`. Write the name down.
5. Switch to Waze, set the destination, and leave Waze in front for the whole drive.

## During the drive

The phone stays in Waze, and nobody touches it except to cancel a confirm sheet, should one open. The macro
only acts while Waze is in front: a notification shade pulled down, or another app opened, when a broadcast
arrives sends its taps to the wrong place.

### What the passenger writes down

With the phone's clock time (the minute is enough; the recording has the seconds):

- every real hazard passed: a work zone (where it starts and ends), a pothole, a police car (standing or moving),
  a crash, a car stopped on the shoulder (reported only with `shoulder_cars` on; each one noted is footage the
  rule needs), and which lane any cones stand in;
- every macro run seen on the screen (the report menu opening and closing again);
- anything else: a call, a Waze pop-up, a stall, the phone getting hot, a hand on the phone.

### What the status line shows

The status line shows on the Status card of the detector's main screen, so it is only visible with the detector
in front: look at it at the start, at the end, and when something seems wrong. Switching to the detector for a
few seconds right after a macro run is safe, because for 60 s after a broadcast nothing else is broadcast. The
service posts its parts in the order below. The whole line is not logged; logcat gets some parts worded a little
differently, for example the `models:` line, the battery and GPS speed lines, the stalls, the light guard, and at
the stop the counts in `drive log closed (...)`. The card sorts the parts: the amber ones first, then what the run
is doing (the clip, light, Waze, counts and scene parts), one a line, then the models, speed and battery under
**Models and setup**, two lines until **Show all**.

| Part | Example | Meaning |
|---|---|---|
| models | `hazard: ... 7 cls xnnpack`, `coco: ...`, `auto hood`, `zoom crop ... (coco not zoomed)`, `vehicle: ...`, `weather: ...`, `surface: missing`, `scene traffic,crash,lanes,signals,weather` | what loaded; `surface: missing` is expected |
| speed | `gps speed` | the GPS speed is in use; amber `gps speed: no location permission` when it is not |
| frames | `portrait frames 720x1280 (model is trained on landscape)` | the phone stands upright: fix the mount or `orientation` |
| stall | `stalled 12s` | no frame for that long; it shows after 5 s without one |
| light | `Dark: pothole, crash, signal, traffic reports paused` | the light guard holds those four types back |
| Waze | `Waze ahead: Police 483 m` | alerts the Waze reader sees on the Waze screen |
| counts | `qualified 5 = broadcast 3 (dry run) + held back 2 (cooldown 1, on Waze 1)` | see below; until the first hazard qualifies the card says `nothing qualified yet`, and only reasons with a count are listed; amber once a `send error` is counted |
| scene | `ego moving` | our own motion (`stationary`, `slow`, `moving`) and any scene label active on the last frame |
| battery | `battery: unrestricted` | amber `battery: restricted` means Android may stop the app behind Waze |

The notification shows less: `source: camera (dry run)`, then the stall, dark and battery notes when there are any,
and a **Stop** button. While the run cannot detect (the camera refused or failing, no model, a clip that cannot be
read) its title reads "Wazeomatic is not detecting" instead of "Wazeomatic is watching the road", and the text
starts with the reason, for example `camera permission missing`.

### What the counts mean

A hazard **qualifies** when it has been seen in 3 of the last 10 frames (Police: 2) above its confidence floor
and its own per-type cooldown of 60 s is over. Each qualified hazard ends as exactly one of the following, and
the drive log gets one line for it ([pipeline-to-macro.md](pipeline-to-macro.md#loss-accounting)):

| Count | Meaning | On this drive |
|---|---|---|
| broadcast (dry run) | the intent went out with `dry_run=true`, and the macro should now open Waze's report menu and close it again. The app cannot see whether it did: a broadcast MacroDroid never got, or one the macro skipped (Waze not in front, its own one-a-minute guard), still counts here | each one should match a macro run in the recording |
| held back: cooldown | another hazard was broadcast less than 60 s before (the macro's one-a-minute limit); counted once per type per minute. If the hazard is still in view when the minute is over it is broadcast then, and the report marks that broadcast "late" | expected in a work zone |
| held back: on Waze | the Waze reader saw the same report on the Waze screen within 1200 m and 120 s; the drive log line carries the Waze alert | item 15 needs at least one |
| held back: send error | the broadcast call failed | should be 0 |
| held back: dark | the light guard held back one of its four types | should be 0 in daylight |

Not counted at all: a repeat of the same type inside its own 60 s cooldown (it never qualifies), and anything
seen in fewer than 3 of 10 frames. Scene reports (traffic, weather, crash, blocked lane, dark signal) have longer
per-type cooldowns, up to 900 s for heavy traffic.

### If something goes wrong

- **A confirm sheet opens.** The macro tapped a tile, so its dry-run branch is wrong. The passenger taps Cancel at
  once, never Report, notes the time and turns the macro off in MacroDroid for the rest of the drive.
- **`stalled` stays for more than a minute, or the app has stopped.** At the next safe moment, press Stop and then
  Start. That starts a new drive log; the report reads them all.
- **The app was killed.** Its drive log has no summary line. The report says "summary line: missing (run did not
  stop cleanly)" and still lists every event.
- **A call or a pop-up covers Waze.** Note the time: a broadcast in that time counts as broadcast with no macro run.

## After the drive

Parked, before anything else:

1. Switch to the detector, take a screenshot of the main screen (it has the final counts), then press **Stop**.
   Stop writes the drive log's summary line (`"ended":"stopped"`), and the laptop's log gets
   `drive log closed (stopped): qualified ...`.
2. Stop the screen recording, the second camera and, a few seconds later, the log capture (Ctrl+C).
3. Copy the screen recording off the phone into the drive folder, and the second
   camera's footage as `front.mp4`.

### Pull the drive logs

The drive logs are in the app's files folder, `/sdcard/Android/data/com.wazeomatic.detector/files/`: one
`drive_<yyyyMMdd_HHmmss>.jsonl` per press of Start (with `_2`, `_3` when two started in the same second), next to
`events.jsonl`. `adb pull` does not expand wildcards on the phone, so pull the files by name:

```powershell
$dir = "/sdcard/Android/data/com.wazeomatic.detector/files"
$out = "runs\drive\2026-12-05"
foreach ($f in (adb shell ls $dir)) {
    $f = $f.Trim()
    if ($f -like "drive_*.jsonl" -or $f -eq "events.jsonl") { adb pull "$dir/$f" $out }
}
```

`adb pull $dir $out` takes the whole folder instead, clips included. Pull before any reinstall: uninstalling the
app deletes the folder.

With the Waze reader on, a line held back for `waze` keeps the text of the Waze alert card. From Waze's alert
panel that is the type, distance, sub-type and age only; a card read by its place on the screen can still name a
street or a place: read a drive log before sharing it outside the team.

### The report

Pass the drive's own files (the name written down at the start, and any restarts after it), not the rehearsal's:

```powershell
python tools/drive_report.py runs\drive\2026-12-05\drive_20261205_101500.jsonl --json runs\drive\2026-12-05\report.json
```

A folder in place of a file reads all of its `drive_*.jsonl`. The output has one line per qualified hazard, then
the totals. An invented example:

```
drive_20261205_101500.jsonl: source camera, started 2026-12-05 10:15:00, dry run, gps speed, Waze reader
time      hazard type                  seen s  km/h  speed  travelled m  outcome
10:17:00  HAZARD_ON_ROAD_CONSTRUCTION  0.50    43.2  gps    6.0          broadcast
10:17:16  POLICE                       0.33    36.0  gps    3.3          held back: cooldown
qualified 2 = broadcast 1 + held back 1 (cooldown 1, on Waze 0, send error 0, dark 0)
summary line: agrees
first sighting to broadcast: median 0.5 s, max 0.5 s
speed known for 2 of 2 events, distance for 2
run: 7012 frames, 1201.7 s of frame time, speed known 1150.2 s (96 %), 18234.1 m driven while known, ended stopped
```

- `time` is the event's clock time, shown in the laptop's time zone.
- `seen s` is the time from first sighting to the event (`since_first_seen_s`).
- `km/h` and `speed` are our speed at the event and where it came from (`gps`, or `camera` for the road fit).
- `travelled m` is the distance driven from first sighting to the event; `-` when the speed was unknown.
- `outcome` is as in the counts table. A broadcast that a cooldown delayed has the note "late, held at ...".

The exit code is 1 when the event lines and the summary line disagree, or when the counts line says
"DOES NOT ADD UP" (an event line whose outcome is neither broadcast nor held back, or held back for a missing or
unknown reason; each one is listed below it). `report.json` has the same rows and
totals. Each event's exact time (`ts`, Unix seconds to the millisecond), label and confidence are in the drive log
itself:

```powershell
Get-Content runs\drive\2026-12-05\drive_20261205_101500.jsonl | ConvertFrom-Json | Where-Object record -eq event | ForEach-Object { "{0}  {1}  {2}  {3}" -f [DateTimeOffset]::FromUnixTimeMilliseconds([long]($_.event.ts * 1000)).ToLocalTime().ToString("HH:mm:ss.fff"), $_.event.hazard_type, $_.outcome, $_.event.confidence }
```

## Filling in the backlog items

Write the results into a dated section at the end of this page ("Drive 2026-12-05") with the tables below, and
update the rows in [sprint2.md](sprint2.md#backlog). The raw files stay in the drive folder.

### Item 4: dry-run drive

Done when the drive lasted 20 minutes or more (the `run:` lines of the report add up to 1200 s of frame time or
more), it passed a real work zone (the passenger's notes), the recording is kept,
and every row of the report is explained:

| Time | Hazard type | Outcome | Macro run in the recording (time the report menu opened) | Real? (notes, second camera) | If no macro run: why |
|---|---|---|---|---|---|

A broadcast with no macro run needs a reason from the recording or the notes: Waze not in front, the macro's own
one-a-minute guard, MacroDroid not running, or the broadcast not delivered. A held-back row is explained by its
reason. A macro run with no row in the report would be a fault (another sender, or a tap by hand): note it too.

### Item 5: report offset

Line the recording up with the phone's clock at the frame where the status bar clock changes its minute: that
frame is hh:mm:00. Then, for each broadcast:

| Time | Hazard type | First sighting to event, s (`seen s`) | Event to confirm sheet, s (recording to the menu, plus the mock's menu to sheet) | Speed, km/h | First sighting to event, m (`travelled m`) | Event to sheet, m (speed × time) | First sighting to sheet, m |
|---|---|---|---|---|---|---|---|

The event's time is its `ts`; the report menu's time is the first frame of the recording that shows the menu. A
dry run stops there, so add the median `menu to sheet` of the mock rehearsal (step 7) for the tile tap it leaves
out. The last part, from the sheet to the pin, cannot be measured on a dry run because no sheet opens: Waze pins a
report where the phone is when the sheet sends, a few seconds later in a live run, so add it as an estimate at the
same speed. Write the budget down before the drive (how far past the hazard a pin may land and still be of use),
then give the median and the maximum against it. If the maximum is over it, the decision is one of a shorter
window, an earlier report, or accepting it. What each part is made of:
[sprint2.md](sprint2.md#what-the-report-offset-is-made-of).

### Item 9: loss accounting

Done when the counts explain every report and every non-report:

- the report's counts line adds up and says "summary line: agrees" (exit code 0);
- the screenshot taken before Stop shows the same qualified, broadcast and held-back numbers;
- every broadcast is matched to a macro run, or to one of the reasons the counts cannot see (the item 4 table);
- every held-back row has its reason, and `send error` and `dark` are 0 or explained.

Hazards the passenger saw that never qualified are misses of the detector, not losses: list them separately, for
items 6 and 8.

### Item 15: Waze reader on real Waze

From the laptop's log:

```powershell
Select-String -Path runs\drive\2026-12-05\logcat.txt -Pattern 'WAZE_ALERT|WAZE_UNKNOWN|WAZE_PIN|CONFIRMED'
```

- `WAZE_ALERT {json}` is an alert the reader understood, with its type and distance.
- `WAZE_UNKNOWN "<text>"` is a Waze text it could not place, logged once per text. For each one that is an alert,
  add a pattern to `ALERT_PATTERNS` in `wazeomatic/waze_reader.py` and the same pattern to `ALERT_PATTERNS` in
  `WazeText.kt`, with the logged text as a test case in `tests/test_waze_reader.py` and `WazeTextTest.kt` (street
  names and other drivers' Waze names left out).
  `python -c "from wazeomatic.waze_reader import classify_text; print(classify_text('<text>'))"` shows what the
  Python side makes of a text. A text that is not an alert gets a line in the results saying so.
- `WAZE_PIN {json}` is a report pin found in a screenshot of the Waze map (Android 11 and later, every
  `waze_pins_s` during a run): its colour, its category when the colour is confirmed, and where it was on the screen. The drive
  log has the same as `waze_pin` lines. A pin on the recording's map with no line near that time is one the finder
  missed; a line with no pin there is a false find. Waze's own marker for a saved place is a false find too: the
  Work marker (orange disc, briefcase icon) is logged as an orange closure pin. For an unnamed colour, note what
  the alert card said about it (sprint item 15, `docs/waze-coverage.md`).
- `CONFIRMED {json}`, and the "held back: on Waze" rows of the report, are hazards counted as confirmed instead of
  reported. The item needs at least one.

Compare with the recording as well: an alert Waze showed that has no `WAZE_ALERT` line is one the reader missed.

### Item 16: camera geometry in the mount

The values are not in the drive log, so write them here:

| Field of view, ° | Mount height, m | Horizon row | How each was measured |
|---|---|---|---|

On the drive, each `BLOCKED_LANE_*` row of the report is checked against the passenger's note of which lane the
cones stood in. If the drive had no blocked lane, the values are set but the lane placement is not checked; say so
in the item's row.

### Item 17: police and crash on own footage

Look up every `POLICE`, `POLICE_OTHER_SIDE`, `CRASH` and `CRASH_OTHER_SIDE` row of the report in the second
camera's footage at its time (lined up with the clock frame of step 8) and mark it true or false. The same footage
also goes through the desktop pipeline, which keeps its frames:

```powershell
python -m wazeomatic.run_video runs\drive\2026-12-05\front.mp4 --clip-clock --sink stdout --drive-log runs\drive\2026-12-05\desktop --record runs\drive\2026-12-05\front_annotated.mp4
python tools/drive_report.py runs\drive\2026-12-05\desktop
```

With `--clip-clock` the report's times are positions in the clip, so each police or crash event can be found in
`front_annotated.mp4` and checked by eye. The second camera sits elsewhere and sees differently from the phone,
so its events are a second look at the same road, not a copy of the phone's.

| Time | Report | From (phone or desktop) | Confidence | True? | What it was |
|---|---|---|---|---|---|

The police floor is `police_vehicle=0.85` in `report_class_conf`. A false Police report scored above it is the case
for raising it; record the decision and the numbers in
[waze-coverage.md](waze-coverage.md#police-and-crash). The footage is also the start of item 6: copy it into
`assets/videos/` (git-ignored) for the clip check.
