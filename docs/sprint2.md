# Sprint 2 plan

Sprint 1 delivered the detection side and a tested loop against a mock Waze
([sprint1.md](sprint1.md)). Nothing has yet run on the real phone against the real macro. Sprint 2
is about closing that gap and measuring what a real drive does.

## Goal

A dry-run drive: the Pixel 9 Pro in a mount, the detector and the MacroDroid macro running next to
real Waze, the macro opening Waze's report menu and closing it (a dry run, no tile tapped) for hazards
that are really there, and numbers
for latency, heat and where the report would have landed.

## Where the sprint 1 acceptance line stands

[model-research.md](model-research.md) set three criteria for sprint 2 before any of this was
built. Measured against the shipped models:

| Criterion | State |
|---|---|
| Pothole and cone mAP50 >= 0.5 | Met, in the metric the target was written in (Ultralytics `val`, the whole v3 validation split): the shipped v4 nano has pothole 0.68, cone 0.58. At the detector's 0.25 cut-off on the 1,201-image subset (`tools/eval_events.py`, zoom pass on) the same boxes give pothole 0.38, cone 0.51; pothole event recall there is 0.59 at 0.98 precision ([model-research.md](model-research.md#training-and-evaluation-procedure)). |
| No more than one false event per test clip | Met, with one false event in all: on the shipped models (int8 hazard, float COCO) the clip check (`tools/eval_events.py`, 12 minutes, each clip also through the camera simulation) gives one false Construction report, a round no-stopping sign; `dashcam_daylight_720p` and `dashcam_urban_1080p` are the same drive, so it shows in both. The Construction report on UK 006 at 76 s is real (cones on the verge). Daylight only. |
| Phone latency under 100 ms per frame | **Not met on the slow test phone; Pixel 9 Pro still unmeasured.** OnePlus Nord N10 5G (Snapdragon 690), release build after the 2026-11-23 speed-ups: on the live camera (1280x720) the detectors take 123 ms a frame and it holds the 6 fps cap, with a report about 140 ms after its frame; on a 1080p road clip 141 ms and 7.1 frames a second (446 ms and 1.9 before); 5.1 frames a second in a busy work zone. From CPU benchmarks the Pixel 9 Pro should be 2 to 3 times faster, about 45 to 70 ms, so the target is likely met there but has to be measured ([model-research.md](model-research.md#phone-speed-second-round-2026-11-23)). |

## Backlog

Owners are proposals to be confirmed at sprint planning. "Needs" lists what blocks the item.
Points use the scale of [user-stories.md](user-stories.md).

### Must have

| # | Item | Done when | Needs | Owner | Pts |
|---|---|---|---|---|---|
| 1 | Macro matches the trigger contract | The macro has the Intent Received trigger, `dry_run_extra`, `DRY_RUN` and the foreground and rate constraints; `tools/macro_selftest.py --check-mock` shows every branch reaching the right confirm sheet in Mock Waze and cancelling it, and on real Waze every branch opens the report menu and closes it without tapping a tile; the `.macro` export is committed in `android_setup/`. **State 2026-11-29:** a ready macro for Mock Waze ([wazeomatic_mock.macro](../android_setup/wazeomatic_mock.macro), MacroDroid 6.2.9) implements the contract and passed `--check-mock` for all 20 types on the N10, and a dry-run chain (detector on a work-zone clip, broadcast, MacroDroid, the mock's confirm sheet, Cancel) for its 3 broadcasts; the drive macro is not in the repository yet | Phone | Drew | 5 |
| 2 | Detector on the Pixel 9 Pro | App installed with the v3 model; orientation correct in the mount (`orientation` setting); status line shows frames, no "stalled", battery unrestricted; a 30-minute run next to Waze without the service dying | Phone, mount | Blake | 5 |
| 3 | Phone latency and heat | Per-frame latency (p50, p90) for the nano with and without the zoom pass and for the small model, plus battery drop and temperature over 30 minutes, recorded in model-research.md; decision on zoom and frame rate for the phone | Item 2 | Blake | 3 |
| 4 | Dry-run drive ([runbook](dry-run-drive.md)) | One drive of 20 minutes or more past at least one real work zone, with detector events and a screen recording kept; every event traced to a macro run or to a counted reason it was not (`heldBack`, not in foreground, rate limit) | Items 1 and 2, a car, a passenger | Both | 8 |
| 5 | Report offset | For each event of item 4: time from first detection to the confirm sheet, vehicle speed, and the distance travelled in between; a stated budget and, if it is exceeded, a decision (shorter window, earlier report, or accept). **State 2026-11-28:** the recording side is built on both pipelines: each event carries `since_first_seen_s`, `speed_mps` (GPS with `use_gps_speed` on) and `travelled_m`, and `tools/drive_report.py` tabulates them; the event-to-sheet part comes from the screen recording up to the report menu and from the mock rehearsal for the last tap ([runbook](dry-run-drive.md#item-5-report-offset)). Nothing measured yet | Item 4 | Blake | 3 |

### Should have

| # | Item | Done when | Needs | Owner | Pts |
|---|---|---|---|---|---|
| 6 | Own footage in the false-report check | At least 30 minutes of the team's own footage from the mount, including dusk, in `assets/videos/`; the clip check rerun on it; operating point confirmed or changed | Phone, mount | Both | 5 |
| 7 | Night and rain envelope | A measured false-report rate on night and wet-road footage, or a written decision that the app is daylight only with a guard that says so in the status line. **State 2026-11-28:** partly done. Per-frame rates by condition on BDD100K stills ([waze-coverage.md](waze-coverage.md#night-and-bad-weather)); the light guard, on by default on both pipelines, holds back Pothole, Crash, Broken traffic light and Traffic while the picture is dark and says so in the status line. No event-level rate on night or wet video yet | Footage (item 6) | Blake | 5 |
| 8 | Pothole accuracy | Pothole box AP50 >= 0.5 on the held-out subset, or a documented reason it cannot be reached with public data; candidates: own labelled frames from item 6, the small model if item 3 allows | Items 3 and 6 | Blake | 8 |
| 9 | Loss accounting on the phone | The app shows events emitted, held back and broadcast; after a drive the three numbers explain every report and every non-report. **State 2026-11-28:** built and unit-tested on both pipelines: the status line shows `qualified = broadcast + held back` by reason, every run writes a drive log, and `tools/drive_report.py` checks its lines against the summary. On the N10, three video runs of Argoverse police clips wrote drive logs that the report reads as "summary line: agrees". Showing that the numbers explain every report needs the drive ([runbook](dry-run-drive.md#item-9-loss-accounting)) | Items 2 and 4 | Blake | 3 |
| 14 | Every report type on real Waze | The macro reaches the right confirm sheet for all 20 `hazard_type` keys of [pipeline-to-macro.md](pipeline-to-macro.md) in Mock Waze (`tools/macro_selftest.py --check-mock`) and opens and closes the report menu for each on the installed Waze; the tile labels in [waze-coverage.md](waze-coverage.md) are checked against the installed Waze: the categories on its report menu, the sub-tiles on the first live reports (they only show on the confirm sheet, which a dry run does not open) | Item 1 | Drew | 5 |
| 15 | Waze reader on real Waze | `WazeWatcherService` reads the alert cards of the installed Waze during item 4; every alert logged as "unknown" is turned into a pattern; at least one hazard counted as confirmed instead of reported. **State 2026-11-29:** the skip window is a setting (`waze_skip_m` 1200 m, `waze_skip_s` 120 s), unknown card texts are logged as `WAZE_UNKNOWN` in logcat, and the reader is tested against the mock Waze (emulator suite, Stage C). On the N10 with the installed Waze, parked and read only, it reads the card a tapped map pin opens (4 of 4), and on Android 11 and later, during a run, it searches a screenshot of the whole screen every 3 s while Waze is in front for report pins (`WAZE_PIN`, about 4 % of one core on a still night map; the desktop finder found the same pins on 18 of 18 screens). Only two pin colours are named (orange closure, yellow hazard), so a pin holds nothing back by default. Not seen yet, because it needs the drive: whether Waze shows the same card by itself on the way to an alert, and a hazard counted as confirmed ([runbook](dry-run-drive.md#item-15-waze-reader-on-real-waze), [waze-coverage.md](waze-coverage.md#reading-waze-before-reporting)) | Item 4 | Blake | 3 |
| 16 | Camera geometry in the mount | Mount height, field of view and horizon row of the Pixel in the car measured and set (`--camera-geometry` / settings), so the blocked-lane rule places cones in the right lane | Item 2 | Blake | 2 |
| 17 | Police and crash on own footage | The vehicle classifier and the crash rule run over the drive of item 4 and item 6; every POLICE and CRASH event checked by eye; the police floor confirmed or raised | Items 4 and 6 | Both | 3 |

### Could have

| # | Item | Done when | Needs | Owner | Pts |
|---|---|---|---|---|---|
| 10 | Raspberry Pi camera path | A Pi running the Python pipeline sends events over TCP to the phone app, which re-broadcasts them; the macro is unchanged. **State 2026-11-28:** built, not run on a Pi. The pipeline reads the camera module (picamera2) or a USB camera (V4L2), sends events over TCP with an optional token and reads the phone's answer to each; the app's TCP listener puts them through its Report Manager; a systemd unit and [raspberry-pi.md](raspberry-pi.md) cover the install, and the TCP path has run end to end on a desktop against `wazeomatic/tcp_listener.py` ([raspberry-pi.md](raspberry-pi.md#status)). Running and timing it needs the Pi | Pi, camera | Blake | 8 |
| 11 | Stopped-vehicle heuristic | Evaluated on footage with parked cars; on by default or removed. **State 2026-11-29:** removed on both pipelines. On 6.28 h of UK dashcam drives (137 clips, MIT licence: town, car parks, rural roads, dual carriageways, motorways) the rule made 20 reports with GPS speed (3.2 an hour, 9.1 on motorways) and none without, where the camera's speed opened its 50 km/h condition on 12 of 85 fast stretches, for about 40 s in all, so the default without GPS was in effect not measured on fast roads; none of the 20 was a car on a shoulder (10 moving, 5 parked, 3 at junctions, 2 in lay-bys), and the one stop on a shoulder found in the footage (a car and a lorry in a motorway emergency area) was missed by every branch (0 of 1). All of it ran with the horizon 0.04 above where it lies on the eval crop. The two settings go with a migration (`settings_version` 2). **Rebuilt the same day** on the ground plane (closing speed by ground point and by box growth, a highway gate on GPS): 0 false reports on 12.7 h of UK and US drives replayed with their camera geometry (57.7 min of them held out), 2 of 6 stops found, and one false report on a UK test drive run with the shipped geometry; off by default behind `--shoulder-cars` / `shoulder_cars` ([waze-coverage.md](waze-coverage.md#car-on-shoulder)) | Footage | Blake | 5 |
| 12 | Continuous integration green | The workflow in `.github/workflows/ci.yml` passes on main and the README badge points at it. **State 2026-11-28:** the badge points at the workflow; on the merged tree the same suites pass locally (pytest 279, emulator-suite logic 49, Kotlin 246) and the detector's debug build succeeds; the CI run on main for 68a082c (the last before this update) passed on all three jobs | - | Blake | 1 |
| 13 | Weights release | A licence answer from the StarLine dataset authors; then either a release of the weights under terms the datasets allow, or a model retrained without the sources that forbid it ([NOTICE.md](../NOTICE.md)) | Reply from the authors | Blake | 3 |

### Not in this sprint

Live reports of any kind (see [responsible-use.md](responsible-use.md)), an iOS version. Police, crash,
traffic, weather and blocked-lane reports were added after this plan was first written; what fires each one
and how well it is measured is in [waze-coverage.md](waze-coverage.md).

## What the report offset is made of

Nobody has measured it on a drive yet. These are the parts, and what the app now records of each, so
that item 5 can be read off the drive of item 4.

1. **First sighting to event, in the app.** Every event carries `since_first_seen_s`: the frame time
   from the first hit of the run of hits that qualified to the frame where it qualified. A run starts
   again after a whole window (10 frames) without a hit; with spatial tracking it is the reporting
   tracklet's own first hit. At up to 6 frames a second on the phone, three hits take two to nine
   frame intervals, 0.33 s to 1.5 s, and longer when sparse hits keep a run alive without three of
   them falling in one window. Police needs two hits. A hazard that qualified during the global
   cooldown is held back and reported, if it is still in view, when the minute is over; its
   `since_first_seen_s` then includes the wait (`tools/drive_report.py` marks such a broadcast "late").
2. **Speed and distance in that time.** `speed_mps` is our speed at the event: GPS (`speed_source`
   `gps`) with the `use_gps_speed` setting on and a fix under 5 s old, otherwise the camera's road
   fit (`camera`), made about once a second by the police motion check; it reads about 0.87 of the
   true speed on Argoverse (mostly under 14 m/s) and less on faster UK drives (a median 0.21 at
   20-40 m/s: waze-coverage.md, Car on shoulder), and is not made while the car stands. A sample
   counts for 3 s. `travelled_m` is that speed integrated over the frame intervals from the first hit
   to the event, and null when the speed was unknown for any interval in between. No positions are
   recorded; `lat` and `lon` stay empty.
3. **Event to confirm sheet, in the macro.** The macro taps the report button, the category and the
   subtype with waits of about a second each. The app cannot see this part; the event's `ts` (phone
   clock) lines the drive log up with the macro's log and the screen recording of item 4. A dry run
   on real Waze stops at the report menu, so the recording shows the menu opening but no confirm
   sheet; the last step, menu to sheet, is taken from the mock rehearsal (`menu to sheet` in
   `tools/macro_selftest.py --check-mock`, the same tap and wait).
4. **Confirm sheet to pin, in Waze.** Waze pins the report at the position of the phone when the sheet
   sends, which in a live run is after its own countdown of a few seconds. Dry runs stop before it, so
   this part stays an estimate.

At 100 km/h every second is 28 m, so the pin is plausibly 100 m or more past where the hazard was
first seen, plus however far ahead it was. Each run of the app writes a drive log
(`drive_<start time>.jsonl` in the app's files folder, format in
[pipeline-to-macro.md](pipeline-to-macro.md#drive-log)); `python tools/drive_report.py <log>` gives the
table item 5 needs (time, hazard type, first sighting to event, speed, distance, outcome) and the
totals item 9 needs (qualified = broadcast + held back by reason). The desktop pipeline writes the same
log with `run_video --drive-log`.

Desktop check on `assets/videos/uk_dashcam_006_1080p.mp4` (3 min, every third frame, the default
hazard, COCO, vehicle and weather models, `--drive-side left --clip-clock`, no GPS): one hazard qualified (a cone, Construction, at 1:15.7) and was
broadcast, 0.2 s after its first hit (three hits in a row at 10 frames a second); no speed at the
event, because without GPS the camera's road fit covered only 27 s of the 180 s (15 %). The fit gave
18 samples in the 3 minutes, none between 41 s and 110 s or after 112 s (it is skipped while the ego
state reads stationary and whenever the fit fails its checks), and neighbouring samples disagree
(58.6, 45.1, 25.0 and 69.7 km/h within 2 s). A drive for item 5 should therefore run with
`use_gps_speed` on; the camera speed is a fallback, not a measurement.

## Risks

| Risk | Effect | Mitigation |
|---|---|---|
| The macro's coordinate taps do not match the installed Waze version | Item 1 slips, and item 4 with it | Self-test on the first day; record the Waze version in the macro guide |
| The phone throttles with Waze and two models running | Latency over budget | Item 3 early; frame rate, the zoom pass and the COCO model are all switchable from settings |
| One person holds the phone, the macro and the car | Items 1, 2 and 4 serialise | Agree the drive date at planning; everything not marked "Phone" can proceed in parallel |
| Only daylight data | A demo at dusk misfires | Item 7, and the demo is scheduled in daylight |

## Definition of done

For every item: the result is written down in the doc the table names, with the numbers; tests pass
on both pipelines; nothing was filed to Waze.
