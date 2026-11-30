# Sprint summary

State on 2026-11-29. Every number is quoted from the doc linked next to it. The plan, the acceptance
criteria and the full backlog are in [sprint2.md](sprint2.md). Nothing has yet run on the real phone
against the real macro.

## Works end to end

- **Desktop pipeline on real dashcam footage.** On clip 006 of UK Road DashCam the default models give one
  Construction report at 1:15.7 for the cones on the verge, 0.2 s after the first hit
  ([sprint2.md](sprint2.md#what-the-report-offset-is-made-of)). The 12-minute clip check of the shipped
  models gives one false report in all, a round no-stopping sign read as Construction
  ([sprint2.md](sprint2.md#where-the-sprint-1-acceptance-line-stands)).
- **Detection.** The shipped v4 nano has pothole mAP50 0.68 and cone 0.58 on the v3 validation split
  (Ultralytics `val`; the target was 0.5;
  [sprint2.md](sprint2.md#where-the-sprint-1-acceptance-line-stands)). The report rules, and the settings
  of each that were chosen on the data it is scored on:
  - Construction: recall 0.99 at precision 0.97 on 163 held-out Argoverse 2 city clips; the worker floor of
    0.6 was set after a false report on these clips
    ([waze-coverage.md](waze-coverage.md#construction-and-the-other-hazard-rules)).
  - Police: reported in 11 of 13 police clips with the standing-still check, which is on by default (every
    clip with a standing police car that the classifier finds), and in none of the 150 clips without police.
    The police SUV that drives past is held back on purpose; with `--police-any-motion` it is reported too,
    12 of 13. The classifier never saw these clips, but its two-hit rule and the check's thresholds were
    chosen on them ([waze-coverage.md](waze-coverage.md#police-and-crash)).
  - Blocked lane: precision and recall 0.77 on 100 Argoverse 2 logs, with `lane_reach` chosen on them; no
    false report on 109 logs never used for tuning ([waze-coverage.md](waze-coverage.md#blocked-lane)).
  - Object on the road: recall 0.55 and precision 0.89 on Lost and Found frames, with the debris floor of 0.5
    chosen on them ([waze-coverage.md](waze-coverage.md#construction-and-the-other-hazard-rules)).
- **Phone pipeline on the slow test phone.** OnePlus Nord N10 5G, release build: the detectors take 123 ms a
  frame on the live camera, which holds its 6 fps cap, and 141 ms (7.1 frames a second) on a 1080p clip
  ([sprint2.md](sprint2.md#where-the-sprint-1-acceptance-line-stands)). Three video runs of Argoverse police
  clips wrote drive logs that `tools/drive_report.py` finds in agreement with their summary lines (item 9).
- **App to Waze, on the emulator.** The detector app replays a clip and broadcasts its events; Mock Waze's
  auto macro takes them through a copy of the 2024 report flow, one a minute (a Construction report a minute
  on the work-zone clip). The Waze reader reads Mock Waze's alert cards, and a police detection that the card
  already shows is logged as confirmed, not sent ([tools/emulator/README.md](../tools/emulator/README.md)). On
  the N10 with real Waze 5.28, parked and read only, the panels of 4 of 4 tapped map pins were read from
  uiautomator dumps and report pins were found in screenshots; nothing has been read on a drive yet
  ([waze-coverage.md](waze-coverage.md#reading-waze-before-reporting)).
- **Pi to phone over TCP, on a desktop.** The Pi's command line on a recorded work-zone clip, into the Python
  port of the app's listener: 319 frames, 62.7 ms mean inference and 14.3 frames a second (a desktop's
  numbers), answered `ok sent`, then `ok cooldown` for the same clip within the minute
  ([raspberry-pi.md](raspberry-pi.md#status)).

Tests: pytest 279, emulator-suite logic 49 and Kotlin 246 ([README](../README.md#development)), 29 checks in a full emulator run ([tools/emulator/README.md](../tools/emulator/README.md)); the CI run on main for 68a082c passed on all three jobs ([sprint2.md](sprint2.md), item 12). <!-- counts: update after merge -->

## In progress

| # | Item | State ([sprint2.md](sprint2.md)) |
|---|---|---|
| 5 | Report offset | Recorded on both pipelines (`since_first_seen_s`, `speed_mps`, `travelled_m`, `tools/drive_report.py`); nothing measured yet |
| 7 | Night and rain | Per-frame rates on BDD100K stills; the light guard holds back four report types while it is dark and says so; no event-level rate on night or wet video |
| 8 | Pothole accuracy | Pothole box AP50 0.38 on the 1,201-image subset at the detector's 0.25 cut-off, target 0.5 ([sprint2.md](sprint2.md#where-the-sprint-1-acceptance-line-stands)); the one real dashcam pothole clip is missed ([waze-coverage.md](waze-coverage.md#pothole-on-a-real-dashcam)) |
| 9 | Loss accounting | Built and unit-tested on both pipelines; that the numbers explain every report needs the drive |
| 10 | Pi camera path | Built; run end to end on a desktop only |
| 11 | Stopped-vehicle heuristic | The first rule made 20 reports on 6.28 h of UK drives, none of a vehicle on a shoulder, and was removed on 2026-11-29. Its successor reads the closing speed on the ground plane and needs a highway: 0 false reports on 12.7 h of UK and US drives replayed with their camera geometry, 2 of 6 stops found, one false report on a UK drive with the shipped geometry; off by default (`--shoulder-cars`) ([waze-coverage.md](waze-coverage.md#car-on-shoulder)) |
| 13 | Weights release | Waiting for a licence answer from the StarLine dataset authors ([NOTICE.md](../NOTICE.md)) |
| 15 | Waze reader | Mock Waze on the emulator; real Waze 5.28 on the N10 parked and read only (4 of 4 tapped pin panels read from uiautomator dumps, report pins found in screenshots); not yet on a drive |

## Needs hardware

| Needs | Items |
|---|---|
| Pixel 9 Pro in the mount | 2 (detector on the Pixel), 3 (latency and heat), 16 (camera geometry), 6 (own footage). Its latency is unmeasured; from CPU benchmarks about 45 to 70 ms a frame is expected, against the 100 ms target |
| The macro on the real Waze, dry run | 1 (the trigger contract), 14 (all 20 `hazard_type` keys reach the right confirm sheet in Mock Waze with `tools/macro_selftest.py --check-mock`; on real Waze each one opens and closes the report menu, no tile, since Waze's confirm sheet sends by itself) |
| The dry-run drive: Pixel, macro, a car and a passenger | 4: 20 minutes or more past a real work zone ([dry-run-drive.md](dry-run-drive.md)); 5, 9, 15 and 17 depend on it |
| Raspberry Pi with a camera | 10: there is no frame rate for any Pi yet ([raspberry-pi.md](raspberry-pi.md#measuring-speed)) |

## Owners

Proposals to be confirmed at sprint planning ([sprint2.md](sprint2.md#backlog)).

| Owner | Items |
|---|---|
| Drew | 1, 14 (the macro on the real Waze) |
| Both | 4, 6, 17 (the drive, own footage, police and crash on it) |
| Blake | 2, 3, 5, 7, 8, 9, 10, 11, 12, 13, 15, 16 |

Not in this sprint: live reports of any kind, an iOS version.
