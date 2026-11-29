# Waze report coverage

Which Waze reports Wazeomatic can file, what it looks at for each one, and how well that is measured. The
Waze menu is the Android one after the 2024 redesign: the top-level tiles and the Hazard subtypes are from
[Waze Help](https://support.google.com/waze/answer/13739290), the Blocked lane options from
[Report a blocked lane](https://support.google.com/waze/answer/13811250); the Traffic, Police, Crash and Bad
weather sub-tiles follow press coverage of the redesign and must be checked on the real phone (the macro taps
by label). The `hazard_type` keys are the contract with the macro (`wazeomatic/schema.py`, `Schema.kt`).

## How each report is detected

| Waze report | `hazard_type` | What fires it | Default |
|---|---|---|---|
| Hazard > Pothole | `HAZARD_ON_ROAD_POTHOLE` | hazard model, class pothole, floor 0.55 | on |
| Hazard > Construction | `HAZARD_ON_ROAD_CONSTRUCTION` | hazard model: cone, sign, delineator, barricade, worker (a worker needs 0.6) | on |
| Hazard > Object | `HAZARD_ON_ROAD_OBJECT` | hazard model class debris (0.5), lying on the road: the box reaches below the horizon less 0.15 and is not mostly inside a person or vehicle box | on |
| Hazard > Car on shoulder | `HAZARD_SHOULDER_CAR_STOPPED` | nothing on the phone or the desktop: the rule (a car, truck or bus read as standing beside the road while we drive at 50 km/h or more) was removed on 2026-11-29 after 6.3 hours of UK drives gave 20 reports with GPS, none of a car on a shoulder, while it missed the one stop on a shoulder found in them (see Measured, Car on shoulder). The key stays for the macro, the Waze reader and events over TCP | removed |
| Hazard > Broken traffic light | `HAZARD_ON_ROAD_TRAFFIC_LIGHT` | two or more signal heads close ahead, none lit, for 4 s; any lit head vetoes | on |
| Hazard (animal) | `HAZARD_SHOULDER_ANIMALS` | COCO animal classes; deer show up as sheep, cow, horse or giraffe. A dog or cat beside a person on the same ground line is a pet on a walk and does not count | on |
| Police | `POLICE` | vehicle classifier says police (0.85 or more) on one of the four largest COCO car / truck / bus boxes, 2 hits in 10 frames, and the car is read as standing still (Waze's Police is for a police car that stands; see Measured, `--police-any-motion` turns the check off) | on |
| Police > Other side | `POLICE_OTHER_SIDE` | police box whose ground point (flat-road camera model) lies 4 m or more to the left of the camera (right-hand traffic), standing like Police | off (`--police-other-side`) |
| Crash | `CRASH` | an ambulance or fire engine, or two kinds of responder, with red / blue flashing lights on them, for 3 s: boxes that grow while we drive towards them, or that stand still while we stand (a responder driving past a waiting car is not a crash); ends as soon as they leave the frame | on |
| Crash > Other side | `CRASH_OTHER_SIDE` | the same, every responder box meeting the road 4 m or more to the left | on |
| Traffic > Standstill | `TRAFFIC_STANDSTILL` | 75 s with at least 90 % of frames read as stopped and at most 1 % as moving, behind a vehicle, no red or amber signal seen in the last 20 s | on |
| Traffic > Heavy | `TRAFFIC_HEAVY` | 150 s with at least 30 % of frames read as stopped and half read slow or stopped, at least two separate stops, three or more vehicles in view, no red signal | on |
| Bad weather > Fog | `WEATHER_FOG` | weather classifier fog, smoothed, above 0.70 for 20 s | on |
| Bad weather > Flood | `WEATHER_FLOOD` | road-surface classifier water above 0.85 for 8 s | off: no road-surface model ships (see Measured) |
| Bad weather > Icy road | `WEATHER_ICE` | road-surface classifier ice above 0.80 for 10 s | off: no road-surface model ships |
| Bad weather > Unplowed road | `WEATHER_UNPLOWED` | road-surface classifier fresh snow above 0.75 for 15 s | off: no road-surface model ships |
| Bad weather > Slippery road | `WEATHER_SLIPPERY` | rain (weather classifier, smoothed, above 0.65) for 60 s; with a road-surface model loaded, a wet, flooded or slushy road as well | on |
| Blocked lane > Left / Center / Right | `BLOCKED_LANE_*` | three or more cones, drums or barricades 3-40 m ahead, placed on the road with a flat-road camera model (mount height, horizon, field of view: `--camera-geometry`), two of them well inside our lane, the same side for 1.5 s; the side is where their median lies | on |

Not automated, on purpose: Map issue, Closure (Waze asks for a reason and a duration the camera cannot know),
Gas prices, Place, Roadside help, Map chat.

Situations that last minutes have longer per-type cooldowns (`SCENE_COOLDOWNS` in `wazeomatic/scene.py`):
15 minutes for a traffic jam, 30 for fog, 5 for a crash or a blocked lane. A jam is reported once, not once a
minute while it lasts.

## Reading Waze before reporting

`wazeomatic/waze_reader.py` (desktop, over adb) and `WazeWatcherService.kt` (phone, an accessibility service
with no rights to tap) read the alert cards Waze shows: "Police · 0.3 mi · Reported 2 min ago",
"Still there?". When a hazard qualifies and Waze already shows that report within 1.2 km in the last two
minutes, nothing is sent: it is counted as a confirmation (`already_reported`, `CONFIRMED` in the log) and the
one-report-a-minute budget stays free for something Waze does not know yet. Traffic, Bad weather, Police and
Crash alerts cover any sub-tile of their category; Hazard subtypes only cover themselves. The status line shows
what Waze has announced ahead.

The alert wording is from the mock app. Real Waze words alerts differently between versions and languages, so
an alert whose text matches no pattern is kept as "unknown" in the log rather than dropped; that log is how the
patterns get extended after a real drive.

The 1.2 km and two-minute limits are settings (`waze_skip_m`, `waze_skip_s`; `--waze-skip-m`, `--waze-skip-s`
in `run_video.py`). The status line splits held-back hazards into "cooldown" and "on Waze", and the pipeline
stats carry the same split as `held_back_by_reason`. A card that reads like an alert (reported, ahead, still
there, ago, thanks, on your route) but names no known type is logged once as `WAZE_UNKNOWN "<text>"`.

Report pins on the map are not in the accessibility tree, so both readers also search screenshots. On Android 11
and later `WazeWatcherService` takes one every `waze_pins_s` seconds (3 by default, 0 = off, 1 to 60) during a
detector run, while real Waze is the active window and the screen is on, searches a copy two times smaller
(`WazeVision.screenPins`) and drops it; no screenshot is stored. A screenshot holds the whole screen, not only
Waze: the status bar, a heads-up notification, an app beside Waze in split screen and any overlay are in it,
which is why one is taken only during a run. The desktop reader does the same over adb while `run_video.py`
runs (`--waze-pins`, with `--waze-reader`), and takes none while the notification shade or the lock screen has
the focus or the screen is off. Pin radii scale with the screen's short side, so a landscape screenshot is
searched like a portrait one (tested on drawn pins only; no real landscape screenshot yet). A
pin that was not in the previous screenshot is logged as `WAZE_PIN` in logcat and as a `waze_pin` line in the
drive log. A pin holds back a report only with `waze_pin_skip` (`--waze-pin-skip`), off by default, and only
when its colour stands for a whole report category (`PIN_KEY`). No colour does yet (below), so for now pins are
only logged.

### What real Waze exposes (Waze 5.28.0.0, OnePlus N10, 2026-11-28)

Read only: a destination entered and a route started, the map panned with Waze's own `waze://?ll=` link, and
report pins opened by a tap to read their card. Nothing was reported, rated, commented on or saved, and no card
button was touched. The dumps and screenshots are in `F:/dev/waze-dumps` (outside the repo).

| Source | What it carried | Usable |
|---|---|---|
| Accessibility tree, navigating, phone standing still (40 dumps over ~3 min) | Only the turn banner and the trip bar: the distance to the next turn in feet, a street name, "and then", "Re-center", the trip time, a distance in miles, "Overview", plus a content description "INSIGHT" | No alert text |
| Map pins | Drawn on the map surface; no node, text or description in the tree | Only from a screenshot (below) |
| A report pin tapped on the map (4 pins: 2 potholes in Los Angeles, 2 closed turns on I-10) | A "take-over" panel whose texts carry view ids: `genTakeOverLine1` type ("Pothole", "Closed turn"), `Line2` distance (a distance in miles and "away"), `Line3` street, `Line4` sub-type ("Pothole Detected", "Construction - Please report when open"), `genTakeOverUser` age and reporter, and buttons (thumbs-up count, "Not there") | Yes: all 4 read, both potholes as `HAZARD_ON_ROAD_POTHOLE` with a distance |
| Hazard marks on the trip sheet's route bar | Drawn; not in the tree. They are the same white-rim discs, and `waze_vision.find_pins` found both on the one trip sheet tried (`real2/tripsheet.png`) | From a screenshot: count and colour, not the type |
| Traffic-jam lines, road-sign diamonds | Drawn; not in the tree, and the diamonds open nothing | No |
| Notifications | One ongoing notification, "Waze / Running. Tap to open." on `CLOSE_WAZE_CHANNEL` | No |

What the reader does with this:

- The phone reader asks for view ids (`flagReportViewIds` in `waze_watcher.xml`; nothing else changed) and
  reads the take-over panel as one card: `Line1`, `Line2` and `Line4` in line order, then the age from
  `genTakeOverUser` without the reporter's name (`WazeText.takeoverCard`, `waze_reader.takeover_card`). The
  street (`Line3`), the name, the buttons and the panel's other ids are left out, so they reach no log and
  cannot set the type: a street named "Police Plaza" is not a police alert. The same panel is very likely
  what Waze pops up while you drive toward an alert, but that is unconfirmed until a drive (sprint items 4
  and 15).
- A card whose title is a closure ("Closed turn", "Road closed", ...) is skipped: it is not a hazard, and its
  "Construction" sub-type must not count as a cone report. It is not logged as unknown either. A lane title
  ("Left lane closed") is a Blocked lane alert, not a closure.
- `wazeomatic/waze_vision.py` and its twin `WazeVision.kt` find report pins in a screenshot: a coloured disc
  with a thin (about 3 px) pure-white rim and a speech-bubble tail. Over the 111 real screenshots kept outside
  the repo they find 13 pins, the same 13 at full size and in the half-size copy (2026-11-29): 9 on the map
  (4 yellow with a dark icon: potholes and plain warning triangles; 3 yellow with a red vehicle icon; 2 orange
  closures) and the two hazard marks of one trip sheet, on two screenshots of it. Every one is a report pin
  when checked by eye, and none of the other drivers' avatars (round, coloured, no white rim) is found. Missed
  pins were not counted. All 111 are night maps (mean brightness 31 to 59 of 255, at most 1.3 % white pixels),
  so the avatar result holds for night maps only. On a map whose ground is near white (every channel at least
  236, the rim threshold) a coloured marker with no rim of its own is walled in by white and taken for a pin:
  a drawn avatar on grey 240 ground was, on grey 232 or beige ground it was not. Real day maps are not
  measured yet. It names the category only where a card confirmed it: orange disc is a closure, yellow disc a
  hazard, and inside a yellow disc a dark icon and a red vehicle icon are told apart (red share
  0.0 against 0.30); the sub-type comes from the card. Other colours stay unnamed: the red marker Waze puts
  on the point of a `waze://?ll=` link is found as a red pin with no category. No Waze artwork is stored.
- `uiautomator dump` suspends other accessibility services while it runs. The detector's reader logged
  "disconnected" and then reconnected about 3 s later. Do not run the desktop adb reader and the phone reader
  at the same time when measuring.
- Limits of this pass: it was night in the US, so few pins were on the map; maps outside North America stay
  blank on this phone (Sydney on 2026-11-28; Tel Aviv and European cities on 2026-11-29), most likely because
  the account is on Waze's North American map server, which holds no other region; the deep link ignores a
  zoom level (`&z=`, `&zoom=`) and `adb` cannot pinch (`sendevent` is refused), so the map stays at Waze's
  street-level default and one view covers a few blocks.

### Pin screenshots on the phone (2026-11-29)

OnePlus N10 (Android 11), Waze 5.28.0.0 in front on a still map of Los Angeles at night with one orange closure
pin in view, 60 s per row. No detector ran: this was measured before the loop was limited to a run. The times
are medians of the service's `WAZE_SHOT` lines; the core share is our process's CPU time (`/proc/<pid>/stat`)
over the wall time. The script that drove the phone is a
scratch tool outside the repo.

| Build | Screenshot every | Screenshots | Capture (ms) | Copy (ms) | Search (ms) | Share of one core |
|---|---|---|---|---|---|---|
| debug | 3 s | 20 | 18.4 | 73.4 | 41.0 | 4.4 % |
| debug | 1 s | 60 | 22.5 | 69.7 | 40.3 | 12.8 % |
| release | 3 s | 20 | 17.4 | 70.1 | 36.5 | 4.2 % |
| debug and release, `waze_pins_s` 0 | - | 0 | - | - | - | 0.0 % |

Capture runs from the request to the callback, copy from the hardware buffer to the pixel array (a software
bitmap and `getPixels`), search is `WazeVision.screenPins` on the half-size copy. That is about 130 ms of CPU
per screenshot, about half of it the copy. The first screenshot after the service starts is slower: 35 ms
capture, 253 ms copy and 125 ms search on the debug build, 41, 89 and 106 ms on the release build. The default
stays one screenshot every 3 s; the share with the detector running was not measured.

With the loop limited to a run (same phone, debug build of 2026-11-29): a TCP dry run with no sender and Waze
parked in front on a night map gave 88 screenshots in 263 s, one every 3.0 s (2.98 to 3.07 s apart), with
medians of 17.6 ms capture, 72.4 ms copy and 40.0 ms search. In the 30 s after the run stopped, with Waze
still in front, the service took none.

On these screens the phone and the desktop agree: 18 screenshots pulled with `adb exec-out screencap` within a
second of one of the phone's own (12 in the debug run, 6 in the release run) give `waze_vision.screen_pins`
the pin the phone's `WAZE_SHOT` line has, at the same place and size, and `find_pins` at full size the same pin
one pixel off. All 18 show the same view and pin, so this is a narrow check. In the Orlando view of the sweep
below, the phone's `WAZE_PIN` lines and the desktop finder on a screenshot of the same view gave the same two
closure pins to the pixel. The 111 stored screenshots above are the wider check of the Python side, and the
unit tests on both sides draw the same synthetic pins. On the desktop the half-size search takes 20 ms per
1080 x 2400 screenshot against 132 ms at full size (mean over the 111, cv2 area resize, on a shared PC).

A colour is named only after at least two cards of one category confirm it. Cards read so far:

| Pin | Cards read | What the cards said | Named as |
|---|---|---|---|
| orange disc, barrier icon | 2 (I-10, Los Angeles, 2026-11-28) | Closed turn | closure |
| yellow disc, dark icon | 2 (Los Angeles, 2026-11-28) | Pothole | hazard; a plain warning triangle has the same colours, so not Pothole |
| yellow disc, red vehicle icon | 0 | - | hazard, by the disc |
| any other colour | 0 | - | nothing |

Two read-only sweeps on 2026-11-29 added no card. 18 points along Los Angeles freeways at about 01:00 local
time showed no pin. 24 points on interstates in 17 cities (Boston to Miami, Chicago, Houston, Dallas) at about
05:00 Eastern time showed two orange pins in Orlando and nothing else; both lay where the report button sits,
so they were not tapped. Naming the police, crash, traffic or weather colours needs a daytime session in North
America.

In the TCP dry run above, the finder also took Waze's own marker for the saved Work place, an orange disc with
a white rim, a tail and a briefcase icon, for an orange pin and named it a closure (`WAZE_PIN` median HSV
13,127,254; the two closure pins in the stored screenshots are 9,179,253). Saved-place markers are not told
apart from report pins yet. A pin holds nothing back while `PIN_KEY` is empty and `waze_pin_skip` is off, so
for now such a marker only adds `WAZE_PIN` and `waze_pin` lines.

The Waze live-map feed and Waze's logcat were checked as other sources and are not usable: the feed needs
a bot-check token and returns only road closures, and logcat holds no alert data ([waze-feed.md](waze-feed.md)).

## Measured

Every number names the data it comes from and the command that produced it. None of this data was used to
pick the thresholds unless the row says so.

### Police and crash

**Police on dashcam footage.** Argoverse 2 front-camera logs (16 s each, 5 fps; six US cities) split in two
by a hash of the clip name: one half was mined for the hard negatives of v5, v6 and v8, the other half was
never trained on and is only scored (v8 also learnt from 300 further logs that are not in either half). The
police cars in that half were found by scoring every 5th frame with a classifier at a low threshold and
checking every candidate by eye (`configs/police_truth_argoverse.txt`); the full pipeline then runs over every
frame (`tools/eval_vehicle.py clips --clip-half 1 --step 1 --police-truth ...`). The first rows were scored
against the list as it was then (9 police clips); v8 turned up four more that no earlier model had scored 0.2,
all checked by eye, and the last two rows use the list of 13:

| 163 held-out clips, 37.9 minutes | crop size | hits in 10 frames | police clips found | clips without police that got a Police report |
|---|---|---|---|---|
| v4 | 128 px | 3 | 5 of 9 | 16 of 154 |
| v5 | 128 px | 3 | 7 of 9 | 12 of 154 |
| v6 | 128 px | 3 | 8 of 9 | 4 of 154 |
| v5 and v6 averaged | 128 px | 3 | 8 of 9 | 2 of 154 |
| v5 and v6 averaged | 160 px | 3 | 5 of 9 | 0 of 154 |
| v5 and v6 averaged (shipped until v8) | 160 px | 2 | 7 of 9 | 0 of 154 |
| v5 and v6 averaged, list of 13 | 160 px | 2 | 7 of 13 | 0 of 150 |
| v8 (ships), list of 13 | 160 px | 2 | 12 of 13 | 0 of 150 |

The classifiers are trained on 160 px crops. Their ONNX export has a dynamic input size, and until this
measurement both the desktop and the phone read that as "no size" and fed them 128 px crops; they now take the
size from the export's metadata (`imgsz`). At 160 px the models are less sure of the police cars on these
clips, so three hits above 0.85 found only five of them; two hits find seven with no false report. The v5, the
averaged and the 160 px rows are the pipeline itself; v4 and v6 come from a cache of the classifier's
per-frame scores on the same frames run through the same rule, which gave the same counts as the pipeline
where both were run. The averaging, the 160 px input and the two-hit rule were chosen on these clips, so the
last rows are in-sample for those choices (not for the models, which never saw these clips). At 160 px no
floor between 0.6 and 0.9 with two to four hits finds more than seven without a false report; at 128 px with
three hits the same clips give eight with two false reports (an old white Chevrolet Impala and a silver Dodge
seen from behind). The two police cars the pair missed are a DC Metropolitan Police SUV seen mostly from behind
(0.72 at most at 160 px) and the car in clip 931b76ee, which the 160 px models score no higher than 0.46.

v8 finds both, and the four the list lacked: two parked sedans with their light bars on, one from behind
(`assets/videos/labelled/argo_2ff4f798_workzone.mp4` is one of them), a DC SUV and a Miami SUV half out of
the frame, the one it misses. It came from mining whole tracks instead of single crops ([models/README.md](../models/README.md#building-the-models));
averaging it with v5 or v6 gives back most of the gain (7 or 8 of 13), so it ships alone. The v8 row is the
pipeline as shipped (`runs/eval/argo_h1_vehicle_v8.json`); the pair's row on the list of 13 is from the cache
of per-frame scores. The rule (0.85, two hits) was kept from the pair, not retuned for v8.

**Police: standing or driving.** Waze's Police report is for a police car that stands (a speed trap, a traffic
stop), so a police box only counts once `wazeomatic/motion.py` (`PoliceMotion.kt` on the phone) has read the
car as standing still. While we drive, it follows corners on the road and on the car with pyramidal
Lucas-Kanade: road point pairs on one row give how fast the static world spreads apart at each row, the road
flow left over is the camera's turn (no gyro), and the car must move the way a static object standing on its
row would (flow residual at most 0.3 on the oncoming side, 0.6 elsewhere) and grow at least 0.3 times as fast
(a car driving ahead at our pace barely moves in the image, like a static one near the focus of expansion, but
does not grow). While we stand, its box must stay put. A car stays *pending*, and is not reported, until three
measurements agree. Truth comes from the Argoverse 3D tracks: each detector box of the 163 held-out clips is
matched to a projected cuboid and takes its ground speed (`tools/label_vehicle_motion_argoverse.py`, 41,996
boxes). Police cars are too few to score the check on, so every vehicle stands in for one
(`tools/eval_police_motion.py`); a track is standing under 0.5 m/s, driving over 2 m/s:

| vehicles within 30 m, verdict on the track's last frame | standing (752 tracks) | driving (314 tracks) |
|---|---|---|
| read standing (would be reported) | 46 % | 4 % |
| still pending (too few measurements: short tracks, small boxes) | 49 % | 56 % |
| of those decided while we drive: read standing | 95 % (of 343) | 10 % (of 121) |
| of those decided while we stand: read standing | 54 % (of 37) | 6 % (of 17) |

From 30 to 60 m, 37 % of standing and 10 % of driving tracks are read standing. The road-based turn estimate
is within 1.1 px a frame of the true rotation (median; from the logs' poses) and separates as well as the true
rotation does. The thresholds were chosen on these clips, so the table is in-sample for them. Through the whole
pipeline (`runs/eval/police_stopped_h1_b.json`, `--camera-geometry 47.2,1.44,0.53` for this camera), Police is
reported on all 11 clips with a standing police car that v8 finds (`ad870270` stays the one v8 misses), not on
`eb222d5d`, whose DC police SUV drives past, and on none of the 150 clips without police. The check is weakest
while we stand (the box test reads only about half the parked cars as standing) and on slow oncoming traffic.
With no police box in view it costs the grey image (about 7 ms a frame on our slowest phone) and, without a
GPS speed, a road fit once a second for the camera's own speed; with one in view, a road fit and a corner
search per followed box every frame (see the phone cost below).

**Police at highway speed.** Argoverse is city driving (median 0-45 km/h on the police clips), and a police
car on a highway shoulder passes through the view in a fraction of the frames. The 13 police logs and 30 of
the police-free ones were fetched at the camera's full 20 Hz (`<datasets>/argoverse2/fullrate_clips`), and
`tools/eval_vehicle.py clips --speedup k` keeps every k-th frame, stamped so that the pipeline still sees 6
frames a second: static objects then move as they would from a car driving k times as fast (moving traffic
moves faster than it would, which only makes the check harder). `tools/eval_police_motion.py --speedup k`
does the same over the cached 5 fps frames. Three changes came out of it:

- The car and road corners are searched again from where a static object would be when the plain search loses
  most of them (a few pyramid levels reach some 50 px; at 3x a roadside car moves twice that between frames).
- When the road fit puts its zero-spread row off the horizon, which at speed is mostly a poorly pinned fit from
  the few road corners left, the rate is fitted again with its zero held on the horizon, if that fits the
  pairs about as well (a residual within twice the free fit's; on roads it is 1-1.4 times as a rule, on a
  uniform zoom, which is not a road, some 40 times).
- The four largest car, truck and bus boxes are followed from the start (`track_vehicles`), so a car has its
  measurements when the classifier becomes sure it is police. Before, a track started with the first police
  score of 0.3, and at 3x the classifier is above 0.85 on only one to three frames of most missed cars. This
  runs only while we drive at 40 km/h or more (GPS speed, or the camera's own from a road fit once a second,
  which reads about 0.87 of the true speed): in town it costs a road fit and a corner search per box every
  frame (22 ms a frame in Python on a desktop on the Argoverse logs, against 0.3 ms with no police in view)
  and gains nothing at 1x.

| 13 police logs, 30 without, at 20 Hz | police logs reported, 1x / 2x / 3x | logs without police reported |
|---|---|---|
| before | 11 / 8 / 4 | (not run) |
| boxes followed at any speed | 11 / 10 / 8 | 0 / 0 / 0 |
| now: boxes followed at 40 km/h and up | 11 / 10 / 6 | 0 / 0 / 0 |

The two police logs the speed condition gives up at 3x (`11ba4e81`, `f61bcee1`) are slow town drives, some
12 km/h and pulling away, so even sped up three times they pass at about 35 km/h and the camera's speed reads
lower still while we accelerate. Lowering the condition to 25 km/h of camera speed does not bring them back
and loses one log at 2x. With the condition, following costs about one road fit a second in town (some 2 ms a
frame averaged on the desktop).

Over the 163 held-out logs at 5 fps the pipeline still reports 11 of 13 and none of the 150 without police
(`runs/eval/argo_h1_vehicle_gate.json`). By vehicle track (`tools/eval_police_motion.py`, share of tracks
read standing on at least two frames, which is what a report needs):

| tracks within 30 m / 30-60 m | standing, 1x | driving, 1x | standing, 3x | driving, 3x |
|---|---|---|---|---|
| before | 59 % / 46 % | 16 % / 23 % | 12 % / 13 % | 2 % / 2 % |
| now | 68 % / 52 % | 17 % / 30 % | 21 % / 25 % | 3 % / 5 % |

More tracks are decided, and somewhat more driving ones from 30 to 60 m pass; every vehicle stands in for a
police car here, so a false report also needs the classifier to call a civilian car police on two frames,
which on the 150 police-free logs and the 30 at 20 Hz it did not. At 3x (some 100 km/h on these clips) most
standing police cars are still missed: they are in view for a handful of frames.

**Cost on the phone (2026-11-28).** Timed on the slowest phone we have (OnePlus Nord N10, release build, the
`police` time of the `WazeomaticPerf` log) by playing Argoverse police clips in real time on a dry run:
`11ba4e81`, `ad870270` and `dc9077b9` at 1x, and `dc9077b9` and `2b044433` at 3x (every third frame of the
20 Hz logs, looped for 35 s). With no police box in view the check costs some 7 ms a frame, plus the road fit
once a second for the camera's speed. With one in view it fits the road every frame and follows the police box,
and at 3x, which the camera's speed puts above the threshold, the four largest vehicles too.

The time goes into the road fit's Lucas-Kanade search over its 250 corners (21 px window, 5 levels, forward and
back). At 3x more than half of those corners are lost, each after its iterations on every level, and are then
searched again from where the road would put them. Two exact changes, keeping the corner search to the mask's
box and sampling each window once, made no measurable difference. The early stop OpenCV makes on a point that
swings between two positions saves almost no iterations here (63.7 to 63.5 a point on Argoverse frame pairs),
so neither shipped. Each point is followed on its own, though, so `Flow.track` now shares the points with up
to three helper threads and finds the same points to the bit (`FlowTest`). On the desktop that takes the road
fit on these frame pairs from 33 to 11 ms at 1x and from 57 to 19 ms at 3x. On the phone:

| N10, release build | police check a frame, mean | frames over 50 ms: their mean (worst) | frames handled | frames a second, median / lowest |
|---|---|---|---|---|
| 1x, one thread | 36-52 ms | 148-166 ms (586) | 69-78 | 5.5-6.5 / 3.5-4.3 |
| 1x, with the helpers | 28-36 ms | 107-113 ms (289) | 77-82 | 5.7-6.8 / 4.1-4.5 |
| 3x, one thread | 170-298 ms | 363-526 ms (980) | 73 / 107 | 3.9-6.3 / 2.5-2.6 |
| 3x, with the helpers | 98-106 ms | 223-239 ms (482) | 133 / 136 | 5.2-6.5 / 3.0-4.1 |

"Frames handled" counts the frames the pipeline took in the same playing time: real-time video skips the
frames that arrive while it is busy, as the camera does. The helpers compete with the next frame's detectors
while both run: the detectors' median time on the frame beside a heavy check went from 161-180 to 164-190 ms at
1x and from 161-162 to 177-189 ms at 3x. But once the check outlasts the detectors they only wait, and at 3x
the phone now takes 27-82 % more frames, so a police car beside the road is measured on more of the frames it is
in view. The Pixel 9 Pro should be 2 to 3 times faster
([model-research.md](model-research.md)). A frame on which the check fails now holds its police boxes back
(`PoliceMotion.holdBack`) rather than passing them on unchecked; the desktop pipeline stops on such an error.

**Vehicle classifier, crop level.** Held-out crops of `<datasets>/vehicle_crops/val` (split by source file;
`tools/eval_vehicle.py crops --data ...`), scored at the shipped police floor of 0.85, at the 160 px input the
models were trained at:

| | v3 | v4 | v5 | v6 | v5 + v6 (ships) | v5 + v6 at 128 px |
|---|---|---|---|---|---|---|
| police crops called police (889) | 74.8 % | 74.1 % | 76.4 % | 75.0 % | 75.6 % | 68.1 % |
| dashcam civilian vehicles called police (BDD100K, 5,784) | 0.02 % | 0.03 % | 0.02 % | 0.02 % | 0.02 % | 0.02 % |
| civilian photos called police (Open Images cars, taxis, vans, 1,542) | 1.4 % | 1.2 % | 1.2 % | 1.2 % | 1.0 % | 1.6 % |
| civilian look-alikes called police (Commons: Tahoes, Explorers, taxis, tow trucks, 193) | 7.3 % | 6.2 % | 5.7 % | 7.8 % | 6.2 % | 7.3 % |
| ambulances called police (554) | 1.3 % | 0.7 % | 0.9 % | 0.9 % | 0.9 % | 2.2 % |
| fire engines called police (416) | 1.0 % | 1.0 % | 1.0 % | 1.0 % | 1.0 % | 1.0 % |

The last column is what ran before the input size was fixed. The averaged pair calls one dashcam vehicle in
5,784 police in a single frame. A report needs two such frames out of ten, so isolated misses do not reach
Waze; what does is a look-alike that stays in view, which is why the floor is 0.85 and not the 0.5 of the
argmax. v4 differs from v3 by 3,000 more ambulance photos from
six countries; v3 called Edinburgh, Toronto and Japanese ambulances police at 0.9 and above.

The val folder has grown since (303 taxi photos, 91 Argoverse look-alikes, 55 frames of police tracks and 28
of look-alike tracks), so v8 is compared with the pair on the current one (`runs/eval/vehicle_v8_crops_E.json`,
`vehicle_v5v6_crops_E.json`), at 0.85:

| | v5 + v6 | v8 (ships) |
|---|---|---|
| police crops called police (944) | 73.4 % | 71.4 % |
| dashcam civilian vehicles called police (BDD100K, 5,784) | 0.02 % (1) | 0.03 % (2) |
| civilian photos called police (Open Images, 1,542) | 0.97 % | 0.71 % |
| civilian look-alikes called police (Commons, 193) | 6.2 % | 3.6 % |
| taxis called police (Commons, 303) | 8.9 % | 1.7 % |
| Argoverse look-alikes called police (91 crops, 28 track frames) | 1.1 %, 0 % | 0 %, 0 % |
| ambulances called police (554) | 0.90 % | 0.54 % |
| fire engines called police (416) | 0.96 % | 0.48 % |

Most police crops are hand-held Commons photos; on those v8 is a little behind the pair, as on the Commons
clips below. Its gain is on dashcam views, which this folder has few of.

**Clips.** The full pipeline (`tools/eval_vehicle.py clips`, report manager as shipped, no global cooldown),
v4 at 128 px / v5 + v6 at 128 px / v5 + v6 at 160 px with two hits / v8 (ships):

| Footage | Minutes | POLICE | CRASH |
|---|---|---|---|
| dashcam drives in `assets/videos`: two Commons drives at two encodings, two UK drives, two Argoverse logs | 14.6 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 |
| Commons videos of police vehicles, mostly hand-held (19 clips) | | 9 / 8 / 10 / 8 clips | 2 / 0 / 1 / 2 clips |
| Commons videos of ambulances (13 clips) | | 0 / 1 / 2 / 2 clips | 6 / 7 / 7 / 6 clips |
| Commons videos of other responders and emergency lighting (11 clips) | | 3 / 3 / 1 / 3 clips | 7 / 6 / 5 / 3 clips |

The v8 Police report on the drives is right: the Argoverse work-zone log
(`labelled/argo_2ff4f798_workzone.mp4`) has a police sedan with its light bar on parked by the cones, which no
earlier model reported. The rows were once described as drives without police; that clip never was one.

The Police report among the other responders is "Toronto Police responding", a real police car. With the pair
the two ambulance clips that get one are false: the box is a taxi in both, a dark Edinburgh private-hire car
with a door badge (0.89) and a white Japanese taxi in Sendai (0.86). v8 drops the Edinburgh car and keeps
Sendai, and adds three false ones: a French ambulance clip (the box is road surface in a blurred pan), dark
cars under blue light at a Berlin fire scene at night, and a Toronto box ambulance, white with blue graphics,
parked at a scene (0.85 to 0.91 for several seconds). The Commons police clips v8 misses and the pair found are
a Poissy municipal police car and the unmarked New York cars.

Taxis also lead the civilian photos called police at the crop level: the pair calls 8.9 % of 303 held-out
Commons taxi photos (Japan, UK, Canada, Germany, France, Australia, New York) police at 0.85. A v7 trained with
1,894 of those photos as civilian, and with softened copies of half the crops (`--res-jitter 0.5`), brings that
to 1.3 % and, averaged with v5 and v6, takes the Commons ambulance and lighting clips to no Police report; but
on the held-out Argoverse clips it finds 6 of 9 police cars, alone or averaged, against 7 of 9 for the pair,
and the Commons police clips from 10 to 8. The pair stayed then; v8 replaced it (see above). The cached scores behind these counts are per-frame classifier scores on the pipeline's own vehicle
boxes, run through the two-hit rule.

**Partly hidden police.** A police car parked behind a hedge, a barrier or another car shows only part of its
livery, and v8 was trained on whole cars. On 400 held-out police crops with part of the car covered
synthetically, v8's police recall at 0.85 falls from 71 % to 38 % with the left 40 % covered (as behind a car
in the next lane), to 7 % with a third covered by foliage and to 12 % when the box holds only the top 60 % of
the car. A v9 trained with a partly hidden copy of half the crops (`tools/train_classifier.py --occlude 0.5`:
a band covered by another car, road-side texture rising from the bottom or one side, or a box cut to the top
or one side of the car) holds up much better on those crops, and is the same on whole ones:

| police recall at 0.85, held-out crops | v8 (ships) | v9 |
|---|---|---|
| whole car | 71 % | 70 % |
| left 40 % covered | 38 % | 61 % |
| bottom 30 % / 50 % covered | 63 % / 2 % | 66 % / 20 % |
| foliage over 35 % | 7 % | 20 % |
| box holds only the top 60 % | 12 % | 55 % |
| civilian crops called police (BDD, 5,784) | 2 | 4 |

It does not ship. On the 20 Hz clips it reports 11 / 9 / 6 of the 13 police logs at 1x / 2x / 3x against
11 / 10 / 8 for v8 in that run (no logs without police reported by either; the 2026-11-25 and 2026-11-29 runs of
v8 give 11 / 10 / 6): at speed the cars are small and in view for a few frames,
and v9 is a little less sure of them. The covered crops are synthetic, and there is no dashcam
truth for hidden police cars, so the gain cannot be checked on real drives. For the same reason the app does
not choose Waze's Hidden option for Police; every police report is a plain Police report.

Real crops came later (2026-11-29). `tools/mine_hidden_police.py` cut 1,188 crops of police cars and of the
boxes around them from ROADWork, the Argoverse logs, Commons photos and videos and BDD, labelled by hand
(`<datasets>/police_hidden_v1`): 688 visible police, 119 partly hidden, 297 not police and 84 unusable; 46 of
the partly hidden ones are borderline (some 20-30 % covered). `tools/study_hidden_police.py split` puts each
source (a ROADWork video, an Argoverse log, a Commons author or video, a BDD frame) wholly in train or in test:
sources v8 was trained or validated on go to train (by photo: other photos by the same Commons photographer can
be in test, see below), the 14 held-out Argoverse logs with police crops go to test,
and one Commons night scene in Yerevan that holds 39 of the 119 partly hidden crops goes to train so that it does
not decide the test; the rest go by a hash of the source. The 14 logs are the 13 police logs of the clip test and
7f7e4709, which the clip test counts as a log without police (its truth list leaves the far sedan out as too small
to tell); the labels call 9 of its 11 crops police, 4 visible and 5 partly hidden. The test split has 303
visible, 36 partly hidden (18 of them borderline) and 142 not-police crops from 151 sources, none of whose
photos v8 saw. The same cars can still be on both sides: 4 of the 13 held-out police logs show a police car that
is also in a log v8 trained on (see the re-run below). At the police floor of 0.85
(`tools/study_hidden_police.py score`), v8 calls 123 of the 303 visible test cars police
(41 %), 2 of the 36 partly hidden ones (6 %), and 11 of the 142 not-police boxes; v9 gets
133, 4 and 5. On real crops, then, v8 misses nearly every partly hidden police car, as the synthetic crops suggested.

A v10 is v8's recipe on v8's crops plus the study's train crops, the partly hidden ones three times
([model-research.md](model-research.md#partly-hidden-police-vehicle-v10-and-a-hidden-signal-2026-11-29)). At 0.85
it calls 3 of the 36 held-out partly hidden police cars police (v8 2; the extra one is borderline, and of the 18
clear ones both get 2), 148 of the 303 visible ones (v8 123) and 21 of the 142 not-police boxes (v8 11). On the
20 Hz clips it reports 12 / 10 / 7 of the 13 police logs at 1x / 2x / 3x (v8 11 / 10 / 6) and none of the 30
logs without police. A variant with synthetic covered copies added, v10_oc, calls 8 of
the 36 partly hidden ones police (5 of the 18 clear ones), 155 visible and 16 not-police boxes, and reports
12 / 10 / 8 police logs, but it also reports Police on one log without police at 1x: a plain white SUV half behind
another car. The BDD crops in the v9 table above (v8 2, v9 4) are police cars filed as
civilian: every BDD civilian crop these models call police at 0.85 shows a marked police car
(`configs/police_in_civilian_val.txt`). v8 stays: v10_oc fails on that false log, and v10's partly hidden gain
is one borderline crop, too few to show it is better, while it calls more not-police boxes police and ties v8 on
BDD only once the four police cars are left out. 59 test sources (175 crops) are Commons photographers that v8
also has other photos from; without them v8 calls 0 of the 20 partly hidden police cars police, v10 1 and v10_oc
3 (`tools/study_hidden_police.py v8-authors`, then `paired --skip-sources`).

A second, independent re-run of v8 and v10 (clips at 1x / 2x / 3x, BDD crops, held-out scores with a separate
onnxruntime scorer, and the Hidden signal) gave the same numbers as above. It also found: the 13 not-police
boxes v10 calls police and v8 does not are real false alarms, not label errors; 4 of the 13 held-out police
logs (f3cd0d0d, 2ff4f798,
dc9077b9, 931b76ee) show the same police car as logs v8 trained on (e4d53680, eec8ae97, 4d324eb4; embedding
cosine 0.99 or a near-identical crop), 26 test crops in all, which raises v8's and v10's absolute numbers alike
(without those 4 logs: visible 96 against 122 of 272, partly hidden 2 against 3); and 5 of 60 random test crops
(8 %) would be labelled differently, mostly visible against unusable. None of this favours v10. The v10_oc clip
runs and the 163-log runs were not repeated.

**A Hidden signal.** `tools/study_hidden_police.py hidden` tries to tell partly hidden from visible police crops
with what the app has: a crop head on v8's pooled 1,280 values (PCA to 64 values and logistic regression,
`models/police_hidden_v1.onnx`), the head's mean over the car's track so far, and the box in its frame (which
frame edges it touches, its shape and size, and how much of it the other boxes at 0.35 cover, all of them and
those nearer the camera), combined by logistic regression. The vehicle classifier's scores are not inputs.
Every choice (head size and penalty, the pooled values or a 2 x 2 grid of them, head, track mean or
combination, and the cut) was made by 5-fold cross-validation over the train sources only, and the test split
was scored once. On train the head's track mean was best (out-of-fold average precision 0.52; the head alone
0.46, the combination 0.35), and none of its cuts reached 0.9 precision over 5 crops or more; its best was
0.83 at 0.24 recall (20 of 83). On the 339 test police crops that cut flags one, a partly hidden one:
precision 1.0, recall 0.03 (1 of 36), average precision 0.28. The recall is low partly because of the cut: it
was picked on the scores of the five fold heads, whose logits run larger than those of the head fitted on all
of train (weight norms 13 to 45 against 10), so it is stricter on the test crops than on train. The average
precision does not depend on the cut, and even on train no cut of the three signals reaches 0.9 precision at
0.3 recall (best 0.79, the track mean). On test, even a cut picked on the test crops reaches at most 0.27
(track mean) or 0.33 (head) precision at 0.3 recall or more (independent re-run). The rule for a Hidden
report is 0.9 precision at 0.3 recall, so there is none:
every police report stays a plain Police report. The signal would only have chosen the report's
subtype, so it could not have removed a Police report.

The police clips that stay silent show unmarked cars (a diplomatic convoy, black saloons), a car far away, or
only a light bar at night. The CRASH events on the Commons clips are responders driving towards a camera that
pans with them: to the rule that looks like approaching a scene. A dashcam meets that only with an oncoming
responder, which leaves the frame within a second or two; the rule now also requires the responders to stand
still while we stand and ends the scene as soon as they leave the frame, which took the Commons count from 20
clips to 13 with v3, and the dashcam clips have none. There is no public dashcam footage of real crash scenes
to measure recall on; that is item 17 of the sprint 2 plan.

### Other side

The rule needs to know where a vehicle is on the road, which the boxes alone do not say. Argoverse 2 has a
vector map with every lane polygon for each log: `tools/fetch_argoverse_hazards.py --stage maps` fetches them,
`tools/label_vehicle_motion_argoverse.py` adds to each detector box matched to a 3D track whether it lies in a
lane and which way the nearest lane runs against ours (ours, other, cross), and `tools/eval_road_side.py` scores
the rule (`runs/eval/road_side_h1.json`, the held-out half: 163 logs, 38 minutes).

Vehicle boxes 8-60 m ahead whose nearest lane runs our way or the other way:

| Rule | Right when it says "other side" | Finds of those on the other side |
|---|---|---|
| old: the whole box in the left 22 % of the frame | 0.83 | 0.25 |
| ground point 3 m or more to the left | 0.81 | 0.70 |
| **ground point 4 m or more to the left** (shipped) | **0.86** | **0.54** |
| ground point 5 m or more to the left | 0.88 | 0.36 |
| ground point 6 m or more to the left | 0.90 | 0.24 |

The ground point is where the box meets the road in the flat-road camera model, the same one the blocked-lane
rule uses, so it needs the right `--camera-geometry`. Police > Other side keeps the standing-still check of
Police. On the 43 Commons emergency clips the crash results did not change (11 CRASH, no CRASH_OTHER_SIDE).

### Car on shoulder (removed 2026-11-29)

**The rule as it was** (`wazeomatic/shoulder.py`, `ShoulderCars.kt`; off by default: `--shoulder-cars` or
`--stopped-vehicle`, app setting `shoulder_cars`). A COCO car, truck or bus at 0.35 or more and 28 px or more on
its short side, whose ground point lies 8-60 m ahead and 2.5-8 m to the drive side, read as standing still by
the police check's tracker (`motion.StandingTracker`: the box's flow against the flow the road fit predicts for a
standing object), while we drive on a fast road: 13.9 m/s (50 km/h) or more on 80 % of the GPS samples of the
last 15 s, or, with no GPS sample in that time, 12 m/s or more on 80 % of the camera's own speed readings, one
every 0.5 s from the road fit (`--no-shoulder-camera-speed`, setting `shoulder_camera_speed`, turned those off).

**Argoverse 2, before.** Argoverse is city driving: our speed is 50 km/h or more on 0.2 % of the frames, so the
fast-road condition was turned off to score the rest. Of the 2,439 boxes the rule then marked, 39 % were parked
on our side outside every lane, 47 % stood in a lane on our side (queues, double parking), 4 % were moving, 3 %
of unclear speed and 7 % without a 3D track to compare with; it marked 105 of the 269 vehicles parked on our
side in its range. The camera's own speed never opened the condition on these clips (0.0 % of frames), and
Argoverse has too few frames above 14 m/s to see whether it opens on a fast road. That left highway footage to
find.

**Footage.** The UK Road DashCam set
([huggingface.co/datasets/aap9002/UK-Road-DashCam](https://huggingface.co/datasets/aap9002/UK-Road-DashCam), MIT
licence): 137 front-camera clips, 6.28 hours, of drives in England in December 2024 and February 2025, from a
Nextbase dashcam at 3840x2160 and 29.97 fps with a 10 Hz GPS fix (UTC time and speed) in its subtitle track;
left-hand traffic. `configs/shoulder_footage.csv` lists every clip with its length and the road type seen in
it, by eye. The clips stay in `<datasets>/dashcam_uk` and are not committed; no position is kept.

| Road type | Clips | Hours | Time at 13.9 m/s or more (GPS) |
|---|---|---|---|
| town (cars parked along the kerb) | 25 | 1.13 | 4.5 % |
| car park | 3 | 0.11 | 0 |
| stopped (parked, at a house) | 5 | 0.10 | 0 |
| rural (A and B roads) | 71 | 3.32 | 64 % |
| dual carriageway | 13 | 0.63 | 54 % |
| motorway | 20 | 0.99 | 68 % |

Five of the clips (0.14 h) are at night. The set holds at least one stop on a shoulder: a car and a lorry
standing in a motorway emergency area (Missed stop, below). The search for standing vehicles below found no other
on motorways, dual carriageways or rural roads; it sees only what the detector boxed.

**Method** (commit 485c0f0, "Measure the shoulder rule on UK drives"). `tools/eval_shoulder.py prep` downloads
the clips, reads their GPS speed and makes 6 fps 1080p copies, the phone's 6 inferences a second. `run` played
the clips of each of the 20 recordings one after the other on one clock through the pipeline that
`run_video.py` builds (hazard model off, it plays no part in the rule), each frame cut to the centre crop
0.205,0.16,0.795,0.75 (about 70 degrees across, as the shipped camera geometry 70,1.3,0.5 has it; that geometry
puts the horizon on the middle row, but on this crop it lies near row 0.54: Horizon, below) and resized to
1280x720, the phone's analysis size. Five copies of the rule ran on the same frames,
each with its own report manager (shipped settings, no global cooldown):

| Branch | What the fast-road condition sees |
|---|---|
| gps | the GPS speed once a second, as the app with `use_gps_speed`; the camera's speed while GPS is missing |
| gps_nocam | the same with `--no-shoulder-camera-speed` |
| camera | no GPS: the camera's road-fit speed (the app's default) |
| off | no GPS and no camera speed: the condition never opens |
| nogate | no condition (`require_highway` off): what the condition keeps out |

```
python -I tools/eval_shoulder.py prep
python -I tools/eval_shoulder.py run --out runs/shoulder --part k/4 --branches gps,gps_nocam,camera,off,nogate \
    --crop 0.205,0.16,0.795,0.75 --no-hazard --drive-side left        # k = 0..3, side by side
python -I tools/eval_shoulder.py report --run runs/shoulder --truth configs/shoulder_truth.txt --json runs/shoulder/report.json
```

`run` and `report` are the tool as of 485c0f0; its sixth branch, `camera_cal` (the camera's speed times a
scale), was not run. Every gps report and 27 of the nogate ones were looked at by eye in their frames (the
dashcam's caption band blacked out). With the frames of the search for standing vehicles below,
`configs/shoulder_truth.txt` labels 44 of the 95 nogate reports: 36 at the same moment as a frame looked at, 8
within 2.2 s of one.

**Reports** (count, and per hour):

| Road type | Hours | gps | gps_nocam | camera | off | nogate |
|---|---|---|---|---|---|---|
| town | 1.13 | 2 (1.8) | 2 (1.8) | 0 | 0 | 38 (33.5) |
| car park | 0.11 | 0 | 0 | 0 | 0 | 7 (63) |
| stopped | 0.10 | 0 | 0 | 0 | 0 | 2 (19.4) |
| rural | 3.32 | 6 (1.8) | 5 (1.5) | 0 | 0 | 29 (8.7) |
| dual carriageway | 0.63 | 3 (4.8) | 3 (4.8) | 0 | 0 | 6 (9.6) |
| motorway | 0.99 | 9 (9.1) | 9 (9.1) | 0 | 0 | 13 (13.1) |
| all | 6.28 | 20 (3.2) | 19 (3.0) | 0 | 0 | 95 (15.1) |

What they show, by eye:

| | gps | gps_nocam | nogate, 44 labelled |
|---|---|---|---|
| a vehicle on a shoulder | 0 | 0 | 0 |
| moving: overtaken slowly (9 in lane 1 of a motorway, 3 of those in rain) or slowing with traffic | 10 | 10 | 6 |
| parked (kerb, drive, forecourt, car park) | 5 | 4 | 25 |
| waiting at a junction, roundabout or entrance | 3 | 3 | 8 |
| in a lay-by | 2 | 2 | 1 |
| in a queue | 0 | 0 | 3 |
| other | 0 | 0 | 1 |

**The fast-road condition.** The drives have 85 stretches of 30 s or more at 13.9 m/s or more by GPS (2.86 h):

| Branch | Stretches it opened on | Wait to open: median / 90th pct / most | Their time open | Open outside them |
|---|---|---|---|---|
| gps | 85 of 85 | 11.9 / 12.9 / 21.0 s | 88.6 % | 730 s |
| gps_nocam | 85 of 85 | 11.9 / 12.9 / 21.0 s | 88.6 % | 712 s |
| camera | 12 of 85 | 45.5 / 135.9 / 167.5 s | 0.4 % | 3 s |
| off | 0 of 85 | | 0 | 0 |

In town the gps condition was open 2.8 % of the time and the camera one never; in the car parks and stops
neither opened. The camera reads well under the GPS speed, and the faster we drive the further under (24,491 of
its 26,796 readings had a GPS speed at the same moment):

| GPS speed | Readings | Camera / GPS: 25th pct / median / 75th pct | Camera at 12 m/s or more |
|---|---|---|---|
| 3-8 m/s | 3,753 | 0.46 / 0.60 / 0.75 | 0.6 % |
| 8-13.9 m/s | 8,014 | 0.34 / 0.50 / 0.69 | 4.3 % |
| 13.9-20 m/s | 8,563 | 0.23 / 0.37 / 0.53 | 8.3 % |
| 20-40 m/s | 4,161 | 0.10 / 0.21 / 0.41 | 15.7 % |

The same fit read 0.87 at the median on Argoverse, mostly under 14 m/s at 5 fps. Why it reads low here is not
settled. The fit gives our speed from how fast the road's flow grows down the picture (`motion.py`: that slope
times fy times the camera height), which does not depend on the horizon row while the fit is free; where the fit
fails and is held with its zero on row 0.50, it does. Of the 24,491 readings with a GPS speed, 9,486 came from a
free fit and 15,005 from a held one (its zero row 0.50 in the run's `speed.jsonl`); the free ones read a median
0.54 of the GPS speed at 3-8 m/s and 0.24 at 20-40 m/s, the held ones 0.67 and 0.20. So the wrong horizon (below)
does not explain the low reading of the free fits. One candidate for the drop with speed is the frame step: at 6
frames a second the near road moves further between two frames the faster we drive, past what the flow search
follows; it was not tested. The standing test predicts a standing object's flow from the same fit, so it likely
errs the same way: a vehicle we overtake slowly moves in the picture about as the low fit says a standing one
would, which fits the 10 moving vehicles among the 20 gps reports.

Without GPS, the app's default, the condition was open for about 40 s in all on the fast stretches (0.4 % of
2.86 h) and the rule made no report: the default was in effect not measured on fast roads. The `camera_cal`
branch, which scales the camera's speed up, was not run.

**Standing vehicles by GPS, without the rule.** To find what the rule should have reported, `boxes` kept every
car, truck and bus box past the rule's floors, 6-70 m ahead and 1.5-10 m to the left, on the 85,487 frames at
11 m/s or more by GPS (3.96 h), and `stops` linked them into tracks on the ground plane and kept those that came
nearer at 0.6-1.5 times our GPS speed over 4 boxes and 0.5 s or more:

```
python -I tools/eval_shoulder.py boxes --out runs/shoulder_boxes --part k/4 --crop 0.205,0.16,0.795,0.75 \
    --no-hazard --drive-side left                                     # k = 0..3, side by side
python -I tools/eval_shoulder.py stops --boxes runs/shoulder_boxes --truth configs/shoulder_truth.txt
python -I tools/eval_shoulder.py stops --boxes runs/shoulder_boxes --truth configs/shoulder_truth.txt \
    --ratio 0.45,0.6 --out runs/shoulder_boxes/stops_low.jsonl
```

That gave 47 standing tracks, with the horizon on row 0.50 as the rule had it (the distances, zones and closing
speeds here and in the next two paragraphs are what that row reads; Horizon, below). By eye from four frames
each: 24 parked (14 in town, 10 on rural roads), 13 moving (4 in slow lane-1 motorway traffic, 1 in slow town
traffic, 3 ahead of us in our lane, 5 coming the other way round bends), 7 at junctions or entrances, 3 signs
read as vehicles, and none on a shoulder. 40 pass through the rule's zone. The rule reported one of them with GPS
(a car at the kerb, 241220_141410_027 at 74.4 s) and two others without the condition (a car on a paved strip,
shop signs); its own standing test read 15 of them as standing at some frame without the condition and 3 with
GPS.

Their closing speed was 0.61-1.21 times our GPS speed, 30 of them at 0.75 or less, so a standing vehicle could
fall under the window. The window 0.45-0.6 (the last command) holds 61 more tracks. The 32 not on town clips were
looked at the same way: 17 parked, 9 moving, 5 at junctions, 1 unclear (a car on a service road beyond the
verge), and none on a shoulder; the 29 on town clips were not. The nearest to a stop on a shoulder in both
windows are two vans parked on the verge of slower roads, at 45 and 46 km/h (241223_110546_101 at 151.8 s,
241223_133026_107 at 117.1 s).

Vehicles standing beside fast roads mostly read under 0.45. Of the 7 standing vehicles among the 20 gps reports,
only the town car of 241220_141410_027 came out standing (0.71); the best track near each of the other six read
0.33-0.57, four of them under 0.45. On motorways and dual carriageways, 213 tracks in the rule's zone of 4 boxes
or more over 0.5 s or more read 0-0.45. The 19 at 0.30-0.45 were looked at by eye (three frames each: first,
middle and last box): 2 are the stop in the emergency area (Missed stop, below), 4 lorries in lay-bys, 2 cars
parked at a roadside stall, 4 vehicles at junctions, 6 moving with traffic and 1 unclear. The 194 under 0.30
were not looked at.

**Horizon.** On this crop the horizon lies near row 0.54, not on the middle row where the shipped geometry and
every run here put it. Lane-line vanishing points (straight segments of lane lines and road edges, left and
right, met per frame) on 229 frames of 25 motorway and dual-carriageway clips at 20 m/s or more put it at a
median row 0.539 (quartiles 0.533-0.543), and the far end of a straight motorway sits on about 0.54 by eye
(241220_133503_016, 241221_111940_057, 241221_140418_069). The 7 stops beside roads we drove at 15.7-27.2 m/s
(the six standing vehicles among the gps reports outside town, and the missed stop below) come nearer at a
median 0.38 of our GPS speed with the horizon on row 0.50, 0.91 on row 0.54 and 1.16 on row 0.55 (the two
longest tracks of each in the rule's zone). With the horizon 0.04 too high, a ground point d rows below the true
horizon reads as d + 0.04: its distance and side read d/(d+0.04) of what they are (0.80 at 10 m ahead, 0.58 at
30 m), and a standing vehicle comes nearer at the square of that (0.65 at 10 m, 0.34 at 30 m, 0.17 at 60 m). The
window 0.6-1.5 then keeps a standing vehicle only within about 12 m, the floor 0.45 within about 20 m. The row is
not the same on every road: on rural and town roads some standing vehicles read well over 1 on row 0.54 (the
town car of 241220_141410_027 at 1.8-6.6, against 0.71 on row 0.50). Everything above ran with the horizon on
row 0.50: the rule's zone, its standing test, its reports and misses, and the search.

**The search with the horizon on row 0.54.** `stops --camera-geometry 70,1.3,0.54` takes the ground points of
the same boxes again with the horizon on row 0.54:

```
python -I tools/eval_shoulder.py stops --boxes runs/shoulder_boxes --truth configs/shoulder_truth.txt \
    --camera-geometry 70,1.3,0.54 --out runs/shoulder_boxes/stops_h054.jsonl
```

That gives 142 standing tracks. The 42 in the rule's zone on motorways and dual carriageways and the 35 on rural
roads were all looked at the same way: on motorways and dual carriageways 26 moving with traffic, 6 at junctions,
4 in lay-bys, 3 parked, 1 unclear and 2 on a shoulder (the missed stop below); on rural roads 25 parked, 5 at
junctions, 3 moving, 1 in a lay-by and 1 unclear. Of the other 65 (62 on town clips), 38 carry a label from the
looks above, none on a shoulder; 27 in town were not looked at. The boxes were kept for the zone as row 0.50
reads it, which leaves out vehicles near our lane far ahead (one 2.5 m to the side was kept only within about
28 m, one 3.5 m to the side within about 55 m), and `boxes` was not run again with the horizon put right. The
search sees only what the detector boxes: a stop it misses is not counted.

**Missed stop.** On 241221_140718_070, a motorway driven at 27.2 m/s by GPS, a dark car and a lorry stand in an
emergency area on our side (SOS sign, orange surface), passed at 35.0-35.5 s. Emergency areas take the place of
the hard shoulder on motorways without one, so this is a stop on a shoulder. The rule's standing test read the
car as standing on one frame (34.53 s, in the gps and gps_nocam branches, 12.6 m ahead and 3.8 m to the side as
row 0.50 reads it); a report needs 3 hits in 10 frames, and no branch reported it. The search's tracks of the
two read 0.41 (the car, 34.03-34.87 s) and 0.32 (the lorry, 34.53-35.70 s), under its 0.45 floor; on row 0.54
they read 0.91 and 0.65, and both stand. Found: 0 of 1.

**Cost.** The rule's own time a frame on the desktop (Python, the four parts side by side), over all 135,612
frames; the whole pipeline took 23.1 ms a frame on the mean:

| Branch | Mean | Condition closed: median / 90th pct | Open: median / 90th pct / most |
|---|---|---|---|
| gps | 0.78 ms | 0.18 / 0.31 ms | 0.19 / 0.38 / 110 ms |
| gps_nocam | 0.61 ms | 0.16 / 0.28 ms | 0.17 / 0.35 / 125 ms |
| camera | 3.48 ms | 0.19 / 12.0 ms | 0.17 / 8.8 / 38 ms |
| off | 0.24 ms | 0.14 / 0.26 ms | |
| nogate | 4.42 ms | | 0.20 / 14.6 / 248 ms |

Without GPS the camera's speed costs a road fit every 0.5 s (the camera row). The rule was not timed on a phone;
the police check, which follows boxes with the same tracker, costs 28-36 ms a frame on the N10 at 1x with its
helper threads and a police box in view (Cost on the phone, above).

**Decision: removed.** On by default needed no false reports on the parked-car footage and real finds; it has
neither. With GPS it made 20 reports in 6.28 h (1.8 an hour in town, 9.1 on motorways), none of a vehicle on a
shoulder, and it missed the one stop on a shoulder the footage is known to hold (0 of 1). Without GPS, the app's
default, the condition was open for about 40 s on the fast stretches and the rule made no report, so the default
was in effect not measured on fast roads. All of it ran with the horizon 0.04 too high; putting it right moves
the zone and the standing test, but not the low reading of the free road fits that the condition and the
standing test lean on. Kept off, it would stay a setting that reports nothing without GPS and only false reports
with it. Removed on both pipelines:

* `wazeomatic/shoulder.py`, `ShoulderCars.kt` and their tests; the scene analyzer no longer runs it, and the
  odometer takes the camera's speed from the police check alone;
* the flags `--shoulder-cars` (`--stopped-vehicle`) and `--no-shoulder-camera-speed`;
* the app settings `shoulder_cars` and `shoulder_camera_speed`: the settings step to version 2 drops their
  stored values (`Settings.migrate`, `SettingsTest`);
* the `scene_car_on_shoulder` label, and the type in the light guard's dark list (the status line now says
  "Dark: pothole, crash, signal, traffic reports paused").

The key `HAZARD_SHOULDER_CAR_STOPPED` stays in the schema, the macro, the mock Waze and the Waze reader, so an
event over TCP (the Pi) can still carry it. `tools/eval_shoulder.py` keeps `prep`, `boxes` and `stops`; `run`
and `report` went with the rule and are in 485c0f0.

A new attempt needs, first, the camera geometry set right on its footage (here the horizon on row 0.54, not
0.50: `boxes --camera-geometry 70,1.3,0.54`) and more stops on a shoulder or verge at speed than the one above;
then a standing test on the GPS speed rather than the road fit (the search above is one); a way to tell a
shoulder from a lay-by, a junction mouth or a drive (12 of the 79 tracks looked at first were at junctions; 2 of
the 20 reports and 4 of the 19 tracks at 0.30-0.45 were in lay-bys); and night footage (the 5 night clips are
dark to the light guard on every frame and gave no standing vehicle).

### Blocked lane

Scored against the 3D cuboids of Argoverse 2 (100 logs selected for road works, 26.7 minutes, front camera at
5 fps; `tools/eval_lanes_argoverse.py`). The truth is a moment with at least three cones or drums 3-40 m ahead,
two of them inside our lane, held without a break; the side is where their median stands.

| Rule | Truth held 1.5 s: precision / recall | Truth held 1.0 s: precision / recall | Side right on hits (1.5 s / 1.0 s) |
|---|---|---|---|
| before: cones in fixed image strips | 0.16 / 1.00 | 0.27 / 1.00 | 0.75 / 0.69 |
| now: flat-road camera model | 0.46 / 0.75 | 0.77 / 0.77 | 0.83 / 0.80 |

The old rule fired in 49 of the 100 clips, the new one in 13. `lane_reach` 0.8 was chosen from ten settings on
these same clips (`--cache ... --sweep`), so the second row is tuned in-sample; the camera model itself and the
other parameters were set before. Most remaining false alarms are cones on a curve, where a flat straight road
puts them in the wrong lane. A Waze user who sees a closed lane holds the 1.0 s definition; the 1.5 s one is
there to show how the numbers move.

The second Argoverse fetch added logs that were never used for tuning. On the held-out half of all logs
(`--clip-half 1`, 163 clips, same geometry), the 109 clips outside the original 100 have no blocked lane by
the label definition and get no Blocked lane report; the 54 inside it give 4 of 6 found with no false report
(1.0 s) and 3 of 5 with one false report (1.5 s) (`runs/eval/lanes_h1*.json`).

### Construction and the other hazard rules

Every rule at once (hazard model, COCO, vehicle classifiers, scene rules; `tools/eval_vehicle.py clips --hazard
--clip-half 1 --step 1`) on the 163 held-out Argoverse clips, 37.9 minutes of city driving in six US cities.
Construction is scored against the 3D labels with `tools/eval_construction_argoverse.py`: a clip is a work
zone when a cone, drum, message-board trailer or flagger with lidar points stands 3-40 m ahead in view and at
most 10 m to the side for a second, and has none when no such object is within 80 m; the 60 clips in between
are left out.

| Report | Result |
|---|---|
| Construction | 85 of 86 work-zone clips reported (recall 0.99); 3 of the 17 clips without a work zone get one (precision 0.97). The v3 model: 81 of 86, the same 3 false |
| Animal | none (a dog on a walk beside its owner was reported before the pet rule) |
| Object | none (two false ones before the debris road rules: a vent on a building front and the legs of a man crossing) |
| Pothole, Broken traffic light, Crash, Traffic | none (Argoverse has no pothole labels, so this only says there was no false one; a real dashcam pothole is in the next section) |
| Police | 12 of 13, none false (vehicle v8; the table above) |

Construction reports without a labelled work zone, checked by eye: striped delineator posts on the pavement
and a row of posts with fencing at a work site (both labelled as bollards in Argoverse, so real work zones the
labels miss), and an "END ROAD WORK" sign (a construction sign, but it marks where the work zone ends: telling
the two apart needs the text). A fourth, a pedestrian in an orange T-shirt taken for a worker at 0.61, is why a
worker box now needs 0.6 to count: replayed on cached detections (`tools/cache_detections.py --clip-half 1`)
that drops it and no work-zone clip, and on the val clips of `tools/eval_events.py` (1,201 clips, `--zoom-crop
--limit 120 --frames 8 --seed 1`) it keeps all 310 Construction events and drops one false one.

These rows are the shipped hazard model v4 (`runs/eval/argo_h1_hazard_v4b.json`). Object on the road is also
measured on Lost and Found, frames of small obstacles on German roads (boxes, tyres, crates, bins) from a
camera like a dashcam: with `--data <datasets>/laf_yolo` on 120 frames with an obstacle and 120 without (8
jittered frames each), 66 of 120 obstacles are reported and 8 of the 120 frames without one get a report
(recall 0.55, precision 0.89). The debris floor of 0.5 is chosen on these frames (0.4: 0.59 / 0.84; 0.6: 0.50 /
0.92), so they are in-sample for it; how v4 compares with v3 is in [model-research.md](model-research.md#hazard-v4-debris-2026-11-14).

### Traffic: what the camera can tell about our own speed

Both Traffic reports rest on the camera-only speed estimate (`EgoMotion`; GPS speed replaces it only when
`use_gps_speed` is on, and it is off by default). The same speed state decides when a lit responder counts for
Crash (approaching while we are not stopped, or standing while we are not moving), whether the Police check
judges a car against the road (we move) or against its own box (we stand), and whether the road
fit that gives the camera's own speed is tried. Argoverse 2 logs carry the car's true pose, so every frame of
the 163 held-out clips has a true speed (`tools/eval_ego_argoverse.py --cache runs/cache/argo_h1.jsonl`, 5 fps
like the phone, first second of each clip and speeds within 0.3 m/s of a cut-off not scored):

| true speed | frames | read stopped | read slow | read moving |
|---|---|---|---|---|
| stopped (< 0.8 m/s) | 1,047 | 91.4 % | 8.3 % | 0.3 % |
| slow (0.8-6 m/s) | 3,482 | 11.2 % | 59.1 % | 29.6 % |
| moving (> 6 m/s) | 5,216 | 5.5 % | 69.9 % | 24.6 % |

In city driving the estimate tells stopped from moving, but not slow from moving: its score stops rising above
about 3 m/s (median 1.6-1.8 at every speed from 3 to 15 m/s). The rules as first written leaned on exactly that. Replayed on
150 s windows chained from held-out clips (no red-light veto, so a worst case), the old Heavy rule fired on
293 of 462 windows of free-flowing traffic (mean true speed above 6 m/s), and the old Standstill rule, which
wanted every frame of 75 s read as stopped, fired on 1 of 500 75 s windows chained from real stops. Both rules now count stopped time
instead:

| rule | fires on slow windows (mean < 4 m/s) | on free-flowing windows (> 6 m/s) |
|---|---|---|
| Heavy, old (slow share 0.75, two stops) | 241 of 459 | 293 of 462 |
| Heavy, shipped (also 30 % stopped, slow share 0.5) | 215 of 459 | 1 of 462 |
| Heavy, old rule on the true speed (what GPS would give) | 430 of 459 | 0 of 462 |

| rule | fires on 75 s of real stops | on 75 s windows of driving |
|---|---|---|
| Standstill, old (every frame stopped) | 1 of 500 | 0 of 1,000 |
| Standstill, shipped (90 % stopped, at most 1 % moving) | 499 of 500 | 0 of 1,000 |

The thresholds were chosen on these windows. The other Argoverse cache (`runs/cache/argoverse.jsonl`, the first 100
logs, 54 of them also in the held-out half) gives the same picture: old Heavy 311 of 471 free-flowing windows,
shipped 4 of 471 with 406 of 463 slow ones; shipped Standstill 208 of 500 stop windows (old 68), none on
driving. The stopped stretches are short (about 3 minutes in all, chained), the windows are made of 15 s clips joined end
to end, and none of this is a real jam: it measures the speed estimate under the rules, not a Traffic report
on a real jam, which still needs footage of one. The eight dashcam drives of `assets/videos` (14.6 min)
give no Traffic report before or after the change. Turning on `use_gps_speed` is the bigger gain where the phone has a
fix.

The replay behind these two tables is not in the repo. `tools/eval_ego_argoverse.py --windows 500 --seed 0` now
replays the shipped rules through `SceneAnalyzer` on windows chained the same way, once with the vehicles the
clips show and once with a vehicle ahead and three in view held on every frame, so that only the speed state
decides. With the vehicles held, Standstill fires on 128 of 500 stop windows (500 on the true speed) and on none
of 500 driving windows; Heavy on 264 of 500 slow windows (221 on the true speed) and on none of 500
free-flowing ones. Its stop windows hold every frame under 0.8 m/s, the first frames of each stop and creeping
at 0.5-0.8 m/s included, and those read stopped on 87.6 % of frames, under the 90 % Standstill wants: that is
why it fires far less often here than in the table above. With the vehicles the clips show, Standstill fires on
9 of the 500 stop windows (25 on the true speed): a stop chained from these clips seldom has a vehicle ahead on
70 % of its frames. On the first-100 cache, with the vehicles held: Standstill on 234 of 500 stop windows,
Heavy on 470 of 500 slow and 2 of 500 free-flowing windows.

**Open roads.** Argoverse is city driving. On open roads the estimate also reads a moving car as stopped. The
UK Road DashCam clips (Nextbase, 30 fps, three minutes each) carry the car's GPS speed in the MP4, a `$GPRMC`
sentence every 0.1 s, and the camera burns the same speed into the strip at the bottom of the picture in mph.
The strip trails the `$GPRMC` track by about 1 s, so the two differ while the speed changes (braking on clip 009:
37 mph on the strip at 36 s, 33.3 mph on the track); at a steady speed they agree within about 1 mph by eye (104
readings on five clips, three more on clip 006). The frames are matched to the track by the subtitle packet
times, which differ from the sentence times by at most 0.06 s on clips 006, 009, 050 and 056. `tools/eval_ego_dashcam.py` scores 22
clips of four kinds against it with the same cut-offs (not scored: the first second, 2 s around each change of
the true state, since the GPS reads a start late, and speeds within 0.3 m/s of a cut-off). Share of frames
read stopped:

| true state (clips) | frames at 10 fps | 10 fps | 6 fps | 3 fps | 2 fps |
|---|---|---|---|---|---|
| stopped, all 22 | 5,389 | 97.6 % | 99.2 % | 99.3 % | 99.3 % |
| slow (0.8-6 m/s), all 22 | 7,075 | 45.7 % | 48.2 % | 50.7 % | 57.0 % |
| moving (> 6 m/s), all 22 | 20,735 | 40.6 % | 50.2 % | 63.1 % | 73.9 % |
| moving: dual carriageways at 25-31 m/s (5) | 8,950 | 50.9 % | 64.6 % | 83.6 % | 93.9 % |
| moving: open roads at 14-23 m/s (6) | 9,947 | 38.5 % | 46.0 % | 55.1 % | 65.0 % |
| moving: town (6) | 1,299 | 1.0 % | 1.8 % | 5.6 % | 28.7 % |
| moving: queues and lights (5) | 539 | 3.5 % | 4.3 % | 7.2 % | 16.7 % |

UK 006, the open-road drive in `assets/videos` (median 40 mph), reads stopped on 504 of its 1,715 scored frames
at 10 fps and 406 of 1,029 at 6 fps. The score is a median over everything outside the hood band and the vehicle and person
boxes; on an open road most of that is sky, smooth asphalt and grass, which hardly change from one frame to the
next at any speed.

**The textured option.** `--ego-textured` on the desktop, `ego_textured` on the phone, off by default: the
score counts only the textured part of the lower picture (the top 35 % is masked as well, and so is every pixel
whose gradient is under 4 grey levels in both frames) and is the median change of the gradient relative to its
size, with its own thresholds (0.15 and 0.35). Both pipelines compute it, with mirrored tests. The same clips
with `--ego textured=1`, share read stopped:

| true state | shipped, 10 fps | textured, 10 fps | shipped, 6 fps | textured, 6 fps |
|---|---|---|---|---|
| stopped | 97.6 % | 98.2 % | 99.2 % | 99.2 % |
| slow | 45.7 % | 59.3 % | 48.2 % | 60.7 % |
| moving | 40.6 % | 6.7 % | 50.2 % | 8.3 % |
| moving: dual carriageways | 50.9 % | 0.7 % | 64.6 % | 2.3 % |
| moving: open roads | 38.5 % | 13.4 % | 46.0 % | 15.3 % |

At 3 and 2 fps a moving car reads stopped on 21.6 % and 37.1 % of frames; UK 006 reads stopped on no frame at
10 and 6 fps. Slow frames,
most of them a crawl in town, read stopped more often (town: 68.8 % against 51.0 % at 10 fps). On Argoverse it
reads 96.0 % of stopped frames stopped, 8.2 % of slow ones and none of the moving ones (shipped: 91.4, 11.2 and
5.5 %), but it does not tell slow from moving either (median score 0.22 at 0.8-3 m/s, 0.34-0.40 from 3 to
15 m/s). On the replayed windows with the vehicles held, Standstill fires on 314 of 500 stop windows (shipped
128) and none of the driving ones, Heavy on 374 of 500 slow windows (shipped 264, true speed 221) and none of the
free-flowing ones; on the first-100 cache Standstill on 298 (234), Heavy on 489 slow (470) and 0 free-flowing
(2) windows.

It stays off by default because of the event checks. Without GPS, the shipped estimate against `--ego-textured`
(after `--` for `tools/eval_vehicle.py`), the same commands on the same machine:

| check | shipped | `--ego-textured` |
|---|---|---|
| the 12-minute clip check and a 227-clip synthetic recall run (`tools/eval_events.py`; neither builds the scene layer) | 2 events (UK 006's cones and one on the daylight clip); recall 0.555, precision 0.942 | identical |
| UK 006 drive log (`run_video ... --drive-side left --clip-clock`) | one Construction at 1:15.7; camera road fit 27 s of 180 s | the same |
| eight dashcam drives of `assets/videos` (14.6 min, `clips --hazard`) | 5 Construction, 2 Blocked lane, 1 Police | the same |
| Mendeley pothole clip (`--hazard --step 1`, next section) | none | none |
| the 22 UK clips (63.9 min, `--hazard --step 5 --drive-side left`, run before the Car on shoulder rule was removed, with it on) | 12 Construction, 6 Pothole, 1 Crash, 2 Standstill, 2 Heavy | one Crash more (clip 009, false); one Construction fewer (clip 025), a timing effect of the tool, not of the option (below) |
| Argoverse held-out half (37.9 min, every rule, Car on shoulder included as it then was, `--step 1`) | 110 Construction, 6 Blocked lane, Police 11 of 13, none false | Police 10 of 13 (931b76ee lost) |
| Argoverse 20 Hz police logs sped up 1x, 2x, 3x | Police 11, 10, 6 of 13, none false | Police 11, 11, 7 of 13, none false (f3cd0d0d found at 2x and 3x) |
| Commons responder videos (12.8 min) | 10 Crash, 2 Police | 9 Crash (an ambulance in Edinburgh) |
| Police standing check per track (`tools/eval_police_motion.py`, 1x): standing cars passed at 0-30 / 30-60 / 60+ m; moving cars passed | 0.52 / 0.49 / 0.16; 0.09 / 0.13 / 0.05 | 0.52 / 0.50 / 0.19; 0.10 / 0.15 / 0.05 |
| Other side and the old Car on shoulder marks (`tools/eval_road_side.py` as it then was) | other-side precision and recall as in Other side above; 133 of 269 parked cars marked | other side the same; 136 of 269 |

No Traffic report, and none from the Car on shoulder rule while it was in, appears or disappears. What changes:

- A false Crash appears on UK clip 241220_131402_009 at 42-43 s, where we slow from 2 to 1 m/s behind an
  orange van that the vehicle classifier takes for an ambulance with lights. The shipped estimate reads us
  stopped there, which keeps the van out of the Crash rule; the textured one reads slow, which is right. Any
  estimate that reads this stretch correctly reports it: the error is the classifier's.
- A true Police report is lost on Argoverse 931b76ee. We pull away past a standing police car, and the textured
  estimate reads us stopped up to 3.4 s into the clip, at 2.5-3.4 m/s (the shipped one reads slow from 2.8 s).
  While we read stopped, the check compares the car with its own box, which moves because we do, so the car
  never reads as standing.
- A true Police report is gained on Argoverse f3cd0d0d at 2x and 3x, a DC police sedan standing ahead: the
  shipped estimate never lets it read as standing there (at 2x, of the 45 frames with its box over the police
  floor, 37 read moving and none standing), the textured one does (36 of 45 standing, and it is reported).
- One of the two Construction reports on UK clip 241220_140810_025 is missing, but not because of the option.
  Nothing on the Construction path reads the speed state, and `tools/eval_vehicle.py` times the 60 s per-type
  cooldown on the wall clock, so whether a repeat gets through depends on how fast the machine runs (those 12
  clips took 41 min for the shipped run and 28 min for the textured one). On the clip clock
  (`run_video --clip-clock --step 5 --global-cooldown 0 --drive-side left`) the clip gives one
  Construction, at 83.9 s, with either estimate: the second one in the shipped run is a repeat of the same cones
  that the slower run let through.
- One Crash fewer on the Commons videos, an ambulance driving past in Edinburgh: the Commons Crash events are
  responders driving towards a camera, not scenes (see Crash above), so this is one false report fewer.

### Pothole on a real dashcam

The pothole numbers in [model-research.md](model-research.md#training-and-evaluation-procedure) come from
labelled still frames. The one public dashcam video with potholes found so far, `Dashcam-Front.mp4` of the
Mendeley pothole set (tp95cdvgm8 v1, CC BY 4.0; 34 s, 1080p, a UK residential street, not redistributed here),
gives **no report** with every rule on (`tools/eval_vehicle.py clips --hazard --step 1`): the pothole is
missed, and nothing false is reported either. The potholes in it are shallow and small (frames 840-880, in the
bottom fifth of the picture); the model gives them under 0.3 in the full frame and in the zoom crop. Moving the
zoom crop down to rows 35-85 % raises the best pothole score in that stretch to 0.65, but every box above the
0.45 floor is on the painted give-way triangle beside the potholes, not on a pothole, so the crop stays where it
is. Small UK-style potholes seen from a car are a gap in the training data; footage from the team's own mount
(sprint 2 item 6) is the planned fix.

The other way round, hazard v4 makes one false Pothole report on real footage: 9 s into
`assets/videos/uk_dashcam_006_1080p.mp4`, on wet asphalt with tyre tracks (scores 0.47-0.63 over about a
second; v3 reports nothing there). The rest of the 14.6 minutes of dashcam drives give no false Pothole. What the floor
buys (`tools/eval_events.py --zoom-crop --limit 120 --frames 8 --seed 1`, `runs/eval/pothole_floor_*`):

| pothole floor | pothole event recall (synthetic clips) | precision | false Pothole, 14.6 min of real drives |
|---|---|---|---|
| 0.45 (shipped until 2026-11-22) | 0.56 | 0.99 | 1 |
| 0.50 | 0.51 | 0.99 | 1 |
| 0.55 (ships) | 0.43 | 0.99 | 0 |

The floor went up to 0.55 on 2026-11-22: a false report on real footage counts for more than 13 points of
recall on synthetic clips, and the one real dashcam pothole is missed at either floor. `report_class_conf`
(phone) and `--report-class-conf pothole=0.45` (desktop) set it back.

### Animal on a real dashcam

`Metskitsed autoteel.webm` from Wikimedia Commons (CC0; 8 s, 1080p, a dashcam on a snowy forest road in
Estonia) has a roe deer crossing the road about 20 m ahead for about a second (frames 80-102). With every rule
on it gives **no report**. COCO has no deer class, and the deer in its winter coat against snow is found in
1 of 17 frames by the shipped nano (dog 0.70), 2 by yolo11s and 3 by yolo11l (dog 0.54-0.66), short of the 3
hits in 10 frames a report needs. A bigger COCO model does not close this, so the fix is an animal class trained on
dashcam frames of deer, elk and moose; until then Animal is reported only for animals the COCO model knows
when they stay in view, and a deer crossing quickly is likely to be missed.

### Weather

The weather classifier on 2,425 BDD100K frames held out by file hash (`tools/eval_scene.py`), one frame at a
time, before the smoothing and hold times of the rules:

| BDD label | frames | classified as that label |
|---|---|---|
| clear (clear, partly cloudy, overcast) | 800 | 96 % |
| rain | 800 | 75 % |
| snow | 800 | 82 % |
| fog | 25 | 12 % (3 frames) |

On clear frames no single frame clears the Fog threshold (fog above 0.70), and 1.5 % clear the rain threshold
of Slippery road (rain above 0.65); on rain frames the rain threshold holds in 70 %. The reports need the
smoothed probability above the threshold for 20 s (fog) and 60 s (rain), so isolated frames do not reach
Waze. These numbers are at the 224 px input the model was trained at (`runs/eval/scene_topview_224w_160s.json`);
fed 128 px frames, as the pipeline did before the input size was read from the model, clear frames met the
fog threshold in 1.0 % and the rain threshold in 3.3 %, and rain frames 62 %. Real fog is rare in BDD100K
(25 val frames): at 224 px a fog threshold as low as 0.4 still catches only 3 of them. A second check
uses DAWN (real road pictures in adverse weather, gathered from the web; evaluation only, see NOTICE.md):
a single picture clears the fog threshold in 46 % of its 300 fog pictures (52 % at 128 px) and the rain
threshold in 60 % of its 200 rain pictures (62 %), and 17 rain pictures come out as fog (31 at 128 px). A
fog threshold of 0.6 would add two points of fog recall, so it stays at 0.70.

### Night and bad weather

Everything above is daylight footage. There is no dashcam video of a night or rain drive in the repository or
the datasets, so night, rain and fog are measured on BDD100K stills instead: US dashcam frames, one per drive,
each labelled with a time of day and a weather, so that night and day come from the same cameras in the same
cities. `tools/eval_conditions.py` runs each frame through the shipped models the way the pipeline does
(hazard model with its zoom pass, COCO model, vehicle classifier v8 on the four largest vehicles, weather
classifier) and then through a fresh report manager with one-frame persistence and no cooldowns, so every
per-detection rule applies: the 0.40 bar and the label floors, the 10 % hood zone, the livery, pet and
on-the-road checks. A type "fires" on a frame when one of its detections gets through.

This is a frame-level measurement, not an event-level one. A report needs 3 hits in 10 frames and survives the
cooldowns, so these rates are not report rates; the ratio between conditions is the part to read. BDD100K labels
no cones, potholes or debris, so a firing is not known to be false until it is looked at; every firing is
written to a contact sheet (`--sheets`) and the Pothole and Construction ones were checked by eye. The hazard
and COCO models never saw BDD100K. The vehicle and weather classifiers were trained on BDD frames, so they run
only on the 15 % held out by file hash; clear and snowy frames are taken from that held-out part only, rain and
fog from every frame (so that rain has 1,000 frames a condition), with Police and the weather rules counted
over the held-out ones. DAWN (web pictures of roads in fog and rain, evaluation only) is a second check with no
clear pictures to compare with.

```
python tools/eval_conditions.py --out runs/eval/conditions.json --sheets runs/eval/conditions_sheets
```

| Condition (BDD100K unless DAWN) | frames | Construction | Pothole | Object | Animal | Police | fog / rain rule | dark |
|---|---|---|---|---|---|---|---|---|
| day, clear | 1,000 | 188 (18.8 %) | 2 (0.2 %) | 1 | 0 | 0 of 1,000 | 0 % / 0.8 % | 1.5 % |
| dusk, clear | 615 | 81 (13.2 %) | 3 (0.5 %) | 1 | 0 | 0 of 615 | 0 % / 1.9 % | 6.7 % |
| night, clear | 1,000 | 60 (6.0 %) | 10 (1.0 %) | 0 | 0 | 0 of 1,000 | 0 % / 1.4 % | 91.9 % |
| day, rain | 1,000 | 201 (20.1 %) | 7 (0.7 %) | 0 | 0 | 1 of 141 | 0 % / 69.5 % | 1.5 % |
| night, rain | 1,000 | 53 (5.3 %) | 6 (0.6 %) | 0 | 0 | 0 of 152 | 0 % / 70.4 % | 85.9 % |
| day, snow | 300 | 38 (12.7 %) | 1 (0.3 %) | 0 | 0 | 2 of 300 | 0.3 % / 1.3 % | 1.3 % |
| night, snow | 300 | 11 (3.7 %) | 3 (1.0 %) | 0 | 0 | 0 of 300 | 0 % / 0.7 % | 88.3 % |
| fog (any time of day) | 143 | 9 (6.3 %) | 0 | 0 | 1 | 0 of 25 | 2 / 2 of 25 | 39.9 % |
| DAWN fog | 300 | 16 (5.3 %) | 10 (3.3 %) | 0 | 0 | 1 of 300 | 46 % / 19 % | 0.3 % |
| DAWN rain | 200 | 9 (4.5 %) | 5 (2.5 %) | 0 | 0 | 0 of 200 | 4 % / 60 % | 2.0 % |

The weather rules are single frames above the thresholds (fog 0.70, rain 0.65), before the smoothing and the
20 s and 60 s holds of the reports. "dark" is the share of frames whose light level (below) is under the
guard's threshold of 40; on a still there is no smoothing or hold time. Crash, Broken traffic light, Traffic
and Blocked lane need video and are not in the table.

What the firings are, by eye:

* **Pothole.** Every night firing (19 of 2,300 frames) is on lane paint, crosswalk or stop-line markings, a
  road diamond or a drain grate lit by the headlights, or on a windscreen full of raindrops; none is a pothole.
  In clear weather the class fires five times as often at night as by day (10 against 2 of 1,000; Fisher p =
  0.04; clear and snowy together 13 against 3 of 1,300, p = 0.02). Rain raises it by day too: 7 of 1,000 rainy
  daytime frames, one of them on what looks like a real water-filled pothole and six wide boxes over wet
  crosswalks and lane paint, against 6 of 1,000 rainy night frames. The two clear daytime firings are a manhole
  cover and a lane line.
* **Construction** fires a quarter as often at night as by day (5.4 % of night frames against 18.6 %). Of the
  120 daytime clear firings on the first sheets about 64 are not work zones (barricades read into concrete
  medians and bridge parapets, signs on buildings, flexible posts), about 10 % of frames; of the 60 night clear
  firings about 27 are not (clusters of headlights or tail lights read as a barricade, dark boxes read as a
  sign, a lit number plate), about 2.7 % of frames. Fewer false firings at night, and fewer real ones: the cones
  and signs it does find are the ones the headlights light.
* **Object, Animal, Police** are rare in every condition: no Object or Animal at night, Police on 3 of 1,441
  classified daytime frames and none of 1,452 at night. The fog Animal is a boulder on the verge read as a
  sheep.
* **Weather.** The fog rule holds on no single clear frame, day or night; the rain rule on 0.8 % of clear
  daytime frames and 1.4 % of clear night frames, and on 70 % of rainy frames by day or by night.
* **Rain and fog against clear, at the same time of day**, show no rise for any type except the Pothole one
  above. DAWN fog and rain pictures give Pothole on 3.3 % and 2.5 %: boxes on cars ahead, a pedestrian, a gantry
  sign and spray in fog or rain. DAWN has no clear pictures and its pictures are framed unlike a dashcam (cars
  close up, press photos of splashes), so that rate has nothing to be compared with; BDD's own 143 foggy frames
  give no Pothole (upper 95 % bound 2.6 %).

**The light level.** The guard reads the median luma (0.299 R + 0.587 G + 0.114 B) of a 32 x 12 grid over the
upper 45 % of the picture: sky, buildings and trees, which the headlights do not light. The road ahead is a
worse signal, because the headlights light it: under 40 on 59 % of night frames and 3.5 % of day ones, where
the upper part is under 40 on 89 % of night frames (BDD clear, rain and snow) and 1.5 % of day ones. The 34
daytime frames under 40 are, by eye, roughly half night or dusk frames labelled as day; the rest are a tunnel
mouth, roads under elevated railways and bridges, a mount or sun visor covering the top of the picture, a tree
canopy and street canyons. All 19 night Pothole firings are on frames under 40 (the brightest at 35.8), and
dusk is mostly light (6.7 % under 40).

**On video.** `tools/eval_light_guard.py` runs the guard alone, with its frame times, over video at 10 frames
a second, and records per clip the dark frames, the state changes, the first frame's level and how low and
how high the smoothed level stood for a full 3 s (the state can only change if that is past a threshold):

| Clips | clips | minutes | dark | state changes |
|---|---|---|---|---|
| Argoverse 2 drives (daylight, US) | 600 | 149.9 | 3 clips, at their start only | 3, all to light |
| The two dashcam drives in `assets/videos` | 2 | 4.0 | the first 26 s of each | 1 each, to light |
| UK dashcam drives, two Argoverse test clips, two Commons pothole videos | 6 | 7.1 | none | 0 |
| Commons emergency vehicle videos, daylight (hand-held, street level) | 37 | 10.8 | none | 0 |
| Commons emergency vehicle videos, night | 6 | 2.0 | all of every clip | 0 |

The two dashcam drives start in an underground car park, so dark is right there; they turn light 3 s after the
exit and stay light. The three Argoverse clips start under a bridge, in an underpass and on a street under
trees in sunshine, under 40 on the first frame, and are held for their first 3.8 to 9.6 s. No daylight clip
turned dark after its first frame, and the 24 Argoverse clips with the lowest levels are all daylight by eye
(streets under trees and between tall buildings, the underpass). The margins are small, though. The lowest
level that stood for 3 s in a daylight clip is 41.3, under trees in sunshine (3 Argoverse clips under 42, 9
under 50). In the night clips the highest is 48.2, so none would have turned light, but one of them, a street
lit by a burning car, never stood under 40 for 3 s (its lowest is 42.9) and is dark only because the first
frame set the state. Day and night overlap between about 41 and 43 on these clips: a higher threshold pauses
daylight drives under trees, a lower one misses lit city streets at night (at 30 the stills give 81 % of the
BDD night frames dark instead of 89 %). Pausing in daylight costs missed reports; missing the dark costs false
ones, so the threshold stays at 40 with the first-frame rule. The night clips are hand-held street videos, not
dashcam drives; there is still no night drive to run it on.

```
python tools/eval_light_guard.py --out runs/eval/light_clips.json assets/videos/dashcam_daylight_720p.mp4 \
    <datasets>/argoverse2/clips <datasets>/argoverse2/clips_mine <datasets>/commons_videos/videos_of_police_vehicles
```

**Decision, per type.** The app is not daylight only, but in the dark it reports only what was measured to
hold up there:

| Report | In the dark | Why |
|---|---|---|
| Pothole | held | fires on lane paint and grates in the headlights, five times the clear-day rate |
| Crash, Crash > Other side | held | the rule is flashing red and blue light; at night every lamp is a bright blob and there is no night video to measure it on |
| Broken traffic light | held | the rule is "no head lit", read from the lamps; not measured at night |
| Traffic > Heavy, Standstill | held | ego motion from frame differences, which headlights and noise change at night; not measured at night |
| Construction, Blocked lane | reported | Construction fires a quarter as often at night; Blocked lane is built on the same cone detections |
| Object, Animal | reported | no firing at night |
| Police, Police > Other side | reported | no firing at night on 1,452 frames; the two-hit and standing-still rules apply as by day |
| Fog, Slippery road | reported | the weather rules hold no more often on clear night frames than by day |

**The guard** (`wazeomatic/light_guard.py`, `LightGuard.kt`) smooths the level with a 2 s time constant and
turns dark when the smoothed level stays under 40 for 3 s, light again when it stays above 55 for 3 s; the first
frame sets the state at once, so a run that starts at night is guarded from its first frame. While it is dark a
held type that qualifies is not sent and is counted once per its cooldown as `dark` in
`ReportManager.held_back_by_reason` / `heldBackByReason`, and its hits are dropped so that evidence gathered in
the dark does not report the moment it lifts. The status line and the notification say "Dark: pothole, crash,
signal, traffic reports paused"; the held count names it beside the cooldown and Waze counts, as in
"held back 2 (cooldown 1, dark 1)". Events from the Pi over TCP are not held: the guard reads the phone's camera,
and the Pi's has its own light. The setting `light_guard` (on by default) and `--no-light-guard` in `run_video.py`,
`tools/eval_events.py` and `tools/eval_vehicle.py clips` turn it off; the evaluation tools apply it by default,
as the app does. Applied to the stills above (one frame, no hold time), it leaves no night Pothole firing.

No low-visibility state was added. On the same cameras rain and fog raise nothing but Pothole, and in rain the
Pothole rate is the same by day and by night (7 and 6 of 1,000) and not clearly above the clear-day rate (p =
0.18): holding Pothole in rain as well would rest on the weather classifier's rain rule, and is the next step
if real wet-road footage confirms it. The DAWN fog rate has no baseline (above).

Limits. These are stills: the rates are per frame, and a report needs 3 hits in 10 frames, so the event rate
is lower and is not measured at night. Glare from low sun, wiper smear and spray on the lens are not separated
out. A city street at night bright enough to keep the upper part above 55 (4 % of night frames) is treated as
day, and one between 40 and 55 is dark only if the run started dark or passed under 40 for 3 s on the way.
An underground car park, an underpass or an elevated railway long enough to keep the level under 40 for 3 s
pauses the held types in daylight, and so does a start in deep shade until it is out of it. Recall at night
is not measured for any type, since BDD100K labels none of them.

### Road surface

A road-surface classifier trained on RSCD (close-up photos of the road surface, 92 % top-1 on RSCD's own
validation split) does not carry over to a dashcam. On the same BDD100K frames, fed the patch of road just
above the hood, it calls 73 % of clear-weather patches "water" and gives the same class mix whatever the
weather label (`runs/eval/scene_v1.json`): the Flood rule's single-frame condition would hold on 49 % of clear
frames. The patch from a dashcam holds the road far ahead in perspective, cars, lane paint and at night mostly
darkness; the RSCD pictures are textures seen from close above.

The second attempt matched the training pictures to the camera instead. RoadSaW and RoadSC (VISCODA, CC BY-NC-SA
4.0) are road patches seen from a car and warped to a bird's-eye view; a YOLO11n-cls model on them (dry, damp,
wet, snow, slush; `tools/build_scene_sets.py topview`) reaches 87 % top-1 on their validation split, and the
pipeline produces the same kind of patch with the blocked-lane camera model, skipping frames where a vehicle or
a person covers it (`RoadSurface` with `topview`, on both the desktop and the phone). On the BDD100K frames it
still does not separate the weather (`runs/eval/scene_topview_d75.json`, square 7.5 m ahead):

| BDD label | wet or slush (Slippery's surface half) | snow (Unplowed) |
|---|---|---|
| clear | 49 % | 1.6 % |
| rain | 59 % | 0.3 % |
| snow | 47 % | 2.2 % |

At 15 m the square is about 20 pixel rows of a 720p frame and often lands on the car ahead or past the
horizon, since BDD100K mixes many mounts; at 7.5 m it is about 80 rows and still mostly wrong. Most clear
frames it calls wet are at night, which RoadSaW (daylight) never shows. Those runs fed the model 128 px
patches; at the 160 px it was trained at, the 15 m square is still called wet or slush on 61 % of clear frames
and 60 % of rain frames (`runs/eval/scene_topview_224w_160s.json`). So no surface model ships, Flood, Icy
road and Unplowed road stay off, and Slippery road rests on rain alone. The code path stays: a top-view model
dropped in as `surface_cls` is picked up from its class names and warped with the mount's `--camera-geometry`
(`camera_geometry` on the phone). Training it on patches from our own camera, day and night, is the next step.
