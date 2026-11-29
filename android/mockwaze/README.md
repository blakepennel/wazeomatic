# Mock Waze (`com.wazeomatic.mockwaze`)

A look-alike of the Android Waze report flow so the MacroDroid macro can be rehearsed without
sending real reports (real Waze publishes a report the moment you tap Send). Shows up in the
launcher as **Waze (Mock)**. Kotlin, plain framework views (no AndroidX), minSdk 29, target 35.

## Build

```powershell
cd android\mockwaze
.\gradlew.bat assembleDebug
# -> app\build\outputs\apk\debug\app-debug.apk
```

Needs `JAVA_HOME` (JDK 17+) and the Android SDK: set `ANDROID_HOME`, or write `local.properties` (not committed)
with `sdk.dir=<path to the SDK>` (on Windows the drive colon is escaped: `sdk.dir=D\:/android-sdk`).

## What it looks like

Laid out after the Android Waze app of 2024 (the "What do you see?" redesign). Sizes, spacing
and colours were measured on press screenshots of the real app at the same dp scale (73.4 dp
tiles on a 127 dp column pitch and 120 dp row pitch, 22 sp titles, 13 sp labels, 44 dp buttons
187 / 173 dp wide, Report #038BE6, selection ring #0275E4, tile grey #F2F4F7) and match within
about 2 dp; the grid sheet shows three rows and scrolls, the map behind the sheet is not dimmed,
the confirm sheet has no drag handle. Waze's own icon assets are not redistributable, so the
tiles use hand-drawn look-alikes with the same motifs and colours.

* Main screen: near-white map with soft grey roads, white menu square top-left (opens the
  mock's settings), pink music button top-right, dark round speedometer bottom-left,
  "Where to?" bar at the bottom and the round white **Report button** (yellow "+" triangle)
  above it on the right. A small dark "MOCK WAZE" badge sits at the top so the two apps are
  never confused.
* Report button -> the sheet slides up (`sheet_ms`, default 300 ms): **What do you see?**
  with 12 round tiles in 3 columns: Traffic, Police, Crash / Hazard, Bad weather, Blocked lane /
  Map issue, Closure, Gas prices / Roadside help, Map chat, Place. The fourth row differs between
  Waze versions and regions (see `WazeMenu.kt`).
* Hazard -> **Report a hazard**: six tiles with Hazard preselected (blue ring and check badge):
  Hazard, Construction, Car on shoulder, Broken traffic light, Pothole, Object. Tapping a tile
  selects it. Traffic, Police, Crash, Bad weather and Blocked lane have their own second-step
  tiles too; the rest go straight to a one-tile confirm sheet.
* Confirm sheet buttons: **Cancel** (grey) and **Report** (blue). Like Waze, the sheet sends by
  itself when the dark-blue fill reaches the end of the Report button (`auto_send_ms`, default
  5 s); Cancel, the X or the back key before that logs a rehearsal instead. Report shows the
  "Thanks! You helped nearby Wazers" card (`toast_ms`) and closes the sheet.
* Every tap target has its label as text or content description (`Report button`, `Hazard`,
  `Pothole`, `Report`, `Cancel`, `Close`), so MacroDroid "UI interaction" by text and plain
  coordinate taps both work.

## Logs

Each Report, auto send or Cancel on the confirm sheet appends one JSON line to
`/sdcard/Android/data/com.wazeomatic.mockwaze/files/reports.jsonl` and logs it to logcat tag
`MockWazeReport`:

```json
{"category":"Hazard","subcategory":"Pothole","ts":1762360000.12,"dry_run":false,"via":"auto_macro","action":"send","trigger":"button","hazard_type":"HAZARD_ON_ROAD_POTHOLE","confidence":"0.87","source":"e2e","event_ts":"1762359999.8"}
```

`action=cancel` rows are rehearsals and always have `dry_run=true`. `via` is `touch` for real
taps (you or MacroDroid) and `auto_macro` for the built-in macro. `trigger` is `button` (Report or
Cancel tapped), `timeout` (the sheet sent by itself after `auto_send_ms`) or `close` (X, back key
or tap outside). A `timeout` send during a macro run means the macro was too slow: the mock then
logs the macro outcome as `failed`. `menu_ts` and `sheet_ts` (Unix seconds, phone clock) are when the
report menu and the confirm sheet opened, so `sheet_ts - menu_ts` is the category tap and its wait and
`ts - sheet_ts` the time on the sheet; `tools/macro_selftest.py --check-mock` prints both. Rows written
by an older build of the mock do not have them. What the auto macro did with
every broadcast (accepted / sent / suppressed_rate_limit / skipped_not_foreground / ...) goes to
`macro_events.jsonl` and logcat tag `MockWazeMacro`.

The macro's taps are dispatched inside the app, so they would still arrive when a system dialog
or another window sits on top, where a MacroDroid tap at screen coordinates would hit that
window instead. Before every step the macro therefore requires that the activity is resumed and
has window focus; if that is not the case for 2 s it stops with outcome `obstructed` (the
`detail` names the step) and taps nothing.

```powershell
adb -s emulator-5554 shell cat /sdcard/Android/data/com.wazeomatic.mockwaze/files/reports.jsonl
adb -s emulator-5554 logcat -s MockWazeReport MockWazeMacro
```

## Auto macro mode

MacroDroid is a Play Store app and the `google_apis` emulator image has no Play Store, so the
mock can replay the macro itself. When `auto_macro` is on, a foreground service registers a
receiver for `com.wazeomatic.HAZARD_DETECTED` **at runtime**. (A receiver declared in the
manifest would never fire: since Android 8 implicit broadcasts are not delivered to manifest
receivers. MacroDroid works around this the same way.) For each event it:

1. maps `hazard_type` to the menu path (same table as `wazeomatic/schema.py`; falls back to
   the `waze_category`/`waze_subcategory` extras),
2. drops it if a real report was made less than `rate_limit_ms` (60 s) ago,
3. drops it if mock Waze is not in the foreground (like the macro's foreground check),
4. taps the Report button, waits `macro_wait_ms`, taps the category, waits, taps the tile, waits,
   taps Report. Taps are real touch events at the view centre, so tapping while the sheet is
   still animating misses, exactly like a too-short wait in MacroDroid would,
5. with `dry_run=true` it stops on the confirm sheet for `dry_run_hold_ms`, taps Cancel and
   logs `dry_run=true`. Dry runs do not use up the one-per-minute slot.

Test helper: `bring_to_front=true` pulls mock Waze in front when an event arrives while another
app (e.g. the detector) is on screen. Android 10+ blocks background activity starts unless the
app may draw over other apps: `adb shell appops set com.wazeomatic.mockwaze SYSTEM_ALERT_WINDOW allow`.

## Settings / timing

Settings button (top-left) or launch extras or a broadcast, all with the same keys:

| key | default | |
|---|---|---|
| `sheet_ms` | 300 | sheet slide up/down |
| `page_ms` | 200 | fade between sheet pages |
| `toast_ms` | 2500 | "Thanks!" card |
| `auto_send_ms` | 5000 | confirm sheet sends by itself after this (0 = never) |
| `macro_start_delay_ms` | 500 | event -> first tap |
| `macro_wait_ms` | 1000 | wait after each tap |
| `dry_run_hold_ms` | 1500 | time on the confirm sheet before Cancel |
| `rate_limit_ms` | 60000 | one real report per window |
| `auto_macro` | false | listen for HAZARD_DETECTED |
| `require_foreground` | true | only tap when on screen |
| `bring_to_front` | false | see above |

One-shot extras: `clear_reports`, `reset_rate_limit`. `share_target` (true / false) turns the share-sheet
target on or off ([below](#rehearsing-the-real-macrodroid-macro)).

```powershell
adb shell am start -n com.wazeomatic.mockwaze/.MainActivity --ez auto_macro true --ei sheet_ms 300 --ez clear_reports true
adb shell am broadcast -a com.wazeomatic.mockwaze.SET_TIMING -p com.wazeomatic.mockwaze --ei sheet_ms 500 --ei macro_wait_ms 1200
adb shell am broadcast -a com.wazeomatic.HAZARD_DETECTED --es hazard_type HAZARD_ON_ROAD_POTHOLE --es confidence 0.87 --es dry_run true
```

Use `-p com.wazeomatic.mockwaze` on SET_TIMING when the app is not open (then only the manifest
receiver can get it, and only for broadcasts aimed at our package). That receiver also starts or
stops the auto macro service to match `auto_macro`. Android 12 and later may refuse to start a
service from the background; the service then starts when the mock is next opened.

## Alert cards (what other drivers reported)

While the map screen is open, `SHOW_ALERT` puts a Waze-style alert card below the menu button:
title, distance, "Reported N min ago" and, with `still_there`, a "Still there?" line whose Yes / No
only dismiss the card. Every text is a TextView, so `uiautomator dump` and the detector's read-only
Waze reader see it. The card stays clear of the report button and is drawn under the report sheet,
so the sheet's tap coordinates do not change. `CLEAR_ALERTS` hides it, and it is hidden when the map
screen goes to the background.

| extra | default | |
|---|---|---|
| `alert_type` | (required) | a `hazard_type` key of `wazeomatic/schema.py`; the title comes from `WazeMenu.alertTitles` |
| `distance` | "" | text as shown, e.g. `0.3 mi` |
| `minutes_ago` | 0 | "Reported just now" / "Reported N min ago" |
| `still_there` | false | add the "Still there?" prompt |
| `duration_ms` | 8000 | hide after this (0 = until cleared) |

```powershell
adb shell am broadcast -a com.wazeomatic.mockwaze.SHOW_ALERT -p com.wazeomatic.mockwaze --es alert_type POLICE --es distance "'0.3 mi'" --ei minutes_ago 2
adb shell am broadcast -a com.wazeomatic.mockwaze.CLEAR_ALERTS -p com.wazeomatic.mockwaze
```

Every card shown, dismissed or cleared is a line in `files/alerts.jsonl` (next to `reports.jsonl`,
cleared with it by `clear_reports`) and in logcat tag `MockWazeAlert`.

## Rehearsing the real MacroDroid macro

On a real phone with MacroDroid, install this APK next to Waze, point the macro's
"application in foreground" check (and its Launch Application action, if it has one) at
`com.wazeomatic.mockwaze` instead of `com.waze`, leave `auto_macro` off, and the macro's taps land
on the mock. Coordinates were laid out for a 1280x2856 screen (Pixel 9 Pro); taps by coordinate
need rechecking on another screen and against the real Waze before going live, taps by label do not.

[android_setup/wazeomatic_mock.macro](../../android_setup/wazeomatic_mock.macro) is such a macro,
ready to import: it launches the mock, checks that the mock is in front, and taps by label, so it
works on any screen size. With `auto_macro` on as well, the mock's own macro and MacroDroid both
act on every broadcast, and `tools/macro_selftest.py --check-mock` reports two confirm sheets for
one broadcast. On a dry run the mock is the only app where the macro goes on to the confirm sheet
and taps Cancel; on real Waze it closes the report menu before any tile
([docs/pipeline-to-macro.md](../../docs/pipeline-to-macro.md#dry_run-semantics)).

The mock can also take a file from the Android share sheet: *Save to Mock Waze* writes it to
`files/shared/` next to `reports.jsonl`, where `adb pull` reaches it. That is how a MacroDroid macro
is exported to the PC without a file picker
([macro_setup_guide.md](../../android_setup/macro_setup_guide.md#exporting-a-macro)). The share
target is off after install, so it does not show up in every share sheet; turn it on only while
exporting (`adb shell pm enable` is not allowed to switch it, so the mock does it):

```powershell
adb shell am broadcast -a com.wazeomatic.mockwaze.SET_TIMING -p com.wazeomatic.mockwaze --ez share_target true
adb shell am broadcast -a com.wazeomatic.mockwaze.SET_TIMING -p com.wazeomatic.mockwaze --ez share_target false
```
