# Setup guide for the Android Macro on Waze
***
## Installation:
***
The program used to write the macros is [MacroDroid](https://macrodroid.com/) downloaded from the Google Playstore.

The macro has 3 distinct parts
* The logic that checks which report to make
* The actions that interact with the UI elements
* The variable that needs updated with the report type

To setup the variable, a local variable named ```hazard_type``` is declared at the bottom of the app inside the macro.

For actions on the device, they are classified as device interactions that click at the location of the report button, after checking its location.
Waits are also inserted to allow for dynamic element movements.

The conditional logic checks which UI element to press based on the ```hazard_type``` variable. It also constrains the user to only
 1 report per minute to prevent triggering Waze timeouts. It also checks that the foreground focus is on the Waze app before making
any clicks.
## Usage:
***
The Macro is performed automatically when it is called from the CV pipeline.

## Versions
***
Checked on 2026-11-29 on the test phone (OnePlus Nord N10, Android 11):

| App | Version | |
|---|---|---|
| MacroDroid | 6.2.9, free version | built, imported and exported [wazeomatic_mock.macro](wazeomatic_mock.macro) |
| Waze | 5.28 (5.28.0.0 installed) | not yet compared with the mock. The labels and the tile order the taps match come from Waze Help and 2024 press screenshots, which Mock Waze copies |
| Mock Waze | 0.1, built from `android/mockwaze` | what the macro was tested against |

A Waze update can rename or move a tile. After one, compare Waze's report menu with Mock Waze
([waze-coverage.md](../docs/waze-coverage.md)) before the macro runs on it again.

## Phone setup
***
MacroDroid asks for a permission when an action that needs it is added or imported. The macro needs
these four and nothing else:

| Permission (Android settings) | Needed by |
|---|---|
| Accessibility: *MacroDroid UI Interaction* | the *UI Interaction* clicks: report button, tiles, Cancel, Report |
| Accessibility: *MacroDroid* (the main service) | *Press Back Button* |
| *Display over other apps* | *Launch Application* while another app (the detector) is in front |
| *Usage access* | the *Application Running* check (is Waze or Mock Waze in the foreground) |

MacroDroid works without an account, and the macro needs no upgrade, cloud or backup feature.
MacroDroid sends crash logs and usage analytics unless they are turned off under *Settings*, *Crash
Logging and Analytics*; the macro works with both off, and both are off on the test phone.
Android turns an app's accessibility services off when the app is force-stopped, so do not
force-stop MacroDroid. For a drive, also set MacroDroid's battery usage to *Unrestricted*
([pipeline-to-macro.md](../docs/pipeline-to-macro.md#macrodroid-setup), step 5).

## Trigger contract and self-test
***
The macro is started by a broadcast from the detector. The contract is fixed and specified in
[docs/pipeline-to-macro.md](../docs/pipeline-to-macro.md); the parts the macro has to implement are:

| Item | Value |
|---|---|
| Trigger | *Intent Received*, action `com.wazeomatic.HAZARD_DETECTED` |
| Extras to save | `hazard_type` into the local variable ```hazard_type```, `dry_run` into ```dry_run_extra``` |
| Global variable | boolean ```DRY_RUN```, default `true` |
| Dry-run rule | if ```DRY_RUN``` is true **or** ```dry_run_extra``` is `true`: on Waze, tap the report button and then press Back, before any tile; on Mock Waze, go on to the confirm sheet and tap Cancel. Never Report |
| Constraints | Waze in the foreground; at most one real report per minute |

`hazard_type` values and the tiles they map to:

| `hazard_type` | Taps after the report button |
|---|---|
| `HAZARD_ON_ROAD_POTHOLE` | Hazard, Pothole |
| `HAZARD_ON_ROAD_CONSTRUCTION` | Hazard, Construction |
| `HAZARD_ON_ROAD_OBJECT` | Hazard, Object |
| `HAZARD_SHOULDER_CAR_STOPPED` | Hazard, Car on shoulder |
| `HAZARD_SHOULDER_ANIMALS` | Hazard (no subtype) |
| `HAZARD_ON_ROAD_TRAFFIC_LIGHT` | Hazard, Broken traffic light |
| `POLICE` | Police |
| `POLICE_OTHER_SIDE` | Police, Other side |
| `CRASH` | Crash |
| `CRASH_OTHER_SIDE` | Crash, Other side |
| `TRAFFIC_HEAVY` | Traffic, Heavy |
| `TRAFFIC_STANDSTILL` | Traffic, Standstill |
| `WEATHER_FOG` | Bad weather, Fog |
| `WEATHER_FLOOD` | Bad weather, Flood |
| `WEATHER_SLIPPERY` | Bad weather, Slippery road |
| `WEATHER_ICE` | Bad weather, Icy road |
| `WEATHER_UNPLOWED` | Bad weather, Unplowed road |
| `BLOCKED_LANE_LEFT` | Blocked lane, Left lane |
| `BLOCKED_LANE_CENTER` | Blocked lane, Center lane |
| `BLOCKED_LANE_RIGHT` | Blocked lane, Right lane |

Construction and pothole are the most frequent, then police, so those branches matter first. The
tiles are tapped by their label; check each label against the installed Waze before enabling a branch
(the sub-tiles of Traffic, Police, Crash and Bad weather are not confirmed on the real phone yet).

Why a dry run stops at the menu on Waze: the category tile (Hazard, Police, ...) opens the confirm
sheet with that category already selected, and the confirm sheet sends the report by itself a few
seconds later unless Cancel is tapped in time. A dry run that went on to the sheet would file a real
report whenever the Cancel tap came late or missed. The tiles are rehearsed on Mock Waze instead,
which copies the labels and their order from the 2024 report flow and sends nothing.

To check the branches, connect the phone over adb, open Mock Waze and run

```
python tools/macro_selftest.py --check-mock
```

It sends every `hazard_type` in turn with `dry_run=true`, prints what the macro should do for each,
watches which app comes to the front, and then reads the mock's log: each type has to reach the right
confirm sheet and be cancelled, with nothing sent. It prints how long each step took and a summary
such as `20/20 hazard types reached the right confirm sheet in the mock`. Run it without
`--check-mock` with Waze in front to watch the real app: each run must open the report menu and
close it again, nothing more. It cannot send a live broadcast.

Export the drive macro from MacroDroid ([Exporting a macro](#exporting-a-macro)) and commit it here
as `android_setup/wazeomatic.macro` whenever it changes, so that it can be imported, reviewed and
compared against the contract. It is not in the repository yet. The rehearsal macro for Mock Waze
is in the repository ([below](#ready-macro-for-mock-waze)).

## Ready macro for Mock Waze
***
[wazeomatic_mock.macro](wazeomatic_mock.macro) is a complete macro that follows the contract above
and drives Mock Waze (`com.wazeomatic.mockwaze`, [android/mockwaze](../android/mockwaze/README.md))
and no other app. It is the reference for the tap path; `tools/macro_selftest.py --check-mock`
passed with it for all 20 types on 2026-11-29. In order, it:

1. starts on *Intent Received* `com.wazeomatic.HAZARD_DETECTED` and saves `hazard_type` into
   ```hazard_type``` and `dry_run` into ```dry_run_extra```;
2. stops at once if the previous run started less than 20 s ago and has not finished
   (```wz_busy_since```). This check comes before anything else: MacroDroid starts a second run of a
   macro next to one that is still running, and both use the same local variables. With the check
   further down, as in an earlier version, two broadcasts 1 s apart gave one confirm sheet with the
   second broadcast's tiles: the second run had overwritten the tiles of the first;
3. picks the category tile (```wz_cat```) and the sub-tile (```wz_sub```) of the table above in an
   If / Else If chain on ```hazard_type``` (exact text). An unknown `hazard_type` taps nothing;
4. counts a run as live only if ```DRY_RUN``` is false **and** ```dry_run_extra``` is exactly
   `false`. Anything else is a dry run;
5. drops a live run less than 60 s after the last live report (```wz_last_send```). Dry runs are not
   limited;
6. launches Mock Waze, waits 2 s and stops unless Mock Waze is in the foreground;
7. clicks the report button (content description `Report button`) and waits 1 s;
8. dry run: checks again that Mock Waze is in front, clicks the category, waits 1 s, clicks the
   sub-tile if there is one, waits 0.5 s and clicks *Cancel*. With any other app in front it presses
   Back instead and taps no tile, which is the rule for real Waze.
   Live: clicks the category, the sub-tile and *Report*.

The clicks are *UI Interaction* clicks on the label (*Text content*, *Matches*), so they work on any
screen size. In the self-test on the test phone a run took 2.1 to 2.3 s from the broadcast to the open
report menu (2 s of it is the wait after the launch), 1.1 to 1.2 s from the menu to the confirm sheet
and 1.1 to 1.7 s on the sheet before Cancel, inside the mock's 5 s countdown. In a dry-run chain with
the detector on a work-zone clip, its 3 broadcasts (Hazard > Construction twice, Blocked lane >
Center lane) took the same path: 2.1 to 2.2 s from the detector's event to the menu, 1.1 s to the
confirm sheet, 1.6 s to Cancel.

To use it:

1. Install Mock Waze and turn its own macro off while MacroDroid drives it; with both on, every
   broadcast opens two confirm sheets:
   `adb shell am broadcast -a com.wazeomatic.mockwaze.SET_TIMING -p com.wazeomatic.mockwaze --ez auto_macro false`
   (`--ez auto_macro true` turns it back on).
2. Import the file. MacroDroid opens `.macro` files; over adb it goes like this:

   ```
   adb push android_setup/wazeomatic_mock.macro /sdcard/Android/data/com.arlosoft.macrodroid/files/
   adb shell am start -a android.intent.action.VIEW -d file:///sdcard/Android/data/com.arlosoft.macrodroid/files/wazeomatic_mock.macro -n com.arlosoft.macrodroid/.filehandler.FileHandlerProxy
   ```

   MacroDroid shows the macro in its editor. Save it with the button at the bottom right. If a macro
   with the same name is already there (an older import), MacroDroid asks whether to overwrite it.
3. Grant what MacroDroid asks for ([Phone setup](#phone-setup)).
4. On MacroDroid's home screen, *Global Variables*: ```DRY_RUN``` must be *True*.
5. The macro comes in disabled. Enable it in the *Macros* list only for a test, run
   `python tools/macro_selftest.py --check-mock`, and disable it again: while it is enabled, every
   hazard broadcast brings Mock Waze to the front, on a drive too.

## Pointing a copy at real Waze
***
This is for the drive macro. Change a copy and keep the mock macro as it is, so that the tap path can
still be rehearsed on the mock after a Waze update. Nothing in this section has run on real Waze yet:
every test of this macro was against the mock.

1. In the *Macros* list, long-press *Wazeomatic (Mock Waze)*, *Clone macro*, and give the clone a
   name of its own, e.g. *Wazeomatic (Waze)*. Keep it disabled while editing. The clone also copies
   the mock macro's description, which says it taps Mock Waze only and that a dry run goes on to the
   confirm sheet. The page icon at the top of the macro editor (*Description*) opens it under the
   name; replace it with one that holds for Waze, e.g. `Wazeomatic hazard broadcasts, tapped into
   Waze (com.waze). Dry run (DRY_RUN true or dry_run=true): report button, then Back, no tile.`
2. In the clone, set three actions to Waze (`com.waze`) instead of Waze (Mock):
   - *Launch Application*;
   - the first *If (App foreground)*, after the launch and its wait, which stops the run unless the
     app is in front;
   - the *Else If* of the live branch (```wz_live``` is true and the app is in front).
3. Leave the second *If (App foreground)*, the first action of the dry-run branch (*If*
   ```wz_live``` is false), on Waze (Mock). It decides how far a dry run goes: with the mock in front
   it taps the tiles and Cancel, with anything else in front (Waze) it presses Back after the report
   button and taps no tile. Set to Waze, it would walk a dry run onto Waze's confirm sheet, which
   sends by itself.
4. Check the labels against the installed Waze: the report button (the mock's content description
   `Report button`; if Waze's button has none, tap its location as the drive macro does), the
   category tiles of the table above and, for the live branch, the sub-tiles and *Report*. They are
   the English labels of the 2024 report flow (Waze Help and press screenshots), which the mock
   copies; nobody has compared them with the installed Waze 5.28 yet. Another language or version
   needs the If chain changed.
5. Test it as a dry run first, with ```DRY_RUN``` *True*, the mock macro disabled and Waze open:
   `python tools/macro_selftest.py`. Every type must open Waze's report menu and close it again, and
   tap nothing else.
6. A live report needs ```DRY_RUN``` off in MacroDroid and the detector's `dry_run` setting off. Only a
   driver turns them off, on a real drive, under the conditions of
   [docs/responsible-use.md](../docs/responsible-use.md#before-anyone-turns-dry-run-off). The live
   branch has not run on any phone: every test of this macro was a dry run.

## Exporting a macro
***
MacroDroid exports a macro as a `.macro` file (JSON) through the share sheet: long-press the macro in
the *Macros* list, *Share macro*. To get the file onto a PC without a file picker, let Mock Waze take
it:

1. Disable the macro, so that the file says disabled and imports that way.
2. Turn the mock's share target on. It is off after install, so it does not show up in every share
   sheet:
   `adb shell am broadcast -a com.wazeomatic.mockwaze.SET_TIMING -p com.wazeomatic.mockwaze --ez share_target true`
3. Long-press the macro, *Share macro*, and pick *Save to Mock Waze* (scroll the share sheet's full
   list if it is not among the first targets).
4. `adb pull /sdcard/Android/data/com.wazeomatic.mockwaze/files/shared/<name>.macro`
5. Turn the share target off: the same broadcast with `--ez share_target false`.

Read the file before committing it; it is plain JSON. MacroDroid writes into it whatever the macro's
triggers, actions and constraints name, so check that it has no device name, account, phone number,
contact, Wi-Fi name, cell tower or location in it.

## Troubleshooting
***
| Symptom | Check |
|---|---|
| Nothing happens when a broadcast is sent | The macro is enabled, and MacroDroid's notification is showing (its service is running). The action and the extra names are case-sensitive, and the trigger needs both `hazard_type` and `dry_run`. MacroDroid's log shows whether the trigger fired: long-press the macro, *Show log*, or *System Log* on the home screen. It lists every action and every If that failed (`If condition failed`). |
| Only the types with a two-word label do nothing (Bad weather, Blocked lane, Other side, ...) when sent by hand over adb | `adb shell` hands the line to the phone's shell, which splits it at spaces again. Quote such values twice, `--es waze_category "'Bad weather'"`, or leave them out: the macro needs only `hazard_type` and `dry_run`. Unquoted, `am` stops reading at the second word and takes it for the target package: its echo shows `pkg=weather`, and nobody gets the broadcast. `tools/macro_selftest.py` and `run_video --sink adb` quote the values, and the self-test fails a run whose echo shows another package. |
| A broadcast sent a few seconds after another one does nothing | With the ready macro, a run that starts while the previous one is still tapping (a run takes about 5 s) stops at its first check: MacroDroid's log shows `If (wz_run_age > 19)` and `If condition failed`. A live run also stops less than 60 s after the last live report. Send the next broadcast after the first run has tapped Cancel. The detector itself sends at most one hazard broadcast a minute (its `global_cooldown`, 60 s), so this happens with broadcasts sent by hand. The dropped broadcast still writes its extras into ```hazard_type``` and ```dry_run_extra```, so one that comes within the first second of a run, while that run is still in its If chain, can change which tiles it taps. |
| The trigger fires but nothing is tapped | MacroDroid's accessibility service is off. Android turns an app's accessibility service off when the app is force-stopped (*Force stop* in its app info, or `adb shell am force-stop`); turn it on again in Settings > Accessibility. |
| MacroDroid asks for a permission while importing or saving | Grant the four of [Phone setup](#phone-setup); the macro needs nothing else. |
| An advert covers MacroDroid after a macro is saved | The free version shows one; it is not part of the macro. Do not tap into it. Back closes most of them after half a minute or so; if it does not, press Home and leave it. |
| `--check-mock`: "no confirm sheet" | The category was tapped before the report menu had opened (lengthen the wait after the report button), or a label does not match the screen. With the ready macro, also a window on top of the mock (a dialog, the notification shade) when the dry-run branch checks the foreground: it then presses Back as on real Waze. |
| `--check-mock`: "the mock filed a report ... trigger timeout" | The confirm sheet stayed open longer than its countdown (`auto_send_ms`, 5 s) and sent by itself: shorten the waits after the tile taps. On real Waze that would have been a real report, which is why a dry run never opens real Waze's confirm sheet. |
| `--check-mock`: "2 confirm sheets for one broadcast" | The mock's own macro (`auto_macro`) is on as well, or two MacroDroid macros listen for the same broadcast. |
| `--check-mock`: "real Waze came to the front during a mock run" | A macro pointed at Waze is enabled during a mock rehearsal. Disable it. |
| A tile is tapped on real Waze in a dry run | The dry-run branch is wrong. Tap Cancel at once, disable the macro, and compare it with the dry-run rule above. |
