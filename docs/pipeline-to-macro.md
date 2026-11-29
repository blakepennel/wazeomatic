# Pipeline to macro contract

How a detection becomes a Waze report. The pipeline side is defined in `wazeomatic/schema.py` (schema version 1). The macro side is the teammate's macro described in [android_setup/macro_setup_guide.md](../android_setup/macro_setup_guide.md); this page covers only the parts that connect to it.

## End to end

```mermaid
sequenceDiagram
    autonumber
    participant Src as Camera / video
    participant Det as Detector (ONNX)
    participant RM as ReportManager
    participant App as Detector app
    participant MD as MacroDroid
    participant Waze as Waze / Mock Waze
    loop every inference frame
        Src->>Det: frame
        Det->>RM: detections
    end
    RM->>App: HazardEvent (3 of 10 frames, not in cooldown)
    Note over RM,App: Pi variant: NDJSON over TCP :8765, admitted by the phone's ReportManager
    App->>MD: broadcast com.wazeomatic.HAZARD_DETECTED
    MD->>MD: extras hazard_type, dry_run into local variables
    alt unknown hazard_type, Waze not in foreground, previous run still tapping, or live and reported in last 60 s
        MD->>MD: stop
    else dry run, real Waze
        MD->>Waze: Report button, then Back (no tile)
    else dry run, Mock Waze
        MD->>Waze: Report button, category, subcategory, Cancel
    else live
        MD->>Waze: Report button, category, subcategory, Report
    end
```

The full diagram, with the second stage, the police motion check and the reasons a hazard is held back: [diagrams/02_sequence.mmd](diagrams/02_sequence.mmd).

## Event JSON

`HazardEvent.to_json()` produces one compact JSON object. This is what the Pi sends over TCP and what `run_video --sink stdout` prints.

```json
{"hazard_type":"HAZARD_ON_ROAD_POTHOLE","confidence":0.71,"source":"phone","ts":1762370000.123,
 "frame_index":412,"bbox":[0.48,0.81,0.12,0.06],"label":"pothole","lat":null,"lon":null,
 "since_first_seen_s":0.5,"speed_mps":12.4,"speed_source":"camera","travelled_m":6.2,"schema":1,
 "waze_category":"Hazard","waze_subcategory":"Pothole"}
```

| Field | Type | Notes |
|-------|------|-------|
| `hazard_type` | string | Key from `HAZARD_TYPES`. The macro switches on this. |
| `confidence` | float | Best confidence in the persistence window |
| `source` | string | `phone`, `pi` or `sim` |
| `ts` | float | Unix seconds |
| `frame_index` | int | Inference frame counter |
| `bbox` | [cx, cy, w, h] | Normalised to the source frame |
| `label` | string | Model class, e.g. `cone` |
| `lat`, `lon` | float or null | Never filled in: positions are not recorded (Waze uses its own GPS fix). The phone's TCP listener, and `wazeomatic.tcp_listener`, drop what a sender puts here |
| `since_first_seen_s` | float or null | Optional. Frame time from the first hit of the run of hits that qualified to the frame that qualified (3 dp) |
| `speed_mps` | float or null | Optional. Our speed at that frame, m/s (2 dp); null when unknown |
| `speed_source` | string or null | Optional. `gps` (the app's use-GPS-speed setting, a fix under 5 s old) or `camera` (the road fit of the police motion check or the shoulder rule) |
| `travelled_m` | float or null | Optional. Distance driven between the first hit and the event, the speed integrated over the frame times (1 dp); null when the speed was unknown for any frame in between |
| `schema` | int | Bump when a field changes meaning |
| `waze_category`, `waze_subcategory` | string | Informational; the macro does not need them |

The four offset fields are for the report-offset measurement ([sprint2.md](sprint2.md), item 5) and stay inside the JSON: the broadcast extras below are unchanged. They are optional on every reader: `HazardEvent.from_dict()` / `HazardEvent.fromJson()`, and with them the app's TCP server, accept an event without them, as an older Pi sends it, and ignore keys they do not know. `schema` stays 1.

### hazard_type values

| hazard_type | Waze menu (schema.py) |
|-------------|------------------------|
| `HAZARD_ON_ROAD_POTHOLE` | Hazard > Pothole |
| `HAZARD_ON_ROAD_CONSTRUCTION` | Hazard > Construction |
| `HAZARD_ON_ROAD_OBJECT` | Hazard > Object |
| `HAZARD_ON_ROAD_TRAFFIC_LIGHT` | Hazard > Broken traffic light |
| `HAZARD_SHOULDER_CAR_STOPPED` | Hazard > Car on shoulder |
| `HAZARD_SHOULDER_ANIMALS` | Hazard (no subtype; Waze removed Animals) |
| `POLICE` | Police |
| `POLICE_OTHER_SIDE` | Police > Other side |
| `CRASH` | Crash |
| `CRASH_OTHER_SIDE` | Crash > Other side |
| `TRAFFIC_HEAVY` | Traffic > Heavy |
| `TRAFFIC_STANDSTILL` | Traffic > Standstill |
| `WEATHER_FOG` | Bad weather > Fog |
| `WEATHER_FLOOD` | Bad weather > Flood |
| `WEATHER_SLIPPERY` | Bad weather > Slippery road |
| `WEATHER_ICE` | Bad weather > Icy road |
| `WEATHER_UNPLOWED` | Bad weather > Unplowed road |
| `BLOCKED_LANE_LEFT` | Blocked lane > Left lane |
| `BLOCKED_LANE_CENTER` | Blocked lane > Center lane |
| `BLOCKED_LANE_RIGHT` | Blocked lane > Right lane |

What fires each one, and its default, is in [waze-coverage.md](waze-coverage.md). The keys of sprint 1 are
unchanged; the macro can add the new branches one at a time, since a key with no branch does nothing.

Since the 2024 redesign the Hazard tile opens a flat list: Construction, Car on shoulder, Broken traffic light, Pothole, Object ([Waze Help](https://support.google.com/waze/answer/13739290?hl=en)). Hazard itself is preselected, so an animal is reported as a plain Hazard. The macro taps by the label the installed Waze shows; the `hazard_type` keys never change.

## Android Intent

| | Value |
|---|---|
| Action | `com.wazeomatic.HAZARD_DETECTED` |
| Type | Broadcast (`sendBroadcast`), no category, no data URI |
| Extras (all strings) | `hazard_type`, `confidence` (3 dp), `ts` (3 dp), `source`, `waze_category`, `waze_subcategory`, `dry_run` (`"true"`/`"false"`) |

All extras are strings because MacroDroid stores them in string variables. `dry_run` is added by the sender, and every sender defaults it to `"true"`: the detector app's `dry_run` setting is on by default, and `run_video --sink adb` on the desktop sends `dry_run=true` unless `--adb-live` is given (`--adb-dry-run` is still accepted for old command lines and changes nothing). The other extras come from `HazardEvent.intent_extras()`.

Test from a PC without the detector app:

```powershell
adb shell am broadcast -a com.wazeomatic.HAZARD_DETECTED --es hazard_type HAZARD_ON_ROAD_POTHOLE --es confidence 0.900 --es source sim --es dry_run true
```

`adb shell` passes the line to the phone's shell, which splits it at spaces again, so a value with a space needs a second pair of quotes: `--es waze_category "'Bad weather'"`. Unquoted, `am` stops reading at the second word and takes it for the target package (its echo shows `pkg=weather`), and nobody gets the broadcast. `AdbBroadcastSink` (`run_video --sink adb`, `tools/macro_selftest.py`) quotes every value. The detector app sends in-process and is not affected.

## MacroDroid setup

These steps add the trigger and dry-run handling to the existing macro. The MacroDroid Intent Received trigger matches an action string and can save each extra into a variable; extra values match with wildcards by default, regex optionally ([MacroDroid wiki](https://macrodroidforum.com/wiki/index.php/Trigger:_Intent_Received)). Names are case-sensitive.

1. **Trigger:** Add trigger, search for *Intent Received*.
   - Action: `com.wazeomatic.HAZARD_DETECTED`
   - Category and data: leave empty.
   - Extras: add `hazard_type`, value `*`, save to variable `hazard_type` (the macro's existing local variable). Add `dry_run`, value `*`, save to local variable `dry_run_extra`. Optionally `confidence` into `confidence`.
2. **Variables:** in the macro's local variables, keep `hazard_type` (string) and add `dry_run_extra` (string). Add a global boolean `DRY_RUN`, default `true`, so it can be flipped from the MacroDroid home screen without editing the macro.
3. **Constraints:** no tap before Waze is in the foreground (the guide already checks foreground focus). Either add the application-in-foreground constraint for Waze, so the macro does nothing when Waze is not in front, or launch Waze first and then check with an If that it is in front; the ready macro for Mock Waze ([wazeomatic_mock.macro](../android_setup/macro_setup_guide.md#ready-macro-for-mock-waze)) does the second, so it also works while the detector's screen is in front. Keep the existing one-report-per-minute guard. It counts live reports only, so dry runs do not use it up (the mock's built-in macro does the same). A broadcast that arrives while the macro is still tapping is dropped, as in the mock's built-in macro, so two runs never tap at the same time. Make that check the first action, before any variable is set: MacroDroid starts a second run of a macro next to one that is still running, and both share the macro's local variables, so a check further down lets the second run change the first run's tiles ([macro guide](../android_setup/macro_setup_guide.md#ready-macro-for-mock-waze), step 2).
4. **Actions:** the existing If/Else on `hazard_type` selects the tiles. After the Report button tap, and before any tile is tapped, add:
   - If `DRY_RUN` = true **or** `dry_run_extra` = `true`:
     - with real Waze in front: press Back to close the report menu, stop. Do not tap a tile: in Waze the category tile (Hazard, Police, ...) opens the confirm sheet, and that sheet sends the report by itself a few seconds later unless Cancel is tapped in time ([below](#dry_run-semantics)).
     - with Mock Waze in front (package `com.wazeomatic.mockwaze`): tap the category and the tile, then **Cancel**, stop. The mock files nothing, so this rehearses the whole tap path. It also has the countdown (`auto_send_ms`, default 5 s) and logs a `trigger=timeout` send when the macro is too slow, so the waits are tuned there (about 1 s after each tap).
   - Else: tap the category, the tile, then **Report** (or let Waze's countdown finish).

   The macro tells the mock from Waze by the package in the foreground, not by a variable, so a copy that was pointed at Waze stops at the menu even if nothing else in it was changed.
5. **Permissions:** grant MacroDroid its accessibility services (*MacroDroid UI Interaction* for the UI interaction taps, the main one for Press Back), *Display over other apps* (Launch Application from the background) and *Usage access* (the application-in-foreground check), and set MacroDroid's battery usage to *Unrestricted* ([macro guide](../android_setup/macro_setup_guide.md#phone-setup)).
6. **Test:** first against Mock Waze: `python tools/macro_selftest.py --check-mock` sends every `hazard_type` with `dry_run=true` and checks in the mock's log that each one reached the right confirm sheet and was cancelled. Then with Waze open and `DRY_RUN` on, run the `adb shell am broadcast` command above: the macro should open the report menu and close it again, and tap nothing else.

## DRY_RUN semantics

| `DRY_RUN` (macro) | `dry_run` (extra) | Behaviour |
|---|---|---|
| true | any | Real Waze: open the report menu and close it with Back, no tile tapped. Mock Waze: every tap up to the confirm sheet, then Cancel |
| false | `true` | Same as above |
| false | `false` | Live report. Only a driver on a real drive should set this. |

Dry-run is the default on both sides. Automated tests never set both to false on a phone with real Waze.

A dry run never opens real Waze's confirm sheet. In the 2024 report flow that the mock copies (from Waze Help and press screenshots; not yet compared with the installed Waze 5.28), a category tile opens the confirm sheet straight away with that category selected, and the sheet sends the report by itself when its countdown ends a few seconds later (the mock uses 5 s, `auto_send_ms`). A dry run that went on to the sheet and relied on tapping Cancel in time would file a real report whenever that tap came late or missed, for example behind a pop-up. So on real Waze a dry run checks the trigger, the variables, the foreground check and the Report button; the tiles, the waits and the Cancel step are checked on the mock, which has the labels of that flow in its order.

## Fallback 1: MacroDroid webhook

If broadcasts cannot be used (for example, the sender is not on the phone), MacroDroid's Webhook trigger accepts HTTP GET or POST at

```
https://trigger.macrodroid.com/<device-id>/<identifier>?hazard_type=HAZARD_ON_ROAD_POTHOLE&dry_run=true
```

`<device-id>` is generated by MacroDroid on first run and changes on reinstall; `<identifier>` is chosen in the trigger. Query parameters set macro variables of the same name ([MacroDroid webhook announcement](https://medium.com/@macrodroid/introducing-the-webhook-trigger-a760e2ee140d), [wiki](https://macrodroidforum.com/wiki/index.php/Trigger:_Webhook_(URL))). The request goes through MacroDroid's server, so it needs internet on both ends and adds latency. Treat the URL as a secret.

## Fallback 2: Pi to phone over TCP

For the Pi variant the phone app runs a TCP server on port **8765**: the TCP listener setting with the Camera or Video source (off by default), or always with the TCP events only source. The Pi connects as a client and writes one event per line (newline-delimited JSON, the format above, `source` = `pi`). The setup is in [raspberry-pi.md](raspberry-pi.md).

The phone app:

- parses each line and rejects an unknown `hazard_type` (the `schema` field is read but not checked);
- puts the event through its own Report Manager (`admit`: the per-type cooldown, the Waze reader's "already shown", the global cooldown), on the phone's clock and with the same budget as its own camera, so Pi and phone together send at most one event a minute;
- broadcasts only what that admits, with the phone's own `dry_run` setting (no field in the line can change it), so the macro is unchanged;
- counts the event in its loss accounting like one of its own (below): in the drive log, with `"via":"tcp"`, and in the status line;
- answers every line with one line: `ok sent`, `ok cooldown`, `ok held_back`, `ok confirmed`, `ok send_error` (admitted, but the broadcast could not be sent; an older app answers a bare `ok`), or `error <reason>`.

An optional shared token (the app's `tcp_token` setting) is carried as a `"token"` field in each line, which `TcpSink` adds (`--tcp-token`, or `$WAZEOMATIC_TCP_TOKEN`). With a token set, a missing or wrong one gets `error token` and the connection is closed. With none set, the field is ignored and any sender on the local network is accepted. The app also serves only local peers (loopback, private, link-local addresses; else `error not local`), caps a line at 4096 bytes (`error line too long`), serves at most 4 connections (`error busy`), and closes one idle for 5 minutes. The token is sent in clear text and nothing is encrypted, so it keeps out other devices on the network, not someone reading its traffic ([raspberry-pi.md](raspberry-pi.md#security)).

Both devices must be on the same network. The phone's hotspot is the intended one, and `--sink tcp:gateway` finds the phone there. Desktop equivalent: `python -m wazeomatic.run_video <clip> --sink tcp:<phone-ip>:8765 --event-source pi --tcp-token <token>`. `python -m wazeomatic.tcp_listener` stands in for the app on a desktop, with the same checks and answers, and broadcasts nothing.

## Cooldown responsibilities

| Rule | Where | Why |
|------|-------|-----|
| 3 hits in 10 frames, each with conf >= 0.40; a per-label floor can raise that (pothole 0.55) | Pipeline | Ignore single-frame flicker; potholes are the noisiest class |
| Boxes whose bottom edge is in the hood zone ignored (learnt from the picture, at least the bottom 10 % of the frame) | Pipeline | The car's own bonnet or dashboard is not a pothole |
| Same hazard type at most once per 60 s | Pipeline | Do not report one pothole repeatedly |
| Any two events at least 60 s apart | Pipeline | Match the macro's guard, so nothing is sent that the macro would drop |
| One report per minute, Waze in foreground | Macro | Avoid Waze rate limits; never tap in another app |

For a label with a floor the higher of the floor and the general 0.40 applies, so a floor can only raise the bar. The defaults are the same in `wazeomatic/report_manager.py` and the app's `ReportManager.kt`.

The pipeline's global cooldown used to be 5 s. The macro files at most one report per minute in total, so a second hazard type that qualified inside that minute was broadcast and then dropped by the macro without a trace. The global cooldown is now 60 s, the same as the macro's guard: such a hazard is not sent, and it is counted instead (held back for `cooldown`, see below), once per hazard type per cooldown window.

Both sides guard independently, so a fault on one side cannot cause a burst of reports.

## Loss accounting

Every hazard that qualifies in the report manager (enough hits in the window, its own 60 s per-type cooldown over) ends as exactly one of these, and is counted under that name on both pipelines:

| Outcome | Reason | When |
|---|---|---|
| `broadcast` | - | Handed to the macro: the intent was sent (app), or every sink took it (desktop). A dry run counts here too; the drive log's start line says whether the run was a dry run |
| `held_back` | `cooldown` | Another hazard type was sent less than 60 s ago (the global cooldown); counted once per hazard type per cooldown window |
| `held_back` | `waze` | The Waze reader saw the same hazard on the Waze screen nearby; the drive log line carries the Waze alert |
| `held_back` | `send_error` | `sendBroadcast` threw (app), or a sink returned failure or raised (desktop: a TCP sink with no connection, an `adb` broadcast that failed, an HTTP error) |
| `held_back` | `dark` | The light guard: the camera's picture is dark and the type is one not trusted at night (Pothole, Crash, Broken traffic light, Traffic, Car on shoulder); counted once per hazard type per its cooldown. Only while the guard is on (the app's `light_guard` setting, `--no-light-guard` on the desktop), and never for an event that came over TCP ([waze-coverage.md](waze-coverage.md#night-and-bad-weather)) |

So `qualified = broadcast + held back`, reason by reason. A reason added later (a new hold point in the report manager) is counted and logged under its own name the same way.

Events that come over TCP from the Pi go through the phone's report manager (`admit`) and are counted the same way: a confirmation is held back for `waze`, a global-cooldown hold for `cooldown` (once per hazard type per window, as for the phone's own), a sent one is `broadcast` or `send_error`. Their drive log lines carry `"via":"tcp"` and no frame time; the event inside is the Pi's, with its own report offset. An event the per-type cooldown refuses (`ok cooldown`) is not qualified and is not counted: on the phone's own frames that check comes before a hazard counts, and over TCP it is the same report again, the Pi's next copy or a resend of one already taken. The light guard does not apply to them (the Pi's camera has its own light), and with the TCP events only source there is no guard at all. On the Pi every line the phone answered `ok` counts as `broadcast`, and `error ...` or no answer as `send_error`; the `tcp` entry of its stats has the phone's answers by outcome. The app shows the counts in its status line ("qualified 5 = broadcast 3 (dry run) + held back 2 (cooldown 1, on Waze 1)"); the desktop has them as `qualified`, `broadcast` and `held_back_by_reason` in the `run_video` stats; and both write them, one line per hazard, to the drive log (below).

What the counts cannot see, because Android gives the sender no word on delivery: a broadcast nobody receives (MacroDroid killed, its accessibility service off, a wrong target package) and the macro's own constraints (Waze not in the foreground, the one-report-per-minute guard). These count as `broadcast`; the macro's log and the screen recording tell them apart from a report that reached the confirm sheet.

### Drive log

One file per run, named by its start time, `drive_<yyyyMMdd_HHmmss>.jsonl`: in the app's external files dir (`/sdcard/Android/data/com.wazeomatic.detector/files/`, next to `events.jsonl`; no permission needed), or where `run_video --drive-log PATH` says (a folder, made if missing, or any path not ending in `.jsonl`, gets a new file, `_2`, `_3` when two runs start in the same second). One JSON object per line:

```json
{"record":"start","log":1,"ts":1764331503.0,"source":"camera","dry_run":true,"target_package":null,"gps_speed":true,"waze_reader":false}
{"record":"event","t":5123.4,"outcome":"broadcast","reason":null,"event":{...the event JSON...}}
{"record":"event","t":5161.0,"outcome":"held_back","reason":"waze","event":{...},"waze":{...the Waze alert...}}
{"record":"event","t":null,"outcome":"held_back","reason":"cooldown","via":"tcp","event":{...the Pi's event...}}
{"record":"waze_pin","ts":1764331620.2,"kind":"hazard","fill":"yellow","icon":"dark","x":301,"y":901,"r":46,"w":1080,"h":2400}
{"record":"summary","ts":1764332710.5,"ended":"stopped","frames":7012,"qualified":2,"broadcast":1,"held_back_by_reason":{"cooldown":0,"waze":1,"send_error":0},"travelled_m":18234.1,"speed_known_s":1150.2,"frame_time_s":1201.7}
```

`t` is the frame time (the camera's or the clip's clock, the same clock as `since_first_seen_s`), null for an event that came over TCP (`"via":"tcp"`, after the reason; a line without `via` is from the run's own camera); `ts` and the event's `ts` are Unix seconds. With the light guard on, `held_back_by_reason` in the summary also has `dark`. The summary is written when the run stops (`ended`: `stopped`, `restarted` or `time_limit` in the app, `completed`, `interrupted` or `error` on the desktop); `travelled_m` and `speed_known_s` cover the frames with a known speed out of `frame_time_s`. No positions are written: an event line's `lat` / `lon` are always null, and the TCP listener drops a sender's on arrival, so they reach neither this log nor `events.jsonl`. With the Waze reader on, a `held_back` line with reason `waze` keeps the Waze alert card's `text`. From real Waze's alert panel that is the type, distance, sub-type and age, with no street and no reporter name; a card grouped by its place on the screen (the mock's, or texts without the panel's view ids) can still name a street or a place, so read a log before sharing it. With the reader's screenshots on (`waze_pins_s` above 0 on Android 11 and later, `--waze-pins` with `--waze-reader` on the desktop), a `waze_pin` line records a report pin that was not in the previous screenshot: its category when the colour is confirmed (`kind`, else null), colour family, icon, and centre and radius in pixels of a `w` x `h` screen. It is not an event, is not counted in the summary, and `drive_report.py` skips it. On the desktop, `python -m wazeomatic.tcp_listener --drive-log PATH` writes the same file for the events it takes over TCP (source `tcp`, `dry_run` null since it broadcasts nothing, ended `interrupted` when stopped). `python tools/drive_report.py <file or folder>` (a folder: its `drive_*.jsonl`) prints one row per hazard (time, hazard type, first sighting to event, speed, distance, outcome; "via tcp" for one that came over TCP) and the totals, and exits 1 when the summary does not agree with the lines, or a line does not fit the accounting (an outcome other than `broadcast` / `held_back`, or a `held_back` with a missing reason or one neither known nor declared in the summary).

## Troubleshooting

| Symptom | Check |
|---------|-------|
| Macro never fires | Action string and extra names are case-sensitive. Confirm with the `adb shell am broadcast` test. Since Android 8, manifest receivers do not get most implicit broadcasts, but receivers registered at runtime (as MacroDroid's are) do ([Android broadcasts](https://developer.android.com/develop/background-work/background-tasks/broadcasts)). If MacroDroid is killed, nothing is registered. |
| Works, then stops after a while | Battery optimisation: set MacroDroid and the detector app to *Unrestricted*. Keep MacroDroid's notification enabled. |
| Trigger fires but no taps | MacroDroid accessibility service was turned off (Android disables it after some updates). Re-enable in Settings > Accessibility. |
| Taps land on the wrong item | Waze menu changed or a different screen size. Compare with the mock app and update tap targets by label. |
| `hazard_type` variable empty | Extra saved to a different variable name, or sent as a non-string. Send with `--es`. |
| Pi events not arriving | The Pi's log says why: `connect ... failed` (wrong address, the TCP listener off, or the detector not started) or `answered: error ...` (token, not local, busy). Test with `run_video --sink tcp` from a laptop. More in [raspberry-pi.md](raspberry-pi.md#troubleshooting). |
