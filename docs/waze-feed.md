# Waze live-map feed

Could Wazeomatic learn what Waze already shows from the public live map (www.waze.com/live-map) instead of,
or next to, reading the Waze screen? This was checked on 2026-11-29, read only. **Answer: no, not as things
stand.** No client is built. The screen reader (`wazeomatic/waze_reader.py`, `WazeWatcherService.kt`, see
[waze-coverage.md](waze-coverage.md#reading-waze-before-reporting)) stays the only source for the "on Waze"
check and keeps working unchanged.

## Why not

1. **Bot check.** Every call needs a reCAPTCHA Enterprise token made by Google's script in a real browser.
   A plain HTTPS request is refused with HTTP 403. Getting a token from an app would mean running Google's
   reCAPTCHA in a WebView and passing its token on, which is circumventing a protection measure. The probe
   stopped at the 403 and did not try to get around it.
2. **No user reports.** The public live map now returns only road closures (`ROAD_CLOSED`). In every box tried
   there was no Police, Hazard, Crash or Jam report. Even with access, the feed would say nothing about the
   reports `waze_skip_m` / `waze_skip_s` hold back.
3. **Terms.** Waze's Terms of Use forbid automated access, mass download and bypassing protection measures
   (details below, and [responsible-use.md](responsible-use.md#wazes-terms)).

Reasons 1 and 2 decide it: the feed cannot be reached honestly and would hold none of the reports we need.
The terms question is not unique to the feed. The screen reader also reads Waze content automatically (the
alert cards Waze draws on the user's own screen, over adb or an accessibility service), and whether that counts
as automated access is open in the same way.

## Endpoint (from the live map's own scripts)

- Page `https://www.waze.com/live-map/` loads a content-hashed script
  (`web-assets.waze.com/livemap/prod/livemap-<hash>.js`); the hash changes with each release.
- Call: `GET https://www.waze.com/live-map/api/georss?top=<lat>&bottom=<lat>&left=<lon>&right=<lon>&env=<na|row|il>&types=<list>`
  - `types`: comma list of `alerts`, `traffic`, `users`.
  - `env`: `na` for North America; the page picks it from the map centre.
  - The page pads its view by 10 % on each side, and asks for alerts only from zoom 10.
- An axios interceptor adds `X-Recaptcha-Token` to every `/live-map/api/` request, from
  `grecaptcha.enterprise.execute(<site key>, {action: "api"})`; the page config has `"enableRecaptcha": true`.
- The page config also has `"hideUserReportsAndWazers": true`. With it the client keeps only `ROAD_CLOSED`
  alerts and never asks for `users`. The server answers held only closures too, so the filter is not only in
  the client.

## What was seen

One `curl` request (generic browser User-Agent, no cookies, Chicago Loop box), 2026-11-29 19:59 UTC:
HTTP 403, a 134-byte "403 Forbidden" page from the Google front end. The page's own calls, watched while
viewing the public site in a browser, got 200:

| Box (2026-11-29 about 20:00 UTC, Sunday midday US) | Size | Alerts | Types |
|---|---|---|---|
| Chicago Loop | about 1.4 x 0.7 km | 4 | ROAD_CLOSED x4 (3 from Chicago DOT) |
| Downtown Los Angeles | about 1.5 x 0.8 km | 2 | ROAD_CLOSED x2 |
| Central Los Angeles | about 12 x 6 km | 16 | ROAD_CLOSED x16 |
| Downtown Atlanta | about 1.5 x 0.8 km | 3 | ROAD_CLOSED x3 |

A 12 x 6 km box over Los Angeles at midday with no police, hazard, crash or jam report is not plausible for
the underlying data, so user reports are filtered out for this client. Closure ages (`pubMillis`) ran from
2026-04-12 to 2026-11-18.

Response: a JSON object with `alerts` and `jams`. An alert has `id`, `location` {x = lon, y = lat}, `type`,
`subtype` (often empty), `street`, `provider`, `reportDescription`, `pubMillis`, `reportBy` (an organisation
or a user name: never store it) and `nThumbsUp` (missing when 0). There is no `uuid`, `reliability` or
`confidence`; those belong to the partner feed. Jams carry `line`, `level` (2-5 seen; 5 meant blocked by a
closure), `speed`, `length`, `updateMillis` (2 to 100 s old) and come for a wider area than the box asked for.
The page does not poll: it fetched once per view change and not again in 90 s on a still view. No rate limit
was seen in about 10 page calls; the reCAPTCHA gate is the limit.

Requests made: 1 direct `curl` (403) and the page's own calls while viewing Chicago (2), Los Angeles (3) and
Atlanta (2). On first load the page centred itself by IP and sent one request for a degenerate box around the
PC's region; that answer was not read or kept.

## Terms

Waze Terms of Use (support.google.com/waze/answer/12373727, last modified 2026-07-08). Among the use
restrictions, you may not: use automated means to access content; mass download content or build a database
of it; bypass or disable Waze's security or protection measures; reverse engineer the service; use it
commercially or combine it with other products without written consent. Polling `georss` from the phone or
the PC is unofficial, undocumented, can change without notice (the user-report flag already changed what it
returns) and is against these terms; with the reCAPTCHA gate it would also be a circumvention.

## Type mapping, if a feed ever becomes available

Waze's alert types and subtypes (enum lists in the live map script) against our `hazard_type` keys
(`wazeomatic/schema.py`). "Category" means the key only stands in so the "on Waze" check covers the whole Waze
category, the same rule the screen reader uses.

| Waze type | Waze subtype | Our key |
|---|---|---|
| POLICE | any | `POLICE` (covers `POLICE_OTHER_SIDE` by category; the feed has no side) |
| ACCIDENT | any | `CRASH` (covers `CRASH_OTHER_SIDE` by category) |
| JAM | JAM_STAND_STILL_TRAFFIC | `TRAFFIC_STANDSTILL` |
| JAM | JAM_HEAVY_TRAFFIC; "", moderate, light (category) | `TRAFFIC_HEAVY` |
| CONSTRUCTION | any | `HAZARD_ON_ROAD_CONSTRUCTION` |
| HAZARD | HAZARD_ON_ROAD_CONSTRUCTION | `HAZARD_ON_ROAD_CONSTRUCTION` |
| HAZARD | HAZARD_ON_ROAD_POT_HOLE | `HAZARD_ON_ROAD_POTHOLE` |
| HAZARD | HAZARD_ON_ROAD_OBJECT | `HAZARD_ON_ROAD_OBJECT` |
| HAZARD | HAZARD_ON_ROAD_TRAFFIC_LIGHT_FAULT | `HAZARD_ON_ROAD_TRAFFIC_LIGHT` |
| HAZARD | HAZARD_ON_SHOULDER_CAR_STOPPED | `HAZARD_SHOULDER_CAR_STOPPED` |
| HAZARD | HAZARD_ON_SHOULDER_ANIMALS, HAZARD_ON_ROAD_ROAD_KILL, HAZARD_ON_ROAD_KILL | `HAZARD_SHOULDER_ANIMALS` |
| HAZARD | HAZARD_WEATHER_FOG / _FLOOD, HAZARD_ON_ROAD_ICE | `WEATHER_FOG` / `WEATHER_FLOOD` / `WEATHER_ICE` |
| HAZARD | HAZARD_WEATHER_HEAVY_SNOW | `WEATHER_UNPLOWED` (category) |
| HAZARD | other HAZARD_WEATHER* (rain, hail, ...) | `WEATHER_SLIPPERY` (category) |
| HAZARD | LANE_CLOSURE_LEFT_LANE / _CENTER_LANE / _RIGHT_LANE | `BLOCKED_LANE_LEFT` / `_CENTER` / `_RIGHT` |
| HAZARD | "", HAZARD_ON_ROAD, HAZARD_ON_SHOULDER, lane closed with no side, car stopped on road, oil, emergency vehicle, missing sign | none (a plain hazard would stand for an animal only by guess) |
| ROAD_CLOSED, SYSTEM_ROAD_CLOSED | any | none: closures are skipped, as in the screen reader, which drops a card titled as a closure ("Closed turn", "Road closed", "Closure") before its "Construction" sub-line is read (`CLOSURE_TITLE`; a closure's "Construction" is not a cone report) |
| CHIT_CHAT, MISC, CAMERA, PARKED, PARKING, DYNAMIC, SOS, TRAFFIC_INFO | any | none |

## The official route

Waze for Cities / Partner Hub "Waze Data Feed" (support.google.com/waze/partners/answer/10618035): GeoRSS in
XML or JSON for a polygon agreed with Waze, refreshed every 2 minutes, up to 5,000 events, with user reports
carrying `reliability` (0-10), `confidence` (0-10) and `reportRating`. It is for partner organisations (cities,
agencies, broadcasters) under a data-sharing agreement, not for one driver. If one ever becomes available (for
example through KU or a city), the mapping above applies; check the current spec version first, field meanings
vary between 2.0 and 2.8. A client for it would then be an option next to the screen reader, never in its place,
since a feed can change or stop at any time.

## Waze's logcat (also checked, also no)

Could the phone read Waze's alerts from logcat instead of the screen? Checked on the OnePlus N10 (Android 11,
user build, no root) with Waze 5.28.0.0, which is not debuggable, on 2026-11-29:

- In a 5 min 20 s session, Waze's process wrote 32 lines: window focus noise, `Invalid ID 0x00000000.`
  resource lookups (when a location card opened and closed), a Firebase telemetry upload URL with no content,
  and shutdown lines. None had an alert type, position, distance or id.
- The events buffer held only activity and process lifecycle. Waze's only notification channel
  (`CLOSE_WAZE_CHANNEL`, "Waze is running") posted once at launch and cancelled after about 1 s. Alerts are
  drawn inside the map view.
- Not tested: opening an alert pin card (no pins were in reach at street zoom, and adb cannot pinch on this
  phone), and Waze's hidden debug logging (it would mean changing Waze settings).
- `READ_LOGS` is a development permission: after declaring it in the manifest, `pm grant` over adb would give
  it to `com.wazeomatic.detector` without root on Android 11 (Android 13 and later ask the user each time).
  It is not worth adding: the stream holds nothing the "on Waze" check could use.
