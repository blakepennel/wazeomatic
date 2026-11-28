# Raspberry Pi camera

In the Pi variant the camera and the detector move off the phone. A Raspberry Pi with a camera runs the
same Python pipeline as the desktop simulator (`python -m wazeomatic.run_video`) and sends each event as one
line of JSON over TCP to the detector app on the phone. The app puts every event through its own Report
Manager (the same cooldowns and the same one-report-a-minute budget as its own camera) and broadcasts the
ones it admits to the MacroDroid macro, which is unchanged. The wire contract is in
[pipeline-to-macro.md](pipeline-to-macro.md#fallback-2-pi-to-phone-over-tcp), the deployment overview in
[architecture.md](architecture.md#deployment-variants).

## Status

What has been checked:

- The Pi's code path, end to end on a desktop: `run_video --event-source pi --sink tcp:...` on a recorded
  work-zone clip, into `wazeomatic.tcp_listener` (the app's listener, ported to Python with the same replies
  and the same `admit` step). That covers the replies, the token and the shared budget (table below).
- Unit tests: picamera2 and V4L2/USB cameras with fakes in place of the devices (`tests/test_sources.py`);
  the sink against a fake app (`tests/test_sinks.py`); the listener (`tests/test_tcp_listener.py`) and its
  Kotlin original on the JVM (`TcpEventServerTest.kt`); the JSON on the wire against what `Schema.kt` parses
  (`tests/test_tcp_end_to_end.py`); the systemd unit below, expanded the way systemd does it and parsed by
  `run_video` (`tests/test_pi_service.py`).

What has not:

- Nothing has run on a Raspberry Pi yet. Neither the Pi camera nor a USB camera has been tried on Linux,
  and the app's listener has not received an event from another device over a real phone hotspot.
- **Speed on a Pi is not measured.** This repository has no frame-rate figure for any Pi, and the Pi row in
  [model-research.md](model-research.md) is still TBD. "Measuring speed" below says how to get one.

For reference, one desktop run of the Pi's command line. These are a desktop's numbers, not a Pi's: AMD
Ryzen 7 9800X3D, Windows 11, Python 3.12, onnxruntime 1.32.0, the int8 models below, `--rect --threads 4
--step 1`, the zoom pass on, vehicle and weather classifiers loaded, 2026-11-28.

| Clip | Frames | Inference ms (mean) | Frames/s | Events | Held back | Listener's answer |
| --- | --- | --- | --- | --- | --- | --- |
| `labelled/argo_2ff4f798_workzone.mp4` | 319 | 62.7 | 14.3 | 1 (Construction) | 3 | `ok sent` |
| Same clip again, within the minute | 319 | 64.5 | 13.6 | 1 | 3 | `ok cooldown` |

The second row shows the phone's budget at work. The Pi's own Report Manager starts each run fresh and sent
the event again, but the listener's had sent one less than a minute before and answered `ok cooldown`.

## How it fits

```
Pi camera ─► run_video on the Pi ─► Report Manager (Pi) ─► TcpSink ── JSON lines, port 8765 ──┐
                                                                                               ▼
macro ◄─ broadcast ◄─ ReportManager.admit (phone budget, Waze reader) ◄─ token, local peers, caps (app)
```

There are two report managers. The Pi's decides when a hazard is real: 3 hits in the last 10 frames, the
per-label floors, the hood zone. It also applies its own cooldowns. The phone's checks the per-type and the
global cooldown again, on the phone's clock. If the phone runs its own camera too, that camera draws on the
same budget, so the two sources together still send at most one event a minute. The Waze reader's "Waze
already shows it" check also applies. `dry_run` is the phone's own setting: the event JSON has no field that
can change it.

The Pi has no GPS, so its events carry no `lat`/`lon`. That costs nothing: the macro reports through Waze,
and Waze places a report at the phone's position.

## Hardware

| Part | Notes |
| --- | --- |
| Board | Raspberry Pi 5 (4x Cortex-A76, 2.4 GHz) recommended. A Pi 4 B (4x Cortex-A72, 1.8 GHz) runs the same code, slower. Memory use on a Pi is not measured; the four model files total about 19 MB. |
| Camera | Camera Module 3 (or 2, or the HQ camera) on the CSI connector, read through picamera2 (`--picamera`). The Pi 5 has the narrower 22-pin connector and needs a 22-pin to 15-pin cable for these cameras. A UVC USB camera can be used instead, through OpenCV on V4L2 (`/dev/video0 --camera`); many need `--camera-fourcc MJPG` for 720p at 30 fps. |
| Power | Pi 5: 5 V, 5 A over USB-C (the official 27 W supply). From a 3 A car adapter it still runs, but it limits the USB ports to 600 mA in total, which a USB camera can exceed. Pi 4: 5 V, 3 A. |
| Cooling | The CPU works flat out for the whole drive, and the Pi slows itself down when hot. A parked car in the sun is hotter still. Use the Pi 5 Active Cooler or a case with a fan. `vcgencmd measure_temp` shows the temperature. `vcgencmd get_throttled` prints `0x0` if there has been no throttling or undervoltage since boot. |
| Mount | Behind the windscreen, level, looking down the road like the phone mount, inside the area the wipers clear. The blocked-lane rule needs the camera geometry: `--camera-geometry HFOV,HEIGHT,HORIZON`, default `70,1.3,0.5`. Raspberry Pi gives the Camera Module 3 a horizontal field of view of about 66 degrees, and 102 for the Wide version. |

## Operating system

Use Raspberry Pi OS 64-bit, Bookworm or later; the Lite image is enough. It has to be 64-bit: onnxruntime
publishes Linux wheels for aarch64, not for 32-bit ARM.

Check that the camera is seen before installing anything:

```
rpicam-hello --list-cameras          # camera module (older images: libcamera-hello)
v4l2-ctl --list-devices              # USB camera (apt install v4l-utils); formats: v4l2-ctl -d /dev/video0 --list-formats-ext
```

## Install

```
sudo apt update
sudo apt install -y git python3-venv python3-picamera2 libgl1 libglib2.0-0
git clone https://github.com/blakepennel/wazeomatic.git ~/wazeomatic
cd ~/wazeomatic
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import onnxruntime as o, cv2, numpy; print(o.__version__, o.get_available_providers(), cv2.__version__, numpy.__version__)"
.venv/bin/python -c "import picamera2"            # the camera module only
.venv/bin/python -m pytest -q tests               # optional: the unit tests need no camera and no model files
```

Notes on the steps:

- picamera2 and libcamera come from apt, not from pip. The venv needs `--system-site-packages` to see them;
  without it `--picamera` stops with "picamera2 is not installed". On Lite, Raspberry Pi suggests
  `sudo apt install -y python3-picamera2 --no-install-recommends`, which leaves out the desktop preview
  parts.
- Leave out `-c constraints.txt` on the Pi. It records the versions tested on Windows with Python 3.12, and
  pip fails on any pin that has no aarch64 wheel for the Pi's Python.
- `libgl1` and `libglib2.0-0` are for `opencv-python`, which Lite does not have the libraries for
  (`ImportError: libGL.so.1`).
- `requirements.txt` asks for numpy 1.26 or newer, and pip installs its own numpy into the venv over the apt
  one. If `import picamera2` then fails with a numpy binary-compatibility error, the apt packages were built
  for an older numpy. `.venv/bin/pip install "numpy<2"` is the usual way out. We have not had to try it.
- The providers line should list `CPUExecutionProvider`. That is the only one the pipeline uses.

## Models

The weights are not published ([NOTICE.md](../NOTICE.md)). Copy them from the machine that built them
([models/README.md](../models/README.md)), into `~/wazeomatic/models/` on the Pi, each with its
`.labels.txt`:

```
scp models/hazard_yolo11n_dyn.qdq.onnx models/hazard_yolo11n_dyn.qdq.labels.txt \
    models/coco_yolo11n_dyn.qat.qdq.onnx models/coco_yolo11n_dyn.qat.qdq.labels.txt \
    models/vehicle_cls.onnx models/vehicle_cls.labels.txt \
    models/weather_cls.onnx models/weather_cls.labels.txt  <user>@<pi-address>:wazeomatic/models/
```

| File | Size | Role |
| --- | --- | --- |
| `hazard_yolo11n_dyn.qdq.onnx` | 3.3 MB | Hazard detector, seven classes (pothole, cone, construction sign, delineator, barricade, worker, debris), int8, open input shape |
| `coco_yolo11n_dyn.qat.qdq.onnx` | 3.4 MB | Stock COCO detector (vehicles, people, animals), int8 after quantization-aware tuning, open input shape |
| `vehicle_cls.onnx` | 6.2 MB | Police / ambulance / fire classifier on COCO vehicles. Picked up from `models/` by name; without it there are no Police reports |
| `weather_cls.onnx` | 6.2 MB | Fog / rain / snow on the whole frame, for the Fog and Slippery rules. Picked up from `models/` by name |

Why these files:

- The two int8 detectors are the ones the Android build bundles (`build.gradle.kts`), so the Pi runs the
  phone's models with the same post-processing. `--rect` runs them at the frame's aspect (640x384 for 16:9),
  as the app does. `tests/test_pi_service.py` fails if the unit and the Android build stop naming the same
  files.
- On the phone the int8 hazard model gave about 1.5x the frames a second, and the int8 COCO pass went from
  about 111 to 71 ms, with the same Construction and Police results on held-out clips
  ([models/README.md](../models/README.md)). Whether int8 is also faster on the
  Pi's CPU is not measured. The Pi 4's Cortex-A72 lacks the int8 dot-product instructions the Pi 5's A76 has,
  so it may gain less.
- The fp32 copies `hazard_yolo11n_dyn.onnx` and `coco_yolo11n_dyn.onnx` (about 11 MB each) work with the same
  flags. Measure both if int8 turns out not to help.
- Do not use the `hazard_yolo11n_320`, `_416`, `_640`, `_640b` or `_640c` files or their `.int8` copies.
  They are older four-class models with no barricade, worker or debris
  ([models/README.md](../models/README.md#retired-files)).

## First run by hand

Run the camera alone first, with no phone. It records what the model saw:

```
cd ~/wazeomatic
.venv/bin/python -m wazeomatic.run_video --picamera --step 1 --max-frames 200 \
    --hazard-model models/hazard_yolo11n_dyn.qdq.onnx --coco-model models/coco_yolo11n_dyn.qat.qdq.onnx --rect \
    --threads 2 --event-source pi --sink stdout --record runs/pi/first.mp4 --stats-json runs/pi/first.json
```

For a USB camera, put `/dev/video0 --camera --camera-fourcc MJPG` where `--picamera` is. `--camera-res`
(default `1280x720`) and `--camera-fps` (default: the camera's) ask for another mode. For a USB camera the
run prints the size and rate it actually got.

Copy `runs/pi/first.mp4` to a desktop and look at it. The pipeline expects B, G, R frames. picamera2's
`RGB888` format is laid out that way, and the source asks for it. If red and blue come out swapped (blue stop
signs), report it: that has not been checked on hardware.

Then point it at a laptop running the listener (see "Testing without the phone"). Last, point it at the
phone.

## Network

The car setup has the Pi on the phone's hotspot:

1. On the phone, turn on the hotspot with a strong password. Turn off the setting that switches the hotspot
   off when nothing is connected; its name varies by phone. Otherwise the hotspot disappears while the Pi
   reboots.
2. On the Pi, run `sudo nmcli dev wifi connect "<hotspot name>" password "<hotspot password>"`.
   NetworkManager reconnects to it at boot.
3. Check with `ip route show default`. It should say `default via <phone address> dev wlan0`.

`--sink tcp:gateway` (the default in the unit) connects to that address. It is read from `/proc/net/route` at
each connect, so the phone's address never needs to be written down. If the Pi has a second default route,
for example over Ethernet, the one with the lowest metric wins. In that case set `PHONE_HOST` to the phone's
address.

On a bench, the phone and the Pi can share an ordinary Wi-Fi instead. Set `PHONE_HOST` to the phone's address
(Settings, About phone, or `ip addr` in a terminal app). Guest and public networks often keep clients from
reaching each other, and then the connect times out.

## Phone app settings

| Setting (extra) | Value |
| --- | --- |
| Source (`source`) | **Camera** with the TCP listener on runs the phone's camera and the Pi together. **TCP events only** (`tcp`) runs no detector on the phone and only passes on the Pi's events |
| TCP listener (`tcp`) | On, for the Camera and Video sources (off by default). The TCP events only source always listens |
| TCP port (`tcp_port`) | 8765, the same as `PHONE_PORT` |
| TCP token (`tcp_token`) | The token below. Empty accepts any sender on the local network |
| Dry run (`dry_run`) | Leave it on unless a driver on a real drive decides otherwise. It is the phone's setting that counts for the Pi's events too |

The status line shows the listener's port and whether it needs a token. A port that cannot be opened is
flagged there too ("could not listen"). Set the detector app's battery use to *Unrestricted*, like
MacroDroid's.

With TCP events only, the app runs as a `dataSync` foreground service. Android 15 stops that after about
6 hours a day; the status line says so, and Start runs it again. The Camera source has no such limit
([android/detector/README.md](../android/detector/README.md)).

## Token

Make one, then enter the same string in the app's TCP token setting and in `/etc/wazeomatic.env`:

```
python3 -c "import secrets; print(secrets.token_urlsafe(24))"
```

The app accepts a token of at least 8 characters with no spaces; the Settings screen will not save another,
and a launch that passes another as `tcp_token` is refused as a whole, with nothing imported, saved or started. With a
token set, a line whose `token` field is missing or different gets `error token` and the connection is
closed. The Pi logs `[tcp] <host>:8765 answered: error token` for each such event and counts it as refused in its stats line.
With the app's token empty, a `token` field is ignored, so senders from before the token existed keep
working.

Keep the token out of command lines, because `ps` shows them to every user on the Pi. The unit reads it from
`WAZEOMATIC_TCP_TOKEN` in a root-only file, and `run_video --tcp-token` defaults to that variable.

## Run at boot

[`tools/pi/wazeomatic@.service`](../tools/pi/wazeomatic@.service) is a template unit. The instance name is
the user who owns `~/wazeomatic`; the unit runs as that user, in that checkout, in the `video` group.

```
cd ~/wazeomatic
sudo cp tools/pi/wazeomatic@.service /etc/systemd/system/
sudo install -m 600 tools/pi/wazeomatic.env.example /etc/wazeomatic.env
sudoedit /etc/wazeomatic.env                 # token; camera; phone address unless on the hotspot
sudo systemctl daemon-reload
sudo systemctl enable --now wazeomatic@$USER.service
journalctl -u wazeomatic@$USER -f
```

[`wazeomatic.env.example`](../tools/pi/wazeomatic.env.example) explains each variable. The defaults are the
camera module, the phone at `gateway:8765`, 2 ONNX Runtime threads per model, and every event also printed to
the journal. After editing the file, run `sudo systemctl restart wazeomatic@$USER`.

How the service behaves:

- **Stop.** `systemctl stop` sends SIGTERM. The run ends like Ctrl+C: the camera is released, a `[stats]`
  line goes to the journal and the exit code is 0.
- **Dead camera.** The run stops with an error and exit code 1, and systemd starts it again after 5 s.
- **Phone out of reach.** The service keeps running and retries the connection at most every 3 s. Events
  that find no phone are dropped, not queued: a hazard from a minute ago is behind the car. The Pi's own
  cooldown still counts each dropped event, so that hazard type is not offered again for 60 s.

## Measuring speed

None of this has been run on a Pi. To get the first numbers, run the same clip as a desktop run, so the two
compare, and then the live camera:

```
cd ~/wazeomatic
M="--hazard-model models/hazard_yolo11n_dyn.qdq.onnx --coco-model models/coco_yolo11n_dyn.qat.qdq.onnx --rect"
.venv/bin/python -m wazeomatic.run_video assets/videos/labelled/argo_2ff4f798_workzone.mp4 --step 1 $M \
    --threads 2 --event-source pi --sink stdout --stats-json runs/pi/clip_t2.json
.venv/bin/python -m wazeomatic.run_video --picamera --step 1 --max-frames 600 $M \
    --threads 2 --event-source pi --sink stdout --stats-json runs/pi/camera_t2.json
vcgencmd measure_temp; vcgencmd get_throttled
```

Copy the clip over from a desktop's `assets/videos/`. In the stats:

- `infer_ms_mean` is all the models of one frame.
- `pipeline_fps` is the rate the pipeline keeps up.
- With a camera, `stale_frames_dropped` counts the frames that arrived while the models were busy. The
  pipeline always takes the newest frame, so a slow Pi skips frames rather than falling behind.

Repeat with `--threads 1` and `--threads 4`. The hazard and COCO models run side by side, so 2 each fills four
cores. Also run for ten minutes or more, to see whether heat slows the Pi down. Record the results in the Pi
row of [model-research.md](model-research.md).

The persistence rule counts inference frames (3 hits in the last 10), not seconds. At 2 inferences a second
a hazard has to stay in view for about 1.5 s before it is reported, against about 0.2 s at the desktop's
rate. `--no-zoom` drops the second hazard pass (a crop of the road ahead, for small and far hazards) and
saves that work. The zoom pass is part of the measured operating point, though, so a run without it needs
its own check of what it misses.

## What the phone answers

Every line gets one reply line. The Pi's stats line counts them (`tcp`: answered ok, refused, not delivered,
and each outcome). In the Pi's own loss accounting (`qualified`, `broadcast` and `held_back_by_reason` in its
stats, and its drive log) an `ok ...` counts as broadcast and an `error ...` or no answer as `send_error`. The
phone counts the event again on its side, by what it did with it, in its status line and in its drive log with
`"via":"tcp"` ([pipeline-to-macro.md](pipeline-to-macro.md#loss-accounting)).

| Reply | Meaning | Connection |
| --- | --- | --- |
| `ok sent` | Admitted; the phone broadcast it to the macro | stays open |
| `ok cooldown` | Same hazard type inside its 60 s; not sent | stays open |
| `ok held_back` | Another report went out within the last minute; counted in the app's held-back number (`cooldown`), not sent | stays open |
| `ok confirmed` | Waze already shows this hazard nearby (Waze reader); counted as a confirmation (held back for `waze`), not sent | stays open |
| `ok send_error` | Admitted, but the phone's broadcast failed; counted as held back for `send_error`, not sent | stays open |
| `ok` | An app from before the replies carried the outcome | stays open |
| `error token` | Token missing or wrong (with a token set, also any line that is not JSON) | closed |
| `error busy` | Four connections are already open | closed |
| `error not local` | The sender's address is not on a local network | closed |
| `error line too long` | A line over 4096 bytes (an event is about 300) | closed |
| `error <reason>` | Not JSON, an unknown `hazard_type`, a bad field, or the detector not running | stays open |

The Pi treats a connection that gives no answer within 2 s as dead. It reconnects once and sends again; if
the first copy did arrive, the resend gets `ok cooldown`, so nothing is reported twice. If the new connection
gets no answer either, the event counts as not delivered.

## Security

The listener is a door into the phone's report path, so the defaults are cautious, and its limits are stated
here plainly.

- **Off by default.** The TCP listener setting starts off. Only the TCP events only source, or the switch,
  opens the port. Older builds had it on and stored that, so an upgrade from one switches the listener off
  once; switch it on again if the Pi feeds the Camera or Video source.
- **Local peers only.** The app serves only loopback, private (10/8, 172.16/12, 192.168/16, fc00::/7),
  link-local and site-local addresses. On mobile data the phone can have a public address, IPv6 especially,
  and anything outside those ranges gets `error not local`. The port is open on every interface, though, the
  mobile one included, and the check goes by the sender's address alone: many carriers give phones a private
  address (often in 10/8), so another device on the carrier's private network can pass it. Set a token whenever
  the listener is on and the phone is on mobile data.
- **Token.** Without one, any device that can reach the port from such an address can make the phone
  broadcast hazard events. On the hotspot, that means anyone with the hotspot password; on a shared Wi-Fi,
  anyone on it.
- **No encryption.** The token travels in clear text in every line. Anyone who can read the traffic on that
  network can copy it, replay events or forge new ones. On WPA2 with a shared password, that includes the
  other people who know the password. The token keeps out a device that merely shares the network, not
  someone who is listening to it.
- **No sender sets `dry_run`.** The phone's own setting applies. With the phone's Dry run on, or the macro's
  `DRY_RUN` on, nothing reaches Waze.
- **Bounded damage.** A sender, honest or not, gets at most one report a minute out of the phone's Report
  Manager, and the macro has its own one-a-minute guard. A hostile sender can also crowd out the Pi: it can
  hold the four connection slots open (each times out after 5 minutes idle) or use up the minute's budget.
- **Size caps.** A line is capped at 4096 bytes, and at most 4 connections are served at a time.

In practice: use the phone's own hotspot with a strong password and nothing else on it, set a token, and
turn the listener off when the Pi is not in use.

## Testing without the phone

`wazeomatic.tcp_listener` is the app's listener for a desktop or laptop. It checks and answers every line as
the app does, and puts each event through a Report Manager's `admit` like the app's. It prints what the phone
would have reported and sends nothing anywhere. With `--drive-log <file or folder>` it also writes the drive
log the phone would (source `tcp`, every line `"via":"tcp"`), for `tools/drive_report.py`; when stopped it
writes the summary and prints the counts. `--token` takes what the app's TCP token setting takes (empty, or at
least 8 characters without spaces) and refuses to start with anything else.

```
python -m wazeomatic.tcp_listener --port 8765 --token <token> --jsonl runs/pi/listener.jsonl
python -m wazeomatic.run_video <clip> --step 1 --event-source pi --sink tcp:127.0.0.1:8765 --tcp-token <token>
```

On the Pi, use `--sink tcp:<laptop address>:8765` (or `PHONE_HOST` in the env file) to try the Pi against the
laptop before the phone. To try the real app from a laptop on the same Wi-Fi, give `run_video` the phone's
address.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `picamera2 is not installed` | `sudo apt install python3-picamera2`, and a venv made with `--system-site-packages` (make it again if not) |
| `no Pi camera 0` | `rpicam-hello --list-cameras`. Check the ribbon cable: its way round, and on a Pi 5 the 22-pin cable |
| `import picamera2` fails with a numpy error | `.venv/bin/pip install "numpy<2"` (see Install) |
| `ImportError: libGL.so.1` | `sudo apt install libgl1 libglib2.0-0` |
| `cannot open camera /dev/video0`, or few frames a second from a USB camera | `v4l2-ctl --list-devices`: the camera may be `/dev/video1`, and some cameras show a second node that carries no picture. Add `--camera-fourcc MJPG` |
| `[tcp] connect gateway:8765 failed: no default gateway` | The Pi is not on the hotspot: `nmcli dev status`, `ip route` |
| `connect ... failed: ... Connection refused` | The app is not listening: the TCP listener is off for the Camera or Video source, the port is different, or the detector is not started |
| `connect ... failed: timed out` | Wrong address, a Wi-Fi that keeps clients apart, or the app held back by battery restrictions |
| `answered: error token` | The two tokens differ. After editing `/etc/wazeomatic.env`, restart the service |
| `answered: error not local` | The Pi reaches the phone through an address outside the local ranges, such as a VPN. Use the hotspot |
| `answered: error busy` | Four connections are open already, for example an old run or a laptop test. They close after 5 minutes idle; stopping and starting the detector closes them now |
| Every answer is `ok cooldown` or `ok held_back` | Working as designed: the phone sends one report a minute, shared with its own camera |
| `ok sent`, but the macro does nothing | The broadcast side: [pipeline-to-macro.md](pipeline-to-macro.md#troubleshooting) (MacroDroid running, `DRY_RUN`, Waze in front) |
| Low frame rate, `vcgencmd get_throttled` not `0x0` | Cooling or the power supply (see Hardware) |
| The service restarts again and again | `journalctl -u wazeomatic@$USER -n 50` names the cause: no camera, a missing model file, a bad flag in `EXTRA_ARGS` |
