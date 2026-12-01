"""Desktop simulator: run the full detection pipeline on a video (or webcam), and the Raspberry Pi's pipeline.

Examples
    python -m wazeomatic.run_video assets/videos/dashcam_urban_1080p.mp4
    python -m wazeomatic.run_video clip.mp4 --camera-sim --show --record runs/sim/out.mp4
    python -m wazeomatic.run_video clip.mp4 --sink tcp:192.168.1.20:8765        # to the phone app
    python -m wazeomatic.run_video clip.mp4 --sink adb                          # straight to emulator (dry_run=true)
    python -m wazeomatic.run_video 0 --camera                                    # webcam
    python -m wazeomatic.run_video /dev/video0 --camera --camera-fourcc MJPG     # USB camera on the Pi (V4L2)
    python -m wazeomatic.run_video --picamera --step 1 --event-source pi --sink tcp:gateway \
        --tcp-token "$WAZEOMATIC_TCP_TOKEN"                                      # Pi camera module to the phone
    python -m wazeomatic.run_video clip.mp4 --ensemble-model models/hazard_yolo11n_416.onnx --zoom-crop \
        --track-iou 0.3 --class-conf cone=0.5                                    # fused + tracked
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
from pathlib import Path


from .build import DetectorSpec, add_detector_args, add_scene_args, build_detectors, build_second_stage
from .drive_log import DriveLog
from .fusion import parse_class_thresholds
from .hood import HoodEstimator
from .light_guard import add_light_guard_args, light_guard_from_args
from .pipeline import Pipeline
from .report_manager import ReportConfig, ReportManager, default_label_floor_spec
from .schema import load_class_to_hazard
from .sinks import AdbBroadcastSink, HttpSink, TcpSink, build_sinks
from .sources import CameraSim, CameraSource, PiCameraSource, Prefetch, SourceError, VideoSource

ROOT = Path(__file__).resolve().parents[1]


def parse_res(s: str) -> tuple[int, int]:
    w, h = (int(v) for v in s.lower().split("x"))
    return w, h


def parse_pins_s(s: str) -> float:
    """--waze-pins: seconds kept within 0..60 like the phone's waze_pins_s (Settings.acceptedPinsS); a value that
    is not a finite number is refused, as one that is not a number at all."""
    v = float(s)
    if not math.isfinite(v):
        raise argparse.ArgumentTypeError(f"not a finite number of seconds: {s!r}")
    return min(max(v, 0.0), 60.0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?",
                    help="video path; with --camera a camera index or a device such as /dev/video0")
    ap.add_argument("--camera", action="store_true", help="SOURCE is a camera (OpenCV: webcam, USB camera)")
    ap.add_argument("--picamera", action="store_true",
                    help="the Raspberry Pi camera module through picamera2 (no SOURCE)")
    ap.add_argument("--camera-res", default="1280x720", help="capture size asked of a camera")
    ap.add_argument("--camera-fps", type=float, default=0.0, help="frame rate asked of a camera (0 = its default)")
    ap.add_argument("--camera-fourcc", default="",
                    help="pixel format asked of an OpenCV camera, e.g. MJPG (most USB cameras need it for 720p30)")
    add_detector_args(ap)
    add_scene_args(ap)
    ap.add_argument("--classes", default=str(ROOT / "configs" / "classes.yaml"))
    ap.add_argument("--prefetch", type=int, default=2, help="frames decoded ahead on a background thread (0 = off)")
    ap.add_argument("--step", type=int, default=3, help="use every Nth frame (30 fps / 3 = 10 inferences/s)")
    ap.add_argument("--start", type=float, default=0.0, help="start offset in seconds")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--loop", action="store_true",
                    help="start the video again at its end; frame time keeps counting across loops, as on the phone")
    ap.add_argument("--camera-sim", action="store_true", help="degrade frames like a phone camera")
    ap.add_argument("--sim-res", default="1280x720")
    # report manager
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--report-conf", type=float, default=0.40)
    ap.add_argument("--cooldown", type=float, default=60.0)
    ap.add_argument("--global-cooldown", type=float, default=60.0,
                    help="seconds between any two events (the macro files at most one report a minute)")
    ap.add_argument("--report-class-conf", default=default_label_floor_spec(),
                    help="per-label hit floors for the report manager, e.g. cone=0.55 "
                         "(default: the shipped floors; pass an empty string for none)")
    ap.add_argument("--track-iou", type=float, default=0.0,
                    help="> 0: hits must come from boxes overlapping frame to frame (spatial tracking)")
    ap.add_argument("--track-grow", type=float, default=1.5, help="box growth factor for the tracking IoU test")
    ap.add_argument("--hood-frac", type=float, default=0.10, help="minimum hood/dashboard zone (fraction of height)")
    ap.add_argument("--no-auto-hood", action="store_true",
                    help="do not grow the hood zone from the static bottom rows of the video (wazeomatic/hood.py)")
    ap.add_argument("--hood-sides", action="store_true",
                    help="read the learnt hood line from the side quarters of the width (hood.py sides; off by default)")
    add_light_guard_args(ap)
    ap.add_argument("--event-source", default="sim", choices=["sim", "pi", "phone"])
    # sinks
    ap.add_argument("--sink", action="append", default=[],
                    help="stdout | jsonl:<path> | tcp:<host>[:port] | adb[:<serial>] | http://<url> "
                         "(or https://<url>, with a host) (repeatable); "
                         "tcp host 'gateway' is this machine's default gateway (the phone, on its hotspot)")
    ap.add_argument("--tcp-token", default=os.environ.get("WAZEOMATIC_TCP_TOKEN", ""),
                    help="token for tcp sinks, the app's tcp_token setting (default $WAZEOMATIC_TCP_TOKEN)")
    ap.add_argument("--adb", default="adb")
    ap.add_argument("--adb-package", help="explicit target package for the broadcast, e.g. com.arlosoft.macrodroid")
    ap.add_argument("--adb-live", action="store_true",
                    help="send dry_run=false on adb broadcasts (the macro may then file a real report if "
                         "its own DRY_RUN is off too); without it every broadcast carries dry_run=true")
    ap.add_argument("--adb-dry-run", action="store_true",
                    help="accepted for old command lines; dry run is already the default")
    # read-only Waze screen
    ap.add_argument("--waze-reader", nargs="?", const="", default=None, metavar="SERIAL",
                    help="read the Waze (or mock Waze) screen of an adb device, read only, and do not send a "
                         "hazard Waze already shows nearby; optional device serial")
    ap.add_argument("--waze-interval", type=float, default=2.0, help="seconds between screen reads")
    ap.add_argument("--waze-skip-m", type=float, default=1200.0,
                    help="a Waze alert shown at most this far ahead counts as already reported")
    ap.add_argument("--waze-skip-s", type=float, default=120.0,
                    help="a Waze alert on screen at most this long ago counts as already reported")
    ap.add_argument("--waze-pins", type=parse_pins_s, default=3.0, metavar="SECONDS",
                    help="with --waze-reader: while real Waze has the focus and the screen is on, search a "
                         "screenshot of the whole screen for report pins this often (1 to 60), read only and never "
                         "stored (0 = off; the phone's waze_pins_s)")
    ap.add_argument("--waze-pin-skip", action="store_true",
                    help="a Waze map pin of a known category counts as already reported too (waze_pin_skip)")
    # output
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--record", help="write annotated video here")
    ap.add_argument("--record-clean", action="store_true",
                    help="the shown and recorded picture with only the boxes that counted toward a report (no hood "
                         "line, info line or context boxes), labels sized for a scaled-down demo (tools/make_demo.py)")
    ap.add_argument("--stats-json", help="write run statistics here")
    ap.add_argument("--drive-log", metavar="PATH",
                    help="append the drive log here: one JSON line per qualified hazard (broadcast, or held back "
                         "with the reason) and a summary, as the phone app writes it (wazeomatic/drive_log.py, "
                         "tools/drive_report.py); a folder (made if missing; any path not ending in .jsonl) gets "
                         "a new drive_<start time>.jsonl")
    ap.add_argument("--clip-clock", action="store_true",
                    help="run the report manager on the frame time instead of the wall clock, as "
                         "tools/eval_events.py does: cooldowns and event ts in clip seconds, whatever the speed")
    return ap


def open_source(args, sim: CameraSim | None):
    """The frame source the arguments name, and whether it is live (a camera: no end, frames go stale)."""
    if args.picamera:
        w, h = parse_res(args.camera_res)
        src = PiCameraSource(width=w, height=h, fps=args.camera_fps, step=args.step, sim=sim,
                             max_frames=args.max_frames)
        print(f"[info] Pi camera: {w}x{h}, inferring every {args.step}", file=sys.stderr)
        return src, True
    if args.camera:
        w, h = parse_res(args.camera_res)
        src = CameraSource(args.source, width=w, height=h, step=args.step, sim=sim, max_frames=args.max_frames,
                           fps=args.camera_fps, fourcc=args.camera_fourcc)
        print(f"[info] camera {src.index}: {src.width}x{src.height} @ {src.fps:.1f} fps, inferring every "
              f"{args.step}", file=sys.stderr)
        return src, True
    src = VideoSource(args.source, step=args.step, loop=args.loop, start_s=args.start,
                      max_frames=args.max_frames, sim=sim)
    print(f"[info] {args.source}: {src.width}x{src.height} @ {src.fps:.1f} fps, "
          f"{src.frame_count} frames, inferring every {args.step} -> {src.effective_fps:.1f}/s",
          file=sys.stderr)
    return src, False


def _source_name(args) -> str:
    """The drive log's source: "picamera", "camera:0" or "video:<file name>"."""
    if args.picamera:
        return "picamera"
    return ("camera:" if args.camera else "video:") + Path(args.source).name


def _stop_on_sigterm(signum, frame):
    # systemd stops the service with SIGTERM: end the run like Ctrl+C, so the camera is released
    raise KeyboardInterrupt


def _clip_clock(source, box: dict):
    """Passes the frames on and sets ``box["t"]`` to each frame's time first (--clip-clock)."""
    for fr in source:
        box["t"] = fr.ts
        yield fr


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.picamera and (args.camera or args.source):
        parser.error("--picamera takes no SOURCE and no --camera")
    if not args.picamera and not args.source:
        parser.error("a SOURCE is needed (a video path, or a camera with --camera), or --picamera")
    for s in args.sink:
        if s.partition(":")[0] in ("http", "https"):
            try:
                HttpSink(s)      # holds nothing; checked here so a bad URL stops the run before the models load
            except ValueError as e:
                parser.error(f"--sink: {e}")

    class_to_hazard = load_class_to_hazard(args.classes)

    if args.zoom_crop is None and not args.no_zoom:
        args.zoom_crop = "0.25,0.35,0.75,0.75"  # the measured operating point: zoom pass on
    spec = DetectorSpec.from_args(args)
    detectors = build_detectors(spec)
    if not detectors:
        raise SystemExit("no models available; see models/README.md for how to get or build them")
    print(f"[info] detectors: {spec.describe()}", file=sys.stderr)

    cfg = ReportConfig(window=args.window, min_hits=args.min_hits, min_confidence=args.report_conf,
                       min_confidence_by_label=parse_class_thresholds(args.report_class_conf),
                       track_iou=args.track_iou, track_grow=args.track_grow,
                       cooldown_s=args.cooldown, global_cooldown_s=args.global_cooldown, hood_frac=args.hood_frac,
                       waze_skip_m=args.waze_skip_m, waze_skip_s=args.waze_skip_s,
                       waze_pin_skip=args.waze_pin_skip, class_to_hazard=class_to_hazard)
    if getattr(args, "camera_geometry", None):
        cfg.road_top = float(args.camera_geometry.split(",")[2]) - 0.15     # debris must lie below the horizon
    waze = reader = None
    pin_log: dict = {"log": None}         # the drive log, once it exists, for the reader's waze_pin lines

    def on_pin(p, w, h):
        print("[waze pin] " + json.dumps(p.to_dict()), file=sys.stderr)
        if pin_log["log"] is not None:
            pin_log["log"].waze_pin(p, w, h)

    if args.waze_reader is not None:
        from .waze_reader import AdbWazeReader, WazeAlerts

        waze = WazeAlerts()
        reader = AdbWazeReader(waze, serial=args.waze_reader or None, adb=args.adb, interval_s=args.waze_interval,
                               on_new=lambda a: print("[waze] " + json.dumps(a.to_dict()), file=sys.stderr),
                               on_unknown=lambda t: print("[waze unknown] " + json.dumps(t), file=sys.stderr),
                               pins_s=args.waze_pins, on_pin=on_pin).start()
    clip_t = {"t": 0.0}
    light_guard = light_guard_from_args(args)
    manager = ReportManager(cfg, source=args.event_source, waze=waze, guard=light_guard,
                            clock=(lambda: clip_t["t"]) if args.clip_clock else None)
    vehicle_clf, weather_clf, scene = build_second_stage(args)
    for name, part in (("vehicle classifier", vehicle_clf), ("weather classifier", weather_clf)):
        if part is not None:
            print(f"[info] {name}: {part.clf.path.name}, {part.clf.labels}", file=sys.stderr)
    hood = None if args.no_auto_hood else HoodEstimator(min_frac=args.hood_frac, sides=args.hood_sides)
    if args.adb_live and args.adb_dry_run:
        raise SystemExit("--adb-live and --adb-dry-run contradict each other")
    try:
        sinks = build_sinks(args.sink or ["stdout"], adb=args.adb, package=args.adb_package,
                            dry_run=not args.adb_live, tcp_token=args.tcp_token)
    except ValueError as e:
        parser.error(f"--sink: {e}")

    sim = None
    if args.camera_sim:
        w, h = parse_res(args.sim_res)
        sim = CameraSim(width=w, height=h)
    try:
        source, live = open_source(args, sim)
    except (SourceError, FileNotFoundError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    for d in detectors:
        print(f"[info] model {d.name}: input {d.size}, {len(d.labels)} classes", file=sys.stderr)
    if args.prefetch > 0:
        # a camera keeps running while a frame is inferred: hand the pipeline the newest frame, not a queued one
        source = Prefetch(source, depth=args.prefetch, latest=live)
    if live:
        signal.signal(signal.SIGTERM, _stop_on_sigterm)

    # dry_run is the flag the adb broadcasts carry; other sinks have none (the phone app applies its own to TCP events)
    adb_dry_run = (not args.adb_live) if any(isinstance(s, AdbBroadcastSink) for s in sinks) else None
    drive_log = None
    if args.drive_log:
        drive_log = DriveLog(args.drive_log, source=_source_name(args),
                             dry_run=adb_dry_run, gps_speed=False, waze_reader=waze is not None,
                             target_package=args.adb_package)
        print(f"[info] drive log: {drive_log.path}", file=sys.stderr)
        pin_log["log"] = drive_log
    pipe = Pipeline(detectors, manager, sinks, show=args.show, record_path=args.record,
                    record_fps=source.effective_fps, parallel=not args.no_parallel, hood=hood,
                    vehicle_classifier=vehicle_clf, scene_classifier=weather_clf, scene=scene,
                    light_guard=light_guard, drive_log=drive_log, record_clean=args.record_clean)
    stats = pipe.run(_clip_clock(source, clip_t) if args.clip_clock else source)
    if reader is not None:
        reader.stop()
    for c in manager.confirmations:
        print("[confirmed] " + json.dumps(c), file=sys.stderr)
    source.release()
    summary = stats.summary()
    if live and isinstance(source, Prefetch):
        summary["stale_frames_dropped"] = source.dropped
    tcp = [s.summary() for s in sinks if isinstance(s, TcpSink)]
    if tcp:
        summary["tcp"] = tcp
    print("[events] " + (pipe.tally.status_text(bool(adb_dry_run)) or "none qualified"), file=sys.stderr)
    print("[stats] " + json.dumps(summary), file=sys.stderr)
    if args.stats_json:
        Path(args.stats_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.stats_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if stats.error:
        # a dead camera or a decoder error must not look like the end of the clip
        print(f"[error] run ended early: {stats.error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
