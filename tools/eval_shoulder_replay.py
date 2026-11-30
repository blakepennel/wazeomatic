"""Measure the Car on shoulder rule (wazeomatic/shoulder.py) on stored boxes: the numbers of docs/waze-coverage.md.

The COCO boxes of every frame at 6 fps, the phone's rate, are stored once (scan), then played through
``ShoulderCars`` with a simplified report rule (replay): a frame is a hit when the rule gives a box at 0.40 or more,
a report needs 3 hits in the last 10 frames, and reports are 60 s apart, as the report manager's defaults have it.
The replay has no vehicle classifier, no light guard and no other rule. sweep plays the held-out drives through 32
camera geometries, as for a mount that was not measured.

Footage (not committed): the UK Road DashCam set, the 6 fps copies that ``tools/eval_shoulder.py prep`` makes in
<datasets>/dashcam_uk (configs/shoulder_footage.csv), and the US drives of configs/shoulder_footage_us.csv in
<datasets>/demo_us/shoulder/<clip>.webm. configs/shoulder_replay.csv gives each clip's camera geometry, hood,
drive side and crop (the UK row is for every UK clip; the default row for any clip it does not name).

    python tools/eval_shoulder_replay.py scan --set uk --out runs/shoulder_scan/uk
    python tools/eval_shoulder_replay.py scan --set us --out runs/shoulder_scan/us
    python tools/eval_shoulder_replay.py replay --set uk --scans runs/shoulder_scan/uk --gps   # UK with GPS
    python tools/eval_shoulder_replay.py replay --set uk --scans runs/shoulder_scan/uk         # UK without GPS
    python tools/eval_shoulder_replay.py replay --set us_dev --scans runs/shoulder_scan/us
    python tools/eval_shoulder_replay.py replay --set us_held_out --scans runs/shoulder_scan/us
    python tools/eval_shoulder_replay.py sweep --set us_held_out --scans runs/shoulder_scan/us

scan writes <out>/<clip>.jsonl, one line per frame: {"t": clip seconds, "b": [[label, conf, cx, cy, w, h], ...]}
for the car, truck, bus, motorcycle and person boxes at 0.3 or more, each frame cut to the clip's crop and scaled
to 1280x720. The detectors are the ones run_video.py builds with --no-hazard --conf 0.3. A clip whose .jsonl
exists is skipped, so a stopped scan goes on where it was.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wazeomatic.paths import datasets_root  # noqa: E402
from wazeomatic.schema import Detection  # noqa: E402
from wazeomatic.shoulder import ShoulderCars, ShoulderConfig  # noqa: E402

TABLE = ROOT / "configs" / "shoulder_replay.csv"
UK_FOOTAGE = ROOT / "configs" / "shoulder_footage.csv"
US_FOOTAGE = ROOT / "configs" / "shoulder_footage_us.csv"
SIZE = (1280, 720)
SCAN_LABELS = ("car", "truck", "bus", "motorcycle", "person")
SETS = ("uk", "us", "us_dev", "us_held_out")
# the sweep's grid: field of view, mount height, horizon row
SWEEP = (tuple(itertools.product((50, 70, 90, 110), (1.2, 1.4), (0.40, 0.45, 0.50, 0.55))))


def _rows(path: Path) -> list[dict]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    return list(csv.DictReader(lines))


def clips_of(name: str, uk: Path = UK_FOOTAGE, us: Path = US_FOOTAGE) -> list[str]:
    """The clips of a set: uk, us (every US drive), us_dev or us_held_out (by the split column)."""
    if name == "uk":
        return [r["clip"] for r in _rows(uk)]
    rows = _rows(us)
    if name == "us":
        return [r["clip"] for r in rows]
    split = {"us_dev": "dev", "us_held_out": "held_out"}[name]
    return [r["clip"] for r in rows if r["split"] == split]


def parse_geometry(spec: str) -> tuple[float, float, float]:
    """'hfov,height,horizon' -> floats."""
    v = tuple(float(x) for x in spec.split(","))
    if len(v) != 3:
        raise ValueError(f"camera geometry needs hfov,height,horizon: {spec!r}")
    return v  # type: ignore[return-value]


def setup(clip: str, uk_clips: Sequence[str], table: Path = TABLE) -> dict:
    """A clip's replay setup from the table: geometry (hfov, height, horizon), hood, drive side, crop."""
    rows = {r["clip"]: r for r in _rows(table)}
    r = rows.get(clip) or (rows["uk"] if clip in uk_clips else rows["default"])
    return {"geometry": parse_geometry(r["geometry"]), "hood": float(r["hood"] or 0.0),
            "side": r["drive_side"] or "right", "crop": tuple(float(v) for v in (r["crop"] or "0,0,1,1").split(","))}


def load_scan(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def replay(frames: Sequence[dict], geometry: Sequence[float], side: str = "right", hood: float = 0.0,
           gps=None, cfg: Optional[ShoulderConfig] = None, report_conf: float = 0.40, min_hits: int = 3,
           window: int = 10, cooldown_s: float = 60.0) -> list[dict]:
    """The reports of stored frames played through the rule: {t, conf, bbox, gps}. ``gps``: an object with
    ``at(t)`` giving m/s or None (tools/eval_shoulder.SpeedTrack), or None."""
    hfov, height, horizon = geometry
    sc = ShoulderCars(cfg, horizon_y=horizon, hfov_deg=hfov, cam_height_m=height, drive_side=side)
    hits: list[bool] = []
    reports: list[dict] = []
    last = -1e9
    for fr in frames:
        t = fr["t"]
        dets = [Detection(b[0], b[1], tuple(b[2:6])) for b in fr["b"]]
        g = gps.at(t) if gps is not None else None
        out = sc.update(t, SIZE[0], SIZE[1], dets, gps_mps=g, hood_frac=hood)
        hit = any(d.confidence >= report_conf for d in out)
        hits = (hits + [hit])[-window:]
        if hit and sum(hits) >= min_hits and t - last >= cooldown_s:
            best = max(out, key=lambda d: d.confidence)
            reports.append({"t": t, "conf": round(best.confidence, 2), "bbox": [round(v, 3) for v in best.bbox],
                            "gps": None if g is None else round(g, 1)})
            last = t
    return reports


def minutes(frames: Sequence[dict]) -> float:
    return (frames[-1]["t"] - frames[0]["t"]) / 60.0 if frames else 0.0


def _gps_track(clip: str):
    p = datasets_root() / "dashcam_uk" / f"{clip}.gps.json"
    if not p.exists():
        return None
    sys.path.insert(0, str(ROOT / "tools"))
    from eval_shoulder import SpeedTrack
    return SpeedTrack(json.loads(p.read_text(encoding="utf-8"))["fixes"])


def _scans(args) -> list[tuple[str, list[dict]]]:
    out = []
    for clip in clips_of(args.set):
        p = Path(args.scans) / f"{clip}.jsonl"
        if p.exists():
            out.append((clip, load_scan(p)))
        else:
            print(f"[skip] {clip}: no scan at {p}")
    return out


# ------------------------------------------------------------------------------ commands
def cmd_scan(args) -> int:
    import numpy as np
    from wazeomatic.build import DetectorSpec, build_detectors
    from wazeomatic.run_video import build_parser

    uk = clips_of("uk")
    dets_fn = build_detectors(DetectorSpec.from_args(build_parser().parse_args(["x.mp4", "--no-hazard", "--conf",
                                                                                  "0.3"])))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = SIZE
    for clip in (args.clips.split(",") if args.clips else clips_of(args.set)):
        dst = out_dir / f"{clip}.jsonl"
        if clip in uk:
            src, fps = datasets_root() / "dashcam_uk" / f"{clip}_6fps.mp4", 6000 / 1001
        else:
            src, fps = datasets_root() / "demo_us" / "shoulder" / f"{clip}.webm", 6.0
        if dst.exists() or not src.exists():
            print(f"[skip] {clip}: {'scanned' if dst.exists() else f'no video at {src}'}")
            continue
        x0, y0, x1, y1 = setup(clip, uk)["crop"]
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height", "-of", "csv=p=0", str(src)],
                               capture_output=True, text=True, check=True).stdout.strip().split(",")
        sw, sh = int(probe[0]), int(probe[1])
        cw, ch = int(round((x1 - x0) * sw)) // 2 * 2, int(round((y1 - y0) * sh)) // 2 * 2
        vf = f"fps={fps},crop={cw}:{ch}:{int(round(x0 * sw))}:{int(round(y0 * sh))},scale={w}:{h}:flags=area"
        cmd = ["ffmpeg", "-v", "error", "-ss", str(args.start), "-i", str(src), "-vf", vf, "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-"]
        part = dst.with_suffix(".jsonl.part")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 4)
        n = 0
        with open(part, "w", encoding="utf-8") as fh:
            while args.max_frames is None or n < args.max_frames:
                buf = proc.stdout.read(w * h * 3)
                if len(buf) < w * h * 3:
                    break
                img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                boxes = [[d.label, round(float(d.confidence), 3), *[round(float(v), 4) for v in d.bbox]]
                         for det in dets_fn for d in det(img) if d.label in SCAN_LABELS]
                fh.write(json.dumps({"t": round(args.start + n / fps, 3), "b": boxes}) + "\n")
                n += 1
        proc.kill()
        proc.wait()
        part.replace(dst)
        print(f"[scan] {clip}: {n} frames -> {dst}")
    return 0


def cmd_replay(args) -> int:
    uk = clips_of("uk")
    total, mins = 0, 0.0
    for clip, frames in _scans(args):
        s = setup(clip, uk)
        geom = parse_geometry(args.camera_geometry) if args.camera_geometry else s["geometry"]
        reps = replay(frames, geom, s["side"], s["hood"], gps=_gps_track(clip) if args.gps else None)
        total += len(reps)
        mins += minutes(frames)
        if reps or args.verbose:
            print(f"== {clip}: {len(frames)} frames, {len(reps)} reports")
        for r in reps:
            print("  REPORT", r)
    print(f"TOTAL {total} reports in {mins:.1f} min")
    return 0


def cmd_sweep(args) -> int:
    uk = clips_of("uk")
    scans = _scans(args)
    mins = sum(minutes(f) for _, f in scans)
    zero = 0
    for geom in SWEEP:
        where = []
        for clip, frames in scans:
            side = setup(clip, uk)["side"]
            where += [f"{clip}@{r['t']:.1f}" for r in replay(frames, geom, side)]
        zero += not where
        print(f"geometry {geom[0]},{geom[1]},{geom[2]}: {len(where)} reports {' '.join(where)}")
    print(f"{len(scans)} clips, {mins:.1f} min; {zero} of {len(SWEEP)} geometries give no report")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="store the COCO boxes of every frame at 6 fps")
    s.add_argument("--set", choices=SETS, default="us")
    s.add_argument("--clips", help="comma list of clips instead of the set")
    s.add_argument("--out", required=True)
    s.add_argument("--start", type=float, default=0.0, help="clip second to start at")
    s.add_argument("--max-frames", type=int, help="stop after this many frames (a check)")
    for name in ("replay", "sweep"):
        r = sub.add_parser(name)
        r.add_argument("--set", choices=SETS, required=True)
        r.add_argument("--scans", required=True, help="folder of <clip>.jsonl from scan")
        if name == "replay":
            r.add_argument("--gps", action="store_true", help="the GPS speed of the UK clips (<clip>.gps.json)")
            r.add_argument("--camera-geometry", help="hfov,height,horizon for every clip instead of the table")
            r.add_argument("--verbose", action="store_true", help="list clips without a report too")
    args = ap.parse_args(argv)
    return {"scan": cmd_scan, "replay": cmd_replay, "sweep": cmd_sweep}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
