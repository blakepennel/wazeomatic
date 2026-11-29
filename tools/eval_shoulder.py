"""Evaluate Hazard > Car on shoulder (wazeomatic/shoulder.py) on dashcam drives that carry their own GPS speed.

Footage: the UK Road DashCam set (huggingface.co/datasets/aap9002/UK-Road-DashCam, MIT licence): 137 front-camera
clips of about three minutes from drives in England (December 2024, February 2025), recorded by a Nextbase
dashcam at 3840x2160 and 29.97 fps. Its subtitle track holds a 10 Hz NMEA fix ($GPRMC: UTC time, status, speed
in knots). configs/shoulder_footage.csv lists the clips with the road type seen in them; left-hand traffic.

    python tools/eval_shoulder.py prep                       # download, GPS speed track, 6 fps 1080p copy
    python tools/eval_shoulder.py run --out runs/shoulder --part 0/4 --branches gps,gps_nocam,camera,off,nogate \
        --crop 0.205,0.16,0.795,0.75 --no-hazard --drive-side left        # and --part 1/4 ... 3/4 beside it
    python tools/eval_shoulder.py report --run runs/shoulder --truth configs/shoulder_truth.txt

**prep** writes, per clip, into <datasets>/dashcam_uk: <clip>_FH.MP4 (downloaded when missing), <clip>.gps.json
(clip time, UTC time, status and speed of each fix; no position is kept) and <clip>_6fps.mp4 (1920x1080, every
5th frame: the phone's 6 inferences a second, as run_video.py --step 5 would take them).

**run** builds the pipeline that run_video.py builds (its flags apply; --shoulder-cars is implied; the vehicle
and weather classifiers, whose labels the rule never reads, stay unloaded) and plays each drive through it: the
clips of one recording one after the other on one clock, as the phone would see them. Each frame is cut to
--crop and resized to --size (1280x720, the phone's analysis size). The dashcam sees about 100 degrees across or
more; the centre crop above, about 59 % of the width with the horizon on its middle row, leaves some 70 degrees,
the shipped camera geometry (70,1.3,0.5), so the rule runs with its defaults. Without --crop the whole frame
needs --camera-geometry (about 100,1.2,0.46 for these clips). The rule runs in branches on the same frames,
detections, hood and ego motion, each with its own ShoulderCars and ReportManager (the shipped ReportConfig with
no global cooldown, so that no other hazard holds a report back):

    gps         GPS speed fed once a second with its fix time, as the app does with use_gps_speed
    gps_nocam   the same with --no-shoulder-camera-speed (no camera speed while GPS is missing)
    camera      no GPS: the camera's road-fit speed opens the fast-road condition (the app's default)
    camera_cal  the same with the camera speed times --camera-speed-scale
    off         no GPS and no camera speed: the fast-road condition never opens
    nogate      no fast-road condition (ShoulderConfig.require_highway off): what the condition keeps out

It writes events.jsonl (each report, with a frame under frames/; the dashcam's caption band is blacked out),
clips.jsonl (per clip and branch: frames, time the condition was open, reports, rule time), drives.jsonl (fast
stretches and open intervals on the drive clock), speed.jsonl (each camera speed with the GPS speed at that
moment), sightings.jsonl (frames with a standing vehicle on our side at 11 m/s or more) and times.jsonl (rule
milliseconds per frame).

**report** sums a run up per road type and branch: reports per hour, the open share, time to open on fast
stretches, camera speed against GPS speed, rule time per frame; with --truth, each report's label by eye.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wazeomatic.paths import datasets_root  # noqa: E402

SOURCE_URL = "https://huggingface.co/datasets/aap9002/UK-Road-DashCam/resolve/main/"
FOOTAGE = ROOT / "configs" / "shoulder_footage.csv"
KNOT = 0.514444                      # m/s
FAST_MPS = 13.9                      # ShoulderConfig.highway_mps
SIGHTING_MPS = 11.0                  # sightings are logged at this GPS speed or more (or with no GPS)
BRANCHES = ("gps", "gps_nocam", "camera", "camera_cal", "off", "nogate")
CAPTION_Y = 0.93                     # the dashcam's caption band (time, position, speed) starts at this row


# ------------------------------------------------------------------------------ NMEA in the subtitle track
TALKERS = ("GP", "GN", "GL", "GA", "GB")


def nmea_checksum_ok(sentence: str) -> bool:
    """``$...*hh``: the XOR of the characters between ``$`` and ``*`` is ``hh``. The checksum may be the one of
    another GNSS talker: these dashcams write ``$GPRMC`` with the checksum of the receiver's ``$GNRMC``."""
    m = re.fullmatch(r"\$([^*$]*)\*([0-9A-Fa-f]{2})", sentence.strip())
    if not m or len(m.group(1)) < 2:
        return False
    x = 0
    for c in m.group(1)[2:]:
        x ^= ord(c)
    want = int(m.group(2), 16)
    return any(x ^ ord(a) ^ ord(b) == want for a, b in [m.group(1)[:2], *TALKERS])


_RMC = re.compile(rb"\$G[PNL]RMC,[^*\r\n\x00$]*\*[0-9A-Fa-f]{2}")


def rmc_fix(payload: bytes) -> Optional[tuple[str, bool, Optional[float]]]:
    """(UTC time, valid, speed in m/s) of the first RMC sentence with a good checksum in one packet. The
    position fields are never read."""
    for m in _RMC.finditer(payload):
        s = m.group(0).decode("ascii", "replace")
        if not nmea_checksum_ok(s):
            continue
        f = s.split("*")[0].split(",")
        if len(f) < 8:
            continue
        try:
            mps = float(f[7]) * KNOT if f[7] else None
        except ValueError:
            mps = None
        return f[1], f[2] == "A", mps
    return None


def split_packets(data: bytes, sizes: Sequence[int]) -> list[bytes]:
    """The raw stream dump cut back into its packets (``sizes`` from ffprobe, in order)."""
    out, k = [], 0
    for n in sizes:
        out.append(data[k:k + n])
        k += n
    if k != len(data):
        raise ValueError(f"packet sizes add up to {k} bytes, the stream has {len(data)}")
    return out


def read_gps(video: Path) -> list[list]:
    """[clip time (s), UTC time, valid, speed (m/s) or None] for each subtitle packet that holds an RMC fix."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "s:0", "-show_entries",
                            "packet=pts_time,size", "-of", "csv=p=0", str(video)],
                           capture_output=True, text=True, check=True)
    rows = [ln.split(",") for ln in probe.stdout.split() if ln.strip()]
    pts, sizes = [float(r[0]) for r in rows], [int(r[1]) for r in rows]
    data = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:s:0", "-c", "copy",
                           "-f", "data", "-"], capture_output=True, check=True).stdout
    out = []
    for t, p in zip(pts, split_packets(data, sizes)):
        fix = rmc_fix(p)
        if fix is not None:
            out.append([round(t, 3), fix[0], fix[1], None if fix[2] is None else round(fix[2], 3)])
    return out


def one_hz(track: Sequence[Sequence]) -> list[tuple[float, float]]:
    """The fixes a 1 Hz receiver gives: the first valid fix of each UTC second, as (clip time, m/s)."""
    out, last = [], None
    for t, utc, ok, mps in track:
        if not ok or mps is None:
            continue
        sec = str(utc).split(".")[0]
        if sec != last:
            out.append((float(t), float(mps)))
            last = sec
    return out


class SpeedTrack:
    """GPS speed at any clip time, from the valid fixes (linear between fixes; None more than ``gap`` from one)."""

    def __init__(self, track: Sequence[Sequence], gap: float = 1.0):
        ok = [(float(t), float(v)) for t, _, good, v in track if good and v is not None]
        self.t = np.array([p[0] for p in ok], float)
        self.v = np.array([p[1] for p in ok], float)
        self.gap = gap

    def at(self, t: float) -> Optional[float]:
        if not len(self.t):
            return None
        i = int(np.searchsorted(self.t, t))
        near = min(abs(self.t[j] - t) for j in (i - 1, i) if 0 <= j < len(self.t))
        if near > self.gap:
            return None
        return float(np.interp(t, self.t, self.v))


# ------------------------------------------------------------------------------ drives and intervals
def clip_start(name: str) -> tuple[str, int]:
    """(date, seconds since midnight) of a ``YYMMDD_HHMMSS_NNN`` clip name."""
    date, hms = name.split("_")[:2]
    return date, int(hms[:2]) * 3600 + int(hms[2:4]) * 60 + int(hms[4:6])


def group_drives(clips: Sequence[tuple[str, float]], max_gap_s: float = 60.0) -> list[list[tuple[str, float, float]]]:
    """Consecutive clips of one recording as drives: [(clip, duration, offset on the drive clock)]. A clip that
    starts more than ``max_gap_s`` after the previous one ended begins a new drive; within a drive a short gap
    moves the clock on by the gap, and the clock never runs backwards (clips overlap by a fraction of a second)."""
    out: list[list[tuple[str, float, float]]] = []
    prev = None
    for name, dur in sorted(clips):
        date, start = clip_start(name)
        if prev is not None:
            pdate, pstart, pdur, poff = prev
            gap = start - (pstart + pdur)
            if date == pdate and gap <= max_gap_s:
                off = poff + pdur + max(0.0, gap)
                out[-1].append((name, dur, off))
                prev = (date, start, dur, off)
                continue
        out.append([(name, dur, 0.0)])
        prev = (date, start, dur, 0.0)
    return out


def split_parts(drives: Sequence[list], n: int) -> list[list]:
    """Drives shared out over ``n`` processes with about equal footage: longest first, each to the part with the
    least so far (in footage order within a part)."""
    parts: list[list] = [[] for _ in range(n)]
    load = [0.0] * n
    length = lambda d: sum(c[1] for c in d)  # noqa: E731
    for i in sorted(range(len(drives)), key=lambda i: (-length(drives[i]), i)):
        k = min(range(n), key=lambda j: (load[j], j))
        parts[k].append(i)
        load[k] += length(drives[i])
    return [[drives[i] for i in sorted(p)] for p in parts]


def runs_of(ts: Sequence[float], flags: Sequence[bool], dt: float) -> list[list[float]]:
    """Runs of True as [first t, last t + dt] (``dt``: the frame interval)."""
    out: list[list[float]] = []
    for t, f in zip(ts, flags):
        if not f:
            continue
        if out and t - out[-1][1] < dt * 0.5 + 1e-6:
            out[-1][1] = t + dt
        else:
            out.append([t, t + dt])
    return [[round(a, 3), round(b, 3)] for a, b in out]


def fast_stretches(fixes: Sequence[tuple[float, float]], mps: float = FAST_MPS, bridge_s: float = 5.0,
                   min_s: float = 30.0) -> list[list[float]]:
    """Stretches of driving at ``mps`` or more by 1 Hz fixes (dips shorter than ``bridge_s`` bridged), at least
    ``min_s`` long: where the fast-road condition should be open."""
    runs: list[list[float]] = []
    for t, v in fixes:
        if v < mps:
            continue
        if runs and t - runs[-1][1] <= bridge_s:
            runs[-1][1] = t
        else:
            runs.append([t, t])
    return [[round(a, 2), round(b, 2)] for a, b in runs if b - a >= min_s]


def first_open(stretch: Sequence[float], opened: Sequence[Sequence[float]]) -> Optional[float]:
    """Seconds from the start of a fast stretch to the first moment the condition is open in it (0 when it is
    already open at the start), None when it never opens inside the stretch."""
    a, b = stretch
    for o0, o1 in opened:
        if o1 > a and o0 < b:
            return round(max(0.0, o0 - a), 2)
    return None


def overlap(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """Total time two sets of [start, end] intervals share."""
    tot = 0.0
    for a0, a1 in a:
        for b0, b1 in b:
            tot += max(0.0, min(a1, b1) - max(a0, b0))
    return tot


def percentile(xs: Sequence[float], q: float) -> Optional[float]:
    return round(float(np.percentile(np.asarray(xs, float), q)), 3) if len(xs) else None


# ------------------------------------------------------------------------------ truth by eye
# what a report showed: a vehicle standing on the shoulder or verge of a fast road (the one right answer), parked
# (kerb, driveway, car park), in a lay-by, in a queue, waiting at a junction or entrance, moving, or else
TRUTH_LABELS = ("shoulder", "parked", "layby", "queue", "junction", "moving", "other")


def load_truth(path: Path) -> list[tuple[str, float, str, str]]:
    """``<clip> <clip time s> <label>  # note`` lines: what a report at that moment showed, by eye."""
    out = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        body, _, note = ln.partition("#")
        parts = body.split()
        if not parts:
            continue
        if len(parts) != 3 or parts[2] not in TRUTH_LABELS:
            raise ValueError(f"bad truth line: {ln!r} (want '<clip> <seconds> <{'|'.join(TRUTH_LABELS)}>')")
        out.append((parts[0], float(parts[1]), parts[2], note.strip()))
    return out


def label_event(ev: dict, truth: Sequence[tuple[str, float, str, str]], tol_s: float = 3.0) -> Optional[str]:
    """The label of the truth line nearest in time to a report on the same clip, within ``tol_s``."""
    best = None
    for clip, t, label, _ in truth:
        if clip == ev["clip"] and abs(t - ev["t_clip"]) <= tol_s:
            if best is None or abs(t - ev["t_clip"]) < best[0]:
                best = (abs(t - ev["t_clip"]), label)
    return best[1] if best else None


# ------------------------------------------------------------------------------ standing vehicles by GPS
# The rule's own standing test cannot be used to find the vehicles it should report. The search below looks at
# every vehicle box the rule would consider, in a wider zone, and calls a vehicle standing when its ground point
# comes nearer at about our GPS speed.
BOX_ZONE = (6.0, 70.0, 1.5, 10.0)      # metres ahead (min, max) and to the drive side (min, max)
RULE_ZONE = (8.0, 60.0, 2.5, 8.0)      # ShoulderConfig's
STAND_RATIO = (0.6, 1.5)               # closing speed over GPS speed of a standing vehicle (1.0 with no error)


def zone_boxes(dets, rule, w: int, h: int, zone: Sequence[float] = BOX_ZONE) -> list[list]:
    """[label, conf, cx, cy, bw, bh, metres ahead, metres to the drive side] of each box the rule would look at
    (class, confidence and size as ShoulderCars.is_candidate) whose ground point lies in ``zone``."""
    cfg, out = rule.cfg, []
    for d in dets:
        if d.label not in ("car", "truck", "bus") or d.confidence < cfg.min_conf \
                or min(d.bbox[2] * w, d.bbox[3] * h) < cfg.min_box_px:
            continue
        g = rule.ground_point(d.bbox, w / h)
        if g is None:
            continue
        side = g[1] if rule.drive_side == "right" else -g[1]
        if zone[0] <= g[0] <= zone[1] and zone[2] <= side <= zone[3]:
            out.append([d.label, round(float(d.confidence), 3), *[round(float(x), 4) for x in d.bbox],
                        round(g[0], 2), round(side, 2)])
    return out


def link_tracks(rows: Sequence[tuple], max_gap_s: float = 0.6, side_gate_m: float = 1.5, slack_m: float = 4.0,
                max_close: float = 1.8) -> list[list[tuple]]:
    """The boxes of one clip (``(t, our speed m/s, zone_boxes)`` in time order) linked into tracks on the ground
    plane. A box continues a track whose last box is at most ``max_gap_s`` back, within ``side_gate_m`` of it to
    the side, and no more than ``slack_m`` further away or ``max_close`` times our travel plus ``slack_m`` nearer.
    The pairs nearest to where a standing or a keeping-pace vehicle would be are taken first. A track is a list of
    (t, our speed, box); tracks of a single box are dropped."""
    done: list[list[tuple]] = []
    live: list[list[tuple]] = []
    for t, v, boxes in rows:
        v = float(v or 0.0)
        done += [tr for tr in live if t - tr[-1][0] > max_gap_s]
        live = [tr for tr in live if t - tr[-1][0] <= max_gap_s]
        pairs = []
        for i, tr in enumerate(live):
            lt, _, lb = tr[-1]
            dt = t - lt
            for j, b in enumerate(boxes):
                ds = abs(b[7] - lb[7])
                if ds > side_gate_m or not lb[6] - max_close * v * dt - slack_m <= b[6] <= lb[6] + slack_m:
                    continue
                miss = min(abs(b[6] - (lb[6] - v * dt)), abs(b[6] - lb[6]))
                pairs.append((ds + miss / max(5.0, 0.2 * lb[6]), i, j))
        used_t: set = set()
        used_b: set = set()
        for _, i, j in sorted(pairs):
            if i not in used_t and j not in used_b:
                used_t.add(i)
                used_b.add(j)
                live[i].append((t, v, boxes[j]))
        live += [[(t, v, b)] for j, b in enumerate(boxes) if j not in used_b]
    return [tr for tr in done + live if len(tr) > 1]


def closing_speed(track: Sequence[tuple]) -> float:
    """How fast a track's ground point comes nearer (m/s): the least-squares slope of its distance over time."""
    t = np.array([p[0] for p in track], float)
    d = np.array([p[2][6] for p in track], float)
    if len(t) < 2 or np.ptp(t) <= 0:
        return 0.0
    return float(-np.polyfit(t, d, 1)[0])


def track_row(clip: str, track: Sequence[tuple], min_boxes: int = 4, min_span_s: float = 0.5,
              ratio: Sequence[float] = STAND_RATIO, rule_zone: Sequence[float] = RULE_ZONE) -> dict:
    """One track summed up. ``standing``: at least ``min_boxes`` boxes over ``min_span_s`` and a closing speed
    within ``ratio`` of our mean GPS speed. ``in_rule_zone``: one of its boxes is inside the rule's own zone.
    ``t_clip`` and ``boxes`` (the middle box as [conf, cx, cy, bw, bh, ahead, side]) say which frame to look at."""
    ts = [p[0] for p in track]
    v = float(np.mean([p[1] for p in track]))
    c = closing_speed(track)
    r = c / v if v > 0 else None
    mid = track[len(track) // 2]
    labels = [p[2][0] for p in track]
    return {"branch": "stops", "clip": clip, "t0": round(ts[0], 2), "t1": round(ts[-1], 2), "n": len(track),
            "gps_mps": round(v, 2), "closing_mps": round(c, 2), "ratio": None if r is None else round(r, 3),
            "standing": bool(len(track) >= min_boxes and ts[-1] - ts[0] >= min_span_s and r is not None
                             and ratio[0] <= r <= ratio[1]),
            "in_rule_zone": any(rule_zone[0] <= p[2][6] <= rule_zone[1] and rule_zone[2] <= p[2][7] <= rule_zone[3]
                                for p in track),
            "label": max(set(labels), key=labels.count), "ahead_m": [track[0][2][6], track[-1][2][6]],
            "side_m": round(float(np.median([p[2][7] for p in track])), 2),
            "t_clip": round(mid[0], 2), "boxes": [list(mid[2][1:8])]}


def reported_by(row: dict, events: Sequence[dict], before_s: float = 1.0, after_s: float = 3.0,
                side_m: float = 2.0) -> list[str]:
    """The branches with a report (events.jsonl) or a standing box (sightings.jsonl) on this track: same clip,
    from ``before_s`` before its first box to ``after_s`` after its last, a ground point within ``side_m`` of the
    track's to the side (the rule looks at the drive side only, so the sign is dropped)."""
    out = set()
    for e in events:
        if e["clip"] != row["clip"] or not row["t0"] - before_s <= e["t_clip"] <= row["t1"] + after_s:
            continue
        if e.get("ground"):
            sides = [abs(e["ground"][1])]
        else:
            sides = [abs(b[6]) for b in e.get("boxes") or [] if len(b) >= 7]
        if not sides or any(abs(s - row["side_m"]) <= side_m for s in sides):
            out.add(e["branch"])
    return sorted(out)


def read_footage(path: Path = FOOTAGE) -> list[dict]:
    """The rows of the footage list; lines starting with ``#`` are comments."""
    lines = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    return [r for r in csv.DictReader(lines) if r.get("clip")]


# ------------------------------------------------------------------------------ prep
def _download(url: str, dst: Path) -> None:
    part = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        while True:
            buf = r.read(1 << 22)
            if not buf:
                break
            f.write(buf)
    part.replace(dst)


def prep_clip(name: str, root: Path, crf: int = 21, step: int = 5) -> str:
    src = root / f"{name}_FH.MP4"
    if not src.exists():
        _download(SOURCE_URL + src.name, src)
    gps = root / f"{name}.gps.json"
    if not gps.exists():
        gps.write_text(json.dumps({"clip": name, "fixes": read_gps(src)}), encoding="utf-8")
    out = root / f"{name}_6fps.mp4"
    if not out.exists():
        tmp = root / f"{name}_6fps.part.mp4"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0:v:0", "-vf",
                        f"select='not(mod(n\\,{step}))',setpts=N/(30000/{1001 * step})/TB,scale=1920:1080:flags=area",
                        "-r", f"30000/{1001 * step}", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                        "-an", "-y", str(tmp)], check=True)
        tmp.replace(out)
    return name


def cmd_prep(args) -> int:
    from concurrent.futures import ThreadPoolExecutor

    root = Path(args.data) if args.data else datasets_root() / "dashcam_uk"
    root.mkdir(parents=True, exist_ok=True)
    names = [r["clip"] for r in read_footage(Path(args.footage))]
    if args.clips:
        keep = set(args.clips.split(","))
        names = [n for n in names if n in keep]
    t0 = time.time()

    def one(name: str) -> Optional[str]:
        try:
            prep_clip(name, root, args.crf)
            return None
        except Exception as e:  # a failed download or decode: the others go on, the run skips this clip
            return f"{type(e).__name__}: {e}"

    failed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for k, (name, err) in enumerate(zip(names, ex.map(one, names))):
            failed += err is not None
            print(f"[prep] {k + 1}/{len(names)} {name}  {time.time() - t0:.0f} s" + (f"  FAILED {err}" if err else ""),
                  flush=True)
    return 1 if failed else 0


# ------------------------------------------------------------------------------ run
class Branch:
    """One variant of the rule: its own ShoulderCars, report manager and log, fed the pipeline's frame."""

    def __init__(self, name: str, scene_cfg, report_cfg, guard, speed_scale: float = 1.0):
        from wazeomatic.report_manager import ReportManager
        from wazeomatic.scene import EgoMotion
        from wazeomatic.shoulder import ShoulderCars, ShoulderConfig

        cfg = {"gps": ShoulderConfig(), "gps_nocam": ShoulderConfig(camera_speed=False),
               "camera": ShoulderConfig(), "camera_cal": ShoulderConfig(), "off": ShoulderConfig(camera_speed=False),
               "nogate": ShoulderConfig(require_highway=False)}[name]
        self.name = name
        self.use_gps = name.startswith("gps")
        self.rule = ShoulderCars(cfg, horizon_y=scene_cfg.horizon_y, hfov_deg=scene_cfg.hfov_deg,
                                 cam_height_m=scene_cfg.cam_height_m, drive_side=scene_cfg.drive_side)
        if name == "camera_cal":
            # the camera speed times a factor (--camera-speed-scale): read as it reads on another camera, with the
            # ground points of this one
            base = self.rule.camera_speed

            def scaled(aspect: float) -> Optional[float]:
                v = base(aspect)
                return None if v is None else v * speed_scale

            self.rule.camera_speed = scaled
        self.ego = EgoMotion()          # ego state from the GPS speed when fresh, as SceneAnalyzer does with GPS
        self.clock = {"t": 0.0}
        self.manager = ReportManager(report_cfg, clock=lambda: self.clock["t"], guard=guard)
        self.out: list = []
        self.state = "moving"
        self.new_camera_speed = False
        self.gps_stale = False          # a GPS branch without a fresh fix: only then can gps and gps_nocam differ

    def step(self, t: float, img, dets, hood_frac: float, scene, fix: Optional[tuple[float, float]]) -> float:
        if self.use_gps:
            if fix is not None:
                self.ego.set_gps_speed(fix[1], fix[0])
            self.ego.flow = scene.ego.flow
            gps, self.state = self.ego.gps_speed(t), self.ego.state(t)
            self.gps_stale = gps is None
        else:
            gps, self.state = None, str(scene.state.get("ego", "moving"))
        t0 = time.perf_counter()
        self.out = self.rule.update(t, img, dets, self.state, gps_mps=gps, gps_fresh=gps is not None,
                                    hood_frac=hood_frac)
        ms = (time.perf_counter() - t0) * 1000.0
        sp = self.rule._speeds
        self.new_camera_speed = bool(sp) and sp[-1][0] == t and sp[-1][2] == "camera"
        return ms


def parse_box(spec: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    """--crop: x0,y0,x1,y1 as fractions of the frame; None (no spec) is the whole frame."""
    if not spec:
        return None
    box = tuple(float(v) for v in spec.split(","))
    if len(box) != 4 or not (0.0 <= box[0] < box[2] <= 1.0 and 0.0 <= box[1] < box[3] <= 1.0):
        raise ValueError(f"--crop wants x0,y0,x1,y1 with 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, not {spec!r}")
    return box  # type: ignore[return-value]


def crop_frame(img, box: Optional[tuple[float, float, float, float]]):
    if box is None:
        return img
    h, w = img.shape[:2]
    return img[int(round(box[1] * h)):int(round(box[3] * h)), int(round(box[0] * w)):int(round(box[2] * w))]


def caption_row(box: Optional[tuple[float, float, float, float]]) -> float:
    """Where the dashcam's caption band starts in the analysed frame, as a share of its height (1 or more: the
    crop leaves it out)."""
    return CAPTION_Y if box is None else (CAPTION_Y - box[1]) / (box[3] - box[1])


def _save_frame(img, bbox, path: Path, text: str, caption_y: float = CAPTION_Y) -> None:
    import cv2

    im = img.copy()
    h, w = im.shape[:2]
    if caption_y < 1.0:
        im[max(0, int(caption_y * h)):] = 0      # the caption band carries the position: never kept
    if bbox is not None:
        cx, cy, bw, bh = bbox
        x0, y0, x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 255), 3)
        pad = max(x1 - x0, y1 - y0)
        crop = im[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]
        if crop.size:
            cv2.imwrite(str(path.with_name(path.stem + "_crop.jpg")), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.putText(im, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 88])


def run_drive(drive, root: Path, out: Path, args, detectors, branches_wanted: Sequence[str], files: dict,
              size: tuple[int, int] = (1280, 720), crop: Optional[tuple[float, float, float, float]] = None) -> None:
    import cv2

    from wazeomatic.fusion import parse_class_thresholds
    from wazeomatic.hood import HoodEstimator
    from wazeomatic.light_guard import light_guard_from_args
    from wazeomatic.pipeline import Pipeline
    from wazeomatic.build import build_second_stage
    from wazeomatic.report_manager import ReportConfig, ReportManager
    from wazeomatic.schema import load_class_to_hazard
    from wazeomatic.sources import Frame, VideoSource

    class_to_hazard = load_class_to_hazard(args.classes)

    def mk(global_cooldown_s: float) -> ReportConfig:     # run_video.py's ReportConfig
        cfg = ReportConfig(window=args.window, min_hits=args.min_hits, min_confidence=args.report_conf,
                           min_confidence_by_label=parse_class_thresholds(args.report_class_conf),
                           track_iou=args.track_iou, track_grow=args.track_grow, cooldown_s=args.cooldown,
                           global_cooldown_s=global_cooldown_s, hood_frac=args.hood_frac,
                           waze_skip_m=args.waze_skip_m, waze_skip_s=args.waze_skip_s,
                           class_to_hazard=class_to_hazard)
        if getattr(args, "camera_geometry", None):
            cfg.road_top = float(args.camera_geometry.split(",")[2]) - 0.15
        return cfg

    clock = {"t": 0.0}
    guard = light_guard_from_args(args)
    manager = ReportManager(mk(args.global_cooldown), clock=lambda: clock["t"], guard=guard)
    _, _, scene = build_second_stage(args)          # the vehicle and weather models cannot change this rule
    if scene is None:
        raise SystemExit("the scene layer is off (--no-scene): the rule needs it")
    scene.shoulder = None                           # the branches below run the rule
    branches = [Branch(b, scene.cfg, mk(0.0), guard, getattr(args, "camera_speed_scale", 1.0))
                for b in branches_wanted]
    hood = None if args.no_auto_hood else HoodEstimator(min_frac=args.hood_frac)
    pipe = Pipeline(detectors, manager, sinks=[], parallel=not args.no_parallel, hood=hood, scene=scene,
                    light_guard=guard)
    fix_now: dict = {"fix": None}
    times: dict = {}

    def hook(t, img, dets, hood_frac=0.0):
        for b in branches:
            times[b.name] = b.step(t, img, dets, hood_frac, scene, fix_now["fix"])
        return []

    scene.shoulder_cars = hook
    drive_name = drive[0][0]
    fixes_drive: list[tuple[float, float]] = []
    opened = {b.name: [] for b in branches}
    for clip, dur, off in drive:
        track = json.loads((root / f"{clip}.gps.json").read_text(encoding="utf-8"))["fixes"]
        speed = SpeedTrack(track)
        fixes = [(off + t, v) for t, v in one_hz(track)]
        fixes_drive += fixes
        fi = 0
        src = VideoSource(root / f"{clip}_6fps.mp4", step=1)
        dt = 1.0 / src.effective_fps
        ts, flags = [], {b.name: [] for b in branches}
        ms = {b.name: [] for b in branches}
        lat = []
        rec = {b.name: {"reports": 0, "held": defaultdict(int), "stopped_frames": 0, "candidate_frames": 0,
                        "gps_stale_frames": 0} for b in branches}
        wall0 = time.time()
        for fr in src:
            t = off + fr.ts
            img = crop_frame(fr.image, crop)
            img = np.ascontiguousarray(img) if img.shape[1::-1] == size else cv2.resize(img, size,
                                                                                        interpolation=cv2.INTER_AREA)
            aspect = img.shape[1] / img.shape[0]
            while fi < len(fixes) and fixes[fi][0] <= t + 1e-6:
                fix_now["fix"] = fixes[fi]
                fi += 1
            clock["t"] = t
            t0 = time.perf_counter()
            pipe.process(Frame(img, fr.index, t))
            lat.append((time.perf_counter() - t0) * 1000.0 - sum(times.values()))
            ts.append(t)
            gps_v = speed.at(fr.ts)
            for b in branches:
                r = rec[b.name]
                ms[b.name].append(round(times[b.name], 3))
                flags[b.name].append(bool(b.rule.highway) or not b.rule.cfg.require_highway)
                r["gps_stale_frames"] += int(b.gps_stale)
                if b.rule.last_candidates:
                    r["candidate_frames"] += 1
                if b.out:
                    r["stopped_frames"] += 1
                    if gps_v is None or gps_v >= SIGHTING_MPS:
                        boxes = []
                        for d in b.out:
                            g = b.rule.ground_point(d.bbox, aspect)
                            boxes.append([round(d.confidence, 3), *[round(x, 4) for x in d.bbox],
                                          *(round(x, 1) for x in (g or (0.0, 0.0)))])
                        files["sightings"].write(json.dumps({"branch": b.name, "clip": clip, "t_clip": round(fr.ts, 2),
                                                             "gps_mps": None if gps_v is None else round(gps_v, 2),
                                                             "ego": b.state, "boxes": boxes}) + "\n")
                if b.name == "camera" and b.new_camera_speed:
                    road = b.rule.tracker.last_road
                    files["speed"].write(json.dumps({"clip": clip, "t_clip": round(fr.ts, 2), "A": round(road[0], 5),
                                                     "B": round(road[1], 5), "sx": round(road[2], 3), "sy": round(road[3], 3),
                                                     "cam_mps": round(b.rule._speeds[-1][1], 3),
                                                     "gps_mps": None if gps_v is None else round(gps_v, 3),
                                                     "ego": b.state}) + "\n")
                b.clock["t"] = t
                evs = b.manager.update(b.out)
                for h in b.manager.last_held_back:
                    r["held"][h.reason] += 1
                for ev in evs:
                    r["reports"] += 1
                    name = f"{clip}_{fr.ts:06.1f}_{b.name}.jpg"
                    _save_frame(img, ev.bbox, out / "frames" / name,
                                f"{b.name} {clip} t={fr.ts:.1f}s conf {ev.confidence:.2f}", caption_row(crop))
                    g = b.rule.ground_point(ev.bbox, aspect) if ev.bbox else None
                    files["events"].write(json.dumps({
                        "branch": b.name, "drive": drive_name, "clip": clip, "t_clip": round(fr.ts, 2),
                        "t": round(t, 2), "hazard_type": ev.hazard_type, "confidence": round(ev.confidence, 3),
                        "bbox": [round(x, 4) for x in ev.bbox] if ev.bbox else None,
                        "ground": [round(x, 1) for x in g] if g else None,
                        "gps_mps": None if gps_v is None else round(gps_v, 2),
                        "speed": None if b.rule.speed is None else round(b.rule.speed, 2),
                        "ego": b.state, "frame": f"frames/{name}"}) + "\n")
        src.release()
        valid = [v for _, _, ok, v in track if ok and v is not None]
        summary = {"clip": clip, "drive": drive_name, "offset": round(off, 2), "frames": len(ts),
                   "seconds": round(len(ts) * dt, 1), "wall_s": round(time.time() - wall0, 1),
                   "pipeline_ms_mean": round(float(np.mean(lat)), 2) if lat else None,
                   "gps_valid_share": round(len(valid) / max(1, len(track)), 3),
                   "gps_median_mps": percentile(valid, 50), "gps_max_mps": round(max(valid), 2) if valid else None,
                   "gps_fast_share": round(sum(v >= FAST_MPS for v in valid) / max(1, len(valid)), 3),
                   "dark_frames": pipe.stats.dark_frames, "branches": {}}
        for b in branches:
            r, f, m = rec[b.name], flags[b.name], ms[b.name]
            idle = [x for x, o in zip(m, f) if not o]
            act = [x for x, o in zip(m, f) if o]
            runs = runs_of(ts, f, dt)
            opened[b.name] += runs
            summary["branches"][b.name] = {
                "open_frames": int(sum(f)), "open_runs": [[round(a - off, 2), round(c - off, 2)] for a, c in runs],
                "reports": r["reports"], "held": dict(r["held"]), "stopped_frames": r["stopped_frames"],
                "candidate_frames": r["candidate_frames"], "gps_stale_frames": r["gps_stale_frames"],
                "ms_mean": round(float(np.mean(m)), 3) if m else None,
                "ms_idle_p50": percentile(idle, 50), "ms_idle_p90": percentile(idle, 90),
                "ms_open_p50": percentile(act, 50), "ms_open_p90": percentile(act, 90)}
            files["times"].write(json.dumps({"clip": clip, "branch": b.name, "ms": m, "open": [int(x) for x in f]}) + "\n")
        files["clips"].write(json.dumps(summary) + "\n")
        for fh in files.values():
            fh.flush()
        print(f"[run] {clip}: {len(ts)} frames in {summary['wall_s']} s, GPS fast {summary['gps_fast_share']}, "
              + ", ".join(f"{k} {v['reports']}" for k, v in summary["branches"].items()), flush=True)
    files["drives"].write(json.dumps({"drive": drive_name, "clips": [c for c, _, _ in drive],
                                      "fast": fast_stretches(fixes_drive), "open": opened}) + "\n")


def cmd_run(args, rest: list[str]) -> int:
    from wazeomatic.build import DetectorSpec, build_detectors
    from wazeomatic.run_video import build_parser

    # the run_video flags: the same detectors, thresholds and scene options as a desktop run
    vargs = build_parser().parse_args(["unused.mp4", *rest])
    vargs.shoulder_cars = True
    # the rule reads COCO vehicle boxes, the hood and the ego motion: the vehicle and weather classifiers add
    # labels it never looks at, so they stay unloaded (memory)
    vargs.no_vehicle = vargs.no_weather = True
    vargs.camera_speed_scale = args.camera_speed_scale
    if vargs.zoom_crop is None and not vargs.no_zoom:
        vargs.zoom_crop = "0.25,0.35,0.75,0.75"
    detectors = build_detectors(DetectorSpec.from_args(vargs))
    root = Path(args.data) if args.data else datasets_root() / "dashcam_uk"
    rows = read_footage(Path(args.footage))
    if args.clips:
        keep = set(args.clips.split(","))
        rows = [r for r in rows if r["clip"] in keep]
    clips = []
    for r in rows:
        p = root / f"{r['clip']}_6fps.mp4"
        if not p.exists():
            print(f"[skip] {p.name} missing (run prep)", file=sys.stderr)
            continue
        import cv2

        cap = cv2.VideoCapture(str(p))
        n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        clips.append((r["clip"], n / fps if fps else 0.0))
    drives = group_drives(clips)
    if args.per_clip:
        drives = [[(c, d, 0.0)] for drive in drives for c, d, _ in drive]
    size = tuple(int(x) for x in args.size.lower().split("x"))
    try:
        crop = parse_box(args.crop)
    except ValueError as e:
        raise SystemExit(str(e))
    k, n = (int(x) for x in args.part.split("/"))
    drives = split_parts(drives, n)[k]
    out = Path(args.out) / f"part{k}"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    branches = [b for b in args.branches.split(",") if b]
    unknown = [b for b in branches if b not in BRANCHES]
    if unknown:
        raise SystemExit(f"unknown branches {unknown}; choose from {BRANCHES}")
    (out / "args.json").write_text(json.dumps({"rest": rest, "branches": branches, "part": args.part,
                                               "per_clip": args.per_clip, "size": args.size, "crop": args.crop,
                                               "camera_speed_scale": args.camera_speed_scale,
                                               "drives": [[c for c, _, _ in d] for d in drives]}, indent=1),
                                   encoding="utf-8")
    names = ("events", "clips", "drives", "speed", "sightings", "times")
    files = {nm: open(out / f"{nm}.jsonl", "w", encoding="utf-8") for nm in names}
    try:
        for d in drives:
            run_drive(d, root, out, vargs, detectors, branches, files, size, crop)
    finally:
        for fh in files.values():
            fh.close()
    return 0


def cmd_boxes(args, rest: list[str]) -> int:
    """The detectors of ``run`` on every frame at --min-gps or more; each vehicle box in BOX_ZONE to boxes.jsonl."""
    import cv2

    from wazeomatic.build import DetectorSpec, build_detectors, build_second_stage
    from wazeomatic.run_video import build_parser
    from wazeomatic.shoulder import ShoulderCars
    from wazeomatic.sources import VideoSource

    vargs = build_parser().parse_args(["unused.mp4", *rest])
    vargs.no_vehicle = vargs.no_weather = True
    if vargs.zoom_crop is None and not vargs.no_zoom:
        vargs.zoom_crop = "0.25,0.35,0.75,0.75"
    detectors = build_detectors(DetectorSpec.from_args(vargs))
    _, _, scene = build_second_stage(vargs)
    sc = scene.cfg
    rule = ShoulderCars(horizon_y=sc.horizon_y, hfov_deg=sc.hfov_deg, cam_height_m=sc.cam_height_m,
                        drive_side=sc.drive_side)
    root = Path(args.data) if args.data else datasets_root() / "dashcam_uk"
    rows = read_footage(Path(args.footage))
    if args.clips:
        keep = set(args.clips.split(","))
        rows = [r for r in rows if r["clip"] in keep]
    clips = [[(r["clip"], float(r.get("minutes") or 3.0) * 60.0, 0.0)] for r in rows
             if (root / f"{r['clip']}_6fps.mp4").exists()]
    size = tuple(int(x) for x in args.size.lower().split("x"))
    try:
        crop = parse_box(args.crop)
    except ValueError as e:
        raise SystemExit(str(e))
    k, n = (int(x) for x in args.part.split("/"))
    out = Path(args.out) / f"part{k}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "boxes.jsonl", "w", encoding="utf-8") as fh:
        for (clip, _, _), in split_parts(clips, n)[k]:
            speed = SpeedTrack(json.loads((root / f"{clip}.gps.json").read_text(encoding="utf-8"))["fixes"])
            src = VideoSource(root / f"{clip}_6fps.mp4", step=1)
            seen = 0
            for fr in src:
                v = speed.at(fr.ts)
                if v is None or v < args.min_gps:
                    continue
                img = crop_frame(fr.image, crop)
                img = np.ascontiguousarray(img) if img.shape[1::-1] == size else cv2.resize(
                    img, size, interpolation=cv2.INTER_AREA)
                dets = []
                for det in detectors:
                    dets.extend(det(img))
                seen += 1
                fh.write(json.dumps({"clip": clip, "t_clip": round(fr.ts, 2), "gps_mps": round(v, 2),
                                     "boxes": zone_boxes(dets, rule, img.shape[1], img.shape[0])}) + "\n")
            src.release()
            fh.flush()
            print(f"[boxes] {clip}: {seen} frames at {args.min_gps} m/s or more", flush=True)
    return 0


def cmd_stops(args) -> int:
    """Link boxes.jsonl into tracks, keep the standing ones, say which branches of a run reported each."""
    rows = _jsonl(sorted(Path(args.boxes).glob("part*/boxes.jsonl")))
    events = _jsonl(sorted(Path(args.run).glob("part*/events.jsonl"))) if args.run else []
    sights = _jsonl(sorted(Path(args.run).glob("part*/sightings.jsonl"))) if args.run else []
    truth = load_truth(Path(args.truth)) if args.truth else []
    road = {r["clip"]: r.get("road", "") for r in read_footage(Path(args.footage))}
    by_clip: dict = defaultdict(list)
    for r in rows:
        by_clip[r["clip"]].append((r["t_clip"], r["gps_mps"], r["boxes"]))
    out = []
    for clip in sorted(by_clip):
        for tr in link_tracks(sorted(by_clip[clip], key=lambda x: x[0])):
            row = track_row(clip, tr)
            if not row["standing"]:
                continue
            row["road"] = road.get(clip, "")
            row["reported"] = reported_by(row, events)
            row["stopped_in"] = reported_by(row, sights, before_s=0.0, after_s=0.0)
            if truth:
                row["truth"] = label_event(row, truth)
            out.append(row)
    with open(Path(args.boxes) / "stops.jsonl", "w", encoding="utf-8") as fh:
        for row in out:
            fh.write(json.dumps(row) + "\n")
    summary: dict = defaultdict(lambda: defaultdict(int))
    for row in out:
        key = (row["road"], row.get("truth") or "-")
        summary[key]["tracks"] += 1
        summary[key]["in rule zone"] += int(row["in_rule_zone"])
        for b in row["reported"]:
            summary[key][f"reported {b}"] += 1
        for b in row["stopped_in"]:
            summary[key][f"standing to {b}"] += 1
    print(f"{len(rows)} frames, {len(out)} standing tracks")
    for (rd, lab), s in sorted(summary.items()):
        print(f"  {rd or '?':>9} {lab:>9}: " + ", ".join(f"{k} {v}" for k, v in sorted(s.items())))
    return 0


# ------------------------------------------------------------------------------ report
def _jsonl(paths: Sequence[Path]) -> list[dict]:
    out = []
    for p in paths:
        if p.exists():
            out += [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return out


def summarize(clips: list[dict], events: list[dict], drives: list[dict], speeds: list[dict], times: list[dict],
              road: dict[str, str], truth=None) -> dict:
    """The numbers of a run: per road type and branch, reports and their rate, the open share; fast stretches
    and how soon the condition opened in them; camera speed against GPS; rule milliseconds per frame."""
    branches = sorted({b for c in clips for b in c["branches"]}, key=BRANCHES.index)
    out: dict = {"road_types": {}, "branches": branches}
    by_type: dict[str, list[dict]] = defaultdict(list)
    for c in clips:
        by_type[road.get(c["clip"], "unknown")].append(c)
    for rt, cs in sorted(by_type.items()):
        hours = sum(c["seconds"] for c in cs) / 3600.0
        row: dict = {"clips": len(cs), "hours": round(hours, 3),
                     "gps_fast_share": round(sum(c["gps_fast_share"] * c["seconds"] for c in cs)
                                             / max(1e-9, sum(c["seconds"] for c in cs)), 3)}
        for b in branches:
            n = sum(c["branches"][b]["reports"] for c in cs)
            fr = sum(c["frames"] for c in cs)
            row[b] = {"reports": n, "per_hour": round(n / hours, 2) if hours else None,
                      "open_share": round(sum(c["branches"][b]["open_frames"] for c in cs) / max(1, fr), 3),
                      "held": {k: sum(c["branches"][b]["held"].get(k, 0) for c in cs)
                               for k in sorted({k for c in cs for k in c["branches"][b]["held"]})}}
        out["road_types"][rt] = row
    # fast stretches (GPS) and the condition
    stretches = [(d["drive"], s) for d in drives for s in d["fast"]]
    out["fast"] = {"stretches": len(stretches), "hours": round(sum(b - a for _, (a, b) in stretches) / 3600, 3)}
    for b in branches:
        waits = [first_open(s, next(d for d in drives if d["drive"] == dn)["open"][b]) for dn, s in stretches]
        got = [w for w in waits if w is not None]
        cover = sum(overlap([s], next(d for d in drives if d["drive"] == dn)["open"][b]) for dn, s in stretches)
        out["fast"][b] = {"opened": len(got), "never": len(waits) - len(got), "wait_p50": percentile(got, 50),
                          "wait_p90": percentile(got, 90), "wait_max": max(got) if got else None,
                          "covered_share": round(cover / max(1e-9, out["fast"]["hours"] * 3600), 3)}
    # open time off the fast stretches (where the GPS says we were not on a fast road)
    for b in branches:
        tot = sum(o1 - o0 for d in drives for o0, o1 in d["open"][b])
        fast = sum(overlap(d["fast"], d["open"][b]) for d in drives)
        out["fast"][b]["open_outside_s"] = round(tot - fast, 1)
    # camera speed against GPS
    pairs = [(s["cam_mps"], s["gps_mps"]) for s in speeds if s["gps_mps"] is not None and s["gps_mps"] >= 3.0]
    bands = ((3, 8), (8, 13.9), (13.9, 20), (20, 40))
    sp: dict = {"samples": len(speeds), "with_gps": len(pairs)}
    for lo, hi in bands:
        r = [c / g for c, g in pairs if lo <= g < hi]
        sp[f"{lo}-{hi}"] = {"n": len(r), "ratio_p25": percentile(r, 25), "ratio_p50": percentile(r, 50),
                            "ratio_p75": percentile(r, 75),
                            "cam_over_12": round(sum(c >= 12.0 for c, g in pairs if lo <= g < hi) / max(1, len(r)), 3)}
    out["camera_speed"] = sp
    # rule time per frame
    cost: dict = {}
    for b in branches:
        idle = [m for tr in times if tr["branch"] == b for m, o in zip(tr["ms"], tr["open"]) if not o]
        act = [m for tr in times if tr["branch"] == b for m, o in zip(tr["ms"], tr["open"]) if o]
        allm = idle + act
        cost[b] = {"frames": len(allm), "mean": round(float(np.mean(allm)), 3) if allm else None,
                   "idle_p50": percentile(idle, 50), "idle_p90": percentile(idle, 90),
                   "open_p50": percentile(act, 50), "open_p90": percentile(act, 90), "open_max": percentile(act, 100)}
    pl = [c["pipeline_ms_mean"] for c in clips if c.get("pipeline_ms_mean") is not None]
    cost["pipeline_ms_mean"] = round(float(np.mean(pl)), 2) if pl else None
    out["cost_ms"] = cost
    if truth is not None:
        lab: dict = {}
        for b in branches:
            evs = [e for e in events if e["branch"] == b]
            counts: dict = defaultdict(int)
            for e in evs:
                counts[label_event(e, truth) or "unlabelled"] += 1
            lab[b] = dict(counts)
        out["labels"] = lab
    return out


def cmd_report(args) -> int:
    run = Path(args.run)
    parts = sorted(p for p in run.glob("part*") if p.is_dir())
    clips = _jsonl([p / "clips.jsonl" for p in parts])
    events = _jsonl([p / "events.jsonl" for p in parts])
    drives = _jsonl([p / "drives.jsonl" for p in parts])
    speeds = _jsonl([p / "speed.jsonl" for p in parts])
    times = _jsonl([p / "times.jsonl" for p in parts])
    road = {r["clip"]: r["road"] for r in read_footage(Path(args.footage))}
    truth = load_truth(Path(args.truth)) if args.truth else None
    res = summarize(clips, events, drives, speeds, times, road, truth)
    res["events"] = [{k: e[k] for k in ("branch", "clip", "t_clip", "confidence", "gps_mps", "ground", "frame")}
                     | ({"label": label_event(e, truth)} if truth is not None else {}) for e in events]
    text = json.dumps(res, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="download the clips, read their GPS speed, make the 6 fps copies")
    p.add_argument("--footage", default=str(FOOTAGE))
    p.add_argument("--data", help="folder for the clips (default <datasets>/dashcam_uk)")
    p.add_argument("--clips", help="comma list of clip names (default all in --footage)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--crf", type=int, default=21)
    r = sub.add_parser("run", help="play the drives through the pipeline with the rule in branches; other "
                                   "flags go to the run_video parser (e.g. --drive-side left --camera-geometry ...)")
    r.add_argument("--footage", default=str(FOOTAGE))
    r.add_argument("--data")
    r.add_argument("--clips")
    r.add_argument("--out", default=str(ROOT / "runs" / "shoulder"))
    r.add_argument("--branches", default="gps,camera,off,nogate")
    r.add_argument("--camera-speed-scale", type=float, default=1.0,
                   help="camera_cal: the camera speed is multiplied by this")
    r.add_argument("--part", default="0/1", help="k/n: the k-th of n shares of the drives (parallel processes)")
    r.add_argument("--per-clip", action="store_true", help="each clip on its own clock (as run_video.py plays it)")
    r.add_argument("--size", default="1280x720", help="frames are resized to this before the pipeline: the "
                   "phone's camera analysis size (CameraSource.kt); the box size floor is in pixels")
    r.add_argument("--crop", metavar="X0,Y0,X1,Y1", help="analyse only this part of each frame (fractions), "
                   "resized to --size: a centre crop narrows the dashcam's wide view to a phone camera's")
    s = sub.add_parser("report", help="sum a run up")
    s.add_argument("--run", default=str(ROOT / "runs" / "shoulder"))
    s.add_argument("--footage", default=str(FOOTAGE))
    s.add_argument("--truth")
    s.add_argument("--json")
    b = sub.add_parser("boxes", help="the vehicle boxes near the drive side on every frame at --min-gps or more, "
                                     "for the search for standing vehicles (run_video flags as for run)")
    b.add_argument("--footage", default=str(FOOTAGE))
    b.add_argument("--data")
    b.add_argument("--clips")
    b.add_argument("--out", default=str(ROOT / "runs" / "shoulder_boxes"))
    b.add_argument("--part", default="0/1")
    b.add_argument("--size", default="1280x720")
    b.add_argument("--crop", metavar="X0,Y0,X1,Y1")
    b.add_argument("--min-gps", type=float, default=SIGHTING_MPS)
    t = sub.add_parser("stops", help="the standing vehicles in a boxes run, and which branches of a run "
                                     "reported them (writes stops.jsonl beside the boxes)")
    t.add_argument("--boxes", default=str(ROOT / "runs" / "shoulder_boxes"))
    t.add_argument("--run", help="a run's folder: its reports and sightings are matched to the tracks")
    t.add_argument("--footage", default=str(FOOTAGE))
    t.add_argument("--truth")
    args, rest = ap.parse_known_args(argv)
    if args.cmd == "prep":
        return cmd_prep(args)
    if args.cmd == "run":
        return cmd_run(args, rest)
    if args.cmd == "boxes":
        return cmd_boxes(args, rest)
    if rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.cmd == "stops":
        return cmd_stops(args)
    return cmd_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
