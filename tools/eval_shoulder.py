"""Find vehicles standing beside the road in dashcam drives that carry their own GPS speed.

This is what is left of the tool that measured Hazard > Car on shoulder (docs/waze-coverage.md, Car on shoulder):
the rule was removed after that measurement, and with it the subcommands that played the drives through the
pipeline with the rule in branches (run) and summed those runs up (report). They are in the commit "Measure the
shoulder rule on UK drives". What stays fetches the footage and searches it for standing vehicles, which a new
attempt at the rule would need first: footage with stops on a shoulder (these drives hold one that the rule missed,
241221_140718_070 at 35 s).

Footage: the UK Road DashCam set (huggingface.co/datasets/aap9002/UK-Road-DashCam, MIT licence): 137 front-camera
clips of about three minutes from drives in England (December 2024, February 2025), recorded by a Nextbase
dashcam at 3840x2160 and 29.97 fps. Its subtitle track holds a 10 Hz NMEA fix ($GPRMC: UTC time, status, speed
in knots). configs/shoulder_footage.csv lists the clips with the road type seen in them; left-hand traffic.

    python tools/eval_shoulder.py prep                       # download, GPS speed track, 6 fps 1080p copy
    python tools/eval_shoulder.py boxes --out runs/shoulder_boxes --part 0/4 --crop 0.205,0.16,0.795,0.75 \
        --camera-geometry 70,1.3,0.54 --no-hazard --drive-side left     # and --part 1/4 ... 3/4 beside it
    python tools/eval_shoulder.py stops --boxes runs/shoulder_boxes --truth configs/shoulder_truth.txt

**prep** writes, per clip, into <datasets>/dashcam_uk: <clip>_FH.MP4 (downloaded when missing), <clip>.gps.json
(clip time, UTC time, status and speed of each fix; no position is kept) and <clip>_6fps.mp4 (1920x1080, every
5th frame: the phone's 6 inferences a second, as run_video.py --step 5 would take them).

**boxes** runs the detectors that run_video.py builds (its flags apply) on every frame of the 6 fps copies at
--min-gps or more, each frame cut to --crop and resized to --size (1280x720, the phone's analysis size). The
dashcam sees about 100 degrees across or more; the centre crop above, about 59 % of the width, leaves some 70
degrees, as the shipped camera geometry (70,1.3,0.5) has it; but its horizon lies near row 0.54, not on the middle
row (lane-line vanishing points on motorways and dual carriageways), hence --camera-geometry 70,1.3,0.54. The
search in docs/waze-coverage.md ran without it. It writes boxes.jsonl: per frame, the car, truck and bus boxes
whose ground point lies 6-70 m ahead and 1.5-10 m to the drive side.

**stops** links those boxes into tracks on the ground plane and keeps the ones that come nearer at about our GPS
speed (standing: --ratio, 0.6-1.5 times it by default), with the road type of the clip and, with --truth, the
label by eye; it writes stops.jsonl beside the boxes, or --out. The search below that window was:

    python tools/eval_shoulder.py stops --boxes runs/shoulder_boxes --truth configs/shoulder_truth.txt \
        --ratio 0.45,0.6 --out runs/shoulder_boxes/stops_low.jsonl

--camera-geometry takes the ground points of the stored boxes again with another geometry; the boxes stay the
ones the boxes run kept for its zone. The search of boxes made on row 0.50, with the horizon put right:

    python tools/eval_shoulder.py stops --boxes runs/shoulder_boxes --truth configs/shoulder_truth.txt \
        --camera-geometry 70,1.3,0.54 --out runs/shoulder_boxes/stops_h054.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import math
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
SIGHTING_MPS = 11.0                  # the box search looks at the frames at this GPS speed or more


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


# ------------------------------------------------------------------------------ clips
def split_parts(clips: Sequence[tuple[str, float]], n: int) -> list[list[tuple[str, float]]]:
    """(clip, seconds) shared out over ``n`` processes with about equal footage: longest first, each to the part
    with the least so far (in footage order within a part)."""
    parts: list[list[int]] = [[] for _ in range(n)]
    load = [0.0] * n
    for i in sorted(range(len(clips)), key=lambda i: (-clips[i][1], i)):
        k = min(range(n), key=lambda j: (load[j], j))
        parts[k].append(i)
        load[k] += clips[i][1]
    return [[clips[i] for i in sorted(p)] for p in parts]


# ------------------------------------------------------------------------------ truth by eye
# what a report or a standing track showed: a vehicle standing on the shoulder or verge of a fast road (the one
# right answer), parked (kerb, driveway, car park), in a lay-by, in a queue, waiting at a junction or entrance,
# moving, or else
TRUTH_LABELS = ("shoulder", "parked", "layby", "queue", "junction", "moving", "other")


def load_truth(path: Path) -> list[tuple[str, float, str, str]]:
    """``<clip> <clip time s> <label>  # note`` lines: what the frame at that moment showed, by eye."""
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
    """The label of the truth line nearest in time to ``ev`` (a report or a track: clip and ``t_clip``) on the
    same clip, within ``tol_s``."""
    best = None
    for clip, t, label, _ in truth:
        if clip == ev["clip"] and abs(t - ev["t_clip"]) <= tol_s:
            if best is None or abs(t - ev["t_clip"]) < best[0]:
                best = (abs(t - ev["t_clip"]), label)
    return best[1] if best else None


# ------------------------------------------------------------------------------ standing vehicles by GPS
# The removed rule's standing test leaned on the camera's road fit, which reads well under our speed on fast roads
# (docs/waze-coverage.md, Car on shoulder). This search does not use it: it looks at every car, truck and bus box
# past the rule's floors, in a zone wider than the rule's, and calls a vehicle standing when its ground point comes
# nearer at about our GPS speed.
VEHICLES = ("car", "truck", "bus")
MIN_CONF, MIN_BOX_PX = 0.35, 28        # the removed rule's confidence floor and least box side (pixels)
BOX_ZONE = (6.0, 70.0, 1.5, 10.0)      # metres ahead (min, max) and to the drive side (min, max)
RULE_ZONE = (8.0, 60.0, 2.5, 8.0)      # the removed rule's zone
STAND_RATIO = (0.6, 1.5)               # closing speed over GPS speed of a standing vehicle (1.0 with no error)


def zone_boxes(dets, ground_point, w: int, h: int, drive_side: str = "right",
               zone: Sequence[float] = BOX_ZONE) -> list[list]:
    """[label, conf, cx, cy, bw, bh, metres ahead, metres to the drive side] of each car, truck or bus box at
    MIN_CONF or more and MIN_BOX_PX on its short side whose ground point lies in ``zone``. ``ground_point(bbox,
    aspect)`` gives (metres ahead, metres to the right) or None, as SceneAnalyzer.ground_point."""
    out = []
    for d in dets:
        if d.label not in VEHICLES or d.confidence < MIN_CONF or min(d.bbox[2] * w, d.bbox[3] * h) < MIN_BOX_PX:
            continue
        g = ground_point(d.bbox, w / h)
        if g is None:
            continue
        side = g[1] if drive_side == "right" else -g[1]
        if zone[0] <= g[0] <= zone[1] and zone[2] <= side <= zone[3]:
            out.append([d.label, round(float(d.confidence), 3), *[round(float(x), 4) for x in d.bbox],
                        round(g[0], 2), round(side, 2)])
    return out


def parse_geometry(spec: str) -> tuple[float, float, float]:
    """--camera-geometry: HFOV,HEIGHT,HORIZON (degrees across, mount height in metres, horizon row of the frame),
    as run_video.py takes it."""
    hfov, height, horizon = (float(v) for v in spec.split(","))
    if not (0.0 < hfov < 180.0 and height > 0.0 and 0.0 < horizon < 1.0):
        raise ValueError(f"--camera-geometry wants HFOV,HEIGHT,HORIZON with 0 < HFOV < 180, HEIGHT > 0 and "
                         f"0 < HORIZON < 1, not {spec!r}")
    return hfov, height, horizon


def reground(boxes: Sequence[Sequence], geometry: Sequence[float], aspect: float = 16 / 9,
             zone: Sequence[float] = BOX_ZONE) -> list[list]:
    """Stored boxes (zone_boxes rows) with their ground points taken again from ``geometry`` (degrees across,
    mount height, horizon row; the flat-road model of SceneAnalyzer.ground_point) on frames of ``aspect``, kept
    while they stay in ``zone``. They all lie on the drive side; a box the boxes run left out stays out."""
    hfov, height, horizon = geometry
    fy = 0.5 / math.tan(math.radians(hfov) / 2) * aspect
    out = []
    for b in boxes:
        dv = b[3] + b[5] / 2 - horizon
        if dv <= 1e-3:
            continue
        ahead, side = fy * height / dv, abs(b[2] - 0.5) * height * aspect / dv
        if zone[0] <= ahead <= zone[1] and zone[2] <= side <= zone[3]:
            out.append([*b[:6], round(ahead, 2), round(side, 2)])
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
    within ``ratio`` of our mean GPS speed. ``in_rule_zone``: one of its boxes is inside the removed rule's zone.
    ``t_clip`` and ``boxes`` (the middle box as [conf, cx, cy, bw, bh, ahead, side]) say which frame to look at."""
    ts = [p[0] for p in track]
    v = float(np.mean([p[1] for p in track]))
    c = closing_speed(track)
    r = c / v if v > 0 else None
    mid = track[len(track) // 2]
    labels = [p[2][0] for p in track]
    return {"clip": clip, "t0": round(ts[0], 2), "t1": round(ts[-1], 2), "n": len(track),
            "gps_mps": round(v, 2), "closing_mps": round(c, 2), "ratio": None if r is None else round(r, 3),
            "standing": bool(len(track) >= min_boxes and ts[-1] - ts[0] >= min_span_s and r is not None
                             and ratio[0] <= r <= ratio[1]),
            "in_rule_zone": any(rule_zone[0] <= p[2][6] <= rule_zone[1] and rule_zone[2] <= p[2][7] <= rule_zone[3]
                                for p in track),
            "label": max(set(labels), key=labels.count), "ahead_m": [track[0][2][6], track[-1][2][6]],
            "side_m": round(float(np.median([p[2][7] for p in track])), 2),
            "t_clip": round(mid[0], 2), "boxes": [list(mid[2][1:8])]}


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


# ------------------------------------------------------------------------------ boxes and stops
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


def cmd_boxes(args, rest: list[str]) -> int:
    """The detectors run_video.py builds on every frame at --min-gps or more; each vehicle box in BOX_ZONE to
    boxes.jsonl."""
    import cv2

    from wazeomatic.build import DetectorSpec, build_detectors, build_second_stage
    from wazeomatic.run_video import build_parser
    from wazeomatic.sources import VideoSource

    vargs = build_parser().parse_args(["unused.mp4", *rest])
    vargs.no_vehicle = vargs.no_weather = True
    if vargs.zoom_crop is None and not vargs.no_zoom:
        vargs.zoom_crop = "0.25,0.35,0.75,0.75"
    _, _, scene = build_second_stage(vargs)
    if scene is None:
        raise SystemExit("boxes takes the ground points from the scene analyzer: leave out --no-scene")
    detectors = build_detectors(DetectorSpec.from_args(vargs))
    root = Path(args.data) if args.data else datasets_root() / "dashcam_uk"
    rows = read_footage(Path(args.footage))
    if args.clips:
        keep = set(args.clips.split(","))
        rows = [r for r in rows if r["clip"] in keep]
    clips = [(r["clip"], float(r.get("minutes") or 3.0) * 60.0) for r in rows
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
        for clip, _ in split_parts(clips, n)[k]:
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
                                     "boxes": zone_boxes(dets, scene.ground_point, img.shape[1], img.shape[0],
                                                         scene.cfg.drive_side)}) + "\n")
            src.release()
            fh.flush()
            print(f"[boxes] {clip}: {seen} frames at {args.min_gps} m/s or more", flush=True)
    return 0


def parse_ratio(spec: str) -> tuple[float, float]:
    """--ratio: lo,hi with 0 <= lo < hi."""
    lo, hi = (float(v) for v in spec.split(","))
    if not 0.0 <= lo < hi:
        raise ValueError(f"--ratio wants lo,hi with 0 <= lo < hi, not {spec!r}")
    return lo, hi


def cmd_stops(args) -> int:
    """Link boxes.jsonl into tracks and keep the standing ones, with the road type and the label by eye."""
    try:
        ratio = parse_ratio(args.ratio)
        geometry = parse_geometry(args.camera_geometry) if args.camera_geometry else None
    except ValueError as e:
        raise SystemExit(str(e))
    rows = _jsonl(sorted(Path(args.boxes).glob("part*/boxes.jsonl")))
    truth = load_truth(Path(args.truth)) if args.truth else []
    road = {r["clip"]: r.get("road", "") for r in read_footage(Path(args.footage))}
    by_clip: dict = defaultdict(list)
    for r in rows:
        boxes = reground(r["boxes"], geometry) if geometry else r["boxes"]
        by_clip[r["clip"]].append((r["t_clip"], r["gps_mps"], boxes))
    out = []
    for clip in sorted(by_clip):
        for tr in link_tracks(sorted(by_clip[clip], key=lambda x: x[0])):
            row = track_row(clip, tr, ratio=ratio)
            if not row["standing"]:
                continue
            row["road"] = road.get(clip, "")
            if truth:
                row["truth"] = label_event(row, truth)
            out.append(row)
    with open(Path(args.out) if args.out else Path(args.boxes) / "stops.jsonl", "w", encoding="utf-8") as fh:
        for row in out:
            fh.write(json.dumps(row) + "\n")
    summary: dict = defaultdict(lambda: defaultdict(int))
    for row in out:
        key = (row["road"], row.get("truth") or "-")
        summary[key]["tracks"] += 1
        summary[key]["in rule zone"] += int(row["in_rule_zone"])
    print(f"{len(rows)} frames, {len(out)} standing tracks")
    for (rd, lab), s in sorted(summary.items()):
        print(f"  {rd or '?':>9} {lab:>9}: " + ", ".join(f"{k} {v}" for k, v in sorted(s.items())))
    return 0


# ------------------------------------------------------------------------------ helpers
def _jsonl(paths: Sequence[Path]) -> list[dict]:
    out = []
    for p in paths:
        if p.exists():
            out += [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="download the clips, read their GPS speed, make the 6 fps copies")
    p.add_argument("--footage", default=str(FOOTAGE))
    p.add_argument("--data", help="folder for the clips (default <datasets>/dashcam_uk)")
    p.add_argument("--clips", help="comma list of clip names (default all in --footage)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--crf", type=int, default=21)
    b = sub.add_parser("boxes", help="the vehicle boxes near the drive side on every frame at --min-gps or more; "
                                     "other flags go to the run_video parser (e.g. --drive-side left)")
    b.add_argument("--footage", default=str(FOOTAGE))
    b.add_argument("--data", help="folder of the prepared clips (default <datasets>/dashcam_uk)")
    b.add_argument("--clips", help="comma list of clip names (default all in --footage)")
    b.add_argument("--out", default=str(ROOT / "runs" / "shoulder_boxes"))
    b.add_argument("--part", default="0/1", help="k/n: the k-th of n shares of the clips (parallel processes)")
    b.add_argument("--size", default="1280x720", help="frames are resized to this before the detectors: the "
                   "phone's camera analysis size (CameraSource.kt); the box size floor is in pixels")
    b.add_argument("--crop", metavar="X0,Y0,X1,Y1", help="analyse only this part of each frame (fractions), "
                   "resized to --size: a centre crop narrows the dashcam's wide view to a phone camera's")
    b.add_argument("--min-gps", type=float, default=SIGHTING_MPS)
    t = sub.add_parser("stops", help="the standing vehicles in a boxes run (writes stops.jsonl beside the boxes, "
                                     "or --out)")
    t.add_argument("--boxes", default=str(ROOT / "runs" / "shoulder_boxes"))
    t.add_argument("--footage", default=str(FOOTAGE))
    t.add_argument("--truth")
    t.add_argument("--ratio", default=",".join(f"{v:g}" for v in STAND_RATIO),
                   help="lo,hi: a track stands when its closing speed over our GPS speed is in this window")
    t.add_argument("--camera-geometry", metavar="HFOV,HEIGHT,HORIZON",
                   help="take the ground points of the stored boxes again with this geometry, as run_video.py takes "
                        "it (70,1.3,0.54: the eval crop's horizon); boxes the boxes run left out stay out")
    t.add_argument("--out", help="where to write the tracks (default <boxes>/stops.jsonl)")
    args, rest = ap.parse_known_args(argv)
    if args.cmd == "boxes":
        return cmd_boxes(args, rest)
    if rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.cmd == "prep":
        return cmd_prep(args)
    return cmd_stops(args)


if __name__ == "__main__":
    raise SystemExit(main())
