"""How well does the camera-only ego-motion estimate tell stopped, slow and moving apart? Scored on UK dashcam drives.

    python tools/eval_ego_dashcam.py --out runs/eval/ego_uk.json
    python tools/eval_ego_dashcam.py --out runs/eval/ego_uk_textured.json --ego textured=1 --steps 3,5,9,15

The UK Road DashCam clips (``<datasets>/dashcam_uk``, Nextbase 4K at 30 fps, three minutes each) carry the car's GPS:
one NMEA ``$GPRMC`` sentence every 0.1 s in a subtitle track of the MP4, whose speed the camera also burns into the
strip at the bottom of the picture (in mph). The sentences are found by scanning the file's bytes, and a frame at
video time ``t`` gets the speed of the sentence stamped ``t`` seconds after the clip's first one (the track's packets
are 0.1 s apart from the first frame on). The alignment check is the packet times: on clips 006, 009, 050 and 056
each subtitle packet's time and its sentence's time differ by at most 0.06 s. The burned-in strip is not: it
trails the sentences by about 1 s (on clip 009, braking, it reads 37 mph at 36 s where the track gives 33.3 and
reaches the track's speed a second later). At a steady speed the two agree within about 1 mph by eye (104
readings on five clips).

A first pass decodes each clip once and stores, for every frame of a 10 fps stream (every 3rd frame) and a 6 fps
stream (every 5th): the 80 x 45 grey ``EgoMotion`` works on and the COCO model's vehicle and person boxes (shipped
detector settings, hazard model off), in ``--cache``. Scoring then replays ``EgoMotion`` over the cache in seconds;
``--ego key=value,...`` passes other constructor settings to compare. ``--steps`` picks the streams scored: any
multiple of 3 or 5 can be made from the cached frames (9 and 15 give 3.3 and 2 fps, a phone that falls behind).

Truth states use the estimate's own speed cut-offs: stationary below 0.8 m/s, slow below 6 m/s, moving above. Not
scored: speeds within 0.3 m/s of a cut-off, frames within 2 s of a change of the true state (the GPS reads a start
late: the receiver holds 0 m/s for a second or more after the image starts to move), void fixes and the first
second of a clip. The report is the confusion matrix per clip type and frame rate, and how often a moving car is
called stationary.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wazeomatic.paths import datasets_root  # noqa: E402
from wazeomatic.scene import EMERGENCY_LABELS, VEHICLE_LABELS, EgoMotion  # noqa: E402
from wazeomatic.schema import Detection  # noqa: E402

STATES = ("stationary", "slow", "moving")
MASKED = VEHICLE_LABELS + EMERGENCY_LABELS + ("person",)
STEPS = (3, 5)                 # every 3rd and every 5th frame of 29.97 fps: about 10 and 6 fps
# clip type -> clips of the UK Road DashCam set (the GPS speed profile of each, from its own track)
CLIPS = {
    # standing in queues and at lights for most of the clip
    "stops": ["241221_105240_050", "241220_151147_038", "250222_090716_029", "241221_143119_078",
              "241220_140810_025"],
    # town traffic: mostly under 6 m/s with stops
    "city": ["241221_110739_053", "241221_111039_054", "241220_135604_023", "241221_141618_073",
             "241221_103439_044", "241220_134404_019"],
    # open roads at 14-23 m/s (30-50 mph); 006 is assets/videos/uk_dashcam_006_1080p.mp4
    "rural": ["241220_130501_006", "241220_131402_009", "250222_080729_006", "250222_161619_034",
              "250222_083609_017", "241220_125301_002"],
    # dual carriageways at 25-31 m/s (55-70 mph)
    "fast": ["241221_111640_056", "241221_111940_057", "241221_140418_069", "241221_141018_071",
             "241220_132903_014"],
}
KNOT = 0.514444
RMC = re.compile(rb"\$G[PN]RMC,(\d{6}(?:\.\d+)?),([AV]),[^,*]*,[NS]?,[^,*]*,[EW]?,([0-9.]*),")


def read_track(path: Path, chunk: int = 64 << 20) -> np.ndarray:
    """(t, m/s) of the clip's $GPRMC sentences, t in seconds from the first one; void fixes are nan. Only the
    time, the fix flag and the speed are read. The 10 Hz track comes first in the file; the end of the file holds
    other logs (a 1 Hz copy, older fixes), so the scan stops at the first step back in time."""
    rows, pos = [], -1
    tail, base = b"", 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            data = tail + buf
            for m in RMC.finditer(data):
                if base + m.start() <= pos:          # seen in the previous chunk's tail
                    continue
                pos = base + m.start()
                hms = m.group(1)
                s = int(hms[0:2]) * 3600 + int(hms[2:4]) * 60 + float(hms[4:])
                v = float(m.group(3)) * KNOT if m.group(2) == b"A" and m.group(3) else float("nan")
                rows.append((s, v))
            base += len(data) - min(len(data), 160)
            tail = data[-160:]
    out = []
    for s, v in rows:
        if out:
            d = s - out[-1][0]
            if d < -43000:                       # past midnight
                s, d = s + 86400, d + 86400
            if d < -1.0 or d > 60.0:             # another log after the track
                break
            if d <= 0:                           # a repeated sentence
                continue
        out.append((s, v))
    if not out:
        return np.zeros((0, 2))
    a = np.array(out, float)
    a[:, 0] -= a[0, 0]
    return a


def speed_at(track: np.ndarray, t: float, gap: float = 0.3) -> float:
    """The track's speed at t (linear between fixes); nan without a valid fix within ``gap`` seconds."""
    i = int(np.searchsorted(track[:, 0], t))
    lo, hi = max(0, i - 1), min(len(track) - 1, i)
    a, b = track[lo], track[hi]
    if np.isnan(a[1]) or np.isnan(b[1]) or t - a[0] > gap or b[0] - t > gap:
        return float("nan")
    return float(a[1] if b[0] == a[0] else a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0]))


def build_cache(clip: Path, out: Path, det) -> None:
    """Decode the clip once; store the frames of both streams (grey, boxes) for replaying the estimate."""
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {clip}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idxs, greys, boxes, offs = [], [], [], [0]
    k = 0
    while cap.grab():
        if any(k % s == 0 for s in STEPS):
            ok, img = cap.retrieve()
            if not ok:
                break
            idxs.append(k)
            greys.append(EgoMotion.grey_small(img))
            for d in (d for dd in det for d in dd(img)):
                if d.label in MASKED:
                    boxes.append([MASKED.index(d.label), float(d.confidence), *map(float, d.bbox)])
            offs.append(len(boxes))
        k += 1
    cap.release()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, fps=fps, idx=np.array(idxs), grey=np.array(greys, np.float32),
             boxes=np.array(boxes, np.float32).reshape(-1, 6), offs=np.array(offs))


def frames(cache, step: int):
    """(t, grey, detections) of the stream that takes every ``step``-th frame."""
    fps = float(cache["fps"])
    idx, grey, boxes, offs = cache["idx"], cache["grey"], cache["boxes"], cache["offs"]
    for i in np.flatnonzero(idx % step == 0):
        dets = [Detection(label=MASKED[int(b[0])], confidence=float(b[1]), bbox=tuple(float(v) for v in b[2:6]))
                for b in boxes[offs[i]:offs[i + 1]]]
        yield idx[i] / fps, grey[i], dets


def truth_state(v: float, ego: EgoMotion, margin: float):
    if np.isnan(v) or any(abs(v - c) < margin for c in (ego.stationary_mps, ego.slow_mps)):
        return None
    return "stationary" if v < ego.stationary_mps else "slow" if v < ego.slow_mps else "moving"


def settled(track: np.ndarray, t: float, state: str, ego: EgoMotion, settle: float) -> bool:
    """True when every fix within ``settle`` seconds of t has the same state as t."""
    sel = track[(track[:, 0] >= t - settle) & (track[:, 0] <= t + settle)]
    v = sel[:, 1]
    if np.isnan(v).any():
        return False
    st = np.where(v < ego.stationary_mps, 0, np.where(v < ego.slow_mps, 1, 2))
    return bool((st == STATES.index(state)).all())


def score_clip(cache, track: np.ndarray, step: int, ego_kw: dict, args) -> tuple[Counter, list]:
    ego = EgoMotion(**ego_kw)
    c, rows = Counter(), []
    for t, grey, dets in frames(cache, step):
        ego.update(t, grey, dets)
        v = speed_at(track, t)
        truth = truth_state(v, ego, args.margin)
        est = ego.state(t)
        rows.append((round(t, 2), None if np.isnan(v) else round(v, 2), round(ego.flow, 3), est))
        if truth and t >= args.warmup and settled(track, t, truth, ego, args.settle):
            c[(truth, est)] += 1
    return c, rows


def table(conf: Counter) -> tuple[str, dict]:
    lines = [f"{'truth \\ estimate':>18} " + " ".join(f"{s:>11}" for s in STATES) + "   frames"]
    summary = {}
    for a in STATES:
        n = sum(conf[(a, b)] for b in STATES)
        cells = " ".join(f"{conf[(a, b)] / n:>10.1%} " if n else f"{'-':>11}" for b in STATES)
        lines.append(f"{a:>18} {cells}  {n}")
        summary[a] = {b: conf[(a, b)] for b in STATES}
    return "\n".join(lines), summary


def parse_kw(s: str | None) -> dict:
    out = {}
    for part in (s or "").split(","):
        if part.strip():
            k, v = part.split("=", 1)
            out[k.strip()] = float(v)
    return out


def main() -> None:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="folder of the *_FH.MP4 clips (default <datasets>/dashcam_uk)")
    ap.add_argument("--clips", default=None, help="comma list of clip names (default: the built-in list by type)")
    ap.add_argument("--cache", default="runs/cache/ego_uk", help="folder for the decoded frames and boxes")
    ap.add_argument("--build-only", action="store_true", help="fill the cache and stop")
    ap.add_argument("--ego", default=None, help="EgoMotion settings, e.g. textured=1,gap_power=1")
    ap.add_argument("--steps", default="3,5", help="frame steps to score, each a multiple of 3 or 5 (default 3,5)")
    ap.add_argument("--margin", type=float, default=0.3, help="m/s around each cut-off left unscored")
    ap.add_argument("--settle", type=float, default=2.0, help="seconds around a change of true state left unscored")
    ap.add_argument("--warmup", type=float, default=1.0, help="seconds at the start of a clip left unscored")
    ap.add_argument("--trace", default=None, help="write per-frame time, true speed, score and state here (jsonl)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)

    root = Path(args.root) if args.root else datasets_root() / "dashcam_uk"
    kinds = {c: k for k, cs in CLIPS.items() for c in cs}
    names = [c.strip() for c in args.clips.split(",")] if args.clips else list(kinds)
    det = None
    caches, tracks = {}, {}
    for name in names:
        src = root / f"{name}_FH.MP4"
        cpath = Path(args.cache) / f"{name}.npz"
        if not cpath.exists():
            if not src.exists():
                print(f"[skip] {src} not found", file=sys.stderr)
                continue
            if det is None:
                from wazeomatic.build import DetectorSpec, add_detector_args, build_detectors
                dap = argparse.ArgumentParser()
                add_detector_args(dap)
                det = build_detectors(DetectorSpec.from_args(dap.parse_args(["--no-hazard"] + extra)))
            build_cache(src, cpath, det)
            print(f"{name}: cached", flush=True)
        tpath = Path(args.cache) / f"{name}.speed.npy"
        if not tpath.exists():
            np.save(tpath, read_track(src))
        caches[name], tracks[name] = cpath, np.load(tpath)
    if args.build_only:
        return

    ego_kw = parse_kw(args.ego)
    steps = [int(x) for x in args.steps.split(",")]
    if any(k % 3 and k % 5 for k in steps):
        ap.error("--steps: the cache holds every 3rd and every 5th frame only")
    res = {"ego": ego_kw, "per_clip": {}, "types": {}}
    totals = {}
    trace = open(args.trace, "w", encoding="utf-8") if args.trace else None
    for name, cpath in caches.items():
        cache = np.load(cpath)
        kind = kinds.get(name, "other")
        for step in steps:
            c, rows = score_clip(cache, tracks[name], step, ego_kw, args)
            totals.setdefault((kind, step), Counter()).update(c)
            totals.setdefault(("all", step), Counter()).update(c)
            res["per_clip"][f"{name}@{step}"] = {f"{a}->{b}": n for (a, b), n in c.items()}
            if trace:
                trace.write(json.dumps({"clip": name, "step": step, "rows": rows}) + "\n")
    if trace:
        trace.close()
    for (kind, step), conf in sorted(totals.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        text, summary = table(conf)
        moving = sum(summary["moving"].values())
        slow = sum(summary["slow"].values())
        stop = sum(summary["stationary"].values())
        key = f"{kind}@{30 // step}fps"
        res["types"][key] = {
            "confusion": summary,
            "stopped_called_stationary": summary["stationary"]["stationary"] / stop if stop else None,
            "slow_called_stationary": summary["slow"]["stationary"] / slow if slow else None,
            "moving_called_stationary": summary["moving"]["stationary"] / moving if moving else None,
        }
        print(f"\n{kind}, step {step} (~{30 // step} fps)\n{text}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
