"""The light guard alone over video clips: how long each clip is dark, how often the state changes, how close
the smoothed level came to the thresholds.

    python tools/eval_light_guard.py --out runs/eval/light_clips.json assets/videos/dashcam_daylight_720p.mp4 \
        <datasets>/argoverse2/clips <datasets>/commons_videos/videos_of_police_vehicles

No model runs. Each clip is decoded at ``--fps`` frames a second (10, about what the pipeline infers at) and
fed with its frame times to a fresh ``LightGuard`` with the shipped defaults. Per clip:

* ``dark_frames`` of ``frames``, and ``changes``, the state changes after the first frame;
* ``first_level``, the first frame's level, which sets the state at once;
* ``held_low``, the lowest smoothed level that stood for a full ``hold_s`` (after the first frame the state
  turns dark only if this is under ``dark_below``), and ``held_high``, the highest one (it turns light again
  only if this is over ``light_above``).

A folder is read one level deep. A clip whose file name and size were already seen (the same Argoverse clip
in two folders) is skipped. The totals are per folder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wazeomatic.light_guard import LightGuard, light_level  # noqa: E402

VIDEO_EXT = (".mp4", ".webm", ".ogv", ".ogg", ".mkv", ".avi", ".mov")


def clip_paths(paths):
    for p in paths:
        if os.path.isdir(p):
            for e in sorted(os.scandir(p), key=lambda e: e.name):
                if e.is_file() and e.name.lower().endswith(VIDEO_EXT):
                    yield e.path
        else:
            yield p


def run_clip(path: str, fps_out: float) -> dict:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / fps_out)))
    g = LightGuard()
    hold = g.cfg.hold_s
    i = n = dark = 0
    first = None
    win: deque = deque()            # (ts, smoothed level): the newest entry at least hold_s old and all after it
    held_low, held_high = float("inf"), float("-inf")
    while cap.grab():
        if i % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            ts = i / fps
            raw = light_level(img, g.cfg.region, g.cfg.grid)
            first = raw if first is None else first
            dark += g.update_level(ts, raw)
            win.append((ts, g.level))
            while len(win) > 1 and ts - win[1][0] >= hold - 1e-6:
                win.popleft()
            if ts - win[0][0] >= hold - 1e-6:
                levels = [v for _, v in win]
                held_low = min(held_low, max(levels))
                held_high = max(held_high, min(levels))
            n += 1
        i += 1
    cap.release()
    return {"frames": n, "seconds": round(i / fps, 1), "dark_frames": dark, "changes": g.changes,
            "first_level": round(first, 1) if first is not None else None,
            "held_low": round(held_low, 1) if n and held_low < float("inf") else None,
            "held_high": round(held_high, 1) if n and held_high > float("-inf") else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="video files or folders of them")
    ap.add_argument("--out", type=Path, required=True, help="JSON with one entry per clip and the folder totals")
    ap.add_argument("--fps", type=float, default=10.0, help="frames a second fed to the guard")
    args = ap.parse_args(argv)

    t0 = time.time()
    seen = set()
    clips: dict[str, dict] = {}
    for path in clip_paths(args.paths):
        key = (os.path.basename(path), os.path.getsize(path))
        if key in seen:
            continue
        seen.add(key)
        name = os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path)
        clips[name] = run_clip(path, args.fps)
    folders: dict[str, dict] = {}
    for name, r in clips.items():
        f = folders.setdefault(name.split("/")[0], {"clips": 0, "minutes": 0.0, "frames": 0, "dark_frames": 0,
                                                     "changes": 0, "dark_clips": 0})
        f["clips"] += 1
        f["minutes"] += r["seconds"] / 60
        f["frames"] += r["frames"]
        f["dark_frames"] += r["dark_frames"]
        f["changes"] += r["changes"]
        f["dark_clips"] += r["dark_frames"] > 0
    for f in folders.values():
        f["minutes"] = round(f["minutes"], 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"folders": folders, "clips": clips}, indent=1), encoding="utf-8")
    for name, f in folders.items():
        print(name, json.dumps(f))
    for name, r in clips.items():
        if r["dark_frames"] or r["changes"]:
            print(" ", name, json.dumps(r))
    print(f"{len(clips)} clips in {time.time() - t0:.0f} s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
