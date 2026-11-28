"""Frame-level false detections by light and weather: night, dusk, rain, snow and fog against daylight.

    python tools/eval_conditions.py --out runs/eval/conditions.json
    python tools/eval_conditions.py --out runs/eval/conditions.json --sheets runs/eval/conditions_sheets

BDD100K (US dashcams) gives one frame per drive with a time-of-day and a weather label, and no video, so this
is a frame-level measurement, not an event-level one: it says how often a single frame holds a detection that
would count as a hit towards a report, not how often a report goes out (that needs 3 hits in 10 frames and
survives the cooldowns). Night and daytime frames come from the same cameras and the same cities, so the
ratio between conditions is the part to read.

Each frame goes through the detectors the way the pipeline runs them (hazard model with its zoom pass, the COCO
model, the vehicle classifier on the four largest vehicles) and then through a fresh ``ReportManager`` with
one-frame persistence (``min_hits`` 1, ``window`` 1, no cooldowns), so that exactly the per-detection rules
of the shipped report manager apply: the 0.40 confidence bar and the per-label floors, the 10 % hood zone (a
still gives the learnt hood zone nothing to learn from), the livery, pet and on-the-road checks. A hazard type
"fires" on a frame when one of its detections gets through. BDD100K labels no cones, potholes or debris, and
some frames do show a real work zone, so a firing is not known to be false; ``--sheets`` writes a crop of
every firing per condition and type so they can be checked by eye. The weather classifier's single-frame
rule rates (fog above 0.70, rain above 0.65) are recorded for every frame too, and so is the light level
(``light_guard.light_level``) of four regions: the light guard's (the upper part of the picture), the road
ahead, the whole frame and a middle band. ``guard_dark_rate`` is the share of frames whose guard level is
under ``dark_below`` (a still has no history, so the smoothing and the hysteresis do not apply), and
``fires_with_guard`` counts the firings left once the guard's types are dropped on those frames.

Conditions. The weather classifier and the vehicle classifier were trained on the BDD frames where
md5(stem) >= 0.15 (``build_scene_sets.py``, ``build_vehicle_crops.py``); the hazard and COCO models never saw
BDD100K. Clear and snowy frames are taken only from the held-out rest. Rain is taken from every frame, so
that each rain condition has 1,000 of them, and fog (143 frames in all) too; the two classifiers run only
on the held-out ones, so the police and weather-rule rates are over ``classified_frames``, the camera hazard
rates over ``frames``. "clear" is BDD's clear, partly cloudy and overcast. DAWN (web pictures of roads in fog
and rain, evaluation only, classified in full) has no clear pictures to compare with.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wazeomatic.build import (DEFAULT_VEHICLE_MODEL, DEFAULT_WEATHER_MODEL, DetectorSpec,  # noqa: E402
                              add_detector_args, build_detectors)
from wazeomatic.light_guard import LightGuardConfig, light_level  # noqa: E402
from wazeomatic.paths import datasets_root  # noqa: E402
from wazeomatic.report_manager import ReportConfig, ReportManager  # noqa: E402
from wazeomatic.schema import load_class_to_hazard  # noqa: E402

CLEAR = {"clear", "partly cloudy", "overcast"}
# condition -> (time of day labels, weather labels, frames at most, held-out frames only)
BDD_CONDITIONS = {
    "day_clear": ({"daytime"}, CLEAR, 1000, True),
    "dusk_clear": ({"dawn/dusk"}, CLEAR, 1000, True),
    "night_clear": ({"night"}, CLEAR, 1000, True),
    "day_rain": ({"daytime"}, {"rainy"}, 1000, False),
    "night_rain": ({"night"}, {"rainy"}, 1000, False),
    "day_snow": ({"daytime"}, {"snowy"}, 300, True),
    "night_snow": ({"night"}, {"snowy"}, 300, True),
    "fog": ({"daytime", "dawn/dusk", "night"}, {"foggy"}, 1000, False),
}
DAWN_CONDITIONS = {"dawn_fog": "fog", "dawn_rain": "rain"}
WEATHER_RULES = {"fog": ("fog", 0.70), "rain": ("rain", 0.65)}
CLASSIFIER_TYPES = {"POLICE"}           # hazard types only the vehicle classifier produces
# light-level variants recorded per frame: the guard's region (the upper part), the road ahead, the whole frame
# and a middle band
LEVEL_REGIONS = {"upper": LightGuardConfig.region, "road": (0.20, 0.55, 0.80, 0.85), "frame": (0.0, 0.0, 1.0, 1.0),
                 "middle": (0.0, 0.35, 1.0, 0.65)}
IMG_EXT = (".jpg", ".jpeg", ".png")


def held_out(stem: str, frac: float = 0.15) -> bool:
    return int(hashlib.md5(stem.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def bdd_labels(root: Path, name: str) -> dict[str, tuple[Path, str]]:
    out = {}
    base = root / name / "data" / "images"
    for split in ("train", "val"):
        if not (base / split).exists():
            continue
        for shard in os.scandir(base / split):
            meta = Path(shard.path) / "metadata.jsonl"
            if not meta.exists():
                continue
            for ln in meta.read_text(encoding="utf-8").splitlines():
                r = json.loads(ln)
                out[r["file_name"]] = (Path(shard.path) / r["file_name"], r.get("label", ""))
    return out


def pick_frames(root: Path, per_condition: float, seed: int) -> dict[str, list[Path]]:
    period = bdd_labels(root, "bdd100k_period")
    weather = bdd_labels(root, "bdd100k_weather")
    rng = random.Random(seed)
    picked: dict[str, list[Path]] = {}
    for cond, (times, wx, cap, only_held_out) in BDD_CONDITIONS.items():
        rows = []
        for fn, (path, w) in sorted(weather.items()):
            t = period.get(fn, (None, ""))[1]
            if t in times and w in wx and (not only_held_out or held_out(Path(fn).stem)):
                rows.append(path)
        rng.shuffle(rows)
        picked[cond] = rows[: int(cap * per_condition)]
    for cond, folder in DAWN_CONDITIONS.items():
        rows = []
        base = root / "dawn" / folder
        for sub in os.scandir(base) if base.exists() else ():
            if sub.is_dir():
                rows += sorted(Path(e.path) for e in os.scandir(sub.path) if e.name.lower().endswith(IMG_EXT))
        picked[cond] = rows
    return picked


def one_frame_config(class_to_hazard: dict[str, str]) -> ReportConfig:
    """The shipped per-detection rules with one-frame persistence and no cooldowns."""
    return ReportConfig(window=1, min_hits=1, min_hits_by_hazard={}, cooldown_s=0.0, cooldown_by_hazard={},
                        global_cooldown_s=0.0, class_to_hazard=class_to_hazard)


def write_sheet(path: Path, crops: list[tuple[np.ndarray, str]], cols: int = 6, size: int = 200) -> None:
    tiles = []
    for img, text in crops:
        t = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, size - 18), (size, size), (0, 0, 0), -1)
        cv2.putText(t, text[:30], (3, size - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros((size, size, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))


def context_crop(img: np.ndarray, bbox, grow: float = 3.0, min_px: int = 96) -> np.ndarray:
    """A square around the box (``grow`` times its larger side, at least ``min_px``), box drawn in."""
    h, w = img.shape[:2]
    cx, cy, bw, bh = bbox[0] * w, bbox[1] * h, bbox[2] * w, bbox[3] * h
    side = max(min_px, grow * max(bw, bh))
    x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x2, y2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    out = img[y1:y2, x1:x2].copy()
    cv2.rectangle(out, (int(cx - bw / 2) - x1, int(cy - bh / 2) - y1), (int(cx + bw / 2) - x1, int(cy + bh / 2) - y1),
                  (0, 0, 255), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_detector_args(ap)
    ap.add_argument("--vehicle-model", default=str(DEFAULT_VEHICLE_MODEL))
    ap.add_argument("--weather-model", default=str(DEFAULT_WEATHER_MODEL))
    ap.add_argument("--datasets")
    ap.add_argument("--scale", type=float, default=1.0, help="fraction of each condition's frame cap to run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", help="comma list of conditions to run")
    ap.add_argument("--out", required=True, help="write the JSON result here")
    ap.add_argument("--sheets", help="folder for crops of every firing, one sheet per condition and type")
    args = ap.parse_args()
    if args.zoom_crop is None and not args.no_zoom:
        args.zoom_crop = "0.25,0.35,0.75,0.75"          # the pipeline's default, as in run_video.py
    spec = DetectorSpec.from_args(args)
    detectors = build_detectors(spec)
    from wazeomatic.classifiers import SceneClassifier, VehicleClassifier

    vehicle = VehicleClassifier([args.vehicle_model]) if Path(args.vehicle_model).exists() else None
    weather = SceneClassifier(args.weather_model, every_s=0.0, threads=2) if Path(args.weather_model).exists() else None
    print(f"[info] {spec.describe()} vehicle={vehicle is not None} weather={weather is not None}", file=sys.stderr)
    class_to_hazard = load_class_to_hazard()
    root = Path(args.datasets) if args.datasets else datasets_root()
    picked = pick_frames(root, args.scale, args.seed)
    if args.only:
        keep = {c.strip() for c in args.only.split(",")}
        picked = {k: v for k, v in picked.items() if k in keep}

    rows: list[dict] = []
    sheets: dict[tuple[str, str], list] = defaultdict(list)
    t0 = time.time()
    for cond, paths in picked.items():
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            # the two classifiers only on frames they were not trained on
            classify = cond in DAWN_CONDITIONS or held_out(p.stem)
            dets = []
            for d in detectors:
                dets.extend(d(img))
            if vehicle is not None and classify:
                dets.extend(vehicle(img, dets))
            rm = ReportManager(one_frame_config(class_to_hazard), clock=lambda: 0.0)
            fires = {}
            for ev in rm.update(dets):
                fires[ev.hazard_type] = {"label": ev.label, "conf": round(ev.confidence, 3),
                                         "bbox": [round(v, 4) for v in ev.bbox]}
                if args.sheets and len(sheets[(cond, ev.hazard_type)]) < 120:
                    sheets[(cond, ev.hazard_type)].append(
                        (context_crop(img, ev.bbox), f"{ev.label} {ev.confidence:.2f} {p.stem[:12]}"))
            row = {"cond": cond, "file": p.name, "fires": fires, "classified": classify,
                   "level": {k: round(light_level(img, r), 1) for k, r in LEVEL_REGIONS.items()}}
            if weather is not None and classify:
                # one second apart on a clock that never goes back, so every frame is classified
                w = weather(img, float(len(rows)))
                row["weather"] = {k: round(v, 3) for k, v in (w or {}).items()}
            rows.append(row)
        print(f"[{cond}] {len(paths)} frames, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)

    guard = LightGuardConfig()
    summary: dict = {"model": spec.describe(),
                     "guard": {"region": guard.region, "dark_below": guard.dark_below,
                               "dark_hazards": list(guard.dark_hazards)},
                     "conditions": {}}
    for cond in picked:
        rs = [r for r in rows if r["cond"] == cond]
        n = max(1, len(rs))
        nc = max(1, sum(1 for r in rs if r["classified"]))
        fired = Counter(t for r in rs for t in r["fires"])
        dark = [r["level"]["upper"] < guard.dark_below for r in rs]
        kept = Counter(t for r, dk in zip(rs, dark) for t in r["fires"] if not (dk and t in guard.dark_hazards))

        def pct(region: str) -> list[float]:
            lv = np.array([r["level"][region] for r in rs]) if rs else np.zeros(1)
            return [round(float(np.percentile(lv, q)), 1) for q in (10, 50, 90)]

        s = {"frames": len(rs),
             "classified_frames": sum(1 for r in rs if r["classified"]),
             "fires": dict(sorted(fired.items())),
             "fire_rate": {t: round(c / (nc if t in CLASSIFIER_TYPES else n), 4) for t, c in sorted(fired.items())},
             "any_camera_hazard_rate": round(sum(1 for r in rs if any(
                 t.startswith("HAZARD_ON_ROAD") for t in r["fires"])) / n, 4),
             "guard_level_p10_p50_p90": pct("upper"),
             "road_level_p10_p50_p90": pct("road"),
             "guard_dark_rate": round(sum(dark) / n, 4),
             "fires_with_guard": dict(sorted(kept.items()))}
        if weather is not None:
            s["weather_rule_rate"] = {k: round(sum(1 for r in rs if r.get("weather", {}).get(lab, 0.0) > thr) / nc, 4)
                                      for k, (lab, thr) in WEATHER_RULES.items()}
        summary["conditions"][cond] = s
        print(cond, json.dumps(s), flush=True)
    summary["rows"] = rows
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if args.sheets:
        for (cond, hz), crops in sheets.items():
            for k in range(0, len(crops), 48):
                write_sheet(Path(args.sheets) / f"{cond}_{hz}_{k // 48}.jpg", crops[k:k + 48])


if __name__ == "__main__":
    main()
