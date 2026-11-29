"""Score the Other side rule against the Argoverse 2 3D tracks and lane maps.

    python tools/fetch_argoverse_hazards.py --stage maps
    python tools/label_vehicle_motion_argoverse.py --cache runs/cache/argo_h1.jsonl --out runs/cache/argo_h1_motion.jsonl
    python tools/eval_road_side.py --cache runs/cache/argo_h1.jsonl --motion runs/cache/argo_h1_motion.jsonl \
        --out runs/eval/road_side_h1.json

Truth per detector box (``tools/label_vehicle_motion_argoverse.py``): its ground speed, whether its centre lies
in a lane segment of the log's vector map (``in_lane``), and which way the nearest lane runs against ours
(``side``: ``ours``, ``other``, ``cross``).

For every vehicle box 8-60 m ahead with a lane ``ours`` or ``other``, the share each rule gets right: the old one
(the whole box in the left 22 % of the frame) and the ground-point offset to the left of the camera beyond a
distance. The Car on shoulder part of this tool went with that rule (docs/waze-coverage.md, Car on shoulder).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wazeomatic.scene import SceneAnalyzer, SceneConfig  # noqa: E402

GEOMETRY = (47.2, 1.44, 0.53)       # Argoverse 2 front camera in the clip crop: hfov, mount height, horizon


def key(t: float, bbox) -> tuple:
    return round(t, 1), tuple(round(v, 4) for v in bbox)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    frames = defaultdict(list)
    with open(args.cache, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            frames[r["clip"]].append(r)
    truth = defaultdict(dict)
    with open(args.motion, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            truth[r["clip"]][key(r["t"], r["bbox"])] = r
    clips = sorted(c for c in frames if c in truth)
    if args.max_clips:
        clips = clips[: args.max_clips]

    scene = SceneAnalyzer(SceneConfig(hfov_deg=GEOMETRY[0], cam_height_m=GEOMETRY[1], horizon_y=GEOMETRY[2],
                                      police_stopped_only=False))
    rules = {"old: box in the left 22 %": lambda b, g: b[0] + b[2] / 2 < 0.22}
    for m in (3.0, 4.0, 5.0, 6.0, 8.0):
        rules[f"ground point {m:g} m or more to the left"] = lambda b, g, m=m: g is not None and -g[1] >= m
    side_counts = {k: Counter() for k in rules}
    for clip in clips:
        for lab in truth[clip].values():
            if lab.get("side") not in ("ours", "other"):
                continue
            b = lab["bbox"]
            g = scene.ground_point(b, 1280 / 1098)
            if g is None or not 8 <= g[0] <= 60:
                continue
            for name, rule in rules.items():
                said = rule(b, g)
                side_counts[name][(lab["side"], said)] += 1
    result = {"other_side": {}}
    print("Other side (vehicle boxes 8-60 m ahead, truth from the lane map):")
    for name, c in side_counts.items():
        tp, fp = c[("other", True)], c[("ours", True)]
        fn = c[("other", False)]
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        result["other_side"][name] = {"precision": round(prec, 3), "recall": round(rec, 3), "tp": tp, "fp": fp, "fn": fn}
        print(f"  {name:40s} precision {prec:.2f} recall {rec:.2f} (other side called {tp}, ours called other {fp})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
