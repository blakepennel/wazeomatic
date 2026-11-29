"""How well does the camera-only ego-motion estimate tell stopped, slow and moving apart? Scored on Argoverse 2.

    python tools/cache_detections.py --clips <datasets>/argoverse2/clips --clip-half 1 --out runs/cache/argo_h1.jsonl
    python tools/eval_ego_argoverse.py --cache runs/cache/argo_h1.jsonl --out runs/eval/ego_h1.json
    python tools/eval_ego_argoverse.py --cache runs/cache/argo_h1.jsonl --windows 500 --out runs/eval/ego_h1_win.json

The Traffic reports (``scene_traffic_standstill``, ``scene_traffic_heavy``) rest on ``EgoMotion``: without GPS
speed (``use_gps_speed`` is off by default on the phone) it is the only thing that says the car is not moving.
Argoverse logs carry the true pose of the car (``city_SE3_egovehicle.feather``), so each clip frame gets a true
speed: the distance travelled between 0.5 s before and 0.5 s after the frame's camera timestamp. Frame ``k`` of
``<clip>.mp4`` is the ``k``-th front-camera image of the log (``tools/fetch_argoverse_hazards.py --stage clips``),
whose file name is its timestamp. The clip is run through ``SceneAnalyzer`` with only the Traffic rules on and the
cached boxes, exactly as in the pipeline, and the first second of each clip (no history yet) is left out.
``--ego key=value,...`` passes other ``EgoMotion`` settings to compare.

Truth states use the estimate's own speed cut-offs: stationary below 0.8 m/s, slow below 6 m/s, moving above.
Speeds within 0.3 m/s of a cut-off are not scored, since 0.5 s of pose noise or a creeping start can sit either
side. The report is the confusion matrix, for the Traffic rules the share of truly stopped frames called
stationary and of moving frames called stationary, and the median score by true speed.

The clips are 15 s, too short for the rules (75 s and 150 s), so ``--windows N`` also replays the rules on windows
chained from them, N of each kind, drawn with ``--seed``: 75 s of real stops (runs of frames under 0.8 m/s), 75 s
of driving (clips whose mean true speed is above 6 m/s), and 150 s windows of slow clips (mean under 4 m/s) and
of free-flowing ones (above 6 m/s). Each window's frames, with their estimated state, vehicle count and vehicle
ahead, go into ``SceneAnalyzer._traffic`` at its last frame, with no red-light veto (a worst case), and once more
with the state the true speed gives (what GPS would give). Both are run twice: with the vehicles the clips show,
and with a vehicle ahead and three in view held on every frame, so that only the speed state decides (a stop
chained from these clips seldom has a vehicle ahead on 70 % of its frames, which the Standstill rule wants). The
windows depend only on the true speeds, so the same seed gives the same windows for every estimate.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wazeomatic.paths import datasets_root  # noqa: E402
from wazeomatic.scene import EgoMotion, SceneAnalyzer, SceneConfig  # noqa: E402
from wazeomatic.schema import Detection  # noqa: E402

STATES = ("stationary", "slow", "moving")
FRAME_GAP = 0.2             # s between the clips' frames (5 fps), also put between two chained pieces
WINDOWS = (                 # name, length (s), pool
    ("stops_75s", 75.0, "stops"),
    ("driving_75s", 75.0, "free"),
    ("slow_150s", 150.0, "slow"),
    ("free_150s", 150.0, "free"),
)


def true_speeds(log: Path, stamps: list[int]) -> list[float]:
    import pandas as pd
    p = pd.read_feather(log / "city_SE3_egovehicle.feather").sort_values("timestamp_ns")
    ts = p.timestamp_ns.to_numpy().astype(np.float64) / 1e9
    x, y = p.tx_m.to_numpy(), p.ty_m.to_numpy()
    out = []
    for s in stamps:
        t = s / 1e9
        a, b = max(ts[0], t - 0.5), min(ts[-1], t + 0.5)
        if b - a < 0.5:
            out.append(float("nan"))
            continue
        dx = np.interp(b, ts, x) - np.interp(a, ts, x)
        dy = np.interp(b, ts, y) - np.interp(a, ts, y)
        out.append(float(np.hypot(dx, dy) / (b - a)))
    return out


def speed_state(v: float, ego: EgoMotion) -> str:
    return "stationary" if v < ego.stationary_mps else "slow" if v < ego.slow_mps else "moving"


def truth_state(v: float, ego: EgoMotion, margin: float) -> str | None:
    if np.isnan(v):
        return None
    for cut in (ego.stationary_mps, ego.slow_mps):
        if abs(v - cut) < margin:
            return None
    return speed_state(v, ego)


def parse_kw(s: str | None) -> dict:
    out = {}
    for part in (s or "").split(","):
        if part.strip():
            k, v = part.split("=", 1)
            out[k.strip()] = float(v)
    return out


def chain(rng: np.random.Generator, pieces: list[list[tuple]], length: float) -> list[tuple]:
    """Random pieces joined end to end, FRAME_GAP apart, until they span ``length`` seconds."""
    out: list[tuple] = []
    while not out or out[-1][0] - out[0][0] < length:
        piece = pieces[int(rng.integers(len(pieces)))]
        start = out[-1][0] + FRAME_GAP if out else 0.0
        out += [(start + s[0] - piece[0][0],) + tuple(s[1:]) for s in piece]
    return out


def replay(sa: SceneAnalyzer, frames: list[tuple]) -> set[str]:
    """The Traffic labels the rules give at the last of ``frames`` ((t, ego state, vehicles, vehicle ahead))."""
    sa._hist.clear()
    sa._hist.extend(frames)
    sa._last_red = -1e9
    return {d.label for d in sa._traffic(frames[-1][0])}


def windows(per_clip: dict[str, list[tuple]], n: int, seed: int) -> dict:
    """Replays the Traffic rules on n chained windows of each kind (module docstring)."""
    rng = np.random.default_rng(seed)
    pools: dict[str, list[list[tuple]]] = {"stops": [], "slow": [], "free": []}
    for clip in sorted(per_clip):
        frames = per_clip[clip]
        if not frames:
            continue
        mean_v = float(np.mean([f[4] for f in frames]))
        if mean_v < 4.0:
            pools["slow"].append(frames)
        elif mean_v > 6.0:
            pools["free"].append(frames)
        run: list[tuple] = []
        for f in frames + [None]:
            if f is not None and f[4] < 0.8:
                run.append(f)
                continue
            if len(run) >= 2:
                pools["stops"].append(run)
            run = []
    sa = SceneAnalyzer(SceneConfig(enabled=("traffic",)))
    res = {}
    counts = {}
    for name, length, pool in WINDOWS:
        if not pools[pool]:
            continue
        c = {"recorded": Counter(), "held": Counter()}
        for _ in range(n):
            w = chain(rng, pools[pool], length)
            for variant, cars in (("recorded", lambda f: (f[2], f[3])), ("held", lambda f: (max(f[2], 3), True))):
                for key, state in (("", 1), ("true_", 5)):
                    got = replay(sa, [(f[0], f[state]) + cars(f) for f in w])
                    c[variant][key + "standstill"] += "scene_traffic_standstill" in got
                    c[variant][key + "heavy"] += "scene_traffic_heavy" in got
        counts[name] = c
        res[name] = {"windows": n, **{v: dict(cv) for v, cv in c.items()}}
    print(f"\nTraffic rules on chained windows ({n} of each, seed {seed}; pools: "
          + ", ".join(f"{k} {len(v)}" for k, v in pools.items()) + ")")
    for variant, title in (("recorded", "vehicles as the clips show them"),
                           ("held", "a vehicle ahead and three in view on every frame")):
        print(f"{title}:\n{'window':>12} {'standstill':>11} {'heavy':>7}   on the true speed: {'standstill':>10} "
              f"{'heavy':>6}")
        for name, c in counts.items():
            cv = c[variant]
            print(f"{name:>12} {cv['standstill']:>11} {cv['heavy']:>7}   {'':>18} {cv['true_standstill']:>10} "
                  f"{cv['true_heavy']:>6}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="jsonl from tools/cache_detections.py")
    ap.add_argument("--root", default=None, help="argoverse2 folder (default <datasets>/argoverse2)")
    ap.add_argument("--clips", default="clips", help="clip folder under the root")
    ap.add_argument("--ego", default=None, help="EgoMotion settings, e.g. textured=1,gap_power=1")
    ap.add_argument("--margin", type=float, default=0.3, help="m/s around each cut-off left unscored")
    ap.add_argument("--warmup", type=float, default=1.0, help="seconds at the start of a clip left unscored")
    ap.add_argument("--windows", type=int, default=0, help="also replay the Traffic rules on this many chained "
                                                           "windows of each kind (0: off)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the window draw")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root) if args.root else datasets_root() / "argoverse2"
    logs = {p.name[:8]: p for split in ("train", "val") for p in (root / "logs" / split).glob("*") if p.is_dir()}
    frames = defaultdict(list)
    with open(args.cache, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            frames[r["clip"]].append(r)
    ego_kw = parse_kw(args.ego)

    conf = Counter()
    per_clip = {}
    replayed: dict[str, list[tuple]] = {}
    scores = []                 # (true speed, smoothed score) of every frame after the warmup
    skipped = 0
    for clip, rows in sorted(frames.items()):
        log = logs.get(clip[:8])
        jpgs = sorted((log / "sensors" / "cameras" / "ring_front_center").glob("*.jpg")) if log else []
        cap = cv2.VideoCapture(str(root / args.clips / clip))
        if not jpgs or not cap.isOpened():
            skipped += 1
            continue
        rows.sort(key=lambda r: r["t"])
        speeds = true_speeds(log, [int(p.stem) for p in jpgs])
        sa = SceneAnalyzer(SceneConfig(enabled=("traffic",)))
        sa.ego = ego = EgoMotion(**ego_kw)
        c = Counter()
        kept = []
        k = 0
        for r in rows:
            ok, img = cap.read()
            if not ok or k >= len(speeds):
                break
            dets = [Detection(label=d[0], confidence=d[1], bbox=tuple(d[2:6])) for d in r["dets"]]
            sa.update(r["t"], img, dets)
            t, est, n_veh, ahead = sa._hist[-1]
            truth = truth_state(speeds[k], ego, args.margin)
            if truth and r["t"] >= args.warmup:
                c[(truth, est)] += 1
            if r["t"] >= args.warmup and not np.isnan(speeds[k]):
                kept.append((t, est, n_veh, ahead, speeds[k], speed_state(speeds[k], ego)))
                scores.append((speeds[k], ego.flow))
            k += 1
        cap.release()
        conf.update(c)
        per_clip[clip] = {f"{a}->{b}": n for (a, b), n in c.items()}
        replayed[clip] = kept

    print(f"{len(per_clip)} clips scored, {skipped} without a log or video")
    print(f"{'truth \\ estimate':>18} " + " ".join(f"{s:>11}" for s in STATES) + "   frames")
    summary = {}
    for a in STATES:
        n = sum(conf[(a, b)] for b in STATES)
        cells = " ".join(f"{conf[(a, b)] / n:>10.1%} " if n else f"{'-':>11}" for b in STATES)
        print(f"{a:>18} {cells}  {n}")
        summary[a] = {b: conf[(a, b)] for b in STATES}
    stop_n = sum(summary["stationary"].values())
    move_n = sum(summary["moving"].values())
    res = {
        "clips": len(per_clip), "ego": ego_kw, "confusion": summary,
        "stopped_called_stationary": summary["stationary"]["stationary"] / stop_n if stop_n else None,
        "moving_called_stationary": summary["moving"]["stationary"] / move_n if move_n else None,
        "per_clip": per_clip,
    }
    print(f"stopped frames called stationary: {res['stopped_called_stationary']}")
    print(f"moving frames called stationary: {res['moving_called_stationary']}")
    sc = np.array(scores).reshape(-1, 2)
    res["median_score_by_speed"] = {}
    for lo, hi in ((0.0, 0.8), (0.8, 3.0), (3.0, 6.0), (6.0, 10.0), (10.0, 15.0), (15.0, 40.0)):
        sel = (sc[:, 0] >= lo) & (sc[:, 0] < hi)
        if sel.any():
            res["median_score_by_speed"][f"{lo:g}-{hi:g} m/s"] = round(float(np.median(sc[sel, 1])), 4)
    print("median score by true speed: " + ", ".join(f"{k} {v}" for k, v in res["median_score_by_speed"].items()))
    if args.windows > 0:
        res["windows"] = windows(replayed, args.windows, args.seed)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
