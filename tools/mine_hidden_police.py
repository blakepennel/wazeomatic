"""Find and cut real police crops for a study of partly hidden police cars.

    python tools/mine_hidden_police.py survey
    python tools/mine_hidden_police.py scan --kinds roadwork argo_heldout argo_trained bdd_mined commons_video
    python tools/mine_hidden_police.py scan --kinds commons_photo
    python tools/mine_hidden_police.py cut --v8-crops <the vehicle_crops build v8 was trained on>

The vehicle classifier was trained on whole cars, and its only test on partly hidden ones covers crops
synthetically (docs/waze-coverage.md, "Partly hidden police"). This tool collects the real police vehicles on
hand and crops them the way the app does: the COCO detector's car / truck / bus box, grown 12 % a side and
letterboxed (``square_crop``). It keeps the weak and partly covered ones. The detector runs below the app's
threshold, every vehicle box is classified (not only the four largest), and the frames around each police track
are searched for boxes of the same car that the classifier does not call police.

Sources (``--kinds``):

  roadwork       ROADWork images with a 'Police Vehicle' box (ODC-By 1.0); each box has an 'occluded' flag
  argo_heldout   the held-out Argoverse 2 police logs (configs/police_truth_argoverse.txt), 20 Hz, every 2nd frame
  argo_trained   the Argoverse 2 clips v8 learned police from (its mt_ and mn_av_ crops), 5 Hz
  commons_video  Wikimedia Commons videos of police and other emergency vehicles, about 10 frames a second
  commons_photo  Wikimedia Commons photos of police cars, and police-looking cars in the ambulance and fire photos
  bdd_mined      BDD100K frames with a police car confirmed by hand (mined_vehicles/police/bdd_*)

``scan`` writes ``<out>/scan/<kind>.jsonl``, one line per frame or photo with every COCO box and the
classifier's probabilities for each vehicle box. It also writes ``<kind>.meta.json`` with the sources, licences,
authors (without e-mail addresses) and truth. ``cut`` links the video boxes into tracks and keeps the police
tracks: two frames at ``--track-score``, or a box of the truth. It extends each track to nearby boxes of the same
car, picks a few spaced frames per track and the police boxes of the photos. It writes ``crops/`` (the app's crop,
192 px), ``tiles/`` (224 px with context), ``index.csv`` and 4 x 4 contact sheets ``shard<N>/sheet_NNN.png``
with ``shard<N>/sheets.csv``. A source photo, clip, ROADWork video or Commons author stays in one shard. Each row
says whether its source is in the crops v8 was trained on (``--v8-crops``), so a test split can leave those out.

index.csv, the less obvious columns:

  box_source     coco (the detector's box), coco_partial (a detector box over part of an annotated car) or
                 truth (the annotated box; the detector found nothing there)
  app_candidate  1 when the app itself would classify this box (0.35, 28 px, the four largest)
  p_*            v8's probabilities for the crop
  track_role     best, core, extension (a box of the same car in the frames around the police track, where v8
                 mostly misses it), annotated, subject (a photo's largest box) or other_box
  pick           why a video frame was picked: best, extension, hinted, low or spread
  cover_front    share of the box covered by boxes nearer the camera (their bottom edge lower in the frame)
  edge_cut       the frame edges the box touches (L, R, T, B)
  truth          annotated (ROADWork, with its own truth_occluded flag), confirmed (a box of hand truth), clip (a
                 log known to show police), possible, or category (the Commons category in truth_note)
  v8_split       the v8 splits that hold the source: train, val, train+val or none; in_v8_train is 1 when train
                 does, and v8_match says how close: same_box, same_frame, same_photo or same_clip
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wazeomatic.classifiers import square_crop  # noqa: E402
from wazeomatic.detector import MAX_DET, MAX_PER_CLASS  # noqa: E402
from wazeomatic.paths import datasets_root  # noqa: E402

KINDS = ("roadwork", "argo_heldout", "argo_trained", "commons_video", "commons_photo", "bdd_mined")
KIND_TAG = {"roadwork": "rw", "argo_heldout": "ah", "argo_trained": "at", "commons_video": "cv",
            "commons_photo": "cp", "bdd_mined": "bd"}
VIDEO_KINDS = ("argo_heldout", "argo_trained", "commons_video")
VEHICLES = ("car", "truck", "bus")
# the app's second stage (VehicleClassifier): car / truck / bus boxes at 0.35 or more, 28 px or more on the short
# side, the four largest, each grown 12 % a side
APP_CONF, APP_MIN_PX, APP_CROPS, PAD = 0.35, 28, 4, 0.12
OTHER_CONF = 0.30            # non-vehicle boxes kept in the scan (people, bikes, poles: what covers a car)
CROP_PX, TILE_PX, TILE_CTX = 192, 224, 0.30
SCORE_BINS = (0.0, 0.10, 0.50, 0.85, 1.0001)
SAME_CAR = 0.8               # two annotated boxes overlapping this much are one car (parked rows reach 0.66)
VIDEO_EXT = {".mp4", ".webm", ".ogv", ".ogg", ".mov", ".mkv"}
LICENCE = {"roadwork": "ODC-By 1.0 (ROADWork)", "argo": "CC BY-NC-SA 4.0 (Argoverse 2)",
           "bdd": "BDD100K licence, non-commercial"}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
EMAIL_AT = re.compile(r"[\w.+-]+\s*[\(\[\{]\s*at\s*[\)\]\}]\s*[\w-]+(?:\s*(?:\.|[\(\[\{]\s*dot\s*[\)\]\}])\s*[\w-]+)+",
                      re.I)
INDEX_COLS = [
    "crop_id", "crop_file", "tile_file", "shard", "sheet", "tile", "kind", "group", "shard_key", "source_file",
    "title", "page", "licence", "author", "frame", "time_s", "img_w", "img_h", "cx", "cy", "bw", "bh",
    "x1", "y1", "x2", "y2", "box_source", "det_label", "det_conf", "app_candidate",
    "p_ambulance", "p_civilian", "p_fire", "p_police", "track", "track_role", "track_len", "track_best_police",
    "ext_dt", "pick", "cover_front", "edge_cut", "n_vehicles", "truth", "truth_note", "truth_occluded",
    "truth_box", "truth_iou", "truth_p_police", "v8_split", "in_v8_train", "v8_match",
]


# ---------------------------------------------------------------------------------------------- box geometry
# Boxes are normalised (cx, cy, w, h) tuples, as Detection.bbox.

def to_xyxy(b) -> tuple[float, float, float, float]:
    return b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2


def area(b) -> float:
    return max(0.0, b[2]) * max(0.0, b[3])


def intersection(a, b) -> float:
    ax1, ay1, ax2, ay2 = to_xyxy(a)
    bx1, by1, bx2, by2 = to_xyxy(b)
    return max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))


def iou(a, b) -> float:
    i = intersection(a, b)
    return i / max(1e-12, area(a) + area(b) - i)


def inside_frac(a, b) -> float:
    """Share of box ``a`` that lies inside box ``b``."""
    return intersection(a, b) / max(1e-12, area(a))


def grow(b, f: float):
    return b[0], b[1], b[2] * (1 + 2 * f), b[3] * (1 + 2 * f)


def covered_fraction(box, others: Sequence, grid: int = 40) -> float:
    """Share of ``box`` under the union of ``others``, measured on a ``grid`` x ``grid`` raster of the box."""
    if not others or area(box) <= 0:
        return 0.0
    x1, y1, x2, y2 = to_xyxy(box)
    xs = x1 + (np.arange(grid) + 0.5) * (x2 - x1) / grid
    ys = y1 + (np.arange(grid) + 0.5) * (y2 - y1) / grid
    gx, gy = np.meshgrid(xs, ys)
    hit = np.zeros(gx.shape, bool)
    for o in others:
        ox1, oy1, ox2, oy2 = to_xyxy(o)
        hit |= (gx >= ox1) & (gx <= ox2) & (gy >= oy1) & (gy <= oy2)
    return float(hit.mean())


def in_front(box, other, tol: float = 0.02) -> bool:
    """``other`` stands nearer the camera than ``box``: on a road its bottom edge is lower in the image."""
    return other[1] + other[3] / 2 > box[1] + box[3] / 2 + tol


def cover_front(box, others: Sequence, tol: float = 0.02, dup_iou: float = 0.7) -> float:
    """Share of ``box`` covered by the boxes in front of it (a near-copy of the box itself does not count)."""
    return covered_fraction(box, [o for o in others if iou(box, o) < dup_iou and in_front(box, o, tol)])


def edge_cut(box, margin: float = 0.005) -> str:
    """The frame edges the box touches, as a subset of "LRTB": a car cut off by the edge is part of a car."""
    x1, y1, x2, y2 = to_xyxy(box)
    return "".join(s for s, cut in (("L", x1 <= margin), ("R", x2 >= 1 - margin), ("T", y1 <= margin),
                                    ("B", y2 >= 1 - margin)) if cut)


def dedupe(boxes: Sequence, confs: Sequence[float], thr: float = 0.7) -> list[int]:
    """Class-agnostic NMS, indices best first: the detector's NMS is per class, so one car can be a car and a truck."""
    keep: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda i: (-confs[i], i)):
        if all(iou(boxes[i], boxes[j]) < thr for j in keep):
            keep.append(i)
    return keep


def app_candidates(dets: Sequence, img_w: int, img_h: int, conf: float = APP_CONF, min_px: int = APP_MIN_PX,
                   max_crops: int = APP_CROPS, max_det: int = MAX_DET, max_per_class: int = MAX_PER_CLASS) -> list[int]:
    """Indices of the boxes the app classifies in a frame, from all the frame's boxes ``(label, conf, cx, cy, w, h)``
    found at a lower threshold: the detector's caps at the app's threshold (cap_detections), then the four largest
    car / truck / bus boxes (VehicleClassifier.candidates). NMS never lets a weaker box remove a stronger one, so
    the boxes at the app's threshold are the same at any lower one."""
    capped: list[int] = []
    seen: Counter = Counter()
    for i in sorted((i for i, d in enumerate(dets) if d[1] >= conf), key=lambda i: -dets[i][1]):
        if max_det and len(capped) >= max_det:
            break
        if max_per_class and seen[dets[i][0]] >= max_per_class:
            continue
        seen[dets[i][0]] += 1
        capped.append(i)
    veh = [i for i in capped if dets[i][0] in VEHICLES and min(dets[i][4] * img_w, dets[i][5] * img_h) >= min_px]
    return sorted(veh, key=lambda i: -(dets[i][4] * dets[i][5]))[:max_crops]


# ---------------------------------------------------------------------------------------------- tracks
def link_tracks(frames: Sequence[Sequence], min_iou: float = 0.3, max_gap: int = 3,
                max_area_ratio: float = 2.0) -> list[list[tuple[int, int]]]:
    """Greedy frame-to-frame association of the boxes of each sampled frame (``frames[pos]`` = list of boxes):
    a box joins the open track whose last box it overlaps most (IoU at least ``min_iou``, area within
    ``max_area_ratio`` either way); a track stays open ``max_gap`` frames without a box. Tracks as (pos, index)."""
    tracks: list[list[tuple[int, int]]] = []
    open_: list[int] = []
    for pos, boxes in enumerate(frames):
        open_ = [k for k in open_ if pos - tracks[k][-1][0] <= max_gap + 1]
        pairs = []
        for k in open_:
            lp, lj = tracks[k][-1]
            last = frames[lp][lj]
            for j, b in enumerate(boxes):
                r = area(b) / max(1e-12, area(last))
                if 1 / max_area_ratio <= r <= max_area_ratio:
                    pairs.append((iou(last, b), -k, j))
        used_k, used_j = set(), set()
        for s, nk, j in sorted(pairs, reverse=True):
            if s < min_iou or -nk in used_k or j in used_j:
                continue
            tracks[-nk].append((pos, j))
            used_k.add(-nk)
            used_j.add(j)
        for j in range(len(boxes)):
            if j not in used_j:
                tracks.append([(pos, j)])
                open_.append(len(tracks) - 1)
    return tracks


def extend_track(track: dict, frames: Sequence[dict], fragment: dict, window: int, grow_f: float = 0.25,
                 min_inside: float = 0.6, max_area: float = 1.3, min_iou: float = 0.3, max_miss: int = 3,
                 exclude: Optional[set] = None) -> dict:
    """Boxes of the same car next to a police track, in the frames where the track has none.

    ``track`` = {pos: box}; ``frames[pos]`` = {key: box} for every box of that frame; ``fragment`` = key -> set of
    the positions of the linked track the box belongs to. Gaps inside the track compare with the nearest box of
    the track; beyond its ends the search walks out up to ``window`` frames, compares with the box accepted last
    and stops after ``max_miss`` frames without one. A box counts when it overlaps the reference by ``min_iou``,
    or lies ``min_inside`` inside the reference grown ``grow_f`` a side and is at most ``max_area`` times its area
    (a car going behind something shrinks to its visible part), and its fragment never shares a frame with the
    track (then it is another vehicle). Returns {pos: key}."""
    if not track:
        return {}
    tpos = set(track)
    exclude = exclude or set()

    def match(pos: int, ref):
        best, best_s = None, -1.0
        for key, b in (frames[pos].items() if 0 <= pos < len(frames) else ()):
            if key in exclude or fragment.get(key, set()) & tpos:
                continue
            o, ins = iou(b, ref), inside_frac(b, grow(ref, grow_f))
            if o >= min_iou or (ins >= min_inside and area(b) <= max_area * area(ref)):
                if o + ins > best_s:
                    best, best_s = key, o + ins
        return best

    out: dict = {}
    first, last = min(tpos), max(tpos)
    for pos in range(first + 1, last):
        if pos not in tpos:
            key = match(pos, track[min(tpos, key=lambda q: (abs(q - pos), q))])
            if key is not None:
                out[pos] = key
    for step, start in ((-1, first), (1, last)):
        ref, miss, pos = track[start], 0, start + step
        while abs(pos - start) <= window and 0 <= pos < len(frames) and miss < max_miss:
            key = match(pos, ref)
            if key is None:
                miss += 1
            else:
                out[pos], ref, miss = key, frames[pos][key], 0
            pos += step
    return out


def pick_frames(items: Sequence[dict], k: int = 8, min_dt: float = 0.5, low: float = 0.5,
                quotas: Sequence[tuple[str, int]] = (("extension", 3), ("hinted", 2), ("low", 1))) -> list[dict]:
    """A few spaced frames of one track. ``items`` are dicts with ``t`` (s), ``score`` (police), ``role``
    ("core" or "extension") and ``hinted`` (partly covered or cut by the edge). First the best core frame, so the
    car can be recognised; then up to the quota of extension, hinted and low-score frames; then any frames,
    farthest from those picked first. No two picks are closer than ``min_dt``. Each pick gets ``pick``."""
    chosen: list[dict] = []
    taken: set[int] = set()

    def gap(it) -> float:
        return min((abs(it["t"] - c["t"]) for c in chosen), default=math.inf)

    def spread(pool: list, n: int, why: str) -> None:
        pool = [it for it in pool if id(it) not in taken]
        got = 0
        while pool and got < n and len(chosen) < k:
            best = max(pool, key=lambda it: (gap(it), -it["t"]))
            if gap(best) < min_dt:
                break
            chosen.append(dict(best, pick=why))
            taken.add(id(best))
            pool.remove(best)
            got += 1

    core = [it for it in items if it["role"] != "extension"]
    if core and k > 0:
        top = max(core, key=lambda it: (it["score"], -it["t"]))
        chosen.append(dict(top, pick="best"))
        taken.add(id(top))
    pools = {"extension": [it for it in items if it["role"] == "extension"],
             "hinted": [it for it in items if it.get("hinted")],
             "low": [it for it in items if it["score"] < low]}
    for name, n in quotas:
        spread(pools[name], n, name)
    spread(list(items), k, "spread")
    return chosen


# ---------------------------------------------------------------------------------------------- photos
def water_fill(avail: Sequence[int], total: int) -> list[int]:
    """Split ``total`` as evenly as the bins allow: a bin with fewer than its share gives the rest to the others."""
    alloc = [0] * len(avail)
    left = max(0, total)
    open_ = [i for i, a in enumerate(avail) if a > 0]
    while left > 0 and open_:
        share = max(1, left // len(open_))
        for i in list(open_):
            take = min(share, avail[i] - alloc[i], left)
            alloc[i] += take
            left -= take
            if alloc[i] >= avail[i]:
                open_.remove(i)
            if left == 0:
                break
    return alloc


def score_bin(s: float, bins: Sequence[float] = SCORE_BINS) -> int:
    for i in range(len(bins) - 1):
        if bins[i] <= s < bins[i + 1]:
            return i
    return len(bins) - 2


def pick_photo_boxes(cands: Sequence[dict], n: int, hinted_share: float = 0.75, per_photo: int = 2,
                     bins: Sequence[float] = SCORE_BINS) -> list[dict]:
    """About ``n`` photo boxes from ``cands`` (dicts with ``group``, ``score``, ``hinted``, ``used`` = the photo is
    in v8's crops, ``order`` = tie-break): ``hinted_share`` of them partly covered or cut by the edge, each part
    spread evenly over the police-score bins, photos v8 did not use first, at most ``per_photo`` per photo."""
    nb = len(bins) - 1
    strata: dict[tuple[bool, int], list] = defaultdict(list)
    for c in cands:
        strata[(bool(c["hinted"]), score_bin(c["score"], bins))].append(c)
    for v in strata.values():
        v.sort(key=lambda c: (bool(c["used"]), c["order"]))
    n_h = sum(len(strata[(True, b)]) for b in range(nb))
    n_n = sum(len(strata[(False, b)]) for b in range(nb))
    want_h = min(n_h, round(n * hinted_share))
    want_n = min(n_n, n - want_h)
    want_h = min(n_h, n - want_n)
    alloc: dict[tuple[bool, int], int] = {}
    for flag, total in ((True, want_h), (False, want_n)):
        for b, a in enumerate(water_fill([len(strata[(flag, b)]) for b in range(nb)], total)):
            alloc[(flag, b)] = a
    per: Counter = Counter()
    picked: list[dict] = []
    done: set[int] = set()
    nxt: Counter = Counter()
    got: Counter = Counter()
    progress = True
    while progress and len(picked) < n:
        progress = False
        for key in sorted(strata, key=lambda k: (not k[0], k[1])):
            lst = strata[key]
            if got[key] >= alloc.get(key, 0):
                continue
            while nxt[key] < len(lst) and per[lst[nxt[key]]["group"]] >= per_photo:
                nxt[key] += 1
            if nxt[key] < len(lst) and len(picked) < n:
                c = lst[nxt[key]]
                nxt[key] += 1
                picked.append(c)
                done.add(id(c))
                per[c["group"]] += 1
                got[key] += 1
                progress = True
    # the per-photo cap can leave a stratum short: top up, hinted and unused photos first
    for c in sorted(cands, key=lambda c: (not c["hinted"], bool(c["used"]), c["order"])):
        if len(picked) >= n:
            break
        if id(c) not in done and per[c["group"]] < per_photo:
            picked.append(c)
            done.add(id(c))
            per[c["group"]] += 1
    return picked


# ---------------------------------------------------------------------------------------------- shards, sheets
def assign_shards(groups: dict, n_shards: int = 3) -> dict:
    """``groups`` = shard key -> Counter(kind -> crops). Largest first, each whole group to the shard with the
    fewest crops of its main kind, then the fewest crops, so the shards are of a size and a mix."""
    load = [0] * n_shards
    load_kind: dict[str, list[int]] = defaultdict(lambda: [0] * n_shards)
    out = {}
    for g in sorted(groups, key=lambda g: (-sum(groups[g].values()), g)):
        kinds = groups[g]
        main = max(kinds, key=lambda k: (kinds[k], k))
        s = min(range(n_shards), key=lambda i: (load_kind[main][i], load[i], i))
        out[g] = s
        for kd, v in kinds.items():
            load_kind[kd][s] += v
        load[s] += sum(kinds.values())
    return out


def sheet_layout(n: int, rows: int = 4, cols: int = 4) -> list[tuple[int, int, int, int]]:
    """(sheet, tile, row, col) of the i-th crop of a shard, all from 1, tiles numbered row by row."""
    per = rows * cols
    return [(i // per + 1, i % per + 1, (i % per) // cols + 1, i % cols + 1) for i in range(n)]


def context_box(box, img_w: int, img_h: int, ctx: float = TILE_CTX, min_px: int = 16) -> tuple[int, int, int]:
    """Square pixel window (x1, y1, side) around a box grown ``ctx`` a side: the contact sheet's view of a crop."""
    side = max(box[2] * img_w * (1 + 2 * ctx), box[3] * img_h * (1 + 2 * ctx), float(min_px))
    return int(round(box[0] * img_w - side / 2)), int(round(box[1] * img_h - side / 2)), int(round(side))


def render_tile(img: np.ndarray, box, label: str, size: int = TILE_PX, ctx: float = TILE_CTX) -> np.ndarray:
    """The box with some context, padded grey past the frame edge, the box outlined, ``label`` top left."""
    h, w = img.shape[:2]
    x1, y1, side = context_box(box, w, h, ctx)
    canvas = np.full((side, side, 3), 114, np.uint8)
    sx1, sy1, sx2, sy2 = max(0, x1), max(0, y1), min(w, x1 + side), min(h, y1 + side)
    if sx2 > sx1 and sy2 > sy1:
        canvas[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = img[sy1:sy2, sx1:sx2]
    tile = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)
    s = size / side
    bx1, by1, bx2, by2 = to_xyxy(box)
    p1 = (int(round((bx1 * w - x1) * s)) - 1, int(round((by1 * h - y1) * s)) - 1)
    p2 = (int(round((bx2 * w - x1) * s)) + 1, int(round((by2 * h - y1) * s)) + 1)
    cv2.rectangle(tile, p1, p2, (0, 230, 255), 1)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(tile, (0, 0), (tw + 6, th + 8), (0, 0, 0), -1)
    cv2.putText(tile, label, (3, th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def render_sheet(tiles: Sequence[np.ndarray], title: str, rows: int = 4, cols: int = 4, size: int = TILE_PX,
                 gap: int = 4, header: int = 26) -> np.ndarray:
    sheet = np.full((header + rows * size + (rows + 1) * gap, cols * size + (cols + 1) * gap, 3), 40, np.uint8)
    cv2.putText(sheet, title, (gap + 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    for i, t in enumerate(tiles[: rows * cols]):
        r, c = divmod(i, cols)
        y, x = header + gap + r * (size + gap), gap + c * (size + gap)
        sheet[y:y + size, x:x + size] = t
    return sheet


# ---------------------------------------------------------------------------------------------- v8's crops
class V8Index:
    """What the crops v8 was trained on (``<split>/<class>/<name>.jpg``, tools/build_vehicle_crops.py) came from:
    Commons photos (cm_ / tx_ + the photo name cut to 80), Argoverse frames (mt_<clip>_t<k>_f<frame>,
    mn_av_<clip>_f<frame>_<k>) and BDD100K frames (bdd_<frame>_<k>, mn_bdd_<frame>_<k>). A trailing _d<k> is a
    degraded copy; a name is filed both with and without it, so a lookup errs towards "in v8"."""

    def __init__(self) -> None:
        self.photo: dict[tuple[str, str], set] = defaultdict(set)       # (class folder, name[:80]) -> splits
        self.clip: dict[str, set] = defaultdict(set)                    # clip -> {(split, class)}
        self.frame: dict[tuple[str, int], set] = defaultdict(set)       # (clip, frame) -> splits
        self.bdd: dict[str, set] = defaultdict(set)                     # frame stem -> splits
        self.counts: Counter = Counter()

    def add(self, split: str, cls: str, name: str) -> None:
        self.counts[(split, cls, name.split("_", 1)[0])] += 1
        for n in dict.fromkeys((name, re.sub(r"_d\d+$", "", name))):
            m = re.match(r"^(?:mt_([0-9a-f]{8})_t\d+_f(\d+)|mn_av_([0-9a-f]{8})_f(\d+)_\d+)$", n)
            if m:
                clip, fr = (m[1], m[2]) if m[1] else (m[3], m[4])
                self.clip[clip].add((split, cls))
                self.frame[(clip, int(fr))].add(split)
                continue
            m = re.match(r"^(?:mn_)?bdd_(.+)_\d+$", n)
            if m:
                self.bdd[m[1]].add(split)
                continue
            m = re.match(r"^(?:cm|tx)_(.+)$", n)
            if m:
                self.photo[(cls, m[1])].add(split)

    @classmethod
    def load(cls, root: Path) -> "V8Index":
        idx = cls()
        for split in ("train", "val"):
            d = root / split
            for c in (sorted(os.listdir(d)) if d.is_dir() else []):
                for e in os.scandir(d / c):
                    if e.name.endswith(".jpg"):
                        idx.add(split, c, e.name[:-4])
        return idx

    def police_clips(self) -> list[str]:
        return sorted(c for c, s in self.clip.items() if any(cl == "police" for _, cl in s))

    def photo_splits(self, folder: str, stem: str) -> set:
        return set(self.photo.get((folder, stem[:80]), set()))

    def clip_splits(self, clip: str) -> set:
        return {s for s, _ in self.clip.get(clip, set())}

    def summary(self) -> dict:
        return {f"{s}/{c}/{p}": n for (s, c, p), n in sorted(self.counts.items())}


def splits_str(s: Iterable[str]) -> str:
    return "+".join(sorted(set(s))) or "none"


# ---------------------------------------------------------------------------------------------- source metadata
def clean_author(text, limit: int = 100) -> str:
    """The author's name from a Commons author field: its first line, without e-mail addresses or the contact
    notes some authors add (index.csv carries no contact details)."""
    s = str(text or "").replace("\r", "\n").split("\n", 1)[0]
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.split(r"(?i)\b(?:contact|e-?mail|mail me|mailto)\b", s, maxsplit=1)[0]
    s = EMAIL_AT.sub("", EMAIL.sub("", s)).replace("\ufffd", "")
    s = re.sub(r"\(\s*\)|\[\s*\]", "", s)
    s = re.sub(r"\s+", " ", s).strip(" -,;:")
    return s[:limit].rstrip() or "unknown"


def author_key(author: str, fallback: str) -> str:
    """Shard key of a Commons source: its author, so one photographer's series stays in one shard."""
    k = re.sub(r"[^a-z0-9]+", "", author.lower())
    return f"commons:{k}" if k and k != "unknown" else f"file:{fallback}"


def slug(text, n: int = 40) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")[:n].rstrip("_") or "x"


def group_runs(numbers: Iterable[int], gap: int = 3) -> dict[int, int]:
    """Number -> first number of its run, a run being numbers at most ``gap`` apart (photos shot in a row)."""
    out: dict[int, int] = {}
    start = prev = None
    for v in sorted(set(numbers)):
        if prev is None or v - prev > gap:
            start = v
        out[v] = start
        prev = v
    return out


RW_VIDEO = re.compile(r"^(?P<city>[a-z_]+?)_(?P<vid>[0-9a-f]{32})_(?P<seq>\d+)_(?P<frame>\d+)$")


def roadwork_keys(names: Iterable[str]) -> dict[str, str]:
    """Shard key of each ROADWork image: its city and video, or for the Pittsburgh phone photos (IMG_<n>) the run
    of photos shot one after another."""
    names = list(names)
    nums = {n: int(m[1]) for n in names if (m := re.match(r"^IMG_(\d+)$", Path(n).stem))}
    runs = group_runs(nums.values())
    out = {}
    for n in names:
        m = RW_VIDEO.match(Path(n).stem)
        if m:
            out[n] = f"rw:{m['city']}_{m['vid'][:8]}"
        elif n in nums:
            out[n] = f"rw:pgh_img{runs[nums[n]]}"
        else:
            out[n] = f"rw:{Path(n).stem}"
    return out


def parse_truth_file(path: Path) -> dict[str, str]:
    """configs/police_truth_argoverse.txt: clip id -> its comment."""
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        body, _, note = ln.partition("#")
        if body.strip():
            out[body.split()[0]] = note.strip()
    return out


def read_meta_jsonl(path: Path) -> dict[str, dict]:
    out = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                m = json.loads(ln)
                out[m.get("file", "")] = m
    return out


@dataclass
class Group:
    """One source file: a photo, a clip or a dataset image."""

    kind: str
    group: str                  # unique within the kind
    src: str                    # absolute path
    rel: str                    # path under the datasets root
    shard_key: str
    licence: str
    author: str = ""
    title: str = ""
    page: str = ""
    truth: str = ""             # annotated | confirmed | clip | possible | category
    truth_note: str = ""
    video: bool = False
    step: int = 1
    folder: str = ""            # Commons category folder (v8 files a photo under its class)
    extra: dict = field(default_factory=dict)


def _rel(p: Path, root: Path) -> str:
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.as_posix()


def video_step(path: Path, target_fps: float) -> int:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return max(1, int(round(fps / target_fps)))


def roadwork_groups(root: Path) -> list[Group]:
    rw = root / "roadwork"
    police: dict[str, list] = defaultdict(list)
    other: dict[str, list] = defaultdict(list)
    sizes: dict[str, tuple[int, int]] = {}
    for f in sorted((rw / "annotations").glob("instances_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        ims = {i["id"]: i for i in d["images"]}
        with_police = {a["image_id"] for a in d["annotations"] if cats[a["category_id"]] == "Police Vehicle"}
        for a in d["annotations"]:
            if a["image_id"] not in with_police:
                continue
            im = ims[a["image_id"]]
            fn, (iw, ih) = im["file_name"], (im["width"], im["height"])
            sizes[fn] = (iw, ih)
            x, y, w, h = a["bbox"]
            box = [round((x + w / 2) / iw, 5), round((y + h / 2) / ih, 5), round(w / iw, 5), round(h / ih, 5)]
            name = cats[a["category_id"]]
            if name == "Police Vehicle":
                occ = int(bool((a.get("attributes") or {}).get("occluded")))
                if all(iou(box, p[:4]) < 0.95 for p in police[fn]):
                    police[fn].append(box + [occ])
            elif all(iou(box, o[1:5]) < 0.95 for o in other[fn] if o[0] == name):
                other[fn].append([name] + box)
    keys = roadwork_keys(police)
    out = []
    for fn in sorted(police):
        p = rw / "images" / fn
        out.append(Group("roadwork", Path(fn).stem, str(p), _rel(p, root), keys[fn], LICENCE["roadwork"],
                         truth="annotated", truth_note="ROADWork 'Police Vehicle' box",
                         extra={"truth": police[fn], "ann": other[fn], "size": sizes[fn]}))
    return out


def find_clip(root: Path, clip: str, folders: Sequence[str]) -> Optional[Path]:
    for f in folders:
        p = root / "argoverse2" / f / f"{clip}.mp4"
        if p.exists():
            return p
    return None


def argo_heldout_groups(root: Path, truth_file: Path, extra: Sequence[str], target_fps: float) -> list[Group]:
    truth = parse_truth_file(truth_file)
    out = []
    for clip, note in list(truth.items()) + [(c, "named in the truth file as too small to tell") for c in extra
                                              if c not in truth]:
        p = find_clip(root, clip, ("fullrate_police", "fullrate_clips", "clips"))
        if p is None:
            print(f"[warn] argo_heldout: no clip for {clip}", file=sys.stderr)
            continue
        out.append(Group("argo_heldout", clip, str(p), _rel(p, root), f"av:{clip}", LICENCE["argo"],
                         truth="clip" if clip in truth else "possible", truth_note=note, video=True,
                         step=video_step(p, target_fps)))
    return out


def argo_truth(root: Path) -> dict[str, dict[int, list]]:
    """The police boxes v8 was taught on the Argoverse clips: every frame of the hand-confirmed tracks
    (mined_tracks/police/<clip>_t<k>, boxes from mining_tracks/*/tracks.json) and the hand-confirmed single crops
    (mined_vehicles/police/av_*, boxes from the miners' candidate lists). clip -> frame -> [cx, cy, w, h, tag]."""
    out: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    entries: dict[tuple[str, int], list] = defaultdict(list)
    for tj in sorted((root / "mining_tracks").glob("*/tracks.json")):
        for e in json.loads(tj.read_text(encoding="utf-8")):
            entries[(Path(e["clip"].replace("\\", "/")).stem, int(e["track"]))].append(e)
    pol = root / "mined_tracks" / "police"
    for d in (sorted(p for p in pol.iterdir() if p.is_dir()) if pol.exists() else []):
        clip, _, k = d.name.rpartition("_t")
        on_disk = {int(p.stem[1:]) for p in d.glob("f*.jpg") if p.stem[1:].isdigit()}
        cands = entries.get((clip, int(k)), []) if k.isdigit() else []
        if not cands:
            print(f"[warn] argo_trained: no tracks.json entry for {d.name}", file=sys.stderr)
            continue
        e = max(cands, key=lambda e: len(on_disk & {f[0] for f in e["frames"]}))
        for t, bb, _ in e["frames"]:
            if t in on_disk:
                out[clip][int(t)].append([*bb, f"track {d.name}"])
    cand: dict[str, dict] = {}
    for cj in sorted(root.glob("mining*/police.json")) + sorted(root.glob("truth_argo*/police.json")):
        for e in json.loads(cj.read_text(encoding="utf-8")):
            cand.setdefault(e["name"], e)
    mv = root / "mined_vehicles" / "police"
    sizes: dict[str, tuple[int, int]] = {}
    for p in (sorted(mv.glob("av_*.jpg")) if mv.exists() else []):
        e = cand.get(p.stem)
        m = re.match(r"^av_([0-9a-f]{8})_f(\d+)_\d+$", p.stem)
        if e is None or not m:
            continue
        path = e["frame"].replace("\\", "/").rsplit("#", 1)[0]
        if path not in sizes:
            cap = cv2.VideoCapture(path)
            sizes[path] = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()
        w, h = sizes[path]
        if not w or not h:
            continue
        x1, y1, x2, y2 = e["box"]
        out[m[1]][int(m[2])].append([(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h,
                                     f"crop {p.stem}"])
    return out


def argo_trained_groups(root: Path, v8: V8Index) -> list[Group]:
    truth = argo_truth(root)
    out = []
    for clip in v8.police_clips():
        p = find_clip(root, clip, ("clips", "clips_mine", "clips_more"))
        if p is None:
            print(f"[warn] argo_trained: no clip for {clip}", file=sys.stderr)
            continue
        tb = {str(f): v for f, v in sorted(truth.get(clip, {}).items())}
        out.append(Group("argo_trained", clip, str(p), _rel(p, root), f"av:{clip}", LICENCE["argo"],
                         truth="confirmed", truth_note=f"{sum(len(v) for v in tb.values())} police boxes v8 was taught",
                         video=True, step=1, extra={"truth": tb}))
    return out


def commons_video_groups(root: Path, target_fps: float) -> list[Group]:
    base = root / "commons_videos"
    out = []
    for folder in (sorted(p for p in base.iterdir() if p.is_dir()) if base.exists() else []):
        meta = read_meta_jsonl(folder / "meta.jsonl")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in VIDEO_EXT:
                continue
            m = meta.get(p.name, {})
            author = clean_author(m.get("author", ""))
            out.append(Group("commons_video", f"{folder.name}/{p.stem}", str(p), _rel(p, root),
                             author_key(author, p.name), m.get("licence", "unknown"), author, m.get("title", ""),
                             m.get("page", ""), truth="category", truth_note=folder.name, video=True,
                             step=video_step(p, target_fps), folder=folder.name))
    return out


def commons_photo_groups(root: Path, folders: Sequence[str]) -> list[Group]:
    out, seen = [], set()
    for folder in folders:
        d = root / "commons_vehicles" / folder
        meta = read_meta_jsonl(d / "meta.jsonl")
        names = sorted(e.name for e in os.scandir(d) if e.name.lower().endswith(".jpg")) if d.is_dir() else []
        for name in names:
            if name in seen:            # the same file in two categories: scanned once, with the first
                continue
            seen.add(name)
            m = meta.get(name, {})
            author = clean_author(m.get("author", ""))
            p = d / name
            out.append(Group("commons_photo", f"{folder}/{Path(name).stem}", str(p), _rel(p, root),
                             author_key(author, name), m.get("licence", "unknown"), author, m.get("title", ""),
                             m.get("page", ""), truth="category", truth_note=folder, folder=folder))
    return out


def bdd_groups(root: Path) -> list[Group]:
    cand: dict[str, dict] = {}
    for cj in sorted((root / "mining").glob("*.json")):
        try:
            data = json.loads(cj.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if isinstance(data, list):
            for e in data:
                if isinstance(e, dict) and "name" in e:
                    cand.setdefault(e["name"], e)
    mv = root / "mined_vehicles" / "police"
    out = []
    for p in (sorted(mv.glob("bdd_*.jpg")) if mv.exists() else []):
        e = cand.get(p.stem)
        if e is None:
            print(f"[warn] bdd_mined: no candidate entry for {p.name}", file=sys.stderr)
            continue
        frame = Path(e["frame"].replace("\\", "/"))
        stem = frame.stem
        out.append(Group("bdd_mined", p.stem, str(frame), _rel(frame, root), f"bdd:{stem}", LICENCE["bdd"],
                         truth="confirmed", truth_note="police car confirmed by hand (mined_vehicles/police)",
                         extra={"box_xyxy": e["box"]}))
    return out


def build_groups(kind: str, root: Path, args, v8: Optional[V8Index]) -> list[Group]:
    if kind == "roadwork":
        return roadwork_groups(root)
    if kind == "argo_heldout":
        return argo_heldout_groups(root, Path(args.truth), args.argo_extra, args.video_fps)
    if kind == "argo_trained":
        return argo_trained_groups(root, v8 or V8Index())
    if kind == "commons_video":
        return commons_video_groups(root, args.video_fps)
    if kind == "commons_photo":
        return commons_photo_groups(root, args.photo_folders)
    if kind == "bdd_mined":
        return bdd_groups(root)
    raise SystemExit(f"unknown kind {kind}")


# ---------------------------------------------------------------------------------------------- scan
def read_image(path: str, keep_orientation: bool = False) -> Optional[np.ndarray]:
    flags = cv2.IMREAD_COLOR | (cv2.IMREAD_IGNORE_ORIENTATION if keep_orientation else 0)
    data = np.fromfile(path, np.uint8) if os.path.exists(path) else None
    return cv2.imdecode(data, flags) if data is not None and data.size else None


class Models:
    def __init__(self, coco_model: str, vehicle_model: str, det_conf: float, threads: int):
        from wazeomatic.build import labels_for
        from wazeomatic.classifiers import OnnxClassifier
        from wazeomatic.detector import OnnxDetector

        # no caps: app_candidates applies the app's caps to the boxes at its own threshold
        self.det = OnnxDetector(coco_model, labels_for(Path(coco_model)), "coco", det_conf, 0.5, threads=threads,
                                max_det=0, max_per_class=0)
        self.clf = OnnxClassifier(vehicle_model, threads=threads)
        self.labels = list(self.clf.labels)

    def probs(self, img: np.ndarray, boxes: Sequence) -> list[list[float]]:
        crops = [square_crop(img, tuple(b[:4]), PAD, self.clf.size) for b in boxes]
        out: list[list[float]] = []
        for i in range(0, len(crops), 32):
            out += [[round(float(v), 4) for v in p] for p in self.clf.predict(crops[i:i + 32])]
        return out

    def frame(self, img: np.ndarray, extra_boxes: Sequence = ()) -> tuple[list, list, list]:
        """(vehicle boxes with probabilities, other boxes, probabilities of ``extra_boxes``) of one image."""
        h, w = img.shape[:2]
        veh, oth = [], []
        for d in self.det(img):
            row = [d.label, round(float(d.confidence), 4)] + [round(float(v), 5) for v in d.bbox]
            if d.label in VEHICLES and min(d.bbox[2] * w, d.bbox[3] * h) >= APP_MIN_PX:
                veh.append(row)
            elif d.label in VEHICLES or d.confidence >= OTHER_CONF:
                oth.append(row)
        probs = self.probs(img, [r[2:6] for r in veh] + list(extra_boxes))
        for r, p in zip(veh, probs):
            r.append(p)
        return veh, oth, probs[len(veh):]


def scan_group(models: Models, g: Group) -> list[dict]:
    from wazeomatic.sources import SourceError, VideoSource

    if g.video:
        recs = []
        try:
            src = VideoSource(g.src, step=g.step)
        except FileNotFoundError as e:
            return [{"g": g.group, "error": str(e)}]
        try:
            for fr in src:
                h, w = fr.image.shape[:2]
                veh, oth, _ = models.frame(fr.image)
                recs.append({"g": g.group, "f": fr.index, "t": round(fr.ts, 3), "w": w, "h": h, "veh": veh, "oth": oth})
        except SourceError as e:
            print(f"[warn] {g.group}: {e}; keeping {len(recs)} frames", file=sys.stderr)
        finally:
            src.release()
        return recs or [{"g": g.group, "error": "no frames"}]
    keep = False
    img = read_image(g.src)
    if g.kind == "roadwork" and img is not None and (img.shape[1], img.shape[0]) != tuple(g.extra["size"]):
        keep = True                 # the annotation's frame is the stored pixels, before any EXIF rotation
        img = read_image(g.src, keep_orientation=True)
    if img is None:
        return [{"g": g.group, "error": "unreadable"}]
    h, w = img.shape[:2]
    truth = []
    if g.kind == "roadwork":
        truth = [list(t) for t in g.extra["truth"]]
    elif g.kind == "bdd_mined":
        x1, y1, x2, y2 = g.extra["box_xyxy"]
        truth = [[(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h, 0]]
    veh, oth, tp = models.frame(img, [t[:4] for t in truth])
    rec = {"g": g.group, "f": 0, "t": 0.0, "w": w, "h": h, "veh": veh, "oth": oth}
    if keep:
        rec["keep_orientation"] = 1
    if truth:
        rec["truth"] = [[round(v, 5) for v in t[:4]] + [int(t[4]), p] for t, p in zip(truth, tp)]
    if g.kind == "roadwork":
        rec["ann"] = g.extra["ann"]
    return [rec]


def cmd_scan(args) -> None:
    root = Path(args.datasets) if args.datasets else datasets_root()
    out = Path(args.out) if args.out else root / "police_hidden_v1"
    (out / "scan").mkdir(parents=True, exist_ok=True)
    v8 = V8Index.load(Path(args.v8_crops)) if "argo_trained" in args.kinds else None
    models = Models(args.coco_model, args.vehicle_model, args.det_conf, args.threads)
    for kind in args.kinds:
        groups = build_groups(kind, root, args, v8)
        if args.limit:
            groups = groups[: args.limit]
        meta = {"kind": kind, "labels": models.labels, "coco_model": Path(args.coco_model).name,
                "vehicle_model": Path(args.vehicle_model).name, "vehicle_md5": md5_file(Path(args.vehicle_model)),
                "det_conf": args.det_conf, "datasets": str(root), "groups": [asdict(g) for g in groups]}
        (out / "scan" / f"{kind}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
        path = out / "scan" / f"{kind}.jsonl"
        done = set()
        if path.exists() and not args.fresh:
            done = {json.loads(ln)["g"] for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        elif path.exists():
            path.unlink()
        print(f"[{kind}] {len(groups)} sources, {len(done)} already scanned", flush=True)
        t0, n_frames = time.time(), 0
        with path.open("a", encoding="utf-8") as f:
            for i, g in enumerate(groups):
                if g.group in done:
                    continue
                recs = scan_group(models, g)
                f.write("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in recs))
                f.flush()
                n_frames += len(recs)
                if g.video or (i + 1) % 250 == 0 or i + 1 == len(groups):
                    print(f"[{kind}] {i + 1}/{len(groups)} {g.group[:60]}: {n_frames} frames, "
                          f"{time.time() - t0:.0f} s", flush=True)


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------- cut
def tie_order(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:8], 16)


def load_scan(out: Path, kind: str) -> tuple[dict, dict[str, list]]:
    meta = json.loads((out / "scan" / f"{kind}.meta.json").read_text(encoding="utf-8"))
    recs: dict[str, list] = defaultdict(list)
    path = out / "scan" / f"{kind}.jsonl"
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if "error" not in r:
                recs[r["g"]].append(r)
    for v in recs.values():
        v.sort(key=lambda r: r["f"])
    return meta, recs


def all_boxes(rec: dict) -> list:
    """Every box of a frame as (label, conf, cx, cy, w, h): vehicles first, in scan order."""
    return [v[:6] for v in rec["veh"]] + [o[:6] for o in rec["oth"]]


def hints(rec: dict, box, skip: int = -1) -> tuple[float, str]:
    """(share covered by boxes in front, frame edges cut) of a box, against the frame's other boxes."""
    others = [tuple(b[2:6]) for i, b in enumerate(all_boxes(rec)) if i != skip]
    others += [tuple(a[1:5]) for a in rec.get("ann", [])]
    others += [tuple(t[:4]) for t in rec.get("truth", []) if iou(t[:4], box) < 0.7]
    return round(cover_front(box, others), 3), edge_cut(box)


def base_item(g: dict, rec: dict, box, labels: Sequence[str], probs, det=None, app: Iterable[int] = (),
              j: int = -1) -> dict:
    p = dict(zip(labels, probs))
    cf, ec = hints(rec, box, j)
    return {"kind": g["kind"], "group": g["group"], "shard_key": g["shard_key"], "source_file": g["rel"],
            "src": g["src"], "title": g["title"], "page": g["page"], "licence": g["licence"], "author": g["author"],
            "frame": rec["f"], "time_s": rec["t"], "t": rec["t"], "img_w": rec["w"], "img_h": rec["h"],
            "box": tuple(box),
            "box_source": "coco" if det is not None else "truth", "det_label": det[0] if det is not None else "",
            "det_conf": det[1] if det is not None else "", "app_candidate": int(j in set(app)),
            "p": p, "score": float(p.get("police", 0.0)), "cover_front": cf, "edge_cut": ec,
            "hinted": cf >= 0.15 or bool(ec), "n_vehicles": len(dedupe([v[2:6] for v in rec["veh"]],
                                                                         [v[1] for v in rec["veh"]])),
            "truth": g["truth"], "truth_note": g["truth_note"], "truth_occluded": "", "truth_box": "",
            "truth_iou": "", "truth_p_police": "", "track": "", "track_role": "", "track_len": "",
            "track_best_police": "", "ext_dt": "", "pick": "", "keep_orientation": rec.get("keep_orientation", 0),
            "folder": g.get("folder", "")}


def match_truth(rec: dict, tbox, min_iou: float = 0.3, min_inside: float = 0.8, min_area: float = 0.15):
    """The vehicle box that is the annotated car: the best overlap, or a box mostly inside the annotation (the
    detector boxed only the visible part). (index, iou) or (None, 0)."""
    best, best_key = None, (0.0, 0.0)
    for j, v in enumerate(rec["veh"]):
        b = v[2:6]
        o, ins = iou(b, tbox), inside_frac(b, tbox)
        if (o >= min_iou or (ins >= min_inside and area(b) >= min_area * area(tbox))) and (o, ins) > best_key:
            best, best_key = j, (o, ins)
    return best, best_key[0]


def truth_items(g: dict, rec: dict, labels: Sequence[str], same_car: float = SAME_CAR) -> list[dict]:
    """ROADWork and BDD: one crop per annotated police box, the matching detector box where there is one. An
    annotation that overlaps a kept one by ``same_car`` or more is the same car and is dropped. Each detector box goes
    to the annotation it overlaps best; another annotation it also matched gets a crop of its own annotated box."""
    pi = labels.index("police")
    app = app_candidates(all_boxes(rec), rec["w"], rec["h"])
    truth = rec.get("truth", [])
    matches = [match_truth(rec, t[:4]) for t in truth]
    taken: set[int] = set()
    kept: list = []
    keep = {}
    for i in sorted(range(len(truth)), key=lambda i: (-matches[i][1], i)):     # the best overlap claims a box first
        if any(iou(truth[i][:4], u) >= same_car for u in kept):
            continue
        j, o = matches[i]
        if j in taken:
            j, o = None, 0.0
        if j is not None:
            taken.add(j)
        kept.append(truth[i][:4])
        keep[i] = (j, o)
    out = []
    for i in sorted(keep):
        tbox, occ, tprobs = truth[i][:4], truth[i][4], truth[i][5]
        j, o = keep[i]
        if j is not None:
            v = rec["veh"][j]
            it = base_item(g, rec, v[2:6], labels, v[6], det=v, app=app, j=j)
            it["box_source"] = "coco" if o >= 0.5 else "coco_partial"
        else:
            it = base_item(g, rec, tbox, labels, tprobs)
        it.update(truth_occluded=occ if g["kind"] == "roadwork" else "", truth_iou=round(o, 3),
                  truth_box=" ".join(f"{v:.4f}" for v in tbox), truth_p_police=tprobs[pi], track_role="annotated")
        out.append(it)
    return out


def merge_frames(pairs: Sequence[tuple]) -> list[tuple]:
    """(group, record) pairs of one image and frame merged into the first, their annotated boxes joined: BDD has
    two hand-confirmed crops of some cars, each scanned as its own source."""
    out: dict[tuple, tuple] = {}
    for g, rec in pairs:
        key = (g["rel"], rec["f"])
        if key in out:
            first = out[key][1]
            first["truth"] = first.get("truth", []) + rec.get("truth", [])
        else:
            out[key] = (g, dict(rec, truth=list(rec.get("truth", []))))
    return list(out.values())


def photo_items(g: dict, rec: dict, labels: Sequence[str], min_police: float, other_min: float) -> list[dict]:
    """Commons photo boxes worth a crop: every box v8 gives ``min_police`` (``other_min`` in the ambulance and fire
    photos), and in a police photo the largest box, its likely subject, however low it scores."""
    pi = labels.index("police")
    veh = rec["veh"]
    keep = dedupe([v[2:6] for v in veh], [v[1] for v in veh])
    if not keep:
        return []
    police_photo = g.get("folder", "police") == "police"
    thr = min_police if police_photo else other_min
    largest = max(keep, key=lambda j: area(veh[j][2:6]))
    pick = [j for j in keep if veh[j][6][pi] >= thr]
    if police_photo and largest not in pick:
        pick.append(largest)
    app = app_candidates(all_boxes(rec), rec["w"], rec["h"])
    out = []
    for j in pick:
        it = base_item(g, rec, veh[j][2:6], labels, veh[j][6], det=veh[j], app=app, j=j)
        it.update(track_role="subject" if j == largest else "other_box", is_largest=j == largest,
                  order=tie_order(g["group"], j))
        out.append(it)
    return out


def video_items(g: dict, recs: list, labels: Sequence[str], args) -> list[dict]:
    """Police tracks of one clip, extended to nearby boxes of the same car, and a few spaced frames of each."""
    pi = labels.index("police")
    if not recs:
        return []
    fps = 1.0 / max(1e-6, float(np.median(np.diff([r["t"] for r in recs])))) if len(recs) > 1 else 10.0
    boxes = [[tuple(v[2:6]) for v in r["veh"]] for r in recs]
    keep = [dedupe(b, [v[1] for v in r["veh"]]) for b, r in zip(boxes, recs)]
    tracks = [[(p, keep[p][k]) for p, k in tr]
              for tr in link_tracks([[boxes[p][j] for j in keep[p]] for p in range(len(recs))],
                                    args.link_iou, args.link_gap, args.link_area)]
    truth = g.get("extra", {}).get("truth", {})

    def score(p: int, j: int) -> float:
        return float(recs[p]["veh"][j][6][pi])

    def truth_iou(p: int, j: int) -> float:
        return max((iou(boxes[p][j], t[:4]) for t in truth.get(str(recs[p]["f"]), [])), default=0.0)

    police = [k for k, tr in enumerate(tracks)
              if sum(score(p, j) >= args.track_score for p, j in tr) >= args.track_hits
              or any(truth_iou(p, j) >= 0.3 for p, j in tr)]
    if not police and g["truth"] in ("clip", "possible") and tracks:
        # a held-out log known to show a police car: its best track, however low v8 scores it
        best = max(range(len(tracks)), key=lambda k: max(score(p, j) for p, j in tracks[k]))
        if max(score(p, j) for p, j in tracks[best]) >= args.fallback_score:
            police.append(best)
    fragment = {}
    for tr in tracks:
        ps = {p for p, _ in tr}
        for pj in tr:
            fragment[pj] = ps
    frames = [{(p, j): boxes[p][j] for j in keep[p]} for p in range(len(recs))]
    in_police = {pj for k in police for pj in tracks[k]}
    window = int(round(args.ext_s * fps))
    apps = {}
    out: list[dict] = []
    seen: set = set()
    for k in police:
        tr = tracks[k]
        best_score = max(score(p, j) for p, j in tr)
        ext = extend_track({p: boxes[p][j] for p, j in tr}, frames, fragment, window, exclude=in_police)
        cand = []
        core_t = [recs[p]["t"] for p, _ in tr]
        for role, pairs in (("core", tr), ("extension", sorted(ext.items()))):
            for p, j in pairs:
                if role == "extension":
                    j = j[1]
                rec = recs[p]
                if p not in apps:
                    apps[p] = app_candidates(all_boxes(rec), rec["w"], rec["h"])
                v = rec["veh"][j]
                it = base_item(g, rec, v[2:6], labels, v[6], det=v, app=apps[p], j=j)
                it.update(role=role, track=f"t{k}", track_len=len(tr), track_best_police=round(best_score, 4),
                          track_role=role, key=(p, j))
                if role == "extension":
                    it["ext_dt"] = round(min(abs(rec["t"] - t) for t in core_t), 2)
                ti = truth_iou(p, j)
                if truth:
                    it["truth_iou"] = round(ti, 3)
                    it["truth"] = "confirmed" if ti >= 0.3 else "clip"
                    it["v8_box"] = ti >= 0.5
                cand.append(it)
        picks = pick_frames(cand, args.per_track, args.min_dt)
        for rank, it in enumerate(picks):
            if it["key"] not in seen:
                seen.add(it["key"])
                it["rank"] = rank
                if rank == 0:
                    it["track_role"] = "best"
                out.append(it)
    if args.per_clip and len(out) > args.per_clip:
        out = sorted(out, key=lambda it: (it["rank"], -it["track_best_police"], it["track"]))[: args.per_clip]
    return out


def v8_fields(it: dict, v8: V8Index) -> dict:
    kind, group = it["kind"], it["group"]
    if kind == "commons_photo":
        # a file in two categories is scanned once, so look it up under every class v8 could have filed it
        stem = group.split("/", 1)[1]
        s = set().union(*(v8.photo_splits(c, stem) for c in ("police", "ambulance", "fire", "civilian")))
        match = ("same_box" if it.get("is_largest") else "same_photo") if s else ""
    elif kind in ("argo_heldout", "argo_trained"):
        s = v8.clip_splits(group)
        fs = v8.frame.get((group, int(it["frame"])), set()) if kind == "argo_trained" else set()
        match = ("same_box" if fs and it.get("v8_box") else "same_frame" if fs else "same_clip") if s else ""
    elif kind == "bdd_mined":
        s = v8.bdd.get(Path(it["source_file"]).stem, set())
        match = ("same_box" if it["truth_iou"] != "" and float(it["truth_iou"]) >= 0.5 else "same_frame") if s else ""
    else:
        s, match = set(), ""
    return {"v8_split": splits_str(s), "in_v8_train": int("train" in s), "v8_match": match}


def read_video_frames(path: str, wanted: set[int]) -> dict[int, np.ndarray]:
    """Decode a clip from the start and keep the wanted frames (counted as VideoSource counts them)."""
    out: dict[int, np.ndarray] = {}
    if not wanted:
        return out
    cap = cv2.VideoCapture(path)
    idx, last = 0, max(wanted)
    while idx <= last:
        if not cap.grab():
            break
        if idx in wanted:
            ok, img = cap.retrieve()
            if ok:
                out[idx] = img
        idx += 1
    cap.release()
    return out


def index_row(it: dict) -> dict:
    h, w = it["img_h"], it["img_w"]
    x1, y1, x2, y2 = to_xyxy(it["box"])
    row = {c: it.get(c, "") for c in INDEX_COLS}
    row.update(cx=f"{it['box'][0]:.5f}", cy=f"{it['box'][1]:.5f}", bw=f"{it['box'][2]:.5f}",
               bh=f"{it['box'][3]:.5f}", x1=int(round(max(0.0, x1) * w)), y1=int(round(max(0.0, y1) * h)),
               x2=int(round(min(1.0, x2) * w)), y2=int(round(min(1.0, y2) * h)))
    for lab in ("ambulance", "civilian", "fire", "police"):
        row[f"p_{lab}"] = f"{it['p'].get(lab, 0.0):.4f}"
    return row


def cmd_cut(args) -> None:
    root = Path(args.datasets) if args.datasets else datasets_root()
    out = Path(args.out) if args.out else root / "police_hidden_v1"
    v8 = V8Index.load(Path(args.v8_crops))
    if not v8.counts:
        raise SystemExit(f"no crops under {args.v8_crops}: pass --v8-crops, the folder v8 was trained on")
    items: list[dict] = []
    stats = {}
    for kind in args.kinds:
        if not (out / "scan" / f"{kind}.jsonl").exists():
            print(f"[{kind}] not scanned, skipped")
            continue
        meta, recs = load_scan(out, kind)
        labels = meta["labels"]
        groups = {g["group"]: g for g in meta["groups"]}
        got: list[dict] = []
        if kind in VIDEO_KINDS:
            for name, rs in recs.items():
                got += video_items(groups[name], rs, labels, args)
        elif kind in ("roadwork", "bdd_mined"):
            for g, rec in merge_frames([(groups[name], rs[0]) for name, rs in recs.items()]):
                got += truth_items(g, rec, labels)
        else:
            cands = [it for name, rs in recs.items()
                     for it in photo_items(groups[name], rs[0], labels, args.photo_min_police, args.other_min_police)]
            for it in cands:
                it.update(v8_fields(it, v8))
                it["used"] = it["v8_split"] != "none"
            got = pick_photo_boxes(cands, args.photo_crops, args.hinted_share, args.per_photo)
            stats["commons_photo_candidates"] = len(cands)
        for it in got:
            it.update(v8_fields(it, v8))
        items += got
        stats[kind] = {"crops": len(got), "sources": len({it["group"] for it in got}),
                       "hinted": sum(bool(it["hinted"]) for it in got),
                       "in_v8_train": sum(it["in_v8_train"] for it in got),
                       "police_ge_0.85": sum(it["score"] >= 0.85 for it in got)}
        print(f"[{kind}] {json.dumps(stats[kind])}", flush=True)
    print(f"total {len(items)} crops")
    if args.dry_run or not items:
        return
    groups_size: dict[str, Counter] = defaultdict(Counter)
    for it in items:
        groups_size[it["shard_key"]][it["kind"]] += 1
    shard_of = assign_shards(groups_size, args.shards)
    for it in items:
        it["shard"] = shard_of[it["shard_key"]] + 1
    items.sort(key=lambda it: (it["shard"], KINDS.index(it["kind"]), it["shard_key"], it["group"], it["track"],
                               it["time_s"], it["box"]))
    for d in ("crops", "tiles"):
        (out / d).mkdir(parents=True, exist_ok=True)
        for old in (out / d).glob("[0-9][0-9][0-9][0-9]_*.jpg"):      # a new cut renumbers the crops
            old.unlink()
    for i, it in enumerate(items):
        it["crop_id"] = i + 1
        tail = f"_f{it['frame']}" if it["kind"] in VIDEO_KINDS else ""
        name = f"{i + 1:04d}_{KIND_TAG[it['kind']]}_{slug(it['group'].split('/')[-1], 40)}{tail}"
        it["crop_file"], it["tile_file"] = f"crops/{name}.jpg", f"tiles/{name}.jpg"
    by_shard: dict[int, list] = defaultdict(list)
    for it in items:
        by_shard[it["shard"]].append(it)
    for s, lst in by_shard.items():
        for it, (sheet, tile, _, _) in zip(lst, sheet_layout(len(lst))):
            it["sheet"], it["tile"] = sheet, tile
    write_images(items, out)
    with (out / "index.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, INDEX_COLS)
        wr.writeheader()
        for it in items:
            wr.writerow(index_row(it))
    shard_info = []
    for s, lst in sorted(by_shard.items()):
        d = out / f"shard{s}"
        d.mkdir(exist_ok=True)
        for old in d.glob("sheet_*.png"):
            old.unlink()
        with (d / "sheets.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["sheet", "tile", "row", "col", "crop_id", "crop_file", "tile_file", "kind", "group", "track"])
            for it, (sheet, tile, r, c) in zip(lst, sheet_layout(len(lst))):
                wr.writerow([f"sheet_{sheet:03d}.png", tile, r, c, it["crop_id"], it["crop_file"], it["tile_file"],
                             it["kind"], it["group"], it["track"]])
        n_sheets = (len(lst) + 15) // 16
        for sh in range(n_sheets):
            part = lst[sh * 16:(sh + 1) * 16]
            tiles = [cv2.imread(str(out / it["tile_file"])) for it in part]
            tiles = [t if t is not None else np.full((TILE_PX, TILE_PX, 3), 114, np.uint8) for t in tiles]
            title = f"shard{s}  sheet {sh + 1:03d}/{n_sheets:03d}  crops {part[0]['crop_id']}-{part[-1]['crop_id']}"
            cv2.imwrite(str(d / f"sheet_{sh + 1:03d}.png"), render_sheet(tiles, title))
        kinds = Counter(it["kind"] for it in lst)
        shard_info.append({"shard": f"shard{s}", "crops": len(lst), "sheets": n_sheets,
                           "ids": [lst[0]["crop_id"], lst[-1]["crop_id"]], "kinds": dict(kinds),
                           "shard_keys": len({it["shard_key"] for it in lst})})
    summary = {"crops": len(items), "kinds": stats, "shards": shard_info, "v8_crops": str(args.v8_crops),
               "args": {k: v for k, v in vars(args).items() if k != "func"}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(shard_info, indent=1))


def write_images(items: Sequence[dict], out: Path) -> None:
    by_src: dict[str, list] = defaultdict(list)
    for it in items:
        by_src[it["src"]].append(it)
    for n, (src, lst) in enumerate(sorted(by_src.items())):
        if lst[0]["kind"] in VIDEO_KINDS:
            frames = read_video_frames(src, {int(it["frame"]) for it in lst})
        else:
            img = read_image(src, keep_orientation=bool(lst[0].get("keep_orientation")))
            frames = {0: img} if img is not None else {}
        for it in lst:
            img = frames.get(int(it["frame"]))
            if img is None:
                print(f"[warn] {src}: frame {it['frame']} not readable", file=sys.stderr)
                continue
            cv2.imwrite(str(out / it["crop_file"]), square_crop(img, it["box"], PAD, CROP_PX),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / it["tile_file"]), render_tile(img, it["box"], str(it["crop_id"])),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        if (n + 1) % 200 == 0:
            print(f"  images: {n + 1}/{len(by_src)} sources", flush=True)


# ---------------------------------------------------------------------------------------------- survey
def cmd_survey(args) -> None:
    """Count the police imagery on hand per source, with licences, and what v8 was trained on."""
    root = Path(args.datasets) if args.datasets else datasets_root()
    out: dict = {}
    for folder in ("police", "ambulance", "fire"):
        d = root / "commons_vehicles" / folder
        meta = read_meta_jsonl(d / "meta.jsonl")
        n = sum(1 for e in os.scandir(d) if e.name.lower().endswith(".jpg")) if d.is_dir() else 0
        out[f"commons_vehicles/{folder}"] = {"photos": n,
                                             "licences": dict(Counter(m.get("licence", "?") for m in meta.values()))}
    for base in ("commons_videos", "commons_hazard_videos", "commons_crash_videos"):
        b = root / base
        for d in (sorted(p for p in b.iterdir() if p.is_dir()) if b.is_dir() else []):
            meta = read_meta_jsonl(d / "meta.jsonl")
            clips = [p for p in d.iterdir() if p.suffix.lower() in VIDEO_EXT]
            out[f"{base}/{d.name}"] = {"clips": len(clips), "seconds": round(sum(
                float(meta.get(p.name, {}).get("duration") or 0) for p in clips)),
                "licences": dict(Counter(meta.get(p.name, {}).get("licence", "?") for p in clips))}
        if b.is_dir() and not any(p.is_dir() for p in b.iterdir()):
            out[base] = {"clips": sum(1 for p in b.iterdir() if p.suffix.lower() in VIDEO_EXT)}
    rw = roadwork_groups(root) if (root / "roadwork" / "annotations").is_dir() else []
    out["roadwork"] = {"images": len(rw), "police_boxes": sum(len(g.extra["truth"]) for g in rw),
                       "occluded": sum(t[4] for g in rw for t in g.extra["truth"]),
                       "videos_or_runs": len({g.shard_key for g in rw}), "licence": LICENCE["roadwork"]}
    truth = parse_truth_file(Path(args.truth))
    out["argoverse2/held_out_police"] = {"logs": len(truth), "fullrate": sum(
        (root / "argoverse2" / "fullrate_police" / f"{c}.mp4").exists() for c in truth), "licence": LICENCE["argo"]}
    v8 = V8Index.load(Path(args.v8_crops))
    pc = v8.police_clips()
    at = argo_truth(root)
    out["argoverse2/trained_police"] = {"clips": len(pc), "truth_boxes": sum(len(b) for c in pc for b in at.get(c, {}).values()),
                                        "licence": LICENCE["argo"]}
    for d in ("mined_vehicles/police", "mined_tracks/police"):
        p = root / d
        names = os.listdir(p) if p.is_dir() else []
        out[d] = dict(Counter(n.split("_", 1)[0] if d.startswith("mined_vehicles") else "tracks" for n in names))
    out["v8_crops"] = {"root": str(args.v8_crops), "counts": v8.summary()}
    print(json.dumps(out, indent=1))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "sources.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--datasets", help="datasets root (default: wazeomatic/paths.py)")
    common.add_argument("--out", help="output folder (default <datasets>/police_hidden_v1)")
    common.add_argument("--v8-crops", default=str(datasets_root() / "vehicle_crops"),
                        help="the crops v8 was trained on (train/ and val/ class folders; default "
                             "<datasets>/vehicle_crops). Pass the build v8 came from if that copy is older")
    common.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS))
    common.add_argument("--truth", default=str(ROOT / "configs" / "police_truth_argoverse.txt"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("survey", parents=[common], help="count the police imagery per source")
    sp.set_defaults(func=cmd_survey)

    sp = sub.add_parser("scan", parents=[common], help="run the detector and v8 over the sources")
    sp.add_argument("--coco-model", default=str(ROOT / "models" / "coco_yolo11n.onnx"))
    sp.add_argument("--vehicle-model", default=str(ROOT / "models" / "vehicle_cls.onnx"))
    sp.add_argument("--det-conf", type=float, default=0.25,
                    help="detector threshold, below the app's 0.35 so weak boxes of half-hidden cars are kept")
    sp.add_argument("--threads", type=int, default=4)
    sp.add_argument("--video-fps", type=float, default=10.0, help="frames a second sampled from the clips")
    sp.add_argument("--argo-extra", nargs="*", default=["7f7e4709"],
                    help="held-out clips scanned as 'possible' police (the truth file's too-small-to-tell one)")
    sp.add_argument("--photo-folders", nargs="+", default=["police", "ambulance", "fire"],
                    help="commons_vehicles folders scanned; the first holding a file keeps it")
    sp.add_argument("--limit", type=int, default=0, help="first N sources per kind (a smoke run)")
    sp.add_argument("--fresh", action="store_true", help="rescan from the start instead of resuming")
    sp.set_defaults(func=cmd_scan)

    sp = sub.add_parser("cut", parents=[common], help="pick the crops, write crops, index and contact sheets")
    sp.add_argument("--shards", type=int, default=3)
    sp.add_argument("--track-score", type=float, default=0.3, help="a police track: frames at this police score")
    sp.add_argument("--track-hits", type=int, default=2, help="a police track: this many such frames")
    sp.add_argument("--fallback-score", type=float, default=0.1,
                    help="held-out log without a police track: its best track if it reaches this")
    sp.add_argument("--link-iou", type=float, default=0.3)
    sp.add_argument("--link-gap", type=int, default=3, help="frames a track may miss")
    sp.add_argument("--link-area", type=float, default=2.0, help="area change allowed from frame to frame")
    sp.add_argument("--ext-s", type=float, default=1.5, help="seconds searched beyond each end of a police track")
    sp.add_argument("--per-track", type=int, default=8)
    sp.add_argument("--min-dt", type=float, default=0.5, help="seconds between two crops of one track")
    sp.add_argument("--per-clip", type=int, default=40)
    sp.add_argument("--photo-crops", type=int, default=420)
    sp.add_argument("--photo-min-police", type=float, default=0.10)
    sp.add_argument("--other-min-police", type=float, default=0.30,
                    help="police score a box of an ambulance or fire photo needs")
    sp.add_argument("--hinted-share", type=float, default=0.75,
                    help="share of photo crops partly covered (cover_front >= 0.15) or cut by the frame edge")
    sp.add_argument("--per-photo", type=int, default=2)
    sp.add_argument("--dry-run", action="store_true", help="print the counts, write nothing")
    sp.set_defaults(func=cmd_cut)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
