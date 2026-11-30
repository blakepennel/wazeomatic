"""Hazard > Car on shoulder: a vehicle standing beside the road on our side while we drive fast.

This rule works on the ground plane only: it uses no optical flow and no road fit, whose speed reads well under
the true one on fast roads (docs/waze-coverage.md, Car on shoulder). Each car, truck or bus box is placed on a
flat road with the camera geometry of ``SceneConfig`` (the point where its bottom edge meets the road), and boxes
are linked frame to frame into tracks on that plane. A vehicle that stands comes nearer at our own speed; one that
drives our way comes nearer at the difference of the two speeds. A track's closing speed is read twice:

* from the ground point: minus the least-squares slope of its distance ahead over time;
* from the box's growth: a box's height goes as one over the distance, so the distances K / height, with K the
  mean of distance times height over the track, come nearer at the closing speed too. This one does not move when the road pitches (a crest, a dip, the car
  nodding), which shifts the horizon and with it every ground point; with a narrow lens a far vehicle that keeps
  its distance can read as one coming nearer fast from the ground point alone.

The rule:

* **Beside the road, our side.** The ground point lies ``min_dist_m`` to ``max_dist_m`` ahead and
  ``min_offset_m`` to ``max_offset_m`` to the drive side (right in right-hand traffic).
* **Standing, and we drive fast.** The track has ``min_boxes`` boxes over ``min_span_s`` or more, and its two
  closing speeds agree: the larger is at most ``max_disagree`` times the smaller (a box that grows much faster
  than its ground point comes nearer is a vehicle turning towards us or a box that changes shape). Without GPS
  both closing speeds are ``min_closing_mps`` (90 km/h) or more: a vehicle on our side comes nearer at most as
  fast as we drive, so this alone says we drive at least that fast, and town and country roads cannot reach it.
  With a fresh GPS speed, GPS says that instead: it must have been at ``highway_mps`` or more on ``highway_frac``
  of the last ``highway_hold_s`` (a fast road, not one fast moment), and both closing speeds must lie within
  ``gps_ratio`` of it.
* **Seen from behind.** The track's median box is at most ``max_aspect`` times as wide as tall in pixels: a
  vehicle parked across the road, in a drive or waiting at a junction mouth shows its side.
* **Not a police car.** The vehicle classifier adds its police box beside the COCO box and keeps the COCO one, so a
  vehicle box that a police box (``police_vehicle``, ``_pending`` or ``_moving``) of ``police_conf`` or more covers
  (IoU ``police_iou`` or more) is left out: that is a Police report, not this one. ``police_conf`` is the report
  manager's Police floor; under it the classifier is not sure and the box counts as any vehicle.

Each frame in which a vehicle meets all of this gives a ``scene_car_on_shoulder`` box; the report manager's hit
rule and cooldown do the rest. The distances scale with the camera geometry (field of view and mount height
scale them, a horizon set too high shortens far ones), so the rule needs ``--camera-geometry`` measured for the
mount. The Kotlin twin is ``ShoulderCars.kt``.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence

from .schema import Detection

LABEL = "scene_car_on_shoulder"
VEHICLES = ("car", "truck", "bus")
POLICE_LABELS = ("police_vehicle", "police_vehicle_pending", "police_vehicle_moving")


@dataclass
class ShoulderConfig:
    min_conf: float = 0.35
    min_box_px: int = 28               # least box side in pixels
    # the rule's zone on the road
    min_dist_m: float = 8.0
    max_dist_m: float = 60.0
    min_offset_m: float = 3.5          # the box's middle; nearer is mostly the next lane (its middle 3.7 m over)
    max_offset_m: float = 8.0
    # tracks on the ground plane (boxes are followed in a wider zone, so a track has its history on entering)
    track_dist_m: tuple = (6.0, 70.0)
    track_offset_m: tuple = (1.5, 10.0)
    max_gap_s: float = 0.6             # a track missing longer than this ends
    side_gate_m: float = 1.5           # a box continues a track within this to the side ...
    slack_m: float = 4.0               # ... and within this of where it should be ahead
    max_closing_mps: float = 45.0      # ... coming nearer at most this fast
    window: int = 12                   # newest boxes of a track that count
    min_boxes: int = 4
    min_span_s: float = 0.5
    # standing and fast
    min_closing_mps: float = 25.0      # 90 km/h, from the ground point and from the box's growth alike
    max_disagree: float = 1.25         # larger closing speed / smaller one
    max_aspect: float = 2.2            # box width / height in pixels, median over the track
    gps_ratio: tuple = (0.7, 1.4)      # closing speed / GPS speed
    highway_mps: float = 25.0
    highway_hold_s: float = 15.0
    highway_frac: float = 0.8
    # a vehicle box a police box covers is the Police rule's (police_conf: the report manager's Police floor)
    police_conf: float = 0.85
    police_iou: float = 0.9


def _iou(a, b) -> float:
    """Intersection over union of two (cx, cy, w, h) boxes."""
    ix = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2)
    iy = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return 0.0 if union <= 0 else inter / union


def _slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Least-squares slope of ys over xs; 0 when the xs do not spread."""
    n = len(xs)
    xm, ym = sum(xs) / n, sum(ys) / n
    num = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
    den = sum((x - xm) * (x - xm) for x in xs)
    return 0.0 if den <= 0 else num / den


class _Track:
    __slots__ = ("pts", "last_t")

    def __init__(self, t: float, ahead: float, side: float, shape: float, height_px: float, keep: int):
        self.pts: deque = deque()        # (t, ahead, side, box width / height in pixels, box height in pixels)
        self.last_t = t
        self.add(t, ahead, side, shape, height_px, keep)

    def add(self, t: float, ahead: float, side: float, shape: float, height_px: float, keep: int) -> None:
        self.pts.append((t, ahead, side, shape, height_px))
        while len(self.pts) > keep:
            self.pts.popleft()
        self.last_t = t

    def closing(self) -> float:
        """How fast the track comes nearer by its ground points (m/s): minus the slope of distance over time."""
        return -_slope([p[0] for p in self.pts], [p[1] for p in self.pts])

    def growth_closing(self) -> float:
        """How fast the track comes nearer by its box's growth (m/s): minus the slope over time of K / box height,
        K the mean of distance times box height (a box's height goes as one over its distance)."""
        k = sum(p[1] * p[4] for p in self.pts) / len(self.pts)
        return -_slope([p[0] for p in self.pts], [k / max(1.0, p[4]) for p in self.pts])


class ShoulderCars:
    def __init__(self, cfg: ShoulderConfig | None = None, horizon_y: float = 0.5, hfov_deg: float = 70.0,
                 cam_height_m: float = 1.3, drive_side: str = "right"):
        self.cfg = cfg or ShoulderConfig()
        self.horizon_y, self.hfov_deg, self.cam_height_m = horizon_y, hfov_deg, cam_height_m
        self.drive_side = drive_side
        self._tracks: list[_Track] = []
        self._gps: deque = deque()       # (t, m/s)
        self.highway = False             # the GPS condition, for the status line
        # this frame's tracks: (track, closing m/s by ground point, by growth, standing), for tools and tests
        self.last_tracks: list[tuple[_Track, float, float, bool]] = []

    # ---------------------------------------------------------------------------------- geometry
    def ground_point(self, bbox, aspect: float) -> Optional[tuple[float, float]]:
        """(metres ahead, metres to the drive side) where the box meets a flat road; None at or above the
        horizon."""
        dv = bbox[1] + bbox[3] / 2 - self.horizon_y
        if dv <= 1e-3:
            return None
        fy = 0.5 / math.tan(math.radians(self.hfov_deg) / 2) * aspect
        side = (bbox[0] - 0.5) * self.cam_height_m * aspect / dv
        return fy * self.cam_height_m / dv, side if self.drive_side == "right" else -side

    def _placed(self, dets: Sequence[Detection], w: int, h: int, hood_frac: float = 0.0
                ) -> list[tuple[Detection, float, float, float, float]]:
        """The vehicle boxes in the tracking zone: (box, metres ahead, metres to the drive side, box width /
        height in pixels, box height in pixels)."""
        cfg = self.cfg
        police = [d.bbox for d in dets if d.label in POLICE_LABELS and d.confidence >= cfg.police_conf]
        out = []
        for d in dets:
            if d.label not in VEHICLES or d.confidence < cfg.min_conf or \
                    min(d.bbox[2] * w, d.bbox[3] * h) < cfg.min_box_px:
                continue
            if hood_frac > 0 and d.bbox[1] + d.bbox[3] / 2 > 1.0 - hood_frac:
                continue                 # its bottom edge lies on the bonnet: a reflection, not the road
            if any(_iou(d.bbox, b) >= cfg.police_iou for b in police):
                continue                 # a police car: the Police rule's
            g = self.ground_point(d.bbox, w / h)
            if g is None:
                continue
            if cfg.track_dist_m[0] <= g[0] <= cfg.track_dist_m[1] and \
                    cfg.track_offset_m[0] <= g[1] <= cfg.track_offset_m[1]:
                hp = d.bbox[3] * h
                out.append((d, g[0], g[1], d.bbox[2] * w / max(1e-6, hp), hp))
        return out

    # ---------------------------------------------------------------------------------- GPS
    def _update_gps(self, t: float, gps_mps: Optional[float]) -> None:
        cfg = self.cfg
        if gps_mps is not None:
            self._gps.append((t, float(gps_mps)))
        while self._gps and t - self._gps[0][0] > cfg.highway_hold_s:
            self._gps.popleft()
        n = len(self._gps)
        fast = sum(1 for _, v in self._gps if v >= cfg.highway_mps)
        # the samples must reach back over most of the hold, or a fresh start would count as a fast road
        span = self._gps[-1][0] - self._gps[0][0] if n else 0.0
        self.highway = n > 0 and span >= cfg.highway_frac * cfg.highway_hold_s and fast >= cfg.highway_frac * n

    # ---------------------------------------------------------------------------------- tracks
    def _link(self, t: float, placed: list) -> list[_Track]:
        cfg = self.cfg
        self._tracks = [tr for tr in self._tracks if t - tr.last_t <= cfg.max_gap_s]
        pairs = []
        for i, tr in enumerate(self._tracks):
            lt, la, ls = tr.pts[-1][:3]
            dt = t - lt
            if dt <= 0:
                continue
            c = max(0.0, tr.closing()) if len(tr.pts) >= 2 else 0.0
            for j, p in enumerate(placed):
                ahead, side = p[1], p[2]
                ds = abs(side - ls)
                if ds > cfg.side_gate_m or not la - cfg.max_closing_mps * dt - cfg.slack_m <= ahead <= la + cfg.slack_m:
                    continue
                miss = min(abs(ahead - (la - c * dt)), abs(ahead - la))
                pairs.append((ds + miss / max(5.0, 0.2 * la), i, j))
        out: list[Optional[_Track]] = [None] * len(placed)
        used: set = set()
        for _, i, j in sorted(pairs):
            if i in used or out[j] is not None:
                continue
            used.add(i)
            self._tracks[i].add(t, *placed[j][1:], cfg.window)
            out[j] = self._tracks[i]
        for j, p in enumerate(placed):
            if out[j] is None:
                tr = _Track(t, *p[1:], cfg.window)
                self._tracks.append(tr)
                out[j] = tr
        return out  # type: ignore[return-value]

    def standing(self, tr: _Track, gps_mps: Optional[float]) -> tuple[float, float, bool]:
        """(closing speed by ground point, by growth, whether the track reads as a vehicle standing while we
        drive fast)."""
        cfg = self.cfg
        c, g = tr.closing(), tr.growth_closing()
        if len(tr.pts) < cfg.min_boxes or tr.pts[-1][0] - tr.pts[0][0] < cfg.min_span_s - 1e-6:
            return c, g, False
        if _median([p[3] for p in tr.pts]) > cfg.max_aspect:
            return c, g, False
        if min(c, g) <= 0 or max(c, g) > cfg.max_disagree * min(c, g):
            return c, g, False
        if gps_mps is None:
            return c, g, min(c, g) >= cfg.min_closing_mps
        lo, hi = cfg.gps_ratio[0] * gps_mps, cfg.gps_ratio[1] * gps_mps
        return c, g, self.highway and lo <= c <= hi and lo <= g <= hi

    # ---------------------------------------------------------------------------------- frame
    def update(self, t: float, w: int, h: int, dets: Sequence[Detection],
               gps_mps: Optional[float] = None, hood_frac: float = 0.0) -> list[Detection]:
        """One frame (``w`` x ``h`` pixels): ``scene_car_on_shoulder`` boxes of vehicles read as standing beside
        the road. ``gps_mps``: a fresh GPS speed, or None. ``hood_frac``: the bottom share of the frame the
        bonnet covers (the report manager's), whose boxes are left out."""
        cfg = self.cfg
        self._update_gps(t, gps_mps)
        placed = self._placed(dets, w, h, hood_frac)
        tracks = self._link(t, placed)
        out, self.last_tracks = [], []
        for (d, ahead, side, _, _), tr in zip(placed, tracks):
            c, g, ok = self.standing(tr, gps_mps)
            self.last_tracks.append((tr, c, g, ok))
            if ok and cfg.min_dist_m <= ahead <= cfg.max_dist_m and cfg.min_offset_m <= side <= cfg.max_offset_m:
                out.append(Detection(LABEL, d.confidence, d.bbox, model="scene"))
        return out


def _median(v: Sequence[float]) -> float:
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
