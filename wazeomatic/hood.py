"""Estimate how much of the bottom of the frame is the car itself (hood, dashboard, wipers).

A phone on the windscreen sees a different amount of dashboard on every car and mount, and the
fixed 10 % hood zone of ``ReportConfig`` turned out too small on the test clips: the dashboard
air vent at 82 % of the frame height was reported as a pothole. Raw frame-to-frame motion does
not find the dashboard (a glossy dash reflects the moving scene, and smooth near asphalt has
little texture), but *persistent structure* does: in a running average of the frames the
dashboard's edges (vents, dash rim, wiper rest) stay sharp while the road and the scenery blur
into a smooth gradient.

Per frame:

* the frame is reduced to a small grey image (default 160 x 90) and folded into an exponential
  moving average (``alpha``);
* the Sobel edge energy of the current frame is accumulated per row band (``rows`` bands), or per
  cell of ``rows`` bands by ``cols`` column blocks with ``sides``.

The estimate (after ``min_frames`` frames) is the edge energy of the averaged image divided by
the mean instantaneous edge energy: close to 1 where the picture never changes, low where it
streams past. Bands are counted from the bottom up while the ratio is at least ``persist``
(0.45). The result is clamped to ``min_frac`` .. ``max_frac``, and it is left unchanged while the
scene itself looks static (standing still, featureless night road) or too dark to judge.

Default rule: the ratio of each band over the whole width, and the line is the count of still
bands. On the two CC0 test clips (the car ends at 20 % of the height, the vent's box at 16.8 %)
it finds the dashboard, but on six of eight UK Road DashCam clips (the car ends at 17-22.5 % at
the left edge, 11-16 % in the middle) it sits at 33-40 % for most of each drive: the A-pillar and
the mount at the edges, and lane lines, the car ahead and the dashboard's reflection in the glass
in the middle, stand still in the picture far above the car, and faint still structure over
smooth near asphalt passes too.

``sides`` (2026-11-29, off by default; ``--hood-sides``, the phone's ``hood_sides``): the ratio
is read from the side quarters of the width without the outermost block, each cell's
instantaneous edge energy gets a floor of ``floor`` (a quarter) of the scene's typical cell (the
median over the middle third of the frame), and the line is the upper quartile of the last
``window`` counts plus ``margin`` (half a band). On the two UK clips of assets/videos (the car
ends at 22.5 %) its median is 25 % against 38.9 % for the default rule, but the near road it
gives back holds worn lane paint that the hazard model calls a pothole: a false Pothole report
on uk_dashcam_002 in the clip check and on 002 and 006 in the 8-drive check, so it is not the default. The numbers per clip are in
docs/model-research.md (dashboard and hood zone).

``hood_frac`` is the fraction of the frame height to ignore. The Android app has the same
logic in ``HoodEstimator.kt``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class HoodEstimator:
    min_frac: float = 0.10       # never less than the configured hood zone
    max_frac: float = 0.40       # never more than this, whatever the picture says
    width: int = 160
    height: int = 90
    rows: int = 18               # row bands (5.6 % of the height each)
    alpha: float = 0.05          # EMA weight of a new frame
    persist: float = 0.45        # band is "car" when mean-image edges / instantaneous edges >= this
    min_frames: int = 30         # frames before the estimate is trusted (3 s at 10 fps)
    min_edge: float = 2.0        # mean instantaneous edge energy below this = too dark/flat to judge
    sides: bool = False          # the side-quarter rule of 2026-11-29; off: whole-width bands
    cols: int = 16               # sides: column blocks (6.25 % of the width each)
    floor: float = 0.25          # sides: added to each cell's instantaneous edges, times the scene's median cell
    margin: float = 0.5          # sides: bands above the last still band
    window: int = 300            # sides: counts kept; the line is their upper quartile (30 s at 10 fps)
    hood_frac: float = field(init=False)
    frames: int = field(init=False, default=0)
    _ema: np.ndarray | None = field(init=False, default=None, repr=False)
    _edge_sum: np.ndarray | None = field(init=False, default=None, repr=False)
    _band: int = field(init=False, default=5, repr=False)
    _block: int = field(init=False, default=10, repr=False)
    _counts: deque = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.hood_frac = self.min_frac
        self._band = self.height // self.rows
        self.height = self._band * self.rows
        if self.sides:
            self._block = self.width // self.cols
            self.width = self._block * self.cols
        self._counts = deque(maxlen=self.window)

    def _reduce(self, frame_bgr: np.ndarray) -> np.ndarray:
        """8-bit grey, area-averaged in float to width x height (EgoMotion.grey_small; ImageOps.greySmall on
        the phone, pinned to this in HoodEstimatorTest)."""
        import cv2

        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        return cv2.resize(g.astype(np.float32), (self.width, self.height), interpolation=cv2.INTER_AREA)

    def _edges(self, img: np.ndarray) -> np.ndarray:
        """Mean |Sobel x| + |Sobel y| (3x3, borders reflected) per row band, or per cell (rows x cols, top left
        first) with ``sides``."""
        import cv2

        e = np.abs(cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3))
        if self.sides:
            return e.reshape(self.rows, self._band, self.cols, self._block).mean(axis=(1, 3))
        return e.reshape(self.rows, self._band, self.width).mean(axis=(1, 2))

    def side_blocks(self) -> list[int]:
        """Column blocks the side rule reads: the side quarters without the outermost block."""
        q = self.cols // 4
        return list(range(1, 1 + q)) + list(range(self.cols - 1 - q, self.cols - 1))

    def update(self, frame_bgr: np.ndarray) -> float:
        """Feed one frame; returns the current hood fraction."""
        small = self._reduce(frame_bgr)
        edges = self._edges(small)
        if self._ema is None:
            self._ema = small.copy()
            self._edge_sum = edges.copy()
        else:
            self._ema = (1 - self.alpha) * self._ema + self.alpha * small
            self._edge_sum += edges
        self.frames += 1
        if self.frames >= self.min_frames:
            self.hood_frac = self._estimate()
        return self.hood_frac

    def _parts(self) -> tuple[np.ndarray, np.ndarray]:
        """Side rule, per cell: edges of the averaged image, and the mean instantaneous edges plus the floor."""
        inst = self._edge_sum / max(self.frames, 1)
        middle = inst[self.rows // 3: (2 * self.rows) // 3]
        return self._edges(self._ema), inst + self.floor * float(np.median(middle))

    def ratios(self) -> np.ndarray:
        """Per band, top to bottom: the persistent-edge ratio the line is read from (whole width; with ``sides``
        the side blocks, floored)."""
        if not self.sides:
            inst = self._edge_sum / max(self.frames, 1)
            return self._edges(self._ema) / (inst + 1e-6)
        ema, den = self._parts()
        s = self.side_blocks()
        return ema[:, s].sum(axis=1) / (den[:, s].sum(axis=1) + 1e-6)

    def _estimate(self) -> float:
        inst = self._edge_sum / max(self.frames, 1)
        if float(inst.mean()) < self.min_edge:
            return self.hood_frac  # dark or featureless: nothing to learn from
        if self.sides:
            ema, den = self._parts()
            whole = ema.sum(axis=1) / (den.sum(axis=1) + 1e-6)
            s = self.side_blocks()
            r = ema[:, s].sum(axis=1) / (den[:, s].sum(axis=1) + 1e-6)
        else:
            whole = r = self.ratios()
        if float(np.median(whole[self.rows // 3: (2 * self.rows) // 3])) >= self.persist:
            return self.hood_frac  # the scene itself is not moving (standing still): keep the estimate
        static_rows = 0
        for v in r[::-1]:  # bottom band first
            if v < self.persist:
                break
            static_rows += 1
        if not self.sides:
            return float(min(self.max_frac, max(self.min_frac, static_rows / self.rows)))
        self._counts.append(static_rows)
        counts = sorted(self._counts)
        n = counts[(3 * (len(counts) - 1)) // 4]  # upper quartile: a few busy frames cannot let the car in
        return float(min(self.max_frac, max(self.min_frac, (n + self.margin) / self.rows)))
