"""Hold back, in the dark, the reports that are not trusted there.

What is held and why (docs/waze-coverage.md, "Night and bad weather"; ``tools/eval_conditions.py``):

* Pothole. On BDD100K stills the pothole class fires on 10 of 1,000 clear night frames against 2 of 1,000
  clear daytime frames from the same cameras, and on 19 of 2,300 night frames in all, every one of them on
  lane paint, a road marking or a drain grate lit by the headlights.
* Crash, Broken traffic light and Traffic. Their evidence is light itself (flashing lamps,
  lamps that are or are not lit, how much the picture changes from frame to frame), they need video, and
  there is no night video to measure them on. They are daylight only until there is.
* Car on shoulder (opt in). It was measured on daylight highway video only, and an unlit car parked beside
  a dark road is seen late or not at all.

Construction, Blocked lane, Object, Animal, Police and the weather reports are not held: on the same stills
none of them fires more often at night than in daylight (Construction about a quarter as often).

The light level is the median luma (0.299 R + 0.587 G + 0.114 B, 0-255) of a grid of ``grid`` points over
``region``, the upper part of the picture (sky, buildings, trees), after the camera's own exposure. It tells
night from day better than the road ahead, which the headlights light: under 40 on 89 % of the night stills
and on 1.5 % of the daytime ones, roughly half of which are night or dusk frames labelled as day and most of
the rest tunnels, elevated railways and bridges. The level is smoothed with a time constant of ``smooth_s``
seconds and the state changes with hysteresis: dark when the smoothed level stays below ``dark_below`` for
``hold_s`` seconds, light again when it stays above ``light_above`` for ``hold_s``. Dusk and a tunnel therefore
switch it once, not on every frame. The first frame sets the state at once, so a run that starts at night is
guarded from its first frame (and one that starts in an underpass or a car park is held until it is out).
On 150 minutes of daylight Argoverse video (``tools/eval_light_guard.py``) the state never turned dark after
the first frame; the lowest level held for 3 s was 41, under trees in sunshine, so the margin to 40 is small.

While dark, a hazard type in ``dark_hazards`` that qualifies in the report manager is not sent; it is
counted as held back with the reason ``"dark"`` (``ReportManager.held_back_by_reason``). The guard knows
nothing about detections: ``ReportManager`` asks it ``held_reason(hazard_type)``.

``LightGuard.kt`` in the Android app is the twin of this file: same defaults, same sampling grid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

DARK = "dark"

# hazard types held back while dark (see the module docstring for the numbers behind each)
DEFAULT_DARK_HAZARDS: tuple[str, ...] = (
    "HAZARD_ON_ROAD_POTHOLE",
    "CRASH",
    "CRASH_OTHER_SIDE",
    "HAZARD_ON_ROAD_TRAFFIC_LIGHT",
    "TRAFFIC_HEAVY",
    "TRAFFIC_STANDSTILL",
    "HAZARD_SHOULDER_CAR_STOPPED",
)

# what the status line calls each held type
SHORT_NAMES = {
    "HAZARD_ON_ROAD_POTHOLE": "pothole",
    "HAZARD_ON_ROAD_CONSTRUCTION": "construction",
    "HAZARD_ON_ROAD_OBJECT": "object",
    "CRASH": "crash",
    "CRASH_OTHER_SIDE": "crash",
    "HAZARD_ON_ROAD_TRAFFIC_LIGHT": "signal",
    "TRAFFIC_HEAVY": "traffic",
    "TRAFFIC_STANDSTILL": "traffic",
    "HAZARD_SHOULDER_CAR_STOPPED": "shoulder",
    "POLICE": "police",
    "POLICE_OTHER_SIDE": "police",
}


@dataclass
class LightGuardConfig:
    region: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.45)   # x1, y1, x2, y2: the upper part
    grid: tuple[int, int] = (32, 12)       # sample points across and down the region
    dark_below: float = 40.0               # smoothed level below this (for hold_s) turns the dark state on
    light_above: float = 55.0              # and above this (for hold_s) turns it off again
    smooth_s: float = 2.0                  # time constant of the exponential smoothing, seconds
    hold_s: float = 3.0                    # how long the smoothed level must stay past a threshold
    dark_hazards: tuple[str, ...] = field(default_factory=lambda: DEFAULT_DARK_HAZARDS)


def grid_points(width: int, height: int, region: Sequence[float], grid: Sequence[int]) -> tuple[list[int], list[int]]:
    """Pixel columns and rows of the sample grid: the centres of ``grid`` cells over ``region``. The Kotlin twin
    (``LightGuard.gridPoints``) computes the same integers."""
    x1, y1, x2, y2 = region
    nx, ny = int(grid[0]), int(grid[1])
    xs = [min(width - 1, max(0, int((x1 + (i + 0.5) * (x2 - x1) / nx) * width))) for i in range(nx)]
    ys = [min(height - 1, max(0, int((y1 + (j + 0.5) * (y2 - y1) / ny) * height))) for j in range(ny)]
    return xs, ys


def light_level(frame_bgr: np.ndarray, region: Sequence[float] = LightGuardConfig.region,
                grid: Sequence[int] = LightGuardConfig.grid) -> float:
    """Median luma (0-255) of the grid points of ``region`` on a BGR frame."""
    h, w = frame_bgr.shape[:2]
    xs, ys = grid_points(w, h, region, grid)
    px = frame_bgr[np.ix_(ys, xs)].reshape(-1, 3).astype(np.float64)
    luma = 0.114 * px[:, 0] + 0.587 * px[:, 1] + 0.299 * px[:, 2]
    return float(np.median(luma))


def status_text(dark_hazards: Sequence[str]) -> Optional[str]:
    """"Dark: pothole, crash, ... reports paused" for these held types; None when nothing is held."""
    names: list[str] = []
    for t in dark_hazards:
        n = SHORT_NAMES.get(t, t.lower())
        if n not in names:
            names.append(n)
    return f"Dark: {', '.join(names)} reports paused" if names else None


class LightGuard:
    """Light level and the dark state with hysteresis. ``update`` once per frame with the frame time."""

    reasons: tuple[str, ...] = (DARK,)

    def __init__(self, cfg: LightGuardConfig | None = None):
        self.cfg = cfg or LightGuardConfig()
        self.level: Optional[float] = None     # smoothed light level; None before the first frame
        self.dark = False
        self.changes = 0                       # state changes after the first frame (flicker shows here)
        self._last_ts: Optional[float] = None
        self._since: Optional[float] = None    # when the level first stood past the opposite threshold
        self._status = status_text(self.cfg.dark_hazards)

    def update(self, ts: float, frame_bgr: np.ndarray) -> bool:
        """Feed one frame; returns whether the dark state is on."""
        return self.update_level(ts, light_level(frame_bgr, self.cfg.region, self.cfg.grid))

    def update_level(self, ts: float, raw: float) -> bool:
        """Feed one frame's light level (``light_level``); returns whether the dark state is on."""
        c = self.cfg
        if self.level is None or self._last_ts is None:
            self.level = float(raw)
            self.dark = self.level < c.dark_below
            self._last_ts = ts
            return self.dark
        dt = min(max(ts - self._last_ts, 0.0), 10.0)
        self._last_ts = ts
        a = 1.0 - float(np.exp(-dt / c.smooth_s)) if c.smooth_s > 0 else 1.0
        self.level += a * (float(raw) - self.level)
        past = self.level > c.light_above if self.dark else self.level < c.dark_below
        if not past:
            self._since = None
        elif self._since is None:
            self._since = ts
        if self._since is not None and ts - self._since >= c.hold_s:
            self.dark = not self.dark
            self.changes += 1
            self._since = None
        return self.dark

    def held_reason(self, hazard_type: str) -> Optional[str]:
        """``"dark"`` when this hazard type is held back now, else None (the ReportManager guard hook)."""
        if self.dark and hazard_type in self.cfg.dark_hazards:
            return DARK
        return None

    def status(self) -> Optional[str]:
        """The status-line note while reports are held back, else None."""
        return self._status if self.dark else None


def add_light_guard_args(ap) -> None:
    """``--no-light-guard``: the CLI side of the app's ``light_guard`` setting (on by default)."""
    ap.add_argument("--no-light-guard", action="store_true",
                    help="report in the dark too: no dark state, nothing held back for the light level "
                         "(wazeomatic/light_guard.py)")


def light_guard_from_args(args) -> Optional[LightGuard]:
    """The guard the pipeline and the report manager share, or None with ``--no-light-guard``."""
    return None if getattr(args, "no_light_guard", False) else LightGuard()
