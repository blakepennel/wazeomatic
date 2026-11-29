"""Our speed and the distance driven, frame by frame, for the report offset of each event (docs/sprint2.md).

The speed is the GPS speed when there is a fresh one (``use_gps_speed`` on the phone), else the camera's own speed
from the road fit (``motion.PoliceMotion`` about once a second), else unknown. The road fit reads about 0.87 of
the true speed on Argoverse city driving and much less on faster roads (docs/waze-coverage.md, Car on shoulder),
and is not made while the car stands, so a stop leaves the speed unknown once the last sample is older than
``camera_hold_s``. The distance is the speed times the frame interval, summed; an interval without a speed counts
as a gap, and a distance across a gap is left unknown rather than guessed. Positions are never used. Twin of
Odometer.kt.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

CAMERA_HOLD_S = 3.0   # a camera sample stands for our speed this long (motion.MotionConfig.speed_hold_s)


@dataclass(frozen=True)
class EgoReading:
    """Our motion at one frame. ``odometer_m`` and ``gaps`` only mean something relative to another reading of the
    same Odometer; a reading made without one (``odometer_m`` None) has no distance."""

    t: float                              # frame time in seconds
    speed_mps: Optional[float] = None
    speed_source: Optional[str] = None    # "gps" | "camera" | None
    odometer_m: Optional[float] = None    # distance driven since the Odometer started
    gaps: int = 0                         # frame intervals so far without a speed (or with time running backwards)


class Odometer:
    def __init__(self, camera_hold_s: float = CAMERA_HOLD_S):
        self.camera_hold_s = camera_hold_s
        self.odometer_m = 0.0
        self.gaps = 0
        self.known_s = 0.0                # frame time with a speed
        self.total_s = 0.0                # frame time in all (forward intervals)
        self.last: Optional[EgoReading] = None
        self._last_t: Optional[float] = None
        self._seen: list = []             # the value each camera input had last frame
        self._cam_v: Optional[float] = None
        self._cam_t = -1e9

    def update(self, t: float, gps_mps: Optional[float] = None,
               camera: Sequence[Optional[float]] = ()) -> EgoReading:
        """One frame. ``gps_mps``: a fresh GPS speed or None. ``camera``: the latest camera speed sample of each
        source (PoliceMotion.speed); a sample is new when its value changes. While the GPS is
        fresh those sources hold the GPS value, so nothing they show then is taken as a camera sample."""
        camera = list(camera)
        if len(self._seen) != len(camera):
            self._seen = [None] * len(camera)
        for i, v in enumerate(camera):
            if v is not None and v != self._seen[i] and gps_mps is None:
                self._cam_v, self._cam_t = float(v), t
            self._seen[i] = v
        if gps_mps is not None:
            v, src = max(0.0, float(gps_mps)), "gps"
        elif self._cam_v is not None and 0.0 <= t - self._cam_t <= self.camera_hold_s:
            v, src = max(0.0, self._cam_v), "camera"
        else:
            v, src = None, None
        if self._last_t is not None:
            dt = t - self._last_t
            if dt < 0 or (dt > 0 and v is None):
                self.gaps += 1            # unknown speed, or a jump back (a looping clip): no distance across it
            elif dt > 0:
                self.odometer_m += v * dt
                self.known_s += dt
            if dt > 0:
                self.total_s += dt
        self._last_t = t
        self.last = EgoReading(t, v, src, self.odometer_m, self.gaps)
        return self.last


def offset(first: EgoReading, now: EgoReading) -> dict:
    """The report-offset fields of HazardEvent for an event at ``now`` whose track was first seen at ``first``."""
    since = now.t - first.t
    travelled = None
    if (since >= 0 and first.odometer_m is not None and now.odometer_m is not None
            and now.gaps == first.gaps):
        travelled = round(max(0.0, now.odometer_m - first.odometer_m), 1)
    return {
        "since_first_seen_s": round(since, 3) if since >= 0 else None,
        "speed_mps": round(now.speed_mps, 2) if now.speed_mps is not None else None,
        "speed_source": now.speed_source,
        "travelled_m": travelled,
    }
