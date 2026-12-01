"""Glue: frames -> detectors -> ReportManager -> sinks, with optional display/recording."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

from .detector import OnnxDetector
from .drive_log import BROADCAST, HELD_BACK, REASONS, DriveLog, DriveTally
from .hood import HoodEstimator
from .odometer import Odometer
from .report_manager import ReportManager
from .schema import Detection, HazardEvent
from .sources import Frame

COLORS = {
    "pothole": (0, 0, 255),
    "cone": (0, 140, 255),
    "construction_sign": (0, 200, 255),
    "delineator": (0, 255, 255),
    "barricade": (0, 170, 255),
    "worker": (60, 255, 160),
    "car": (200, 200, 200),
    "truck": (200, 200, 200),
    "bus": (200, 200, 200),
    "person": (255, 0, 255),
    "police_vehicle": (255, 80, 0),
    "ambulance": (255, 255, 255),
    "fire_truck": (0, 0, 200),
    "emergency_lights": (255, 0, 160),
}


def draw(frame: np.ndarray, dets: Iterable[Detection], events: Iterable[HazardEvent], info: str = "",
         hood_frac: float = 0.0, clean: bool = False) -> np.ndarray:
    """Boxes, the hood line, the info line and the REPORT lines over a copy of ``frame``. ``clean`` (run_video
    --record-clean, for demos) draws the boxes only, with labels sized to the picture: whoever shows the video
    says what was reported."""
    out = frame.copy()
    h, w = out.shape[:2]
    if hood_frac > 0 and not clean:  # boxes below this line are ignored (car body)
        y = int((1 - hood_frac) * h)
        cv2.line(out, (0, y), (w, y), (80, 80, 255), 1)
    scale, thick = (max(0.5, 0.8 * w / 1280), max(2, round(3 * w / 1280))) if clean else (0.5, 2)
    for d in dets:
        if d.model == "scene":
            continue
        cx, cy, bw, bh = d.bbox
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        col = COLORS.get(d.label, (0, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thick)
        text = f"{d.label.replace('_', ' ')} {d.confidence:.2f}" if clean else f"{d.label} {d.confidence:.2f}"
        if clean:  # a filled tag above the box, readable once the picture is scaled down
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            ty = y1 - 4 if y1 - th - base - 4 > 0 else y2 + th + 4
            cv2.rectangle(out, (x1, ty - th - base), (x1 + tw + 6, ty + base // 2), col, -1)
            cv2.putText(out, text, (x1 + 3, ty - base // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick)
        else:
            cv2.putText(out, text, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    if clean:
        return out
    y = 22
    if info:
        cv2.putText(out, info, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y += 24
    for ev in events:
        cv2.putText(out, f"REPORT {ev.hazard_type} ({ev.confidence:.2f})", (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        y += 26
    return out


@dataclass
class PipelineStats:
    frames: int = 0
    detections: int = 0
    events: int = 0
    infer_ms: list = field(default_factory=list)      # summed model time per frame (compute)
    latency_ms: list = field(default_factory=list)    # wall time of one process() call
    started: float = field(default_factory=time.time)
    ended: str = "running"            # completed | interrupted | error
    held_back: int = 0                # hazards that qualified during another report's cooldown
    already_reported: int = 0         # hazards Waze already showed nearby (confirmations, nothing sent)
    dark_frames: int = 0              # frames the light guard was in its dark state
    error: str = ""                   # what stopped the run when ended == "error"
    # loss accounting (drive_log.DriveTally): qualified = broadcast + every held_back_by_reason count
    qualified: int = 0
    broadcast: int = 0
    held_back_by_reason: dict = field(default_factory=lambda: {r: 0 for r in REASONS})

    def summary(self) -> dict:
        ms = sorted(self.infer_ms)
        lat = sorted(self.latency_ms)

        def pct(arr: list, p: float) -> float:
            return arr[min(len(arr) - 1, int(p * len(arr)))] if arr else 0.0

        wall = time.time() - self.started
        return {
            "ended": self.ended,
            "error": self.error,
            "frames": self.frames,
            "detections": self.detections,
            "events": self.events,
            "qualified": self.qualified,
            "broadcast": self.broadcast,
            "held_back": self.held_back,
            "already_reported": self.already_reported,
            # everything that qualified and was not sent, by reason (the phone's status line shows the same)
            "held_back_by_reason": dict(self.held_back_by_reason),
            "dark_frames": self.dark_frames,
            "infer_ms_mean": round(sum(ms) / len(ms), 2) if ms else 0.0,
            "infer_ms_p50": round(pct(ms, 0.5), 2),
            "infer_ms_p90": round(pct(ms, 0.9), 2),
            "latency_ms_mean": round(sum(lat) / len(lat), 2) if lat else 0.0,
            "latency_ms_p90": round(pct(lat, 0.9), 2),
            "wall_s": round(wall, 1),
            "pipeline_fps": round(self.frames / wall, 2) if wall else 0.0,
        }


class Pipeline:
    def __init__(self, detectors: Sequence[OnnxDetector], manager: ReportManager, sinks: Sequence,
                 show: bool = False, record_path: Optional[str | Path] = None, record_fps: float = 10.0,
                 on_frame=None, parallel: bool = True, hood: Optional[HoodEstimator] = None,
                 vehicle_classifier=None, scene_classifier=None, scene=None, light_guard=None,
                 drive_log: Optional[DriveLog] = None, record_clean: bool = False):
        self.detectors = list(detectors)
        # the shown / recorded picture without the hood line, info line and context boxes (draw(clean=True))
        self.record_clean = record_clean
        # dark state from the frames' light level (light_guard.py); the manager asks it which types to hold back
        self.light_guard = light_guard
        if light_guard is not None and getattr(manager, "guard", None) is None:
            manager.guard = light_guard
        # second stage and scene layer (classifiers.py, scene.py); each is optional
        self.vehicle_classifier = vehicle_classifier
        self.scene_classifier = scene_classifier
        self.scene = scene
        # learns how much of the bottom of the frame is the car itself (dashboard, hood)
        self.hood = hood
        # independent models (hazard, COCO) run side by side; ONNX Runtime releases the GIL
        self._pool = None
        if parallel and len(self.detectors) > 1:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(max_workers=len(self.detectors), thread_name_prefix="detect")
        self.manager = manager
        self.sinks = list(sinks)
        self.show = show
        self.record_path = Path(record_path) if record_path else None
        self.record_fps = record_fps
        self._writer = None
        self.on_frame = on_frame
        self.stats = PipelineStats()
        self.recent_events: list[tuple[float, HazardEvent]] = []
        # our speed and distance for the report offset of each event, on the frame clock
        self.odometer = Odometer()
        # every qualified hazard as broadcast or held back (and a JSON line in the drive log when there is one)
        self.drive_log = drive_log
        self.tally = drive_log.tally if drive_log is not None else DriveTally()
        # the guard's reasons ("dark") are listed with 0 from the start, as ReportManager.held_back_by_reason does
        for r in getattr(getattr(manager, "guard", None), "reasons", ()):
            self.tally.declare(r)
        self.stats.held_back_by_reason = dict(self.tally.held_back_by_reason)

    def process(self, frame: Frame) -> tuple[list[Detection], list[HazardEvent]]:
        t0 = time.perf_counter()
        dets: list[Detection] = []
        if self._pool is not None:
            for part in self._pool.map(lambda d: d(frame.image), self.detectors):
                dets.extend(part)
        else:
            for det in self.detectors:
                dets.extend(det(frame.image))
        ms = float(sum(det.last_ms for det in self.detectors))
        if self.vehicle_classifier is not None:
            dets.extend(self.vehicle_classifier(frame.image, dets))
            ms += self.vehicle_classifier.last_ms
        weather = None
        if self.scene_classifier is not None:
            weather = self.scene_classifier(frame.image, frame.ts, dets)
            ms += self.scene_classifier.last_ms
        if self.scene is not None:
            dets.extend(self.scene.update(frame.ts, frame.image, dets, weather))
            dets = self.scene.gate_police(frame.ts, frame.image, dets, self.manager.hood_frac)
            dets.extend(self.scene.shoulder_cars(frame.ts, frame.image, dets, self.manager.hood_frac))
        if self.hood is not None:
            self.manager.set_hood_frac(self.hood.update(frame.image))
        if self.scene_classifier is not None and hasattr(self.scene_classifier, "set_hood_frac"):
            self.scene_classifier.set_hood_frac(self.manager.hood_frac)
        if self.light_guard is not None:
            self.stats.dark_frames += self.light_guard.update(frame.ts, frame.image)
        # the persistence window counts the frames that ran the detectors, as the app does: frame.index counts decoded
        # frames, so with --step 5 a window of 10 held only two inference frames and min_hits 3 could never be met
        ego = self.odometer.update(frame.ts, *self._speed_inputs(frame.ts))
        events = self.manager.update(dets, ego=ego)
        self.stats.latency_ms.append((time.perf_counter() - t0) * 1000.0)
        for h in self.manager.last_held_back:
            self._record(h.event, HELD_BACK, h.reason, ego.t, h.waze)
        for ev in events:
            failed = []
            for s in self.sinks:
                try:
                    ok = s.send(ev)
                except Exception:
                    self._record(ev, HELD_BACK, "send_error", ego.t)
                    raise
                if ok is False:              # a sink that reports failure (tcp not connected, adb error, http)
                    failed.append(type(s).__name__)
            self._record(ev, HELD_BACK if failed else BROADCAST, "send_error" if failed else None, ego.t)
        self.stats.frames += 1
        self.stats.detections += len(dets)
        self.stats.events += len(events)
        self.stats.held_back = self.manager.held_back
        self.stats.already_reported = self.manager.already_reported
        self.stats.qualified, self.stats.broadcast = self.tally.qualified, self.tally.broadcast
        self.stats.held_back_by_reason = dict(self.tally.held_back_by_reason)
        self.stats.infer_ms.append(ms)
        now = time.time()
        self.recent_events += [(now, e) for e in events]
        self.recent_events = [(t, e) for t, e in self.recent_events if now - t < 3.0]
        if self.show or self.record_path or self.on_frame:
            info = f"frame {frame.index}  t={frame.ts:6.1f}s  infer {ms:5.1f} ms  dets {len(dets)}"
            if self.scene is not None:
                info += f"  ego {self.scene.state.get('ego', '?')}"
            if self.light_guard is not None and self.light_guard.status():
                info += "  " + self.light_guard.status()
            waze = getattr(self.manager, "waze", None)
            if waze is not None and waze.summary():
                info += "  " + waze.summary()
            # hazard boxes are drawn only when they counted as hits: what the reports are made of, not every box
            # the model put out (a pothole under its floor on plain road is no part of any report)
            shown = self.manager.shown(dets) if hasattr(self.manager, "shown") else dets
            if self.record_clean:
                # demo picture: what the reports are made of and nothing else (no cars or people for context);
                # a box that a rule reports without a hazard label (Car on shoulder) is drawn from its event
                shown = list(getattr(self.manager, "last_hits", [])) + [
                    Detection(e.label or e.hazard_type.lower(), e.confidence, e.bbox, model="event")
                    for e in events if e.bbox is not None
                    and not any(d.label == e.label and d.bbox == e.bbox for d in self.manager.last_hits)]
            vis = draw(frame.image, shown, [e for _, e in self.recent_events], info, hood_frac=self.manager.hood_frac,
                       clean=self.record_clean)
            if self.record_path:
                if self._writer is None:
                    self.record_path.parent.mkdir(parents=True, exist_ok=True)
                    h, w = vis.shape[:2]
                    self._writer = cv2.VideoWriter(str(self.record_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                   self.record_fps, (w, h))
                self._writer.write(vis)
            if self.show:
                cv2.imshow("wazeomatic", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt
            if self.on_frame:
                self.on_frame(vis, dets, events)
        return dets, events

    def _speed_inputs(self, t: float) -> tuple:
        """(fresh GPS speed or None, the camera speed samples) for the odometer; nothing without the scene layer."""
        sc = self.scene
        if sc is None:
            return None, ()
        motion = getattr(sc, "motion", None)
        return sc.ego.gps_speed(t), (motion.speed if motion is not None else None,)

    def _record(self, ev: HazardEvent, outcome: str, reason: Optional[str] = None, t: Optional[float] = None,
                waze: Optional[dict] = None) -> None:
        if self.drive_log is not None:
            self.drive_log.event(ev, outcome, reason, t, waze)
        else:
            self.tally.add(outcome, reason)

    def run(self, source: Iterable[Frame]) -> PipelineStats:
        try:
            for frame in source:
                self.process(frame)
            self.stats.ended = "completed"
        except KeyboardInterrupt:
            self.stats.ended = "interrupted"
        except Exception as e:  # noqa: BLE001 - a dead source or model must end up in the stats,
            # not be mistaken for the end of the clip; callers check stats.error
            self.stats.ended = "error"
            self.stats.error = f"{type(e).__name__}: {e}"
        finally:
            # a sink that raised mid-frame was still counted (send_error) before the stats of that frame were set
            self.stats.qualified, self.stats.broadcast = self.tally.qualified, self.tally.broadcast
            self.stats.held_back_by_reason = dict(self.tally.held_back_by_reason)
            if self.drive_log is not None:
                self.drive_log.summary(self.stats.ended, self.stats.frames, self.odometer)
                self.drive_log.close()
            self.close()
        return self.stats

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        for d in self.detectors:
            if hasattr(d, "close"):
                d.close()
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        for s in self.sinks:
            s.close()
        if self.show:
            cv2.destroyAllWindows()
