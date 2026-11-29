"""Loss accounting and the drive log: what qualified, what reached the macro, and why the rest did not.

Every hazard that qualifies in the ReportManager ends as exactly one of

* ``broadcast``: handed to the macro (the phone's broadcast, or every sink on the desktop), dry run or not;
* ``held_back`` with a reason: ``cooldown`` (another report held the global cooldown), ``waze`` (Waze already
  showed it nearby), ``dark`` (the light guard held the type back, once per type cooldown; light_guard.py) or
  ``send_error`` (the broadcast or a sink failed).

so qualified = broadcast + held back, reason by reason. Events from the Pi over TCP count the same way when the
phone's ReportManager admits them (``ReportManager.admit``; their lines carry ``"via":"tcp"``, and ``t`` is
null); one its per-type cooldown refuses is not qualified. ``DriveTally`` keeps the counts (the phone's status line
and PipelineStats show them); ``DriveLog`` also writes one JSON line per qualified hazard plus a start and a
summary line, the format ``tools/drive_report.py`` reads. Twin of DriveLog.kt: same records, same keys.

Lines (``record``):
  start    {"record":"start","log":1,"ts":..,"source":..,"dry_run":..,"target_package":..,"gps_speed":..,
            "waze_reader":..}
  event    {"record":"event","t":<frame time>,"outcome":"broadcast"|"held_back","reason":null|..,
            "via":"tcp" (TCP events only),"event":{..},"waze":{..} (reason "waze" only)}
  summary  {"record":"summary","ts":..,"ended":..,"frames":..,"qualified":..,"broadcast":..,
            "held_back_by_reason":{..},"travelled_m":..,"speed_known_s":..,"frame_time_s":..}
  waze_pin {"record":"waze_pin","ts":..,"kind":..,"fill":..,"icon":..,"x":..,"y":..,"r":..,"w":..,"h":..}: a report
            pin the Waze reader found in a screenshot (waze_reader.AdbWazeReader), in screen pixels of a w x h screen

No positions are written: an event's lat / lon are written empty whatever it holds (and the TCP listener drops a
sender's before the event gets here).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

from .schema import HazardEvent

LOG_VERSION = 1
BROADCAST, HELD_BACK = "broadcast", "held_back"
REASONS = ("cooldown", "waze", "send_error")       # always present in held_back_by_reason, in this order
REASON_TEXT = {"cooldown": "cooldown", "waze": "on Waze", "send_error": "send error"}


def reason_text(reason: str) -> str:
    return REASON_TEXT.get(reason, reason.replace("_", " "))


class DriveTally:
    """Counts of qualified hazards by outcome. A reason not in REASONS (a new hold point) is added as it comes."""

    def __init__(self):
        self.qualified = 0
        self.broadcast = 0
        self.held_back_by_reason: dict[str, int] = {r: 0 for r in REASONS}

    def add(self, outcome: str, reason: Optional[str] = None) -> None:
        self.qualified += 1
        if outcome == BROADCAST:
            self.broadcast += 1
        else:
            key = reason or "unknown"
            self.held_back_by_reason[key] = self.held_back_by_reason.get(key, 0) + 1

    def declare(self, reason: str) -> None:
        """Lists ``reason`` with 0 until it is counted (a guard's reasons while the guard is on)."""
        self.held_back_by_reason.setdefault(reason, 0)

    @property
    def held_back(self) -> int:
        return sum(self.held_back_by_reason.values())

    def status_text(self, dry_run: bool = False) -> Optional[str]:
        """"qualified 5 = broadcast 3 (dry run) + held back 2 (cooldown 1, on Waze 1)", None before the first."""
        if self.qualified == 0:
            return None
        parts = ", ".join(f"{reason_text(k)} {v}" for k, v in self.held_back_by_reason.items() if v)
        return (f"qualified {self.qualified} = broadcast {self.broadcast}" + (" (dry run)" if dry_run else "") +
                f" + held back {self.held_back}" + (f" ({parts})" if parts else ""))

    def to_dict(self) -> dict:
        return {"qualified": self.qualified, "broadcast": self.broadcast,
                "held_back_by_reason": dict(self.held_back_by_reason)}


def drive_log_name(ts: float) -> str:
    """drive_20261128_141503.jsonl: one file per run, named by its start time (local)."""
    return time.strftime("drive_%Y%m%d_%H%M%S.jsonl", time.localtime(ts))


def is_log_folder(path: str | Path) -> bool:
    """Whether ``path`` names a folder for drive logs rather than one log file: an existing folder, a path that
    ends in a separator (``runs/phone/``), or one without the ``.jsonl`` suffix that is not an existing file
    (``runs\\drive\\2026-12-05\\desktop``), which need not exist yet."""
    s = str(path)
    p = Path(path)
    if p.is_dir():
        return True
    if s.endswith(tuple(c for c in (os.sep, os.altsep) if c)):
        return True
    return not p.is_file() and p.suffix.lower() != ".jsonl"


def new_log_file(folder: str | Path, started: float):
    """A new drive_<start time>.jsonl in ``folder`` (made if missing), opened for writing, and its path; _2, _3 ...
    when one started in the same second, created exclusively so two runs never share a file (DriveLog.newFile)."""
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    base = drive_log_name(started)[:-len(".jsonl")]
    n = 1
    while True:
        p = d / (f"{base}.jsonl" if n == 1 else f"{base}_{n}.jsonl")
        try:
            return p, p.open("x", encoding="utf-8")
        except FileExistsError:
            n += 1


class DriveLog:
    """Appends the drive log of one run to ``path``: a ``.jsonl`` file, or a folder (see ``is_log_folder``) that
    gets a new file named by the start time. Lines after ``close`` are dropped."""

    def __init__(self, path: str | Path, source: str = "", dry_run: Optional[bool] = True, gps_speed: bool = False,
                 waze_reader: bool = False, target_package: Optional[str] = None, clock=time.time):
        self.clock = clock
        self.started = clock()
        self._lock = threading.Lock()        # the Waze reader's thread writes waze_pin lines
        if is_log_folder(path):
            self.path, self._f = new_log_file(path, self.started)
        else:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self.path, self._f = p, p.open("a", encoding="utf-8")
        self.tally = DriveTally()
        self.dry_run = dry_run
        self._write({"record": "start", "log": LOG_VERSION, "ts": round(self.started, 3), "source": source,
                     "dry_run": dry_run, "target_package": target_package or None, "gps_speed": gps_speed,
                     "waze_reader": waze_reader})

    def event(self, ev: HazardEvent, outcome: str, reason: Optional[str] = None, t: Optional[float] = None,
              waze: Optional[dict] = None, via: Optional[str] = None) -> None:
        """One qualified hazard: ``broadcast``, or ``held_back`` with its reason. ``t``: the frame time.
        ``via``: "tcp" for an event that came over TCP (written only when given). After ``close`` (a late TCP line
        of a run that has stopped) the event is neither written nor counted, so the tally keeps matching the
        summary, as DriveLog.kt."""
        if self.closed:
            return
        self.tally.add(outcome, reason)
        rec = {"record": "event", "t": round(t, 3) if t is not None else None, "outcome": outcome,
               "reason": reason if outcome != BROADCAST else None}
        if via:
            rec["via"] = via
        rec["event"] = ev.without_position().to_dict()
        if waze is not None:
            rec["waze"] = waze
        self._write(rec)

    def waze_pin(self, pin, w: int, h: int) -> None:
        """A report pin (waze_vision.Pin) the Waze reader found in a screenshot ``w`` x ``h`` pixels; not a
        qualified hazard."""
        self._write({"record": "waze_pin", "ts": round(self.clock(), 3), "kind": pin.kind, "fill": pin.fill,
                     "icon": pin.icon, "x": pin.x, "y": pin.y, "r": pin.r, "w": w, "h": h})

    def summary(self, ended: str, frames: int, odometer=None) -> dict:
        rec = {"record": "summary", "ts": round(self.clock(), 3), "ended": ended, "frames": frames,
               **self.tally.to_dict(),
               "travelled_m": round(odometer.odometer_m, 1) if odometer is not None else None,
               "speed_known_s": round(odometer.known_s, 1) if odometer is not None else None,
               "frame_time_s": round(odometer.total_s, 1) if odometer is not None else None}
        self._write(rec)
        return rec

    @property
    def closed(self) -> bool:
        return self._f.closed

    def close(self) -> None:
        """Lines after this are dropped (DriveLog.kt)."""
        with self._lock:
            if not self._f.closed:
                self._f.close()

    def _write(self, rec: dict) -> None:
        line = json.dumps(rec, separators=(",", ":")) + "\n"
        with self._lock:
            if self._f.closed:
                return
            self._f.write(line)
            self._f.flush()


def read_log(path: str | Path) -> list[dict]:
    """The records of one drive log; a line that is not JSON (a run killed mid-write) is skipped."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out
