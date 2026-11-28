"""Table of the events in one or more drive logs (wazeomatic/drive_log.py; the phone app writes the same format).

    python tools/drive_report.py drive_20261128_141503.jsonl [more.jsonl | folder ...] [--json out.json]

One row per qualified hazard: time, hazard type, seconds from the first sighting of the track to the event, our
speed at the event (km/h, and whether it came from the GPS or the camera's road fit), the metres driven in between,
and the outcome: broadcast to the macro, or held back with the reason. A broadcast that a cooldown hold of the same
sighting delayed is marked "late", one that came from the Pi over TCP "via tcp". The totals reconcile: qualified = broadcast + held back, reason by reason, and
are checked against the summary line each run ends with (missing when the app or the process was killed). A run
does not add up when an event line's outcome is neither broadcast nor held_back, or a held_back line has no reason
or one that is neither known nor declared in the summary.

Time is the clock time of the event (phone, or run_video on the wall clock), or the clip position for
``run_video --clip-clock``. Exit code 1 when a run does not add up or its event lines and its summary disagree.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wazeomatic.drive_log import BROADCAST, HELD_BACK, REASONS, read_log, reason_text  # noqa: E402

# every reason a run can hold a hazard back for: the drive log's own, and the light guard's DARK (light_guard.py,
# LightGuard.kt; declared in the summary while the guard is on, but a run killed before its summary has none)
KNOWN_REASONS = (*REASONS, "dark")


@dataclass
class Run:
    path: Path
    start: Optional[dict] = None
    events: list = field(default_factory=list)
    summary: Optional[dict] = None


def log_files(paths) -> list[Path]:
    """The files named, with a folder standing for its drive_*.jsonl files in name (= start time) order."""
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(Path(e.path) for e in os.scandir(p)
                          if e.is_file() and e.name.startswith("drive_") and e.name.endswith(".jsonl"))
        else:
            out.append(p)
    return out


def load_runs(paths) -> list[Run]:
    """Every run in the files, in order; a start line begins a new run (run_video appends to an existing file)."""
    runs: list[Run] = []
    for p in paths:
        cur: Optional[Run] = None
        for rec in read_log(p):
            kind = rec.get("record")
            if kind == "start" or cur is None:
                cur = Run(Path(p), start=rec if kind == "start" else None)
                runs.append(cur)
            if kind == "event":
                cur.events.append(rec)
            elif kind == "summary":
                cur.summary = rec
    return runs


def fmt_time(ts) -> str:
    if ts is None:
        return "?"
    if ts >= 1e9:                                       # an epoch time: the clock time of the event
        return time.strftime("%H:%M:%S", time.localtime(ts))
    return f"{int(ts // 60)}:{ts % 60:04.1f}"           # clip seconds (--clip-clock)


def _num(v, fmt: str) -> str:
    return "-" if v is None else format(v, fmt)


def rows(run: Run) -> list[dict]:
    out = []
    held: list[tuple[str, float, object]] = []          # cooldown holds so far: (hazard, first sighting, event ts)
    for rec in run.events:
        ev = rec.get("event") or {}
        hazard = ev.get("hazard_type", "?")
        t = rec.get("t")
        since = ev.get("since_first_seen_s")
        first_t = t - since if t is not None and since is not None else None
        outcome = rec.get("outcome")
        reason = rec.get("reason")
        note = ""
        if outcome == BROADCAST and first_t is not None:
            # the same sighting (same first frame, t and since are rounded to 1 ms) was held for the cooldown before
            late = [h for h in held if h[0] == hazard and abs(h[1] - first_t) <= 2e-3]
            if late:
                note = f"late, held at {fmt_time(late[0][2])}"
        if outcome != BROADCAST and reason == "cooldown" and first_t is not None:
            held.append((hazard, first_t, ev.get("ts")))
        if rec.get("via"):
            # an event from the Pi over TCP: no frame time on the phone, the offset fields are the Pi's
            note = (note + ", " if note else "") + f"via {rec['via']}"
        speed = ev.get("speed_mps")
        out.append({
            "time": fmt_time(ev.get("ts")),
            "hazard_type": hazard,
            "label": ev.get("label"),
            "since_first_seen_s": since,
            "speed_kmh": round(speed * 3.6, 1) if speed is not None else None,
            "speed_source": ev.get("speed_source"),
            "travelled_m": ev.get("travelled_m"),
            "outcome": "broadcast" if outcome == BROADCAST else f"held back: {reason_text(reason or 'unknown')}",
            "reason": None if outcome == BROADCAST else (reason or "unknown"),
            "note": note,
        })
    return out


def problems(run: Run) -> list[str]:
    """The event lines that do not fit the accounting: an outcome other than broadcast / held_back, or a
    held_back line whose reason is missing or neither a known one (KNOWN_REASONS) nor one the summary declared."""
    declared = set(KNOWN_REASONS) | set((run.summary or {}).get("held_back_by_reason") or {})
    out = []
    for i, rec in enumerate(run.events, 1):
        hazard = (rec.get("event") or {}).get("hazard_type", "?")
        outcome = rec.get("outcome")
        if outcome not in (BROADCAST, HELD_BACK):
            out.append(f"event {i} ({hazard}): outcome {outcome!r} is neither {BROADCAST} nor {HELD_BACK}")
        elif outcome == HELD_BACK and not rec.get("reason"):
            out.append(f"event {i} ({hazard}): held back without a reason")
        elif outcome == HELD_BACK and rec["reason"] not in declared:
            out.append(f"event {i} ({hazard}): unknown reason {rec['reason']!r}")
    return out


def totals(run: Run) -> dict:
    by_reason = {r: 0 for r in REASONS}
    # a reason the run declared (the light guard's "dark") shows with 0 when it held nothing, as the run's own
    # status line and stats have it
    by_reason.update({k: 0 for k in (run.summary or {}).get("held_back_by_reason") or {} if k not in by_reason})
    broadcast = 0
    for rec in run.events:
        if rec.get("outcome") == BROADCAST:
            broadcast += 1
        else:
            key = rec.get("reason") or "unknown"
            by_reason[key] = by_reason.get(key, 0) + 1
    t = {"qualified": len(run.events), "broadcast": broadcast, "held_back_by_reason": by_reason}
    # qualified = broadcast + held back holds by construction for the counts above; what can break it is a line
    # that is neither, or held back for no reason the accounting has
    t["problems"] = problems(run)
    t["reconciles"] = not t["problems"]
    s = run.summary
    if s is None:
        t["summary"] = "missing (run did not stop cleanly)"
    else:
        sb = dict(s.get("held_back_by_reason") or {})
        same = (s.get("qualified") == t["qualified"] and s.get("broadcast") == broadcast and
                all(sb.get(k, 0) == v for k, v in by_reason.items()) and
                all(by_reason.get(k, 0) == v for k, v in sb.items()))
        t["summary"] = "agrees" if same else (f"DISAGREES: summary says qualified {s.get('qualified')}, "
                                              f"broadcast {s.get('broadcast')}, held back {sb}")
    sent = [r for r in run.events if r.get("outcome") == BROADCAST]
    offs = [r["event"].get("since_first_seen_s") for r in sent if r.get("event")]
    offs = [v for v in offs if v is not None]
    if offs:
        t["since_first_seen_s_broadcast"] = {"median": round(statistics.median(offs), 2), "max": round(max(offs), 2)}
    n = len(run.events)
    t["with_speed"] = sum(1 for r in run.events if (r.get("event") or {}).get("speed_mps") is not None)
    t["with_travelled"] = sum(1 for r in run.events if (r.get("event") or {}).get("travelled_m") is not None)
    t["events"] = n
    return t


def render(run: Run) -> str:
    st = run.start or {}
    lines = []
    head = f"{run.path.name}: source {st.get('source', '?')}"
    if st.get("ts"):
        head += ", started " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st["ts"]))
    if st.get("dry_run") is not None:
        head += ", dry run" if st["dry_run"] else ", LIVE"
    if st.get("gps_speed"):
        head += ", gps speed"
    if st.get("waze_reader"):
        head += ", Waze reader"
    lines.append(head)
    cols = ["time", "hazard type", "seen s", "km/h", "speed", "travelled m", "outcome", ""]
    table = [[r["time"], r["hazard_type"], _num(r["since_first_seen_s"], ".2f"), _num(r["speed_kmh"], ".1f"),
              r["speed_source"] or "-", _num(r["travelled_m"], ".1f"), r["outcome"], r["note"]] for r in rows(run)]
    widths = [max([len(c)] + [len(row[i]) for row in table]) for i, c in enumerate(cols)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines.append(fmt.format(*cols).rstrip())
    for row in table:
        lines.append(fmt.format(*row).rstrip())
    t = totals(run)
    held = t["held_back_by_reason"]
    parts = ", ".join(f"{reason_text(k)} {v}" for k, v in held.items())
    lines.append(f"qualified {t['qualified']} = broadcast {t['broadcast']} + held back "
                 f"{sum(held.values())} ({parts})" + ("" if t["reconciles"] else "  DOES NOT ADD UP"))
    lines += [f"  {p}" for p in t["problems"]]
    lines.append(f"summary line: {t['summary']}")
    if "since_first_seen_s_broadcast" in t:
        o = t["since_first_seen_s_broadcast"]
        lines.append(f"first sighting to broadcast: median {o['median']} s, max {o['max']} s")
    lines.append(f"speed known for {t['with_speed']} of {t['events']} events, distance for {t['with_travelled']}")
    s = run.summary or {}
    if s.get("frame_time_s"):
        lines.append(f"run: {s.get('frames')} frames, {s['frame_time_s']} s of frame time, speed known "
                     f"{s.get('speed_known_s')} s ({100 * (s.get('speed_known_s') or 0) / s['frame_time_s']:.0f} %), "
                     f"{s.get('travelled_m')} m driven while known, ended {s.get('ended')}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="drive_*.jsonl files, or folders of them (as pulled from the phone)")
    ap.add_argument("--json", help="also write the rows and totals here")
    args = ap.parse_args(argv)
    runs = load_runs(log_files(args.logs))
    ok = True
    out = []
    for run in runs:
        print(render(run))
        print()
        t = totals(run)
        ok &= t["reconciles"] and not t["summary"].startswith("DISAGREES")
        out.append({"file": str(run.path), "start": run.start, "rows": rows(run), "totals": t})
    if len(runs) > 1:
        q = sum(len(r.events) for r in runs)
        b = sum(1 for r in runs for e in r.events if e.get("outcome") == BROADCAST)
        print(f"all {len(runs)} runs: qualified {q} = broadcast {b} + held back {q - b}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
