"""Loss accounting, the report offset and the drive log (drive_log.py, odometer.py); twin of DriveLogTest.kt."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from wazeomatic.drive_log import DriveLog, DriveTally, drive_log_name, read_log
from wazeomatic.odometer import EgoReading, Odometer, offset
from wazeomatic.pipeline import Pipeline
from wazeomatic.report_manager import ReportConfig, ReportManager
from wazeomatic.schema import Detection, HazardEvent
from wazeomatic.sources import Frame
from wazeomatic.waze_reader import WazeAlert, WazeAlerts, WazeScreen

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("drive_report", ROOT / "tools" / "drive_report.py")
dr = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dr
_spec.loader.exec_module(dr)


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def pothole(conf=0.9):
    return Detection("pothole", conf, (0.5, 0.6, 0.05, 0.05))


# ------------------------------------------------------------------------------------------------- odometer
def test_odometer_takes_gps_then_camera_then_nothing():
    o = Odometer()
    r = o.update(0.0, gps_mps=10.0, camera=(9.0, None))
    assert (r.speed_mps, r.speed_source, r.odometer_m, r.gaps) == (10.0, "gps", 0.0, 0)
    r = o.update(0.5, gps_mps=10.0, camera=(10.0, None))     # the motion module holds the GPS value
    assert (r.speed_source, r.odometer_m) == ("gps", 5.0)
    r = o.update(1.0, camera=(10.0, None))                   # GPS gone, no new road fit: unknown
    assert (r.speed_mps, r.speed_source, r.odometer_m, r.gaps) == (None, None, 5.0, 1)
    r = o.update(1.5, camera=(8.0, None))                    # a road fit
    assert (r.speed_mps, r.speed_source, r.odometer_m, r.gaps) == (8.0, "camera", 9.0, 1)
    r = o.update(4.5, camera=(8.0, None))                    # a sample stands for 3 s
    assert (r.speed_source, r.odometer_m) == ("camera", 33.0)
    r = o.update(4.75, camera=(8.0, None))
    assert (r.speed_mps, r.gaps) == (None, 2)
    r = o.update(5.0, camera=(None, 7.0))                    # the shoulder rule's sample counts the same way
    assert (r.speed_mps, r.speed_source, r.odometer_m) == (7.0, "camera", 34.75)
    assert o.known_s == 4.25 and o.total_s == 5.0
    assert o.update(5.5, gps_mps=-0.25).speed_mps == 0.0     # GPS noise at a standstill


def test_odometer_jump_back_is_a_gap():
    o = Odometer()
    o.update(10.0, gps_mps=5.0)
    r = o.update(2.0, gps_mps=5.0)                           # a looping clip starts again
    assert (r.odometer_m, r.gaps) == (0.0, 1)
    assert o.update(2.5, gps_mps=5.0).odometer_m == 2.5
    assert o.update(2.5, gps_mps=None).gaps == 1              # no time passed: no gap


def test_offset_fields():
    a = EgoReading(10.0, 5.0, "gps", 100.0, 2)
    b = EgoReading(12.5, 6.25, "gps", 112.0, 2)
    assert offset(a, b) == {"since_first_seen_s": 2.5, "speed_mps": 6.25, "speed_source": "gps", "travelled_m": 12.0}
    gap = EgoReading(12.5, None, None, 112.0, 3)
    assert offset(a, gap) == {"since_first_seen_s": 2.5, "speed_mps": None, "speed_source": None, "travelled_m": None}
    assert offset(EgoReading(5.0), EgoReading(7.25))["travelled_m"] is None       # no odometer, no distance
    assert offset(b, a)["since_first_seen_s"] is None and offset(b, a)["travelled_m"] is None


# ---------------------------------------------------------------------------------- report manager offsets
def test_event_offset_runs_from_the_first_sighting():
    clk = Clock(1000.0)
    rm = ReportManager(ReportConfig(window=10, min_hits=3), clock=clk)
    o = Odometer()
    events = []
    for i in range(5):
        clk.t += 0.2
        r = o.update(100.0 + 0.2 * i, gps_mps=20.0)
        events += rm.update([pothole()] if i >= 2 else [], ego=r)
    (ev,) = events
    assert (ev.since_first_seen_s, ev.speed_mps, ev.speed_source, ev.travelled_m) == (0.4, 20.0, "gps", 8.0)
    assert ev.lat is None and ev.lon is None


def test_a_full_window_without_hits_starts_a_new_sighting():
    clk = Clock()
    rm = ReportManager(ReportConfig(window=10, min_hits=3), clock=clk)

    def run(frames):
        out = []
        for i in range(1, 15):
            clk.t = i * 0.5
            out += rm.update([pothole()] if i in frames else [], frame_index=i)
        return out

    (ev,) = run({1, 12, 13, 14})                  # frame 1 left the window before frame 12
    assert ev.since_first_seen_s == 1.0           # frames 12 to 14
    rm = ReportManager(ReportConfig(window=10, min_hits=3), clock=clk)
    (ev,) = run({1, 5, 6})                        # one run of hits from frame 1
    assert ev.since_first_seen_s == 2.5
    # no ego reading: timed on the clock, no speed and no distance
    assert ev.speed_mps is None and ev.speed_source is None and ev.travelled_m is None


def test_spatial_tracking_times_the_tracklet_that_reports():
    clk = Clock()
    rm = ReportManager(ReportConfig(window=10, min_hits=3, track_iou=0.3), clock=clk)
    left, right = (0.2, 0.6, 0.05, 0.05), (0.8, 0.6, 0.05, 0.05)
    events = []
    for i in range(1, 8):
        clk.t = i * 0.25
        dets = [Detection("pothole", 0.9, left)] if i in (1, 3) else []      # never three hits
        if i >= 5:
            dets.append(Detection("pothole", 0.9, right))
        events += rm.update(dets, frame_index=i)
    (ev,) = events
    assert ev.bbox == right and ev.since_first_seen_s == 0.5     # frames 5 to 7, not from frame 1


def test_held_back_records_match_the_counters():
    clk = Clock()
    w = WazeAlerts(clock=clk)
    w.update(WazeScreen(package="com.waze", alerts=[WazeAlert("POLICE", "Police · 0.2 mi", 320)]))
    m = ReportManager(ReportConfig(), clock=clk, waze=w)
    police = Detection("police_vehicle", 0.9, (0.6, 0.5, 0.1, 0.1), model="vehicle")
    cone = Detection("cone", 0.9, (0.5, 0.5, 0.05, 0.1))
    held, events = [], []
    for i, d in enumerate([police] * 5 + [cone] * 4 + [pothole()] * 6):
        clk.t += 0.1
        events += m.update([d], frame_index=i)
        held += m.last_held_back
    assert [e.hazard_type for e in events] == ["HAZARD_ON_ROAD_CONSTRUCTION"]
    assert [(h.reason, h.event.hazard_type) for h in held] == [("waze", "POLICE"),
                                                              ("cooldown", "HAZARD_ON_ROAD_POTHOLE")]
    assert m.held_back_by_reason == {"cooldown": 1, "waze": 1}
    assert held[0].waze["hazard_type"] == "POLICE" and held[1].waze is None
    assert held[0].event.since_first_seen_s == 0.1                 # police: two hits, frames 0 and 1
    assert held[1].event.since_first_seen_s == 0.2                 # pothole: three hits, frames 9 to 11
    assert m.update([]) == [] and m.last_held_back == []           # cleared every frame


# ------------------------------------------------------------------------------------------------ event JSON
def test_event_json_has_the_offset_fields_and_old_json_still_parses():
    ev = HazardEvent("HAZARD_ON_ROAD_POTHOLE", 0.873, "phone", 1762345678.25, 42, (0.5, 0.25, 0.1, 0.2), "pothole",
                     since_first_seen_s=1.25, speed_mps=13.4, speed_source="camera", travelled_m=16.8)
    d = json.loads(ev.to_json())
    assert list(d) == ["hazard_type", "confidence", "source", "ts", "frame_index", "bbox", "label", "lat", "lon",
                       "since_first_seen_s", "speed_mps", "speed_source", "travelled_m", "schema",
                       "waze_category", "waze_subcategory"]
    assert HazardEvent.from_dict(d) == ev
    # the broadcast extras are unchanged
    assert list(ev.intent_extras()) == ["hazard_type", "confidence", "ts", "source", "waze_category",
                                        "waze_subcategory"]
    old = json.loads('{"hazard_type":"POLICE","confidence":0.9,"source":"pi","ts":5.0,"frame_index":3,'
                     '"bbox":null,"label":"police_vehicle","lat":null,"lon":null,"schema":1,"extra":7}')
    o = HazardEvent.from_dict(old)
    assert (o.hazard_type, o.frame_index, o.label) == ("POLICE", 3, "police_vehicle")
    assert (o.since_first_seen_s, o.speed_mps, o.speed_source, o.travelled_m) == (None, None, None, None)
    bare = HazardEvent.from_dict({"hazard_type": "CRASH"})
    assert (bare.source, bare.confidence, bare.schema) == ("pi", 1.0, 1)
    with pytest.raises(ValueError):
        HazardEvent.from_dict({"hazard_type": "NOT_A_TYPE"})


# ------------------------------------------------------------------------------------------- tally and log
def test_tally_status_text():
    t = DriveTally()
    assert t.status_text() is None
    t.add("broadcast")
    assert t.status_text() == "qualified 1 = broadcast 1 + held back 0"
    t.add("broadcast")
    for r in ("cooldown", "waze", "send_error"):
        t.add("held_back", r)
    assert t.status_text(dry_run=True) == \
        "qualified 5 = broadcast 2 (dry run) + held back 3 (cooldown 1, on Waze 1, send error 1)"
    t.add("held_back", "low_light")                # a hold point added later shows up as it comes
    assert t.held_back_by_reason == {"cooldown": 1, "waze": 1, "send_error": 1, "low_light": 1}
    assert t.status_text().endswith("held back 4 (cooldown 1, on Waze 1, send error 1, low light 1)")
    assert t.qualified == t.broadcast + t.held_back


def test_drive_log_lines(tmp_path):
    started = 1764331503.0
    log = DriveLog(tmp_path, source="video:clip.mp4", dry_run=True, clock=lambda: started)
    assert log.path == tmp_path / drive_log_name(started) and log.path.name.startswith("drive_")
    ev = HazardEvent("HAZARD_ON_ROAD_CONSTRUCTION", 0.8, ts=started + 3, since_first_seen_s=0.75)
    log.event(ev, "broadcast", t=12.0)
    log.event(HazardEvent("POLICE", 0.9, ts=started + 4), "held_back", "waze", t=13.0, waze={"kind": "alert"})
    o = Odometer()
    o.update(0.0, gps_mps=10.0)
    o.update(2.0, gps_mps=10.0)
    log.summary("completed", 20, o)
    log.close()
    recs = read_log(log.path)
    assert [r["record"] for r in recs] == ["start", "event", "event", "summary"]
    assert recs[0] == {"record": "start", "log": 1, "ts": started, "source": "video:clip.mp4", "dry_run": True,
                       "target_package": None, "gps_speed": False, "waze_reader": False}
    assert list(recs[1]) == ["record", "t", "outcome", "reason", "event"]
    assert (recs[1]["outcome"], recs[1]["reason"], recs[1]["t"]) == ("broadcast", None, 12.0)
    assert recs[1]["event"]["since_first_seen_s"] == 0.75
    assert (recs[2]["reason"], recs[2]["waze"]) == ("waze", {"kind": "alert"})
    s = recs[3]
    assert (s["qualified"], s["broadcast"], s["held_back_by_reason"]) == \
        (2, 1, {"cooldown": 0, "waze": 1, "send_error": 0})
    assert (s["frames"], s["ended"], s["travelled_m"], s["speed_known_s"], s["frame_time_s"]) == \
        (20, "completed", 20.0, 2.0, 2.0)
    with log.path.open("a", encoding="utf-8") as f:
        f.write('{"record":"ev')                  # a run killed mid-line
    assert len(read_log(log.path)) == 4


def test_a_waze_pin_line(tmp_path):
    # twin of aWazePinLine: a pin the reader found, in screen pixels; drive_report reads past it
    from wazeomatic.waze_vision import Pin
    log = DriveLog(tmp_path / "d.jsonl", source="camera", dry_run=True, clock=lambda: 100.0)
    log.waze_pin(Pin(301, 901, 46, "yellow", (24, 255, 255), "hazard", 1.0, {"icon": "dark"}), 1080, 2400)
    log.summary("stopped", 10)
    log.close()
    log.waze_pin(Pin(1, 1, 40, "orange", (9, 194, 250)), 1080, 2400)        # after close: dropped
    recs = read_log(log.path)
    assert recs[1] == {"record": "waze_pin", "ts": 100.0, "kind": "hazard", "fill": "yellow", "icon": "dark",
                       "x": 301, "y": 901, "r": 46, "w": 1080, "h": 2400}
    assert [r["record"] for r in recs] == ["start", "waze_pin", "summary"]
    assert dr.rows(dr.load_runs([log.path])[0]) == [] and dr.main([str(log.path)]) == 0


def test_a_drive_log_folder_need_not_exist(tmp_path):
    started = 1764331503.0
    name = drive_log_name(started)

    def log(path):
        d = DriveLog(path, source="test", clock=lambda: started)
        d.close()
        assert d.path.is_file() and read_log(d.path)[-1]["record"] == "start"
        return d.path
    # no separator at the end and no .jsonl: a folder, made (the runbook's --drive-log runs\drive\<date>\desktop)
    assert log(tmp_path / "drive" / "desktop") == tmp_path / "drive" / "desktop" / name
    # a separator at the end, even after a name with .jsonl
    assert log(str(tmp_path / "phone") + "/") == tmp_path / "phone" / name
    assert log(str(tmp_path / "odd.jsonl") + "/") == tmp_path / "odd.jsonl" / name
    if os.name == "nt":                           # a backslash is a separator on Windows only
        assert log(str(tmp_path / "pc") + "\\") == tmp_path / "pc" / name
    # an explicit .jsonl file, its folder made; appended to when it is there
    explicit = tmp_path / "logs" / "run.jsonl"
    assert log(explicit) == explicit and log(explicit) == explicit
    assert [r["record"] for r in read_log(explicit)] == ["start", "start"]
    # a file that is already there is a file, suffix or not
    other = tmp_path / "drive.log"
    other.write_text("", encoding="utf-8")
    assert log(other) == other


def test_two_runs_in_the_same_second_get_their_own_files(tmp_path):
    # as DriveLog.newFile: _2, _3 ...; each file is created exclusively, so no two runs share one
    started = 1764331503.0
    base = drive_log_name(started)[:-len(".jsonl")]
    logs = [DriveLog(tmp_path, source="test", clock=lambda: started) for _ in range(3)]
    for d in logs:
        d.close()
    assert [d.path.name for d in logs] == [f"{base}.jsonl", f"{base}_2.jsonl", f"{base}_3.jsonl"]
    assert all([r["record"] for r in read_log(d.path)] == ["start"] for d in logs)


def test_a_tcp_event_line_says_via_tcp(tmp_path):
    log = DriveLog(tmp_path / "d.jsonl", source="tcp", dry_run=None)
    log.event(HazardEvent("POLICE", 0.9, source="pi", ts=5.0, since_first_seen_s=0.4), "broadcast", via="tcp")
    log.event(HazardEvent("CRASH", 0.9, source="pi"), "held_back", "cooldown", via="tcp")
    log.close()
    recs = read_log(log.path)[1:]
    # "via" sits after the reason, so a camera line keeps the keys and the order it had
    assert list(recs[0]) == ["record", "t", "outcome", "reason", "via", "event"]
    assert (recs[0]["t"], recs[0]["via"], recs[0]["event"]["since_first_seen_s"]) == (None, "tcp", 0.4)
    assert (recs[1]["reason"], recs[1]["via"]) == ("cooldown", "tcp")
    assert log.tally.to_dict() == {"qualified": 2, "broadcast": 1,
                                   "held_back_by_reason": {"cooldown": 1, "waze": 0, "send_error": 0}}


def test_a_late_event_after_close_is_neither_written_nor_counted(tmp_path):
    # a TCP line of a run that has stopped: the summary and the tally still agree, and nothing raises. Twin of
    # aLateEventAfterCloseIsNeitherWrittenNorCounted
    log = DriveLog(tmp_path / "d.jsonl", source="tcp", dry_run=True)
    log.event(HazardEvent("POLICE", 0.9, source="pi"), "broadcast", via="tcp")
    summary = log.summary("stopped", 0)
    log.close()
    assert log.closed
    log.event(HazardEvent("CRASH", 0.9, source="pi"), "held_back", "cooldown", via="tcp")
    log.summary("stopped", 0)
    log.close()
    recs = read_log(log.path)
    assert [r["record"] for r in recs] == ["start", "event", "summary"]
    assert (log.tally.qualified, log.tally.held_back) == (1, 0)
    assert recs[-1] == summary


def test_a_position_is_never_written(tmp_path):
    # whatever the event holds (a sender over TCP may fill lat / lon): twin of aPositionIsNeverWritten
    log = DriveLog(tmp_path / "d.jsonl", source="tcp", dry_run=None)
    ev = HazardEvent("POLICE", 0.9, source="pi", ts=5.0, lat=12.3456, lon=-45.6789)
    log.event(ev, "broadcast", via="tcp")
    log.event(ev, "held_back", "cooldown", via="tcp")
    log.close()
    events = [r["event"] for r in read_log(log.path)[1:]]
    assert len(events) == 2
    assert all(e["lat"] is None and e["lon"] is None and e["hazard_type"] == "POLICE" for e in events)
    text = log.path.read_text(encoding="utf-8")
    assert "12.34" not in text and "45.67" not in text
    assert ev.lat == 12.3456                       # the caller's event is left as it was


class _Script:
    """A detector that returns the next list of the script on each call."""
    last_ms = 0.0

    def __init__(self, script):
        self.script = list(script)

    def __call__(self, _image):
        return self.script.pop(0) if self.script else []


def _frames(n):
    return [Frame(np.zeros((36, 64, 3), np.uint8), i, i / 10) for i in range(n)]


def test_pipeline_accounts_for_every_qualified_hazard(tmp_path):
    cone = Detection("cone", 0.9, (0.5, 0.5, 0.05, 0.1))

    class Refusing:                                # a TCP sink with no connection
        def send(self, ev):
            return False

        def close(self):
            pass

    log = DriveLog(tmp_path / "run.jsonl", source="test")
    pipe = Pipeline([_Script([[cone]] * 3 + [[pothole()]] * 4)], ReportManager(ReportConfig()), [Refusing()],
                    parallel=False, drive_log=log)
    stats = pipe.run(_frames(8))
    s = stats.summary()
    assert (s["events"], s["qualified"], s["broadcast"]) == (1, 2, 0)
    assert s["held_back_by_reason"] == {"cooldown": 1, "waze": 0, "send_error": 1}
    assert pipe.tally.status_text() == "qualified 2 = broadcast 0 + held back 2 (cooldown 1, send error 1)"
    recs = read_log(tmp_path / "run.jsonl")
    assert [(r["record"], r.get("reason")) for r in recs] == [("start", None), ("event", "send_error"),
                                                             ("event", "cooldown"), ("summary", None)]
    assert recs[1]["t"] == 0.2 and recs[1]["event"]["since_first_seen_s"] == 0.2    # frame time, cone frames 0-2
    assert recs[-1]["frames"] == 8 and recs[-1]["frame_time_s"] == 0.7
    assert recs[-1]["travelled_m"] == 0.0 and recs[-1]["speed_known_s"] == 0.0   # no scene layer: no speed


def test_a_sink_that_raises_is_counted_and_still_ends_the_run():
    class Broken:
        def send(self, ev):
            raise RuntimeError("socket gone")

        def close(self):
            pass

    cone = Detection("cone", 0.9, (0.5, 0.5, 0.05, 0.1))
    pipe = Pipeline([_Script([[cone]] * 3)], ReportManager(ReportConfig()), [Broken()], parallel=False)
    stats = pipe.run(_frames(4))
    assert stats.ended == "error" and "socket gone" in stats.error
    assert stats.summary()["held_back_by_reason"]["send_error"] == 1 and stats.summary()["qualified"] == 1


# ------------------------------------------------------------------------------------------- drive_report
def test_drive_report_reconciles_and_marks_late_reports(tmp_path, capsys):
    p = tmp_path / "drive.jsonl"
    log = DriveLog(p, source="camera", dry_run=True, clock=lambda: 1764331503.0)
    late = dict(hazard_type="HAZARD_ON_ROAD_POTHOLE", confidence=0.9, ts=1764331560.0)
    log.event(HazardEvent("HAZARD_ON_ROAD_CONSTRUCTION", 0.8, ts=1764331510.0, since_first_seen_s=0.5,
                          speed_mps=12.5, speed_source="camera", travelled_m=6.2), "broadcast", t=50.0)
    log.event(HazardEvent(**late, since_first_seen_s=0.4), "held_back", "cooldown", t=60.0)
    log.event(HazardEvent(**late, since_first_seen_s=55.4), "broadcast", t=115.0)        # same first frame, 59.6
    log.event(HazardEvent("POLICE", 0.9, ts=1764331600.0), "held_back", "waze", t=155.0)
    log.summary("stopped", 900)
    log.close()
    (run,) = dr.load_runs([p])
    rows = dr.rows(run)
    assert [r["outcome"] for r in rows] == ["broadcast", "held back: cooldown", "broadcast", "held back: on Waze"]
    assert rows[0]["speed_kmh"] == 45.0 and rows[0]["travelled_m"] == 6.2
    assert rows[2]["note"].startswith("late, held at") and rows[0]["note"] == ""
    t = dr.totals(run)
    assert (t["qualified"], t["broadcast"], t["reconciles"], t["summary"]) == (4, 2, True, "agrees")
    assert t["held_back_by_reason"] == {"cooldown": 1, "waze": 1, "send_error": 0}
    assert dr.main([str(p)]) == 0
    assert "qualified 4 = broadcast 2 + held back 2 (cooldown 1, on Waze 1, send error 0)" in capsys.readouterr().out
    # a folder stands for its drive_*.jsonl files, by name
    (tmp_path / "drive_20261128_150000.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "events.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "drive_20261128_140000.jsonl").write_text("", encoding="utf-8")
    assert dr.log_files([tmp_path, p]) == [tmp_path / "drive_20261128_140000.jsonl",
                                           tmp_path / "drive_20261128_150000.jsonl", p]
    # a summary that does not match its lines (a line lost) fails the report
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(lines[:2] + lines[3:]) + "\n", encoding="utf-8")
    assert dr.totals(dr.load_runs([p])[0])["summary"].startswith("DISAGREES") and dr.main([str(p)]) == 1


def _log_lines(p, events, summary=None):
    """A drive log written line by line, so a test can put in what DriveLog itself would never write."""
    recs = [{"record": "start", "log": 1, "ts": 1764331503.0, "source": "camera", "dry_run": True}]
    for i, (outcome, reason) in enumerate(events):
        recs.append({"record": "event", "t": 5.0 + i, "outcome": outcome, "reason": reason,
                     "event": HazardEvent("POLICE", 0.9, ts=1764331510.0 + i).to_dict()})
    if summary is not None:
        recs.append({"record": "summary", "ts": 1764331600.0, "ended": "stopped", "frames": 10, **summary})
    p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return p


def test_drive_report_fails_an_outcome_that_is_neither(tmp_path, capsys):
    p = _log_lines(tmp_path / "drive.jsonl", [("broadcast", None), ("sent", None)])
    t = dr.totals(dr.load_runs([p])[0])
    assert t["reconciles"] is False
    assert t["problems"] == ["event 2 (POLICE): outcome 'sent' is neither broadcast nor held_back"]
    assert dr.main([str(p)]) == 1
    out = capsys.readouterr().out
    assert "DOES NOT ADD UP" in out and "outcome 'sent'" in out


def test_drive_report_fails_a_reason_it_does_not_know(tmp_path, capsys):
    # no summary (a run that was killed): only the known reasons pass, the light guard's "dark" among them
    p = _log_lines(tmp_path / "drive.jsonl", [("held_back", "cooldown"), ("held_back", "dark"),
                                             ("held_back", "low_light")])
    t = dr.totals(dr.load_runs([p])[0])
    assert t["summary"].startswith("missing") and t["reconciles"] is False
    assert t["problems"] == ["event 3 (POLICE): unknown reason 'low_light'"]
    assert dr.main([str(p)]) == 1
    assert "DOES NOT ADD UP" in capsys.readouterr().out
    # a held_back line without a reason fails too
    p2 = _log_lines(tmp_path / "noreason.jsonl", [("held_back", None)])
    assert dr.totals(dr.load_runs([p2])[0])["problems"] == ["event 1 (POLICE): held back without a reason"]
    assert dr.main([str(p2)]) == 1
    # a reason the summary declared is one the run knew (a hold point added later)
    p3 = _log_lines(tmp_path / "declared.jsonl", [("broadcast", None), ("held_back", "low_light")],
                    {"qualified": 2, "broadcast": 1,
                     "held_back_by_reason": {"cooldown": 0, "waze": 0, "send_error": 0, "low_light": 1}})
    t3 = dr.totals(dr.load_runs([p3])[0])
    assert (t3["reconciles"], t3["summary"], t3["problems"]) == (True, "agrees", [])
    assert dr.main([str(p3)]) == 0
    from wazeomatic.light_guard import DARK
    assert DARK in dr.KNOWN_REASONS


def test_drive_report_lists_a_reason_the_run_declared(tmp_path, capsys):
    # with the light guard on, "dark" is in the summary with 0 when nothing was dark: the report keeps it, so a
    # guarded run that held nothing reads differently from one without the guard
    p = tmp_path / "drive.jsonl"
    log = DriveLog(p, source="camera", dry_run=True)
    log.tally.declare("dark")
    log.event(HazardEvent("POLICE", 0.9, ts=5.0), "broadcast", t=5.0)
    log.summary("stopped", 10)
    log.close()
    t = dr.totals(dr.load_runs([p])[0])
    assert t["held_back_by_reason"] == {"cooldown": 0, "waze": 0, "send_error": 0, "dark": 0}
    assert (t["reconciles"], t["summary"]) == (True, "agrees")
    assert dr.main([str(p)]) == 0
    assert "qualified 1 = broadcast 1 + held back 0 (cooldown 0, on Waze 0, send error 0, dark 0)" in \
        capsys.readouterr().out
