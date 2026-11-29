"""Light guard (wazeomatic/light_guard.py): the light level, the dark state with hysteresis, and how the report
manager holds types back while it is dark. LightGuardTest.kt in the Android app runs the same cases."""
import re
from pathlib import Path

import numpy as np

from wazeomatic.light_guard import (DARK, DEFAULT_DARK_HAZARDS, SHORT_NAMES, LightGuard, LightGuardConfig,
                                    grid_points, light_guard_from_args, light_level, status_text)
from wazeomatic import run_video
from wazeomatic.drive_log import DriveTally
from wazeomatic.pipeline import Pipeline
from wazeomatic.report_manager import ADMIT_SENT, ReportConfig, ReportManager
from wazeomatic.schema import Detection, HazardEvent
from wazeomatic.sources import Frame
from wazeomatic.tcp_listener import admit_event

ROOT = Path(__file__).resolve().parents[1]
KOTLIN = ROOT / "android/detector/app/src/main/java/com/wazeomatic/detector/LightGuard.kt"
STATUS = "Dark: pothole, crash, signal, traffic reports paused"


def _frame(bgr, w=64, h=36):
    return np.full((h, w, 3), bgr, dtype=np.uint8)


def _feed(g, t0, t1, level, fps=10.0):
    """Feed a constant level from t0 to t1 (exclusive); returns the state after each frame."""
    out = []
    t = t0
    while t < t1 - 1e-9:
        out.append(g.update_level(t, level))
        t += 1.0 / fps
    return out


def test_grid_points_are_the_cell_centres_of_the_upper_region():
    xs, ys = grid_points(1280, 720, LightGuardConfig.region, LightGuardConfig.grid)
    assert (len(xs), len(ys)) == (32, 12)
    assert xs[:3] == [20, 60, 100] and xs[-2:] == [1220, 1260]
    assert ys[:3] == [13, 40, 67] and ys[-2:] == [283, 310]
    # a tiny frame still gives in-range pixels
    xs, ys = grid_points(7, 5, LightGuardConfig.region, LightGuardConfig.grid)
    assert min(xs) >= 0 and max(xs) <= 6 and min(ys) >= 0 and max(ys) <= 4


def test_light_level_reads_the_upper_part_not_the_road():
    f = _frame((10, 20, 30), 1280, 720)                       # BGR
    assert abs(light_level(f) - (0.114 * 10 + 0.587 * 20 + 0.299 * 30)) < 1e-9
    f[int(0.45 * 720):] = 255                                 # road lit by the headlights leaves the level alone
    assert abs(light_level(f) - 21.85) < 1e-9
    # an even number of samples: like numpy, the median of half 0 and half 100 is their mean
    g = _frame((0, 0, 0), 1280, 720)
    g[:, 640:] = 100
    assert light_level(g) == 50.0


def test_first_frame_sets_the_state_at_once():
    cfg = LightGuardConfig()
    night = LightGuard()
    assert night.update(0.0, _frame((5, 5, 5))) is True
    assert night.status() == STATUS
    day = LightGuard()
    assert day.update_level(0.0, cfg.light_above + 40) is False and day.status() is None
    assert night.changes == 0 and day.changes == 0


def test_levels_between_the_thresholds_never_switch():
    cfg = LightGuardConfig()
    mid = (cfg.dark_below + cfg.light_above) / 2
    g = LightGuard()
    g.update_level(0.0, cfg.light_above + 40)
    assert not any(_feed(g, 0.1, 120.0, mid))
    g2 = LightGuard()
    g2.update_level(0.0, cfg.dark_below - 30)
    assert all(_feed(g2, 0.1, 120.0, mid))
    assert g.changes == 0 and g2.changes == 0


def test_flicker_around_the_threshold_does_not_flip_the_state():
    # street lights and shade: frames alternate far either side of the band; smoothing keeps it in the band
    cfg = LightGuardConfig()
    mid = (cfg.dark_below + cfg.light_above) / 2
    g = LightGuard()
    g.update_level(0.0, cfg.light_above + 40)
    t = 0.1
    for i in range(1200):
        g.update_level(t, mid - 25 if i % 2 else mid + 25)
        t += 0.1
    assert g.changes == 0 and not g.dark


def test_a_short_tunnel_does_not_switch_and_a_long_dark_stretch_switches_once():
    cfg = LightGuardConfig(dark_below=50.0, light_above=65.0, smooth_s=2.0, hold_s=3.0)
    g = LightGuard(cfg)
    g.update_level(0.0, 120.0)
    _feed(g, 0.1, 10.0, 120.0)
    assert not any(_feed(g, 10.0, 14.0, 15.0))               # a 4 s tunnel
    _feed(g, 14.0, 30.0, 120.0)
    assert g.changes == 0
    states = _feed(g, 30.0, 45.0, 15.0)                      # dusk falls for good
    assert states[0] is False and states[-1] is True and g.changes == 1
    # level under 50 after ~2.2 s, then the 3 s hold: dark from about 5.2 s, never before 5 s
    first = 30.0 + states.index(True) / 10.0
    assert 35.0 <= first <= 36.0
    back = _feed(g, 45.0, 60.0, 120.0)
    assert back[0] is True and back[-1] is False and g.changes == 2


def test_held_reason_names_dark_only_for_the_listed_types():
    g = LightGuard(LightGuardConfig(dark_hazards=("HAZARD_ON_ROAD_CONSTRUCTION",)))
    g.update_level(0.0, 120.0)
    assert g.held_reason("HAZARD_ON_ROAD_CONSTRUCTION") is None
    g = LightGuard(LightGuardConfig(dark_hazards=("HAZARD_ON_ROAD_CONSTRUCTION",)))
    g.update_level(0.0, 5.0)
    assert g.held_reason("HAZARD_ON_ROAD_CONSTRUCTION") == DARK
    assert g.held_reason("POLICE") is None
    assert g.status() == "Dark: construction reports paused"
    nothing = LightGuard(LightGuardConfig(dark_hazards=()))
    nothing.update_level(0.0, 5.0)
    assert nothing.dark and nothing.status() is None          # nothing held, nothing to say


def test_the_default_list_holds_potholes_and_not_work_zones():
    g = LightGuard()
    g.update_level(0.0, 5.0)
    for t in ("HAZARD_ON_ROAD_POTHOLE", "CRASH", "HAZARD_ON_ROAD_TRAFFIC_LIGHT", "TRAFFIC_STANDSTILL"):
        assert g.held_reason(t) == DARK
    # Car on shoulder: no rule on the phone reports it any more, and events over TCP are never held
    for t in ("HAZARD_ON_ROAD_CONSTRUCTION", "HAZARD_ON_ROAD_OBJECT", "BLOCKED_LANE_LEFT", "HAZARD_SHOULDER_ANIMALS",
              "POLICE", "WEATHER_FOG", "HAZARD_SHOULDER_CAR_STOPPED"):
        assert g.held_reason(t) is None
    # one name per kind of report, in list order; an unnamed type falls back to its lower-case name
    assert status_text(DEFAULT_DARK_HAZARDS) == STATUS
    assert status_text(("WEATHER_FOG", "CRASH")) == "Dark: weather_fog, crash reports paused"


def _pothole():
    return Detection("pothole", 0.9, (0.5, 0.6, 0.05, 0.08))


def _run(rm, t, frames, det, dt=0.1):
    out = []
    for _ in range(frames):
        t[0] += dt
        out += rm.update([det])
    return out


def test_report_manager_holds_a_dark_type_and_counts_it_once_per_cooldown():
    t = [1000.0]
    g = LightGuard()
    g.update_level(0.0, 5.0)
    rm = ReportManager(ReportConfig(global_cooldown_s=0.0), clock=lambda: t[0], guard=g)
    assert rm.held_back_by_reason == {"cooldown": 0, "waze": 0, "dark": 0}
    assert _run(rm, t, 10, _pothole()) == []
    assert rm.held_back_by_reason == {"cooldown": 0, "waze": 0, "dark": 1}
    t[0] += 61.0                                              # past the 60 s cooldown of the type
    assert _run(rm, t, 5, _pothole()) == []
    assert rm.held_back_by_reason["dark"] == 2
    # light again: the dark hits are gone, so the pothole needs three fresh ones
    _feed(g, 0.1, 10.0, 200.0)
    assert not g.dark
    assert rm.update([_pothole()]) == [] and rm.update([_pothole()]) == []
    assert [e.hazard_type for e in rm.update([_pothole()])] == ["HAZARD_ON_ROAD_POTHOLE"]


def test_report_manager_still_reports_a_type_the_guard_does_not_hold():
    t = [1000.0]
    g = LightGuard()
    g.update_level(0.0, 5.0)
    rm = ReportManager(ReportConfig(global_cooldown_s=0.0), clock=lambda: t[0], guard=g)
    cone = Detection("cone", 0.9, (0.5, 0.6, 0.05, 0.08))
    assert [e.hazard_type for e in _run(rm, t, 3, cone)] == ["HAZARD_ON_ROAD_CONSTRUCTION"]
    assert rm.held_back_by_reason["dark"] == 0


def test_no_guard_keeps_the_two_reasons():
    rm = ReportManager(ReportConfig())
    assert rm.held_back_by_reason == {"cooldown": 0, "waze": 0}


class _DarkPothole:
    last_ms = 0.0

    def __call__(self, _image):
        return [_pothole()]


def test_pipeline_feeds_the_guard_and_counts_dark_frames():
    events = []

    class Sink:
        def send(self, ev):
            events.append(ev)

        def close(self):
            pass

    t = [0.0]
    g = LightGuard()
    rm = ReportManager(ReportConfig(global_cooldown_s=0.0), clock=lambda: t[0])
    pipe = Pipeline([_DarkPothole()], rm, [Sink()], parallel=False, light_guard=g)
    assert rm.guard is g
    night = _frame((8, 8, 8))
    for i in range(20):
        t[0] = i * 0.1
        pipe.process(Frame(index=i, ts=i * 0.1, image=night))
    assert events == []
    s = pipe.stats.summary()
    assert s["dark_frames"] == 20 and s["held_back_by_reason"]["dark"] == 1


def test_tcp_events_are_not_held_in_the_dark():
    # the guard reads the phone camera's light; an event from the Pi (ReportManager.admit) comes with its own
    t = [1000.0]
    g = LightGuard()
    g.update_level(0.0, 5.0)
    rm = ReportManager(ReportConfig(global_cooldown_s=0.0), clock=lambda: t[0], guard=g)
    assert _run(rm, t, 3, _pothole()) == []                         # the phone's own pothole: held, dark
    assert [h.reason for h in rm.last_held_back] == [DARK]
    pi = HazardEvent("HAZARD_ON_ROAD_POTHOLE", 0.8, source="pi", ts=5.0)
    assert rm.admit(pi) == ADMIT_SENT and rm.last_held_back == []
    assert rm.held_back_by_reason == {"cooldown": 0, "waze": 0, "dark": 1}


def test_a_guard_that_has_seen_no_frame_holds_nothing():
    # the TCP events only source runs no camera: no frame reaches a guard, and one that has seen none is not dark
    g = LightGuard()
    assert g.level is None and not g.dark and g.status() is None
    assert all(g.held_reason(h) is None for h in DEFAULT_DARK_HAZARDS)


def test_a_pipeline_in_the_dark_still_passes_tcp_events_through_its_manager():
    # as on the phone, where the camera pipeline and the TCP listener share one ReportManager
    events = []

    class Sink:
        def send(self, ev):
            events.append(ev)

        def close(self):
            pass

    t = [0.0]
    g = LightGuard()
    rm = ReportManager(ReportConfig(global_cooldown_s=0.0), clock=lambda: t[0])
    pipe = Pipeline([_DarkPothole()], rm, [Sink()], parallel=False, light_guard=g)
    night = _frame((8, 8, 8))
    for i in range(5):
        t[0] = i * 0.1
        pipe.process(Frame(index=i, ts=i * 0.1, image=night))
    assert g.dark and events == [] and rm.held_back_by_reason["dark"] == 1
    tally = DriveTally()
    assert admit_event(rm, HazardEvent("HAZARD_ON_ROAD_POTHOLE", 0.8, source="pi", ts=5.0), tally) == ADMIT_SENT
    assert tally.to_dict() == {"qualified": 1, "broadcast": 1,
                               "held_back_by_reason": {"cooldown": 0, "waze": 0, "send_error": 0}}
    assert rm.held_back_by_reason["dark"] == 1


def test_cli_turns_the_guard_off():
    assert isinstance(light_guard_from_args(run_video.build_parser().parse_args(["clip.mp4"])), LightGuard)
    assert light_guard_from_args(run_video.build_parser().parse_args(["clip.mp4", "--no-light-guard"])) is None


def test_clip_tool_reports_a_dark_start_that_lifts(tmp_path):
    import importlib.util

    import cv2

    spec = importlib.util.spec_from_file_location("eval_light_guard", ROOT / "tools/eval_light_guard.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    path = tmp_path / "car_park.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 36))
    for i in range(80):                    # 2 s in a dark car park, then 6 s of daylight
        out.write(_frame((10, 10, 10) if i < 20 else (200, 200, 200)))
    out.release()
    r = tool.run_clip(str(path), 10.0)
    assert r["frames"] == 80 and abs(r["first_level"] - 10) < 3
    assert r["changes"] == 1 and 40 <= r["dark_frames"] <= 70
    assert r["held_high"] > LightGuardConfig.light_above


def test_kotlin_twin_has_the_same_defaults():
    src = KOTLIN.read_text(encoding="utf-8")
    cfg = LightGuardConfig()

    def num(name):
        return float(re.search(rf"val {name}: \w+ = ([0-9.]+)", src).group(1))

    assert num("darkBelow") == cfg.dark_below and num("lightAbove") == cfg.light_above
    assert num("smoothS") == cfg.smooth_s and num("holdS") == cfg.hold_s
    assert (int(num("gridX")), int(num("gridY"))) == cfg.grid
    region = re.search(r"doubleArrayOf\(([^)]*)\)", src).group(1)
    assert tuple(float(v) for v in region.split(",")) == cfg.region
    block = re.search(r"DEFAULT_DARK_HAZARDS: Set<String> = linkedSetOf\(([^)]*)\)", src).group(1)
    assert tuple(re.findall(r'"([A-Z_]+)"', block)) == DEFAULT_DARK_HAZARDS
    names = re.search(r"SHORT_NAMES: Map<String, String> = linkedMapOf\(([^)]*)\)", src).group(1)
    assert dict(re.findall(r'"([A-Z_]+)" to "([a-z]+)"', names)) == SHORT_NAMES
    assert '"Dark: ${names.joinToString(", ")} reports paused"' in src
