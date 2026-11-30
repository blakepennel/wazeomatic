"""The Car on shoulder rule (wazeomatic/shoulder.py). Kotlin twin: ShoulderCarsTest.kt."""
import math

import numpy as np

from wazeomatic.report_manager import ReportConfig, ReportManager
from wazeomatic.scene import SceneAnalyzer, SceneConfig
from wazeomatic.schema import Detection
from wazeomatic.shoulder import LABEL, ShoulderCars, ShoulderConfig

W, H = 1280, 720
ASPECT = W / H
FY = 0.5 / math.tan(math.radians(35)) * ASPECT


def at(ahead, side, h=None, aspect=1.2):
    """A car box whose bottom edge meets a flat road ``ahead`` m ahead and ``side`` m to the right (hfov 70,
    1.3 m high, horizon 0.5), as tall as a 1.5 m car there unless ``h`` is given."""
    dv = FY * 1.3 / ahead
    cx = 0.5 + side * dv / (1.3 * ASPECT)
    h = h if h is not None else 1.5 * dv / 1.3
    w = h * aspect / ASPECT
    return (cx, 0.5 + dv - h / 2, w, h)


def car(box, conf=0.8, label="car"):
    return Detection(label, conf, box, model="coco")


def drive(sc, closing, side=4.0, start=60.0, fps=6.0, n=40, gps=None, aspect=1.2, label="car", t0=0.0):
    """Frames of one vehicle that comes nearer at ``closing`` m/s; the rule's boxes per frame."""
    out = []
    for k in range(n):
        t = t0 + k / fps
        ahead = start - closing * (t - t0)
        if ahead < 6.5:
            break
        out.append(sc.update(t, W, H, [car(at(ahead, side, aspect=aspect), label=label)], gps_mps=gps))
    return out


def fired(frames):
    return sum(1 for f in frames if f)


def test_ground_point_on_a_flat_road():
    sc = ShoulderCars()
    g = sc.ground_point(at(20.0, 4.0), ASPECT)
    assert abs(g[0] - 20.0) < 1e-6 and abs(g[1] - 4.0) < 1e-6
    assert sc.ground_point((0.5, 0.4, 0.1, 0.1), ASPECT) is None             # at the horizon
    left = ShoulderCars(drive_side="left")
    assert abs(left.ground_point(at(20.0, -4.0), ASPECT)[1] - 4.0) < 1e-6


def test_a_car_standing_on_the_shoulder_while_we_drive_fast():
    sc = ShoulderCars()
    frames = drive(sc, 30.0)                                                  # 108 km/h past a standing car
    assert fired(frames) >= 5
    d = next(f for f in frames if f)[0]
    assert d.label == LABEL and d.model == "scene"
    tr, c, g, ok = sc.last_tracks[0]
    assert ok and abs(c - 30.0) < 0.5 and abs(g - 30.0) < 1.0


def test_slow_closing_is_a_car_driving_our_way_or_town_driving():
    assert fired(drive(ShoulderCars(), 12.0)) == 0                          # 43 km/h
    assert fired(drive(ShoulderCars(), 22.0)) == 0                          # 79 km/h: a country road
    assert fired(drive(ShoulderCars(), -3.0, start=20.0)) == 0               # pulling away


def test_only_beside_the_road_on_our_side():
    assert fired(drive(ShoulderCars(), 30.0, side=0.0)) == 0                 # in our lane
    assert fired(drive(ShoulderCars(), 30.0, side=-4.0)) == 0                # the other side
    assert fired(drive(ShoulderCars(), 30.0, side=12.0)) == 0                # a car park
    assert fired(drive(ShoulderCars(drive_side="left"), 30.0, side=-4.0)) >= 5


def test_a_vehicle_seen_from_the_side_is_not_on_the_shoulder():
    assert fired(drive(ShoulderCars(), 30.0, aspect=3.0)) == 0               # across a drive or a junction
    assert fired(drive(ShoulderCars(), 30.0, label="truck")) >= 5
    assert fired(drive(ShoulderCars(), 30.0, label="person")) == 0


def test_small_faint_and_hood_boxes_are_left_out():
    sc = ShoulderCars()
    assert sc._placed([car(at(20.0, 4.0), conf=0.2)], W, H) == []
    assert sc._placed([car(at(20.0, 4.0, h=0.02))], W, H) == []
    assert len(sc._placed([car(at(20.0, 4.0))], W, H)) == 1
    low = at(7.0, 2.0)                                                        # bottom edge at 0.74
    assert sc._placed([car(low)], W, H, hood_frac=0.3) == [] and len(sc._placed([car(low)], W, H)) == 1


def test_short_tracks_do_not_count():
    sc = ShoulderCars(ShoulderConfig(min_span_s=1.0))
    assert fired(drive(sc, 30.0, n=5)) == 0


def test_two_cars_keep_their_own_tracks():
    sc = ShoulderCars()
    hits = 0
    for k in range(30):
        t = k / 6.0
        standing = at(60.0 - 30.0 * t, 4.0) if 60.0 - 30.0 * t > 6.5 else None
        merging = at(30.0 - 3.0 * t, 3.0)                                     # driving at 27 m/s next to us
        dets = [car(merging)] + ([car(standing)] if standing else [])
        out = sc.update(t, W, H, dets)
        hits += sum(1 for d in out if abs(d.bbox[0] - merging[0]) > 1e-9)
        assert all(abs(d.bbox[0] - merging[0]) > 1e-9 for d in out)
    assert hits >= 5


def _gps(speeds, dt=0.5, **cfg):
    sc = ShoulderCars(ShoulderConfig(**cfg))
    for k, v in enumerate(speeds):
        sc.update(k * dt, W, H, [], gps_mps=v)
    return sc


def test_fast_road_needs_sustained_gps_speed():
    assert _gps([28.0] * 32).highway                                          # 16 s at 101 km/h
    assert not _gps([28.0] * 10).highway                                      # 5 s is too short
    assert not _gps([22.0] * 32).highway                                      # 79 km/h: a country road
    assert not _gps([28.0] * 20 + [8.0] * 12).highway                         # slowing down for an exit
    assert _gps([28.0] * 29 + [12.0] * 3).highway                             # one slow patch is fine


def test_with_gps_the_closing_speed_must_match_it():
    def run(gps, closing):
        sc = _gps([gps] * 32)
        return fired(drive(sc, closing, gps=gps, t0=16.0))
    assert run(30.0, 30.0) >= 5
    assert run(30.0, 44.0) == 0                                               # reads faster than we drive
    assert run(40.0, 26.0) == 0                                               # a car on our side driving slower
    assert run(27.0, 21.0) >= 5                                               # with GPS the 90 km/h floor ...
    assert fired(drive(ShoulderCars(), 21.0)) == 0                            # ... is GPS's to say
    sc = ShoulderCars()                                                       # GPS just started: no highway yet
    assert fired(drive(sc, 30.0, gps=30.0)) == 0


def test_the_two_closing_speeds_must_agree():
    def run(grow):
        """A standing car whose box grows faster than its ground point comes nearer when ``grow`` > 0."""
        sc = ShoulderCars()
        n = 0
        for k in range(40):
            t = k / 6.0
            ahead = 60.0 - 30.0 * t
            if ahead < 6.5:
                break
            h = at(ahead, 4.0)[3] * (60.0 / ahead) ** grow
            n += bool(sc.update(t, W, H, [car(at(ahead, 4.0, h=h))]))
        return n
    assert run(0.0) >= 5
    assert run(0.5) == 0


def test_off_by_default_and_reported_through_the_scene_layer():
    img = np.zeros((H, W, 3), np.uint8)
    assert SceneAnalyzer(SceneConfig()).shoulder is None
    assert SceneAnalyzer(SceneConfig()).shoulder_cars(0.0, img, [car(at(20.0, 4.0))]) == []
    scene = SceneAnalyzer(SceneConfig(shoulder_cars=True))
    clock = [0.0]
    rm = ReportManager(ReportConfig(), clock=lambda: clock[0])
    events = []
    for k in range(11):
        clock[0] = t = k / 6.0
        events += rm.update(scene.shoulder_cars(t, img, [car(at(60.0 - 30.0 * t, 4.0))]))
    assert [e.hazard_type for e in events] == ["HAZARD_SHOULDER_CAR_STOPPED"]


def test_a_police_car_is_the_police_rules():
    """The vehicle classifier keeps the COCO box beside its police box: a sure police box takes the car out."""
    def run(label, conf, shift=0.0):
        sc = ShoulderCars()
        n = 0
        for k in range(40):
            t = k / 6.0
            ahead = 60.0 - 30.0 * t
            if ahead < 6.5:
                break
            b = at(ahead, 4.0)
            p = (b[0] + shift * b[2], b[1], b[2], b[3])
            n += bool(sc.update(t, W, H, [car(b), Detection(label, conf, p, model="vehicle")]))
        return n
    assert run("police_vehicle", 0.95) == 0
    assert run("police_vehicle_pending", 0.95) == 0                          # not yet read as standing
    assert run("police_vehicle_moving", 0.90) == 0
    assert run("police_vehicle", 0.07) >= 5                                   # a civilian car's police score
    assert run("police_vehicle", 0.95, shift=1.0) >= 5                        # a police box on another car
    assert run("ambulance", 0.95) >= 5


def test_a_police_car_on_the_shoulder_gives_no_car_on_shoulder_report():
    img = np.zeros((H, W, 3), np.uint8)
    scene = SceneAnalyzer(SceneConfig(shoulder_cars=True))
    clock = [0.0]
    rm = ReportManager(ReportConfig(), clock=lambda: clock[0])
    events = []
    for k in range(11):
        clock[0] = t = k / 6.0
        b = at(60.0 - 30.0 * t, 4.0)
        dets = [car(b), Detection("police_vehicle", 0.95, b, model="vehicle")]
        events += rm.update(scene.shoulder_cars(t, img, dets))
    assert "HAZARD_SHOULDER_CAR_STOPPED" not in [e.hazard_type for e in events]
