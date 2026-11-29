import importlib.util
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "eval_shoulder", Path(__file__).resolve().parents[1] / "tools" / "eval_shoulder.py")
es = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = es
_spec.loader.exec_module(es)


def nmea(body: str, talker_for_sum: str | None = None) -> str:
    """``$body*hh``; with ``talker_for_sum`` the checksum is the one of that talker (as the dashcam writes it)."""
    summed = (talker_for_sum + body[2:]) if talker_for_sum else body
    x = 0
    for c in summed:
        x ^= ord(c)
    return f"${body}*{x:02X}"


# made-up position fields: the tool never reads them
RMC = "GPRMC,{utc},{status},0000.0000,N,00000.0000,W,{knots},90.0,201224,,,A"


def rmc(utc="125302.000", status="A", knots="22.579", talker_for_sum=None) -> str:
    return nmea(RMC.format(utc=utc, status=status, knots=knots), talker_for_sum)


# ------------------------------------------------------------------ NMEA
def test_checksum_own_and_other_talker():
    assert es.nmea_checksum_ok(rmc())
    assert es.nmea_checksum_ok(rmc(talker_for_sum="GN"))     # $GPRMC with the $GNRMC checksum
    s = rmc()
    bad = s[:-2] + f"{(int(s[-2:], 16) ^ 0x01):02X}"
    assert not es.nmea_checksum_ok(bad)
    assert not es.nmea_checksum_ok("GPRMC,1,A*00")           # no $
    assert not es.nmea_checksum_ok("$GPRMC,1,A")              # no checksum


def test_rmc_fix_reads_time_status_and_speed():
    pkt = b"\x04\x18" + b"2024122012530" + rmc().encode() + b"\r\n" + nmea("GPGGA,125302.000,1,08").encode()
    utc, ok, mps = es.rmc_fix(pkt)
    assert utc == "125302.000" and ok
    assert mps == pytest.approx(22.579 * 0.514444)
    _, ok, _ = es.rmc_fix(rmc(status="V").encode())
    assert not ok
    assert es.rmc_fix(rmc(knots="").encode())[2] is None
    assert es.rmc_fix(nmea("GPGGA,125302.000,1,08").encode()) is None


def test_rmc_fix_skips_a_sentence_with_a_bad_checksum():
    good = rmc(utc="125303.000", knots="10.0")
    s = rmc(utc="125302.000")
    bad = s[:-2] + f"{(int(s[-2:], 16) ^ 0x10):02X}"
    utc, _, mps = es.rmc_fix((bad + "\r\n" + good).encode())
    assert utc == "125303.000" and mps == pytest.approx(5.14444)


def test_split_packets():
    assert es.split_packets(b"aabbbc", [2, 3, 1]) == [b"aa", b"bbb", b"c"]
    with pytest.raises(ValueError):
        es.split_packets(b"aabbbc", [2, 3])


def test_speed_track_interpolates_and_gives_none_far_from_a_fix():
    st = es.SpeedTrack([[0.0, "a", True, 10.0], [1.0, "b", True, 12.0], [5.0, "c", True, 20.0],
                        [6.0, "d", False, 99.0]])
    assert st.at(0.5) == pytest.approx(11.0)
    assert st.at(3.0) is None                       # 2 s from the nearest fix
    assert st.at(5.5) == pytest.approx(20.0)        # the invalid fix is not used
    assert es.SpeedTrack([]).at(1.0) is None


# ------------------------------------------------------------------ truth and footage list
def test_truth_and_labels(tmp_path):
    p = tmp_path / "truth.txt"
    p.write_text("# by eye\n241220_125301_002 12.5 parked   # a row of cars\n"
                 "241220_125301_002 80.0 shoulder\n", encoding="utf-8")
    truth = es.load_truth(p)
    assert truth[0] == ("241220_125301_002", 12.5, "parked", "a row of cars")
    assert es.label_event({"clip": "241220_125301_002", "t_clip": 13.4}, truth) == "parked"
    assert es.label_event({"clip": "241220_125301_002", "t_clip": 79.0}, truth) == "shoulder"
    assert es.label_event({"clip": "241220_125301_002", "t_clip": 40.0}, truth) is None
    assert es.label_event({"clip": "other", "t_clip": 12.5}, truth) is None
    p.write_text("241220_125301_002 12.5 bus_stop\n", encoding="utf-8")
    with pytest.raises(ValueError):
        es.load_truth(p)


def test_read_footage_skips_comments(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("# source, licence\nclip,minutes,road,light,notes\n# a note\na,3.0,town,day,\nb,3.0,motorway,day,x\n",
                 encoding="utf-8")
    rows = es.read_footage(p)
    assert [(r["clip"], r["road"]) for r in rows] == [("a", "town"), ("b", "motorway")]


# ------------------------------------------------------------------ parts and frames
def test_split_parts_balances_footage():
    clips = [("a", 100.0), ("b", 300.0), ("c", 200.0), ("d", 100.0), ("e", 50.0)]
    parts = es.split_parts(clips, 2)
    loads = [sum(s for _, s in p) for p in parts]
    assert loads == [400.0, 350.0]       # 300 | 200, then 100 to the second, 100 to the first (a tie), 50 to the second
    assert parts[1] == [("a", 100.0), ("c", 200.0), ("e", 50.0)]     # footage order within a part
    assert sorted(c for p in parts for c, _ in p) == ["a", "b", "c", "d", "e"]
    assert es.split_parts(clips, 1) == [clips]


def test_crop_box_and_frame():
    import numpy as np

    assert es.parse_box(None) is None and es.parse_box("") is None
    box = es.parse_box("0.2,0.16,0.8,0.75")
    assert box == (0.2, 0.16, 0.8, 0.75)
    for bad in ("0.2,0.16,0.8", "0.8,0.16,0.2,0.75", "0.2,0.16,0.8,1.2", "-0.1,0,1,1"):
        with pytest.raises(ValueError):
            es.parse_box(bad)
    img = np.zeros((1080, 1920, 3), np.uint8)
    assert es.crop_frame(img, None) is img
    assert es.crop_frame(img, box).shape == (637, 1152, 3)     # rows 173-810, columns 384-1536


# ------------------------------------------------------------------ standing vehicles by GPS
def _box(ahead, side, label="car"):
    return [label, 0.8, 0.0, 0.0, 0.05, 0.05, ahead, side]


def test_zone_boxes_keeps_vehicle_boxes_near_the_drive_side():
    import math

    from wazeomatic.scene import SceneAnalyzer, SceneConfig
    from wazeomatic.schema import Detection

    scene = SceneAnalyzer(SceneConfig(horizon_y=0.5, hfov_deg=70.0, cam_height_m=1.3, police_stopped_only=False))
    w, h = 1280, 720
    fy = 0.5 / math.tan(math.radians(35.0)) * w / h

    def at(ahead, left, label="car", conf=0.8, size=0.06):
        dv = fy * 1.3 / ahead
        return Detection(label, conf, (0.5 - left * dv / (1.3 * w / h), 0.5 + dv - size / 2, size, size))

    dets = [at(20.0, 4.0), at(20.0, 4.0, "person"), at(20.0, 4.0, conf=0.2),
            at(20.0, 4.0, size=0.02), at(20.0, -4.0), at(90.0, 4.0)]
    got = es.zone_boxes(dets, scene.ground_point, w, h, "left")
    assert len(got) == 1
    assert got[0][0] == "car" and got[0][6] == pytest.approx(20.0, abs=0.05) and got[0][7] == pytest.approx(4.0, abs=0.05)
    got = es.zone_boxes(dets, scene.ground_point, w, h, "right")     # driving on the right: the box 4 m to the right
    assert len(got) == 1 and got[0][7] == pytest.approx(4.0, abs=0.05)
    assert got[0][2] > 0.5


def test_link_tracks_follows_a_standing_and_a_keeping_pace_vehicle():
    v, rows = 25.0, []
    for k in range(13):                                   # 2 s at 6 frames a second
        t = k / 6
        rows.append((t, v, [_box(60.0 - v * t, 6.0), _box(25.0 - 2.0 * t, 3.5, "truck")]))
    tracks = es.link_tracks(rows)
    assert len(tracks) == 2 and all(len(tr) == 13 for tr in tracks)
    by_side = {round(tr[0][2][7]): tr for tr in tracks}
    assert es.closing_speed(by_side[6]) == pytest.approx(25.0)
    assert es.closing_speed(by_side[4]) == pytest.approx(2.0)
    stand, pace = es.track_row("c", by_side[6]), es.track_row("c", by_side[4])
    assert stand["standing"] and stand["ratio"] == pytest.approx(1.0) and stand["in_rule_zone"]
    assert not pace["standing"] and pace["label"] == "truck"
    assert stand["t_clip"] == pytest.approx(1.0) and stand["boxes"] == [by_side[6][6][2][1:8]]
    assert stand["t0"] == 0.0 and stand["t1"] == 2.0 and stand["side_m"] == 6.0


def test_link_tracks_splits_at_a_gap_and_drops_single_boxes():
    rows = [(0.0, 20.0, [_box(40.0, 4.0)]), (0.2, 20.0, [_box(36.0, 4.0)]),
            (1.5, 20.0, [_box(30.0, 4.0)]), (1.7, 20.0, [_box(26.0, 4.0)]), (3.0, 20.0, [_box(50.0, 4.0)])]
    tracks = es.link_tracks(rows)
    assert [[p[0] for p in tr] for tr in tracks] == [[0.0, 0.2], [1.5, 1.7]]
    # a box too far to the side, or further away than the slack, starts a track of its own
    rows = [(0.0, 20.0, [_box(40.0, 4.0)]), (0.2, 20.0, [_box(36.0, 6.0)]), (0.4, 20.0, [_box(45.0, 6.0)])]
    assert es.link_tracks(rows) == []


def test_track_row_needs_boxes_and_time_to_stand():
    rows = [(k / 6, 20.0, [_box(40.0 - 20.0 * k / 6, 4.0)]) for k in range(3)]
    (tr,) = es.link_tracks(rows)
    assert es.closing_speed(tr) == pytest.approx(20.0)
    assert not es.track_row("c", tr)["standing"]          # three boxes over 0.33 s
    rows = [(k / 6, 20.0, [_box(70.0 - 20.0 * k / 6, 9.0)]) for k in range(6)]
    (tr,) = es.link_tracks(rows)
    row = es.track_row("c", tr)
    assert row["standing"] and not row["in_rule_zone"]     # 9 m to the side: beyond the removed rule's 8 m


def _boxes_run(tmp_path):
    """A boxes run of one rural clip at 20 m/s: a car coming nearer at our speed and a truck at 0.3 times it."""
    import json

    part = tmp_path / "boxes" / "part0"
    part.mkdir(parents=True)
    ts = [round(k / 6, 2) for k in range(12)]
    rows = [{"clip": "a", "t_clip": t, "gps_mps": 20.0,
             "boxes": [_box(60.0 - 20.0 * t, 4.0), _box(40.0 - 6.0 * t, 6.0, "truck")]} for t in ts]
    (part / "boxes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    footage = tmp_path / "f.csv"
    footage.write_text("clip,minutes,road,light,notes\na,3.0,rural,day,\n", encoding="utf-8")
    return tmp_path / "boxes", footage


def _jsonl(path):
    import json

    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]


def test_stops_keeps_the_standing_tracks_with_road_and_label(tmp_path):
    boxes, footage = _boxes_run(tmp_path)
    truth = tmp_path / "t.txt"
    truth.write_text("a 1.0 parked\n", encoding="utf-8")
    assert es.main(["stops", "--boxes", str(boxes), "--footage", str(footage), "--truth", str(truth)]) == 0
    (row,) = _jsonl(boxes / "stops.jsonl")
    assert row["clip"] == "a" and row["road"] == "rural" and row["truth"] == "parked"
    assert row["ratio"] == pytest.approx(1.0) and row["in_rule_zone"]     # the truck, at 0.3, is not standing


def test_stops_takes_another_window_and_output(tmp_path):
    boxes, footage = _boxes_run(tmp_path)
    out = tmp_path / "low.jsonl"
    assert es.main(["stops", "--boxes", str(boxes), "--footage", str(footage), "--ratio", "0.2,0.5",
                    "--out", str(out)]) == 0
    (row,) = _jsonl(out)
    assert row["label"] == "truck" and row["ratio"] == pytest.approx(0.3)   # the car, at 1.0, is outside 0.2-0.5
    assert "truth" not in row and not (boxes / "stops.jsonl").exists()
    with pytest.raises(SystemExit):
        es.main(["stops", "--boxes", str(boxes), "--footage", str(footage), "--ratio", "0.6,0.45"])


def test_parse_ratio():
    assert es.parse_ratio("0.45,0.6") == (0.45, 0.6)
    assert es.parse_ratio("0,1.5") == (0.0, 1.5)
    for bad in ("0.6,0.45", "0.5,0.5", "-1,1", "0.4,0.5,0.6", "0.5", "a,1"):
        with pytest.raises(ValueError):
            es.parse_ratio(bad)


def test_reground_takes_the_ground_points_again_with_another_horizon():
    import math

    fy = 0.5 / math.tan(math.radians(35.0)) * 16 / 9
    box = ["car", 0.8, 0.35, 0.65, 0.06, 0.10, 0.0, 0.0]            # bottom on row 0.70, left of the centre
    (b,) = es.reground([box], (70.0, 1.3, 0.50))
    assert b[:6] == box[:6]
    assert b[6] == pytest.approx(fy * 1.3 / 0.20, abs=0.01)
    assert b[7] == pytest.approx(0.15 * 1.3 * 16 / 9 / 0.20, abs=0.01)
    (c,) = es.reground([box], (70.0, 1.3, 0.54))                     # horizon 0.04 lower: further ahead and out
    assert c[6] == pytest.approx(b[6] * 0.20 / 0.16, abs=0.01) and c[7] == pytest.approx(b[7] * 0.20 / 0.16, abs=0.01)
    high = ["car", 0.8, 0.47, 0.50, 0.06, 0.06, 0.0, 0.0]             # bottom on row 0.53
    far = ["car", 0.8, 0.45, 0.55, 0.02, 0.02, 0.0, 0.0]              # bottom on row 0.56
    assert len(es.reground([high, far], (70.0, 1.3, 0.50))) == 2
    assert es.reground([high, far], (70.0, 1.3, 0.54)) == []          # above the horizon, and past 70 m ahead


def test_stops_takes_the_ground_points_again_with_another_camera_geometry(tmp_path):
    """A car standing 4 m to the left of a road whose horizon is on row 0.54, boxed by a run that put the horizon
    on 0.50: it comes nearer at well under our speed until the ground points are taken again on 0.54."""
    import json
    import math

    k = 0.5 / math.tan(math.radians(35.0)) * 16 / 9 * 1.3
    part = tmp_path / "boxes" / "part0"
    part.mkdir(parents=True)
    rows = []
    for i in range(6):
        t = round(i / 6, 2)
        dv = k / (30.0 - 20.0 * t)                                   # rows below the true horizon
        box = ["car", 0.8, round(0.5 - 4.0 * dv / (1.3 * 16 / 9), 4), round(0.54 + dv - 0.03, 4), 0.06, 0.06]
        rows.append({"clip": "a", "t_clip": t, "gps_mps": 20.0,
                     "boxes": es.reground([box + [0.0, 0.0]], (70.0, 1.3, 0.50))})
    assert all(len(r["boxes"]) == 1 for r in rows)
    (part / "boxes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    footage = tmp_path / "f.csv"
    footage.write_text("clip,minutes,road,light,notes\na,3.0,motorway,day,\n", encoding="utf-8")
    boxes = tmp_path / "boxes"
    assert es.main(["stops", "--boxes", str(boxes), "--footage", str(footage), "--ratio", "0,1.5",
                    "--out", str(tmp_path / "h050.jsonl")]) == 0
    (low,) = _jsonl(tmp_path / "h050.jsonl")
    assert low["ratio"] < 0.6                                        # under the default window
    assert es.main(["stops", "--boxes", str(boxes), "--footage", str(footage), "--camera-geometry", "70,1.3,0.54",
                    "--out", str(tmp_path / "h054.jsonl")]) == 0
    (row,) = _jsonl(tmp_path / "h054.jsonl")
    assert row["standing"] and row["ratio"] == pytest.approx(1.0, abs=0.02)
    assert row["ahead_m"][0] == pytest.approx(30.0, abs=0.1) and row["side_m"] == pytest.approx(4.0, abs=0.05)
    with pytest.raises(SystemExit):
        es.main(["stops", "--boxes", str(boxes), "--footage", str(footage), "--camera-geometry", "70,1.3"])


def test_parse_geometry():
    assert es.parse_geometry("70,1.3,0.54") == (70.0, 1.3, 0.54)
    for bad in ("70,1.3", "70,1.3,0.5,1", "0,1.3,0.5", "70,0,0.5", "70,1.3,1.2", "a,1.3,0.5"):
        with pytest.raises(ValueError):
            es.parse_geometry(bad)


def test_main_refuses_flags_it_does_not_know(tmp_path):
    with pytest.raises(SystemExit):
        es.main(["stops", "--boxes", str(tmp_path), "--no-such-flag"])
    with pytest.raises(SystemExit):
        es.main(["run"])                                    # run and report went with the rule
