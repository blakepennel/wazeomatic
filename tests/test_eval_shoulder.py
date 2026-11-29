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


def test_one_hz_takes_the_first_valid_fix_of_each_second():
    track = [[0.0, "125302.000", True, 10.0], [0.1, "125302.100", True, 10.5],
             [1.0, "125303.000", False, 11.0], [1.1, "125303.100", True, 11.5],
             [2.0, "125304.000", True, None], [3.0, "125305.000", True, 12.0]]
    assert es.one_hz(track) == [(0.0, 10.0), (1.1, 11.5), (3.0, 12.0)]


def test_speed_track_interpolates_and_gives_none_far_from_a_fix():
    st = es.SpeedTrack([[0.0, "a", True, 10.0], [1.0, "b", True, 12.0], [5.0, "c", True, 20.0],
                        [6.0, "d", False, 99.0]])
    assert st.at(0.5) == pytest.approx(11.0)
    assert st.at(3.0) is None                       # 2 s from the nearest fix
    assert st.at(5.5) == pytest.approx(20.0)        # the invalid fix is not used
    assert es.SpeedTrack([]).at(1.0) is None


# ------------------------------------------------------------------ drives and intervals
def test_clip_start():
    assert es.clip_start("241220_125301_002") == ("241220", 12 * 3600 + 53 * 60 + 1)


def test_group_drives_joins_consecutive_clips_on_one_clock():
    clips = [("241220_125601_003", 180.2), ("241220_125301_002", 180.2), ("241220_125901_004", 180.2),
             ("241220_140000_010", 180.0), ("241221_125901_001", 180.0)]
    drives = es.group_drives(clips)
    assert [[c for c, _, _ in d] for d in drives] == [
        ["241220_125301_002", "241220_125601_003", "241220_125901_004"], ["241220_140000_010"],
        ["241221_125901_001"]]
    offs = [o for _, _, o in drives[0]]
    assert offs == pytest.approx([0.0, 180.2, 360.4])    # the clips overlap a little: the clock never goes back


def test_group_drives_moves_the_clock_on_by_a_short_gap():
    drives = es.group_drives([("241220_120000_001", 100.0), ("241220_120200_002", 100.0)])
    assert [o for _, _, o in drives[0]] == pytest.approx([0.0, 120.0])


def test_runs_of():
    ts = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert es.runs_of(ts, [True, True, False, True, True, True], 0.5) == [[0.0, 1.0], [1.5, 3.0]]
    assert es.runs_of(ts, [False] * 6, 0.5) == []


def test_fast_stretches_bridge_short_dips_and_drop_short_runs():
    fixes = [(float(t), 20.0) for t in range(0, 40)] + [(40.0, 10.0), (41.0, 10.0)] + \
            [(float(t), 20.0) for t in range(42, 60)] + [(float(t), 5.0) for t in range(60, 80)] + \
            [(float(t), 20.0) for t in range(80, 90)]
    assert es.fast_stretches(fixes) == [[0.0, 59.0]]


def test_first_open_and_overlap():
    assert es.first_open([10.0, 100.0], [[0.0, 20.0]]) == 0.0
    assert es.first_open([10.0, 100.0], [[0.0, 5.0], [19.5, 50.0]]) == 9.5
    assert es.first_open([10.0, 100.0], [[0.0, 5.0], [120.0, 150.0]]) is None
    assert es.overlap([[0.0, 10.0], [20.0, 30.0]], [[5.0, 25.0]]) == pytest.approx(10.0)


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


# ------------------------------------------------------------------ summary
def _branch(open_frames, reports):
    return {"open_frames": open_frames, "reports": reports, "held": {"dark": 1} if reports else {}}


def test_summarize_rates_waits_speed_and_cost():
    clips = [{"clip": "a", "seconds": 1800.0, "frames": 100, "gps_fast_share": 0.0, "pipeline_ms_mean": 50.0,
              "branches": {"camera": _branch(10, 1), "nogate": _branch(100, 4)}},
             {"clip": "b", "seconds": 1800.0, "frames": 100, "gps_fast_share": 1.0, "pipeline_ms_mean": 70.0,
              "branches": {"camera": _branch(90, 0), "nogate": _branch(100, 2)}}]
    drives = [{"drive": "a", "fast": [[1800.0, 3600.0]],
               "open": {"camera": [[100.0, 110.0], [1830.0, 3600.0]], "nogate": [[0.0, 3600.0]]}}]
    speeds = [{"cam_mps": 17.4, "gps_mps": 20.0}, {"cam_mps": 8.0, "gps_mps": 10.0},
              {"cam_mps": 13.0, "gps_mps": 10.0}, {"cam_mps": 1.0, "gps_mps": None}]
    times = [{"branch": "camera", "ms": [1.0, 1.0, 5.0], "open": [0, 0, 1]},
             {"branch": "nogate", "ms": [4.0, 6.0], "open": [1, 1]}]
    road = {"a": "town", "b": "motorway"}
    res = es.summarize(clips, [], drives, speeds, times, road)
    assert res["branches"] == ["camera", "nogate"]
    town = res["road_types"]["town"]
    assert town["hours"] == 0.5 and town["camera"]["reports"] == 1 and town["camera"]["per_hour"] == 2.0
    assert town["camera"]["open_share"] == 0.1 and town["camera"]["held"] == {"dark": 1}
    assert res["road_types"]["motorway"]["nogate"]["per_hour"] == 4.0
    assert res["fast"]["stretches"] == 1
    assert res["fast"]["camera"]["opened"] == 1 and res["fast"]["camera"]["wait_p50"] == 30.0
    assert res["fast"]["camera"]["open_outside_s"] == pytest.approx(10.0)
    sp = res["camera_speed"]
    assert sp["with_gps"] == 3
    assert sp["8-13.9"]["n"] == 2 and sp["8-13.9"]["cam_over_12"] == 0.5
    assert sp["13.9-20"]["n"] == 0 and sp["20-40"]["ratio_p50"] == pytest.approx(0.87)
    assert res["cost_ms"]["camera"]["idle_p50"] == 1.0 and res["cost_ms"]["camera"]["open_p50"] == 5.0
    assert res["cost_ms"]["pipeline_ms_mean"] == 60.0


def test_summarize_labels_reports_by_eye():
    clips = [{"clip": "a", "seconds": 3600.0, "frames": 10, "gps_fast_share": 0.0, "pipeline_ms_mean": None,
              "branches": {"camera": _branch(0, 2)}}]
    events = [{"branch": "camera", "clip": "a", "t_clip": 10.0}, {"branch": "camera", "clip": "a", "t_clip": 90.0}]
    truth = [("a", 11.0, "parked", "")]
    res = es.summarize(clips, events, [], [], [], {"a": "town"}, truth)
    assert res["labels"] == {"camera": {"parked": 1, "unlabelled": 1}}


def test_split_parts_balances_footage():
    drives = [[("a", 100.0, 0.0)], [("b", 300.0, 0.0)], [("c", 100.0, 0.0), ("d", 100.0, 100.0)], [("e", 50.0, 0.0)]]
    parts = es.split_parts(drives, 2)
    loads = [sum(c[1] for d in p for c in d) for p in parts]
    assert sorted(loads) == [300.0, 350.0]           # 300 | 200 + 100, then 50 to the first
    assert sorted(c[0] for p in parts for d in p for c in d) == ["a", "b", "c", "d", "e"]
    assert es.split_parts(drives, 1) == [drives]


def test_crop_box_frame_and_caption_row():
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
    assert es.caption_row(None) == es.CAPTION_Y
    assert es.caption_row(box) > 1.0                           # the caption band lies below this crop
    assert es.caption_row((0.0, 0.0, 1.0, 1.0)) == pytest.approx(es.CAPTION_Y)
    assert es.caption_row((0.0, 0.5, 1.0, 1.0)) == pytest.approx((es.CAPTION_Y - 0.5) / 0.5)


# ------------------------------------------------------------------ standing vehicles by GPS
def _box(ahead, side, label="car"):
    return [label, 0.8, 0.0, 0.0, 0.05, 0.05, ahead, side]


def test_zone_boxes_keeps_vehicle_boxes_near_the_drive_side():
    import math

    from wazeomatic.schema import Detection
    from wazeomatic.shoulder import ShoulderCars

    rule = ShoulderCars(horizon_y=0.5, hfov_deg=70.0, cam_height_m=1.3, drive_side="left")
    w, h = 1280, 720
    fy = 0.5 / math.tan(math.radians(35.0)) * w / h

    def at(ahead, left, label="car", conf=0.8, size=0.06):
        dv = fy * 1.3 / ahead
        return Detection(label, conf, (0.5 - left * dv / (1.3 * w / h), 0.5 + dv - size / 2, size, size))

    got = es.zone_boxes([at(20.0, 4.0), at(20.0, 4.0, "person"), at(20.0, 4.0, conf=0.2),
                         at(20.0, 4.0, size=0.02), at(20.0, -4.0), at(90.0, 4.0)], rule, w, h)
    assert len(got) == 1
    assert got[0][0] == "car" and got[0][6] == pytest.approx(20.0, abs=0.05) and got[0][7] == pytest.approx(4.0, abs=0.05)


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
    assert row["standing"] and not row["in_rule_zone"]     # 9 m to the side: beyond the rule's 8 m


def test_reported_by_matches_clip_time_and_side():
    row = {"clip": "c", "t0": 10.0, "t1": 12.0, "side_m": 4.0}
    events = [{"branch": "gps", "clip": "c", "t_clip": 13.5, "ground": [12.0, -4.5]},
              {"branch": "camera", "clip": "c", "t_clip": 13.5, "ground": [12.0, -7.5]},     # another vehicle
              {"branch": "nogate", "clip": "c", "t_clip": 9.5, "ground": [30.0, -4.0]},
              {"branch": "off", "clip": "c", "t_clip": 20.0, "ground": [12.0, -4.0]},       # too late
              {"branch": "off", "clip": "c", "t_clip": 8.5, "ground": [30.0, -4.0]},        # too early
              {"branch": "gps_nocam", "clip": "d", "t_clip": 11.0, "ground": [12.0, -4.0]}]
    assert es.reported_by(row, events) == ["gps", "nogate"]
    sights = [{"branch": "nogate", "clip": "c", "t_clip": 11.0, "boxes": [[0.8, 0.3, 0.5, 0.1, 0.1, 20.0, -3.0]]},
              {"branch": "gps", "clip": "c", "t_clip": 11.0, "boxes": [[0.8, 0.3, 0.5, 0.1, 0.1, 20.0, -9.0]]}]
    assert es.reported_by(row, sights, before_s=0.0, after_s=0.0) == ["nogate"]
