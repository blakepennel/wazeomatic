import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_demo", ROOT / "tools" / "make_demo.py")
md = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = md
_spec.loader.exec_module(md)

HEADER = "hazard,clip,start,end,warmup,flags,crop_top,crop_bottom,expect,author,licence,source,page,url\n"


def row(**kw) -> str:
    base = dict(hazard="Police", clip="police/a.webm", start="10", end="16", warmup="3", flags="",
                crop_top="0", crop_bottom="0.1", expect="POLICE", author="Jane Doe", licence="CC BY-SA 4.0",
                source="Wikimedia Commons", page="https://commons.wikimedia.org/wiki/File:A.webm", url="u")
    base.update(kw)
    return ",".join(f'"{base[c]}"' for c in md.COLUMNS) + "\n"


def test_parse_reads_rows_and_skips_comments():
    text = "# a comment\n" + HEADER + row() + "\n# another\n" + row(hazard="Animal", flags="", start="0", end="6")
    segs = md.parse_segments(text)
    assert [s.hazard for s in segs] == ["Police", "Animal"]
    s = segs[0]
    assert (s.start, s.end, s.warmup, s.crop_bottom, s.flags) == (10.0, 16.0, 3.0, 0.1, [])
    assert s.run_start == 7.0
    assert segs[1].run_start == 0.0          # the warm-up never reaches before the clip's first frame


def test_committed_segment_list_parses():
    segs = md.parse_segments((ROOT / "configs" / "demo_segments.csv").read_text(encoding="utf-8"))
    assert segs
    for s in segs:
        assert s.end - s.start <= 7.0
        assert Path(s.clip).name


def test_parse_rejects_missing_columns():
    with pytest.raises(ValueError, match="lacks columns"):
        md.parse_segments("hazard,clip\nPolice,a.webm\n")


@pytest.mark.parametrize("kw, msg", [
    (dict(flags="--report-conf 0.2"), "not an opt-in rule flag"),
    (dict(start="16", end="10"), "empty"),
    (dict(licence="CC BY-NC 4.0"), "licence"),
    (dict(licence="All rights reserved"), "licence"),
    (dict(author=""), "author"),
    (dict(crop_top="0.6"), "fractions"),
    (dict(warmup="-1"), "warm-up"),
])
def test_parse_rejects_bad_rows(kw, msg):
    with pytest.raises(ValueError, match=msg):
        md.parse_segments(HEADER + row(**kw))


def test_opt_in_flag_is_allowed_and_named_in_the_credit():
    s = md.parse_segments(HEADER + row(hazard="Car on shoulder", flags="--shoulder-cars"))[0]
    assert s.flags == ["--shoulder-cars"]
    assert md.credit_text(s) == ("Car on shoulder - Jane Doe, CC BY-SA 4.0, Wikimedia Commons "
                                 "(--shoulder-cars on)")


def test_credit_text():
    s = md.parse_segments(HEADER + row(hazard="Animal", author="BLM Oregon & Washington",
                                       licence="Public domain (US federal government work)"))[0]
    assert md.credit_text(s) == ("Animal - BLM Oregon & Washington, Public domain (US federal government work), "
                                 "Wikimedia Commons")


def test_gif_licence_follows_share_alike():
    pd = row(licence="Public domain (US federal government work)")
    by = md.parse_segments(HEADER + row(licence="CC BY 3.0") + pd)
    sa = md.parse_segments(HEADER + row(licence="CC BY 3.0") + row(licence="CC BY-SA 3.0")
                           + row(licence="CC BY-SA 4.0") + pd)
    assert md.gif_licence(by) == "CC BY 3.0"
    assert md.gif_licence(sa) == "CC BY-SA 4.0"
    assert md.gif_licence(md.parse_segments(HEADER + pd)) == "CC0 / public domain"


def test_processed_times_follow_the_step_after_a_seek():
    # a seek that lands on frame 301 with step 3: the first frame run_video takes is 303
    assert md.processed_times(301, 30.0, 3, 3) == pytest.approx([10.1, 10.2, 10.3])
    assert md.processed_times(0, 30.0, 3, 2) == pytest.approx([0.0, 0.1])


def test_max_frames_cover_warm_up_and_span():
    s = md.parse_segments(HEADER + row(start="10", end="16", warmup="3"))[0]
    assert md.max_frames(s, 30.0, 3) == 9 * 10 + 2


def test_gif_frame_plan_holds_the_report_frame():
    times = [i / 10 for i in range(100)]            # recorded at 10 fps from 0 s
    plan = md.gif_frame_plan(times, 2.0, 3.0, 10.0, {25}, hold_s=0.3)
    ks = [k for k, _ in plan]
    assert ks == [20, 21, 22, 23, 24, 25, 25, 25, 25, 26, 27, 28, 29]
    assert [held for _, held in plan].count(True) == 3


def test_gif_frame_plan_shows_a_report_between_ticks():
    times = [i / 20 for i in range(200)]            # recorded at 20 fps, GIF at 10 fps
    plan = md.gif_frame_plan(times, 1.0, 1.5, 10.0, {23}, hold_s=0.2)
    assert (23, False) in plan and plan.count((23, True)) == 2


def test_waze_name():
    assert md.waze_name({"waze_category": "Hazard", "waze_subcategory": "Construction"}) == "Hazard > Construction"
    assert md.waze_name({"waze_category": "Police", "waze_subcategory": ""}) == "Police"
    assert md.waze_name({"waze_category": "Hazard", "waze_subcategory": "", "label": "cow"}) == "Hazard (cow)"


def test_label_bar_is_one_line_without_credit():
    bar = md.label_bar(640, "1/5  Police:  reported Police", True)
    assert bar.shape == (34, 640, 3)


def test_clean_drawing_has_no_hood_line_or_text_rows():
    import numpy as np

    from wazeomatic.pipeline import draw
    from wazeomatic.schema import Detection, HazardEvent

    frame = np.zeros((360, 640, 3), np.uint8)
    ev = HazardEvent("POLICE", 0.9, label="police_vehicle")
    busy = draw(frame, [], [ev], "frame 1  infer 5 ms", hood_frac=0.2)
    clean = draw(frame, [], [ev], "frame 1  infer 5 ms", hood_frac=0.2, clean=True)
    assert busy.any() and not clean.any()
    boxed = draw(frame, [Detection("cone", 0.8, (0.5, 0.5, 0.2, 0.2))], [], clean=True)
    assert boxed[:, 288].any() and not boxed[:20].any()


def test_frames_of_any_shape_come_out_16_by_9():
    import numpy as np

    for h, w in ((480, 640), (720, 1280), (300, 1280)):
        assert md.fit_frame(np.zeros((h, w, 3), np.uint8), 640).shape == (360, 640, 3)
