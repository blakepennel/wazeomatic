import importlib.util
from pathlib import Path

import pytest

from wazeomatic.schema import HAZARD_TYPES
from wazeomatic.sinks import AdbBroadcastSink
from wazeomatic.schema import HazardEvent

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("macro_selftest", ROOT / "tools" / "macro_selftest.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)


def row(category, subcategory="", action="cancel", trigger="button", via="touch", **kw):
    return {"category": category, "subcategory": subcategory, "action": action, "trigger": trigger, "via": via,
            "dry_run": action != "send", "ts": 100.0, **kw}


def test_right_sheet_cancelled_passes():
    ok, why = st.check_mock_rows("HAZARD_ON_ROAD_POTHOLE", [row("Hazard", "Pothole")])
    assert ok, why
    assert "Cancel tapped" in why and "via touch" in why


def test_type_without_a_tile_passes_with_an_empty_subcategory():
    for key in ("POLICE", "CRASH", "HAZARD_SHOULDER_ANIMALS"):
        cat = HAZARD_TYPES[key].waze_category
        ok, why = st.check_mock_rows(key, [row(cat, "")])
        assert ok, (key, why)


def test_wrong_tile_fails():
    ok, why = st.check_mock_rows("HAZARD_ON_ROAD_POTHOLE", [row("Hazard", "Object")])
    assert not ok and "Hazard > Object" in why


def test_plain_category_when_a_tile_was_expected_fails():
    ok, _ = st.check_mock_rows("POLICE_OTHER_SIDE", [row("Police", "")])
    assert not ok


def test_any_send_fails_even_with_a_cancel():
    rows = [row("Hazard", "Pothole"), row("Hazard", "Pothole", action="send", trigger="timeout")]
    ok, why = st.check_mock_rows("HAZARD_ON_ROAD_POTHOLE", rows)
    assert not ok and "filed a report" in why and "timeout" in why


def test_no_sheet_fails():
    ok, why = st.check_mock_rows("CRASH", [])
    assert not ok and "no confirm sheet" in why


def test_two_sheets_for_one_broadcast_fail():
    rows = [row("Hazard", "Pothole", via="touch"), row("Hazard", "Pothole", via="auto_macro")]
    ok, why = st.check_mock_rows("HAZARD_ON_ROAD_POTHOLE", rows)
    assert not ok and "2 confirm sheets" in why


def test_sheet_closed_by_back_still_counts_as_a_rehearsal():
    ok, why = st.check_mock_rows("TRAFFIC_HEAVY", [row("Traffic", "Heavy", trigger="close")])
    assert ok and "closed by close" in why


def test_parse_focus():
    line = "  mCurrentFocus=Window{97e965c u0 com.wazeomatic.mockwaze/com.wazeomatic.mockwaze.MainActivity}\n"
    assert st.parse_focus(line) == "com.wazeomatic.mockwaze"
    assert st.parse_focus("  mCurrentFocus=Window{1a2b3c u0 NotificationShade}") == "NotificationShade"
    assert st.parse_focus("  mCurrentFocus=null") is None


def test_expectation_never_taps_a_tile_on_real_waze():
    for key in HAZARD_TYPES:
        text = st.expectation(key)
        mock, real = text.split("\n")
        assert "Cancel" in mock
        assert "without tapping" in real and HAZARD_TYPES[key].waze_category in real


def test_step_times_from_the_mock_row():
    r = row("Hazard", "Pothole", menu_ts=10.0, sheet_ts=11.5, ts=13.0)
    assert st.step_times(r, 8.0) == "broadcast to menu 2.0 s, menu to sheet 1.5 s, sheet to cancel 1.5 s"
    assert st.step_times(row("Police"), None) == ""


def test_broadcast_echo_check():
    ok = "Broadcasting: Intent { act=com.wazeomatic.HAZARD_DETECTED flg=0x400020 (has extras) }\nBroadcast completed: result=0"
    assert st.broadcast_problem(ok, None) is None
    to_md = ok.replace("(has", "pkg=com.arlosoft.macrodroid (has")
    assert st.broadcast_problem(to_md, "com.arlosoft.macrodroid") is None
    # "--es waze_category Bad weather" unquoted: am read "weather" as the target package
    split = ok.replace("(has", "pkg=weather (has")
    assert "weather" in st.broadcast_problem(split, None)
    assert st.broadcast_problem(split, "com.arlosoft.macrodroid") is not None
    assert st.broadcast_problem(to_md, None) is not None
    assert st.broadcast_problem("Error: unknown option", None) is not None


@pytest.mark.parametrize("key", list(HAZARD_TYPES))
def test_every_selftest_broadcast_is_a_dry_run(key):
    cmd = AdbBroadcastSink(adb="adb", serial="x", dry_run=True).command(HazardEvent(hazard_type=key, confidence=0.9))
    assert cmd[cmd.index("dry_run") + 1] == "true"
