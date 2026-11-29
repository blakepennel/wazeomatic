import importlib.util
import shlex
from pathlib import Path

import pytest

from wazeomatic.schema import HAZARD_TYPES, INTENT_ACTION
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


def am_options(words):
    """Read `am broadcast` words the way am does: options up to the first bare word."""
    assert words[:2] == ["am", "broadcast"], words
    rest, opts, es = words[2:], {}, {}
    while rest:
        opt = rest.pop(0)
        assert opt.startswith("-"), f"bare word {opt!r} ends am's options: {words}"
        if opt == "--es":
            key = rest.pop(0)
            es[key] = rest.pop(0)
        else:
            opts[opt] = rest.pop(0)
    return opts, es


def through_both_shells(line):
    # A pasted line goes through the PC's shell first. shlex.split stands in for PowerShell, bash and
    # cmd.exe alike: the line holds only plain double and single quotes, which all three read the same
    # way. adb then joins the words after `shell` into one line, and the phone's shell (shlex.split
    # again) splits that.
    pc = shlex.split(line)
    i = pc.index("shell")
    return pc[:i + 1], shlex.split(" ".join(pc[i + 1:]))


@pytest.mark.parametrize("key", list(HAZARD_TYPES))
def test_printed_command_survives_the_pc_shell_and_the_phone_shell(key):
    ev = HazardEvent(hazard_type=key, confidence=0.9, source="sim")
    cmd = AdbBroadcastSink(adb="adb", serial="emulator-5554", dry_run=True).command(ev)
    pc, phone = through_both_shells(st.paste_line(cmd))
    assert pc == ["adb", "-s", "emulator-5554", "shell"]
    opts, es = am_options(phone)
    assert opts["-a"] == INTENT_ACTION and "-p" not in opts
    assert es["hazard_type"] == key
    assert es["dry_run"] == "true"
    for name, value in ev.intent_extras().items():
        if value:
            assert es[name] == value, name


def test_printing_the_command_bare_splits_a_two_word_label():
    # What --print showed before: for 12 of the 20 types am took the label's second word for the
    # target package, and the pasted broadcast reached nobody.
    cmd = AdbBroadcastSink(adb="adb", dry_run=True).command(HazardEvent(hazard_type="WEATHER_FOG", confidence=0.9))
    _, phone = through_both_shells(" ".join(cmd))
    with pytest.raises(AssertionError, match="bare word 'weather'"):
        am_options(phone)


def test_paste_line_refuses_a_value_a_pc_shell_would_change():
    with pytest.raises(ValueError):
        st.paste_line(["adb", "shell", "am", "broadcast", "--es", "x", "'$HOME'"])
