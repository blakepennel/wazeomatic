"""tools/eval_shoulder_replay.py: the set lists, the setup table and the replay's report rule."""
import importlib.util
import math
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "eval_shoulder_replay", Path(__file__).resolve().parents[1] / "tools" / "eval_shoulder_replay.py")
esr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(esr)

FY = 0.5 / math.tan(math.radians(35)) * 1280 / 720


def box(ahead, side=4.0):
    """A car box on a flat road ``ahead`` m ahead, ``side`` m right (hfov 70, 1.3 m, horizon 0.5)."""
    dv = FY * 1.3 / ahead
    h = 1.5 * dv / 1.3
    return [0.5 + side * dv / (1.3 * 1280 / 720), 0.5 + dv - h / 2, h * 1.2 * 720 / 1280, h]


def frames(closing=30.0, start=60.0, t0=0.0, n=40, label="car"):
    out = []
    for k in range(n):
        t = t0 + k / 6.0
        ahead = start - closing * (t - t0)
        out.append({"t": round(t, 3), "b": [[label, 0.8, *box(ahead)]] if ahead > 6.5 else []})
    return out


def test_sets_come_from_the_footage_lists():
    uk = esr.clips_of("uk")
    assert len(uk) == 137 and "241221_140718_070" in uk
    dev, held = esr.clips_of("us_dev"), esr.clips_of("us_held_out")
    assert "ca_la_to_lv" in dev and "va_i264_pursuit" in held and not set(dev) & set(held)
    assert sorted(esr.clips_of("us")) == sorted(dev + held)


def test_setup_table():
    uk = esr.clips_of("uk")
    s = esr.setup("241221_140718_070", uk)
    assert s["geometry"] == (70.0, 1.3, 0.54) and s["side"] == "left" and s["crop"] == (0.205, 0.16, 0.795, 0.75)
    il = esr.setup("il_i70_east_2", uk)
    assert il["geometry"] == (39.0, 1.23, 0.506) and il["hood"] == 0.07 and il["crop"] == (0.0, 0.0, 1.0, 1.0)
    assert esr.setup("md_i270_south", uk)["geometry"] == (70.0, 1.3, 0.5)          # the default row
    assert esr.setup("co_i70_west", uk)["crop"] == (0.0, 0.04, 1.0, 0.79)


def test_a_standing_car_passed_fast_is_one_report():
    reps = esr.replay(frames(), (70.0, 1.3, 0.5))
    assert len(reps) == 1 and reps[0]["gps"] is None
    assert esr.replay(frames(closing=12.0), (70.0, 1.3, 0.5)) == []                # town speed
    assert esr.replay(frames(label="person"), (70.0, 1.3, 0.5)) == []


def test_reports_are_a_cooldown_apart():
    two = frames() + frames(t0=30.0)
    assert len(esr.replay(two, (70.0, 1.3, 0.5))) == 1
    assert len(esr.replay(frames() + frames(t0=70.0), (70.0, 1.3, 0.5))) == 2


def test_the_sweep_grid():
    assert len(esr.SWEEP) == 32 and (70, 1.2, 0.45) in esr.SWEEP
