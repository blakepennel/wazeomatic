"""Fire every hazard type at a connected phone or emulator as a DRY RUN, one at a time, so the
macro's branches can be checked against the trigger contract (docs/pipeline-to-macro.md).

    python tools/macro_selftest.py                       # the device adb sees, every hazard type
    python tools/macro_selftest.py --serial <serial> --check-mock
    python tools/macro_selftest.py --serial emulator-5554 --only HAZARD_ON_ROAD_POTHOLE POLICE
    python tools/macro_selftest.py --print               # just print the adb commands

Every broadcast carries dry_run=true and there is no option to change that. How far a dry run goes
depends on the app the macro drives:

* real Waze (com.waze) files a report by itself a few seconds after its confirm sheet opens, and the
  category tile (Hazard, Police, ...) is the tap that opens that sheet. There a dry run opens the
  report menu and closes it again without tapping a tile.
* mock Waze (com.wazeomatic.mockwaze) files nothing, so there a dry run goes on to the confirm
  sheet, picks the tiles and taps Cancel. That is how the whole tap path is rehearsed.

For each type the script prints both expectations, sends the broadcast and watches which app comes
to the front. --check-mock then reads the mock's report log (files/reports.jsonl) and checks that
exactly one confirm sheet with the right category and tile opened, that it was cancelled and that
nothing was sent. That works with MacroDroid driving the mock (rows "via":"touch") and with the
mock's own built-in macro ("via":"auto_macro"). With --check-mock, real Waze coming to the front
fails the run; without it, it is reported.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wazeomatic.schema import HAZARD_TYPES, INTENT_ACTION, HazardEvent  # noqa: E402
from wazeomatic.sinks import AdbBroadcastSink  # noqa: E402

MOCK_PKG = "com.wazeomatic.mockwaze"
WAZE_PKG = "com.waze"
MOCK_FILES = f"/sdcard/Android/data/{MOCK_PKG}/files"


def find_adb(explicit: str | None) -> str:
    if explicit:
        return explicit
    for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        root = os.environ.get(var)
        if root:
            for name in ("adb.exe", "adb"):
                cand = Path(root) / "platform-tools" / name
                if cand.exists():
                    return str(cand)
    found = shutil.which("adb")
    if not found:
        raise SystemExit("adb not found: pass --adb, set ANDROID_HOME, or put platform-tools on PATH")
    return found


def waze_path(key: str) -> tuple[str, str]:
    h = HAZARD_TYPES[key]
    return h.waze_category, h.waze_subcategory


def expectation(key: str) -> str:
    """What the macro should do for this hazard type, on the mock and on real Waze."""
    cat, sub = waze_path(key)
    tiles = f"{cat} > {sub}" if sub else f"{cat} (no tile after it)"
    return (f"mock: open the report menu, tap {tiles}, tap Cancel on the confirm sheet\n"
            f"    real Waze: open the report menu, close it again without tapping {cat} or any other tile")


def adb_cmd(adb: str, serial: str | None, *args: str) -> list[str]:
    return [adb] + (["-s", serial] if serial else []) + list(args)


def paste_line(cmd: list[str]) -> str:
    """The adb command `cmd` as one line to paste into PowerShell, cmd.exe or bash.

    The values in `cmd` are already quoted for the phone's shell ('Bad weather'). Printed as they
    are, PowerShell and bash take those quotes off before adb sees them, adb hands the phone
    `--es waze_category Bad weather`, and the phone's shell splits it: am takes "weather" for the
    target package and nobody gets the broadcast. So everything after `shell` goes into one pair of
    double quotes, which all three shells pass to adb as one argument with the inner quotes kept.
    """
    i = cmd.index("shell")
    remote = " ".join(cmd[i + 1:])
    # Inside double quotes these mean something to one of the three shells.
    if any(c in remote for c in '"$`\\!%'):
        raise ValueError(f"cannot print this command for pasting: {remote}")
    return " ".join(cmd[:i + 1]) + f' "{remote}"'


def read_jsonl(adb: str, serial: str | None, path: str) -> list[dict]:
    r = subprocess.run(adb_cmd(adb, serial, "shell", f"cat {path} 2>/dev/null"),
                       capture_output=True, text=True, timeout=30)
    out = []
    for line in r.stdout.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def mock_reports(adb: str, serial: str | None) -> list[dict]:
    return read_jsonl(adb, serial, f"{MOCK_FILES}/reports.jsonl")


def broadcast_problem(am_out: str, package: str | None) -> str | None:
    """What is wrong with the intent that `am broadcast` echoed, or None when it is the one meant.

    A value that the phone's shell split in two ends am's options. Without -p, am takes the stray
    word for the target package (pkg=weather): the broadcast then reaches nobody and nothing else
    says so. The extras after the stray word are dropped either way."""
    m = re.search(r"Broadcasting: Intent \{ (.*) \}", am_out)
    if not m:
        return "am did not echo the intent"
    intent = m.group(1)
    if not intent.startswith(f"act={INTENT_ACTION} "):
        return f"wrong action: {intent}"
    pkg = re.search(r"\bpkg=(\S+)", intent)
    if (pkg.group(1) if pkg else None) != package:
        return f"sent to package {pkg.group(1) if pkg else '(any)'} instead of {package or '(any)'}: {intent}"
    if re.search(r"\b(dat|cmp)=", intent):
        return f"unexpected data or component: {intent}"
    return None


def parse_focus(dumpsys: str) -> str | None:
    """Package (or window name) of mCurrentFocus in `dumpsys window` output; None if there is none."""
    m = re.search(r"mCurrentFocus=Window\{\S+ u\d+ ([^/\s}]+)", dumpsys)
    return m.group(1) if m else None


def foreground(adb: str, serial: str | None) -> str | None:
    try:
        r = subprocess.run(adb_cmd(adb, serial, "shell", "dumpsys window | grep mCurrentFocus"),
                           capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        return None
    return parse_focus(r.stdout)


def watch_front(adb: str, serial: str | None, since: float, until: float,
                interval: float = 0.5) -> list[tuple[float, str]]:
    """Poll the foreground app until time.time() reaches `until`; (seconds after `since`, app) at each change."""
    seen: list[tuple[float, str]] = []
    last = None
    while time.time() < until:
        app = foreground(adb, serial) or "?"
        if app != last:
            seen.append((time.time() - since, app))
            last = app
        time.sleep(max(0.0, min(interval, until - time.time())))
    return seen


def phone_clock_offset(adb: str, serial: str | None) -> float | None:
    """Phone clock minus this computer's clock, in seconds (about 0.1 s accurate), or None."""
    t0 = time.time()
    try:
        r = subprocess.run(adb_cmd(adb, serial, "shell", "date +%s.%N"), capture_output=True, text=True,
                           timeout=15)
    except subprocess.TimeoutExpired:
        return None
    t1 = time.time()
    try:
        phone = float(r.stdout.strip())
    except ValueError:
        return None
    return phone - (t0 + t1) / 2


def check_mock_rows(key: str, rows: list[dict]) -> tuple[bool, str]:
    """Judge the mock's report rows written after one dry-run broadcast of `key`.

    Passes when exactly one confirm sheet with the expected category and tile was opened and
    cancelled and nothing was sent (a send in the mock is what would be a real report in Waze).
    """
    cat, sub = waze_path(key)
    want = f"{cat} > {sub}" if sub else f"{cat} (no tile)"
    sends = [r for r in rows if r.get("action") == "send"]
    if sends:
        r = sends[0]
        return False, (f"the mock filed a report ({r.get('category')} > {r.get('subcategory') or '(no tile)'}, "
                       f"trigger {r.get('trigger')}, via {r.get('via')}): on real Waze that is a real report")
    sheets = [r for r in rows if r.get("action") == "cancel"]
    if not sheets:
        return False, f"no confirm sheet in the mock's log (expected {want}; a longer --pause may help)"
    vias = sorted({str(r.get("via")) for r in sheets})
    if len(sheets) > 1:
        return False, f"{len(sheets)} confirm sheets for one broadcast (via {', '.join(vias)}): two macros?"
    r = sheets[0]
    got_cat, got_sub = r.get("category"), r.get("subcategory") or ""
    if (got_cat, got_sub) != (cat, sub):
        return False, f"confirm sheet was {got_cat} > {got_sub or '(no tile)'}, expected {want}"
    how = "Cancel tapped" if r.get("trigger") == "button" else f"closed by {r.get('trigger')}"
    return True, f"{want}, {how}, via {r.get('via')}"


def step_times(row: dict, sent_phone_ts: float | None) -> str:
    """Broadcast to report menu, menu to confirm sheet, sheet to its end, from the mock's row."""
    menu, sheet, end = row.get("menu_ts"), row.get("sheet_ts"), row.get("ts")
    parts = []
    if sent_phone_ts is not None and isinstance(menu, (int, float)):
        parts.append(f"broadcast to menu {menu - sent_phone_ts:.1f} s")
    if isinstance(menu, (int, float)) and isinstance(sheet, (int, float)):
        parts.append(f"menu to sheet {sheet - menu:.1f} s")
    if isinstance(sheet, (int, float)) and isinstance(end, (int, float)):
        parts.append(f"sheet to cancel {end - sheet:.1f} s")
    return ", ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adb")
    ap.add_argument("--serial", help="adb serial when more than one device is connected")
    ap.add_argument("--package", help="deliver only to this package, e.g. com.arlosoft.macrodroid")
    ap.add_argument("--only", nargs="+", choices=list(HAZARD_TYPES), help="hazard types to send (default: all)")
    ap.add_argument("--pause", type=float, default=12.0, help="seconds to watch each run before the next")
    ap.add_argument("--print", action="store_true", dest="print_only", help="print the commands, send nothing")
    ap.add_argument("--check-mock", action="store_true",
                    help="mock Waze on the device: check each run in the mock's report log")
    args = ap.parse_args()

    adb = "adb" if args.print_only and not args.adb else find_adb(args.adb)
    sink = AdbBroadcastSink(adb=adb, serial=args.serial, package=args.package, dry_run=True)
    keys = args.only or list(HAZARD_TYPES)
    print(f"action {INTENT_ACTION}, {len(keys)} hazard type(s), every broadcast dry_run=true\n")
    offset = None if args.print_only else phone_clock_offset(adb, args.serial)
    failures = 0
    for i, key in enumerate(keys, 1):
        ev = HazardEvent(hazard_type=key, confidence=0.9, source="sim")
        cmd = sink.command(ev)
        assert cmd[cmd.index("dry_run") + 1] == "true"
        print(f"[{i}/{len(keys)}] {key}\n    {expectation(key)}")
        if args.print_only:
            print("    " + paste_line(cmd))
            continue
        before = len(mock_reports(adb, args.serial)) if args.check_mock else 0
        sent = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode != 0 or "Broadcast completed" not in r.stdout:
            print(f"    !! adb: {(r.stderr or r.stdout).strip()}")
            failures += 1
            continue
        problem = broadcast_problem(r.stdout, args.package)
        if problem:
            print(f"    !! the broadcast is not the one meant, {problem}")
            failures += 1
            continue
        seen = watch_front(adb, args.serial, since=sent, until=sent + args.pause)
        print("    in front: " + (", ".join(f"{app} at +{t:.1f} s" for t, app in seen) or "?"))
        waze_seen = any(app == WAZE_PKG for _, app in seen)
        if waze_seen and not args.check_mock:
            print("    real Waze is in front: the macro may only open its report menu and close it, no tile")
        if args.check_mock:
            rows = mock_reports(adb, args.serial)
            new = rows[before:] if len(rows) >= before else rows
            ok, why = check_mock_rows(key, new)
            if ok and waze_seen:
                ok, why = False, "real Waze came to the front during a mock run"
            print(f"    mock: {why} -> {'OK' if ok else 'FAIL'}")
            sheets = [x for x in new if x.get("action") == "cancel"]
            if ok and sheets:
                times = step_times(sheets[0], None if offset is None else sent + offset)
                if times:
                    print(f"    times: {times}")
            failures += 0 if ok else 1
    if args.check_mock and not args.print_only:
        print(f"\n{len(keys) - failures}/{len(keys)} hazard types reached the right confirm sheet in the mock "
              f"and were cancelled, nothing sent")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
