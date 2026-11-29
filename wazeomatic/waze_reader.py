"""Read-only view of what the Waze app is showing: alerts ahead, "Still there?" prompts, the report sheet.

The reader never taps, types or scrolls. It looks at the text the app puts on screen:

* on a desktop with a phone or emulator on adb, ``AdbWazeReader`` polls ``uiautomator dump`` (the same
  accessibility tree a screen reader sees) while Waze is in the foreground, and while real Waze is in front it
  searches a screenshot (``screencap``) for report pins every ``pins_s`` seconds (``waze_vision``);
* on the phone, ``WazeWatcherService.kt`` is an AccessibilityService with no gesture or action rights that
  feeds the same parser (``WazeText.kt`` is the Kotlin twin of ``group_cards`` / ``parse_cards``) and searches
  its own screenshots for pins (``WazeVision.kt``).

What it is used for:

1. **No duplicates.** Before an event goes to the macro, ``WazeAlerts.covering`` says whether Waze already
   shows that report nearby. If it does, the event is not sent; it is counted as a confirmation (our camera
   agrees with what other drivers reported) instead of piling a second report on the same spot.
2. **What is ahead.** ``WazeAlerts.ahead`` is the list of reports Waze announced recently, nearest first, for
   the status line and the logs.

The strings below are the ones Waze shows in English (alert cards, the "Still there?" prompt, the list of
reports on the route). They have been checked against the mock app and against the few real-app phrases
quoted in press reports ("Police reported ahead", "Car on shoulder reported ahead", "Are they still there?" with
"Not there"; tests/test_waze_reader.py), not against a live session of the real app: its wording changes
between versions and languages, so every pattern is data, and an unknown text is kept as an alert of unknown
type rather than dropped (``hazard_type`` None) so a log shows what to add.
"""
from __future__ import annotations

import re
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from .schema import HAZARD_TYPES

WAZE_PACKAGES = ("com.waze", "com.wazeomatic.mockwaze")

# (pattern, hazard key). First match wins, so specific phrases come before the bare category words.
# Patterns are matched case-insensitively against one on-screen text at a time.
ALERT_PATTERNS: list[tuple[str, str]] = [
    (r"police.*other side|other side.*police", "POLICE_OTHER_SIDE"),
    (r"\bpolice\b|speed trap|\bcops?\b", "POLICE"),
    (r"(crash|accident).*other side|other side.*(crash|accident)", "CRASH_OTHER_SIDE"),
    (r"pile-?up|\bcrash\b|\baccident\b|collision", "CRASH"),
    (r"standstill|stopped traffic|traffic (is )?stopped", "TRAFFIC_STANDSTILL"),
    (r"heavy traffic|traffic jam|\bjam\b|slow traffic", "TRAFFIC_HEAVY"),
    (r"pothole", "HAZARD_ON_ROAD_POTHOLE"),
    (r"construction|road ?work|work zone", "HAZARD_ON_ROAD_CONSTRUCTION"),
    (r"(car|vehicle) (stopped )?on (the )?shoulder|stopped (car|vehicle)|car on shoulder", "HAZARD_SHOULDER_CAR_STOPPED"),
    (r"(broken|faulty|dark) traffic light|traffic light (out|not working|broken)", "HAZARD_ON_ROAD_TRAFFIC_LIGHT"),
    (r"object on (the )?road|\bdebris\b|\bobject\b|lost load", "HAZARD_ON_ROAD_OBJECT"),
    (r"\banimals?\b|\bdeer\b|roadkill", "HAZARD_SHOULDER_ANIMALS"),
    (r"\bfog\b|foggy", "WEATHER_FOG"),
    (r"\bflood", "WEATHER_FLOOD"),
    (r"\bic(e|y)\b", "WEATHER_ICE"),
    (r"unplowed|snow on (the )?road|\bsnow\b", "WEATHER_UNPLOWED"),
    (r"slippery", "WEATHER_SLIPPERY"),
    (r"left lane (closed|blocked)|blocked.*left lane", "BLOCKED_LANE_LEFT"),
    (r"right lane (closed|blocked)|blocked.*right lane", "BLOCKED_LANE_RIGHT"),
    (r"(center|centre|middle) lane (closed|blocked)|blocked.*(center|centre|middle) lane", "BLOCKED_LANE_CENTER"),
]
_COMPILED = [(re.compile(p, re.I), k) for p, k in ALERT_PATTERNS]

# Texts that mark the thing on screen as a report somebody else filed (an alert), as opposed to a tile of our
# own report sheet. A bare "Police" on the report sheet is a button, not an alert.
ALERT_CONTEXT = re.compile(r"reported|ahead|still there|\bago\b|\bthanks\b|not there|on your route|"
                           r"\b\d+(\.\d+)?\s?(mi|ft|km|m|yd)\b", re.I)
STILL_THERE = re.compile(r"still there\??|is it still there|not there", re.I)
# The report sheet's own titles. Anchored on the category names: the round report button on the map is
# described as "Report" or "Report button" and must not count as an open sheet.
REPORT_SHEET = re.compile(r"^what do you see\??$|^report (a |an )?(traffic|police|crash|hazard|bad weather|"
                          r"blocked lane|map issue|closure|gas prices)$", re.I)

_DIST = re.compile(r"(\d+(?:[.,]\d+)?)\s?(mi|miles?|ft|feet|yd|km|m|meters?|metres?)\b", re.I)
_TO_M = {"mi": 1609.344, "mile": 1609.344, "miles": 1609.344, "ft": 0.3048, "feet": 0.3048, "yd": 0.9144,
         "km": 1000.0, "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0}


def parse_distance(text: str) -> Optional[float]:
    """'0.3 mi' -> 482.8, '500 ft' -> 152.4, '1,2 km' -> 1200. None if the text carries no distance."""
    m = _DIST.search(text)
    if not m:
        return None
    return float(m.group(1).replace(",", ".")) * _TO_M[m.group(2).lower()]


def classify_text(text: str) -> Optional[str]:
    for rx, key in _COMPILED:
        if rx.search(text):
            return key
    return None


@dataclass
class WazeAlert:
    hazard_type: Optional[str]      # schema key, None when the wording is not one we know
    text: str                       # the texts of the card, joined
    distance_m: Optional[float]
    kind: str = "alert"             # alert | still_there | pin (a map pin, WazeAlerts.covering with pins)
    ts: float = field(default_factory=time.time)

    @property
    def category(self) -> str:
        return HAZARD_TYPES[self.hazard_type].waze_category if self.hazard_type else ""

    def to_dict(self) -> dict:
        return {"hazard_type": self.hazard_type, "category": self.category, "text": self.text,
                "distance_m": None if self.distance_m is None else round(self.distance_m, 1),
                "kind": self.kind, "ts": round(self.ts, 3)}


@dataclass
class WazeScreen:
    """One look at the screen."""

    package: str = ""
    alerts: list[WazeAlert] = field(default_factory=list)
    report_sheet_open: bool = False
    texts: list[str] = field(default_factory=list)
    # cards that read like an alert ("... ahead", "Reported ...") but name no type we know: logged, never used
    unknown: list[str] = field(default_factory=list)


def group_cards(nodes: list[tuple[str, tuple[int, int, int, int]]], gap_px: int = 40,
                max_height_frac: float = 0.33) -> list[list[str]]:
    """Group on-screen texts into cards by vertical proximity: an alert card is a title, a distance and a
    'reported ... ago' line stacked within a few dozen pixels. ``nodes`` is (text, (x1, y1, x2, y2))."""
    cards: list[list[str]] = []
    last_bottom = None
    # a node as tall as a good part of the screen (the map, a full-screen container with a description) is
    # not a line of a card; letting it in would stretch one card over every text on screen
    screen_h = max((b[3] for _, b in nodes), default=0)
    nodes = [n for n in nodes if screen_h <= 0 or (n[1][3] - n[1][1]) <= max_height_frac * screen_h]
    for text, (_, y1, _, y2) in sorted(nodes, key=lambda n: (n[1][1], n[1][0])):
        if last_bottom is None or y1 - last_bottom > gap_px:
            cards.append([])
        cards[-1].append(text)
        last_bottom = y2 if last_bottom is None else max(last_bottom, y2)
    return cards


def parse_cards(cards: Iterable[list[str]], now: Optional[float] = None) -> list[WazeAlert]:
    """Turn groups of texts into alerts. A group is an alert when it names a report type and carries alert
    context (a distance, 'reported', 'ahead', 'Still there?'), so tiles of the report sheet are not alerts."""
    return parse_cards_and_unknown(cards, now)[0]


# A card titled as a closure ("Closed turn", "Road closed") is a Closure report, which is never automated
# (schema.NOT_AUTOMATED); its sub-line often says "Construction", which must not make it a construction alert.
# "Left lane closed" is a Blocked lane report, not a closure, so "lane" is not in the list.
CLOSURE_TITLE = re.compile(r"^(closed|closure)\b|\b(road|street|turn) closed$|^closure", re.I)

# alert context without the bare distance: what makes an unclassified card worth logging
_WORDED_CONTEXT = re.compile(r"reported|ahead|still there|\bago\b|\bthanks\b|not there|on your route", re.I)


def parse_cards_and_unknown(cards: Iterable[list[str]],
                            now: Optional[float] = None) -> tuple[list[WazeAlert], list[str]]:
    """``parse_cards`` plus the joined texts of the cards that read like an alert of a type we do not know."""
    now = time.time() if now is None else now
    out: list[WazeAlert] = []
    unknown: list[str] = []
    for card in cards:
        joined = " · ".join(t.strip() for t in card if t and t.strip())
        if not joined or not ALERT_CONTEXT.search(joined):
            continue
        if card and CLOSURE_TITLE.search(card[0].strip()):
            continue                         # "Closed turn": a closure, a report we never make; not unknown either
        key = None
        for t in card:                       # the title line names the type; try it before the joined text
            key = classify_text(t)
            if key:
                break
        key = key or classify_text(joined)
        kind = "still_there" if STILL_THERE.search(joined) else "alert"
        if key is None and kind == "alert" and not re.search(r"reported", joined, re.I):
            if _WORDED_CONTEXT.search(joined):   # "Speed camera ahead": worth a log line, not an alert
                unknown.append(joined)
            continue                         # a distance alone (the speedometer, a turn instruction)
        out.append(WazeAlert(hazard_type=key, text=joined, distance_m=parse_distance(joined), kind=kind, ts=now))
    return out, unknown


_BOUNDS = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")

# Real Waze (5.28) shows an alert, both the one that pops up on the way and the one opened from a map pin, in
# one "take-over" panel whose lines carry resource ids: genTakeOverLine1 is the type ("Pothole"), Line2 the
# distance ("0.4 mi away"), Line3 the street, Line4 the sub-type ("Pothole Detected"), User the age and
# reporter ("2 days ago by" and a user name). The card keeps Line1, Line2, Line4 and the age only: the street
# and the reporter's name reach no log, and they cannot set the type (a street named "Police Plaza" is not a
# police alert). The panel's buttons (thumbs up and its count) and any other id are not part of the alert.
TAKEOVER_ID = re.compile(r"TakeOver", re.I)
TAKEOVER_SKIP = re.compile(r"Button", re.I)
TAKEOVER_LINES = (1, 2, 4)
_LINE_NO = re.compile(r"Line(\d+)")
_TAKEOVER_USER = re.compile(r"User", re.I)
_BY_NAME = re.compile(r"\s*\bby\b.*$", re.I | re.S)


def takeover_age(text: str) -> str:
    """The User line without the reporter: '2 days ago by someone' -> '2 days ago'."""
    return _BY_NAME.sub("", text).strip()


def takeover_card(nodes: list[tuple[str, str]]) -> list[str]:
    """The alert's texts from the take-over panel's (resource id, text) pairs: Line1, Line2 and Line4 in line
    order, then the age from the User line. The street (Line3), the reporter's name, the buttons and any other
    id are left out (twin of WazeText.takeoverCard)."""
    lines, ages = [], []
    for rid, text in nodes:
        if not TAKEOVER_ID.search(rid) or TAKEOVER_SKIP.search(rid):
            continue
        m = _LINE_NO.search(rid)
        if m:
            if int(m.group(1)) in TAKEOVER_LINES:
                lines.append((int(m.group(1)), rid, text))
        elif _TAKEOVER_USER.search(rid):
            age = takeover_age(text)
            if age:
                ages.append((rid, age))
    return ([t for _, _, t in sorted(lines, key=lambda x: (x[0], x[1]))]
            + [a for _, a in sorted(ages, key=lambda x: x[0])])


def parse_uiautomator_xml(xml: str, now: Optional[float] = None) -> WazeScreen:
    """Parse ``uiautomator dump`` output. Only nodes of a Waze package count."""
    start = xml.find("<?xml")
    if start < 0:
        start = xml.find("<hierarchy")
    end = xml.rfind("</hierarchy>")
    if start < 0 or end < 0:
        return WazeScreen()
    root = ET.fromstring(xml[start:end + len("</hierarchy>")])
    nodes, takeover, texts, package = [], [], [], ""
    for n in root.iter("node"):
        pkg = n.get("package", "")
        if pkg not in WAZE_PACKAGES:
            continue
        package = package or pkg
        text = (n.get("text") or "").strip() or (n.get("content-desc") or "").strip()
        m = _BOUNDS.match(n.get("bounds", ""))
        if not (text and m):
            continue
        texts.append(text)
        rid = n.get("resource-id", "")
        if TAKEOVER_ID.search(rid):
            takeover.append((rid, text))
        else:
            nodes.append((text, tuple(int(v) for v in m.groups())))
    return screen_from_nodes(package, nodes, takeover, texts, now)


def screen_from_nodes(package: str, nodes: list[tuple[str, tuple[int, int, int, int]]],
                      takeover: list[tuple[str, str]], texts: list[str],
                      now: Optional[float] = None) -> WazeScreen:
    """Shared by the uiautomator path and tests: the take-over panel is one card whatever its line gaps; the
    other texts are grouped by position."""
    sheet = any(REPORT_SHEET.search(t) for t in texts)
    # while our own report sheet is open its tiles are not alerts; nothing else is read from that screen
    if sheet:
        return WazeScreen(package=package, report_sheet_open=True, texts=texts)
    cards = group_cards(nodes)
    panel = takeover_card(takeover)
    if panel:
        cards = [panel] + cards
    alerts, unknown = parse_cards_and_unknown(cards, now)
    return WazeScreen(package=package, alerts=alerts, texts=texts, unknown=unknown)


def _same_report(alert_key: str, event_key: str) -> bool:
    """Does an alert of ``alert_key`` already stand for an event of ``event_key``?

    Same key, always. Traffic and Bad weather are one condition per stretch of road whatever the sub-tile, so
    any alert of the category covers. A Police alert covers police on either side (Waze shows one icon).
    """
    if alert_key == event_key:
        return True
    a, e = HAZARD_TYPES[alert_key], HAZARD_TYPES[event_key]
    if a.waze_category != e.waze_category:
        return False
    return a.waze_category in ("Traffic", "Bad weather", "Police", "Crash")


def _same_pin(p, q, side: int) -> bool:
    """Two finds in consecutive screenshots that are one pin (WazeAlerts.samePin); ``side`` is the screen's short
    side in pixels, so the tolerance is the same in portrait and in landscape."""
    tol = max(3.0 * max(p.r, q.r), 0.15 * side)
    return (p.x - q.x) ** 2 + (p.y - q.y) ** 2 <= tol * tol


class WazeAlerts:
    """What Waze has shown recently, with expiry. Thread safe; the reader thread writes, the pipeline reads.

    ``ttl_s`` is how long an alert is remembered at all; ``covering`` and ``ahead`` look at a shorter window
    (``max_age_s``, or the age the caller passes from ReportConfig.waze_skip_s). ``pin_keys`` maps a pin
    category to the hazard key it stands for (waze_vision.PIN_KEY when not given)."""

    def __init__(self, ttl_s: float = 600.0, max_distance_m: float = 1200.0,
                 clock: Callable[[], float] = time.time, max_age_s: float = 120.0,
                 pin_keys: Optional[dict[str, str]] = None):
        self.ttl_s = ttl_s
        self.pin_keys = pin_keys
        self.max_distance_m = max_distance_m
        self.max_age_s = max_age_s
        self.clock = clock
        self._alerts: list[WazeAlert] = []
        self._lock = threading.Lock()
        self.report_sheet_open = False
        self.last_seen = 0.0             # last time a Waze screen was read at all
        self.pins_seen_at = 0.0          # last time a Waze screenshot was searched for pins
        self._pin_seen: dict[str, float] = {}   # pin category -> last time a screenshot showed one
        self._last_pins: list = []

    def update(self, screen: WazeScreen) -> list[WazeAlert]:
        """Merge one screen read. Returns the alerts that are new (not seen within the TTL)."""
        now = self.clock()
        new: list[WazeAlert] = []
        with self._lock:
            self.last_seen = now if screen.package else self.last_seen
            self.report_sheet_open = screen.report_sheet_open
            self._expire(now)
            for a in screen.alerts:
                a.ts = now
                same = [b for b in self._alerts if b.hazard_type == a.hazard_type and b.text == a.text]
                if same:
                    same[0].ts, same[0].distance_m = now, a.distance_m
                else:
                    self._alerts.append(a)
                    new.append(a)
        return new

    def update_pins(self, pins: list, side: int) -> list:
        """Merge the pins (waze_vision.Pin) found in one screenshot whose short side is ``side`` pixels. Returns
        the pins that are new: no pin of the same fill and icon within max(3 r, 15 % of the short side) in the
        previous screenshot (the map moves between two)."""
        now = self.clock()
        with self._lock:
            self._expire(now)
            new = [p for p in pins if not any(q.fill == p.fill and q.icon == p.icon and _same_pin(p, q, side)
                                              for q in self._last_pins)]
            self._last_pins = list(pins)
            self.pins_seen_at = now
            for p in pins:
                if p.kind:
                    self._pin_seen[p.kind] = now
        return new

    def _expire(self, now: float) -> None:
        self._alerts = [a for a in self._alerts if now - a.ts <= self.ttl_s]
        self._pin_seen = {k: t for k, t in self._pin_seen.items() if now - t <= self.ttl_s}

    def covering(self, hazard_type: str, max_distance_m: Optional[float] = None,
                 max_age_s: Optional[float] = None, pins: bool = False) -> Optional[WazeAlert]:
        """The alert that already reports ``hazard_type`` nearby, if any (most recently seen first): the same
        report, last on screen at most ``max_age_s`` ago and shown at most ``max_distance_m`` ahead. An alert
        without a distance ("Still there?") is at the car and always near enough. With ``pins``, a map pin of a
        category that stands for a report (waze_vision.PIN_KEY) seen in a screenshot at most ``max_age_s`` ago
        counts too (kind "pin", no distance)."""
        max_d = self.max_distance_m if max_distance_m is None else max_distance_m
        max_age = self.max_age_s if max_age_s is None else max_age_s
        now = self.clock()
        with self._lock:
            self._expire(now)
            for a in sorted(self._alerts, key=lambda x: -x.ts):
                if now - a.ts > max_age:
                    break
                if a.hazard_type is None or not _same_report(a.hazard_type, hazard_type):
                    continue
                if a.distance_m is not None and a.distance_m > max_d:
                    continue
                return a
            if pins:
                if self.pin_keys is None:
                    from .waze_vision import PIN_KEY as keys
                else:
                    keys = self.pin_keys
                for kind, at in sorted(self._pin_seen.items(), key=lambda kv: -kv[1]):
                    key = keys.get(kind)
                    if now - at > max_age or key is None or not _same_report(key, hazard_type):
                        continue
                    return WazeAlert(hazard_type=key, text=f"map pin: {kind}", distance_m=None, kind="pin", ts=at)
        return None

    def ahead(self) -> list[WazeAlert]:
        """Alerts on screen in the last ``max_age_s`` seconds, nearest first; alerts without a distance last."""
        now = self.clock()
        with self._lock:
            self._expire(now)
            return sorted((a for a in self._alerts if now - a.ts <= self.max_age_s), key=lambda a: (a.distance_m is None, a.distance_m or 0.0))

    def summary(self, limit: int = 3) -> str:
        items = self.ahead()[:limit]
        if not items:
            return ""
        def one(a: WazeAlert) -> str:
            name = HAZARD_TYPES[a.hazard_type].waze_category if a.hazard_type else "?"
            sub = HAZARD_TYPES[a.hazard_type].waze_subcategory if a.hazard_type else ""
            d = "" if a.distance_m is None else f" {a.distance_m:,.0f} m"
            return f"{name}{(' ' + sub) if sub else ''}{d}"
        return "Waze ahead: " + ", ".join(one(a) for a in items)


_CURRENT_FOCUS = re.compile(r"mCurrentFocus=Window\{[^ ]+ [^ ]+ ([\w.]+)/")


class AdbWazeReader:
    """Polls the screen of an adb device while Waze (or the mock) is in front. Read only: ``uiautomator dump``,
    ``screencap``, ``dumpsys window`` and ``dumpsys power`` observe, nothing is injected. Runs in a daemon thread.

    With ``pins_s`` > 0, while real Waze (not the mock) has the input focus and the screen is on, a screenshot is
    taken every ``pins_s`` seconds (1 to 60; ``waze_vision.pins_interval_s``) and searched for report pins
    (``waze_vision.screen_pins``), as WazeWatcherService does on the phone. A screenshot holds the whole screen,
    so none is taken while the notification shade or the lock screen covers Waze. The image is decoded in memory
    and dropped; nothing is written to disk. New pins go to ``WazeAlerts.update_pins`` and to
    ``on_pin(pin, width, height)``."""

    def __init__(self, alerts: WazeAlerts, serial: Optional[str] = None, adb: str = "adb",
                 interval_s: float = 2.0, on_new: Optional[Callable[[WazeAlert], None]] = None,
                 on_unknown: Optional[Callable[[str], None]] = None, pins_s: float = 0.0,
                 on_pin: Optional[Callable[..., None]] = None):
        self.alerts = alerts
        self.on_unknown = on_unknown
        self.unknown_seen: set[str] = set()
        self.adb = [adb] + (["-s", serial] if serial else [])
        self.interval_s = interval_s
        self.on_new = on_new
        self.pins_s = pins_s
        self.on_pin = on_pin
        self.reads = 0
        self.shots = 0
        self.errors = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self, *args: str, timeout: float = 10.0, binary: bool = False):
        if binary:
            return subprocess.run(self.adb + list(args), capture_output=True, timeout=timeout).stdout
        return subprocess.run(self.adb + list(args), capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace").stdout

    def foreground_package(self) -> str:
        out = self._run("shell", "dumpsys", "window", "displays")
        m = _CURRENT_FOCUS.search(out) or re.search(r"mFocusedApp=.*? ([\w.]+)/", out)
        return m.group(1) if m else ""

    def focused_package(self) -> str:
        """The package of the window that has the input focus (mCurrentFocus), with no fallback to the focused
        app: '' while a system window has the focus (``NotificationShade`` is the pulled-down shade and the lock
        screen, and names no package) or nothing does. The focused app is still Waze under the shade."""
        m = _CURRENT_FOCUS.search(self._run("shell", "dumpsys", "window", "displays"))
        return m.group(1) if m else ""

    def screen_on(self) -> bool:
        """False when ``dumpsys power`` says the device is not awake (screen off, dozing); True when it cannot tell."""
        m = re.search(r"mWakefulness=(\w+)", self._run("shell", "dumpsys", "power"))
        return m is None or m.group(1) == "Awake"

    def read_once(self) -> Optional[WazeScreen]:
        if self.foreground_package() not in WAZE_PACKAGES:
            return None
        xml = self._run("exec-out", "uiautomator", "dump", "/dev/tty", timeout=20.0)
        screen = parse_uiautomator_xml(xml)
        self.reads += 1
        for a in self.alerts.update(screen):
            if self.on_new:
                self.on_new(a)
        for u in screen.unknown:             # once per wording, so a drive's log lists the patterns to add
            if u not in self.unknown_seen:
                self.unknown_seen.add(u)
                if self.on_unknown:
                    self.on_unknown(u)
        return screen

    def pins_once(self) -> Optional[list]:
        """One screenshot, taken while real Waze has the focus, searched for report pins; the new ones
        (``WazeAlerts.update_pins``) go to ``on_pin``. Returns all pins found, or None when real Waze does not have
        the focus (the shade or the lock screen over it included), the screen is off, or the image is unreadable."""
        if self.focused_package() != WAZE_PACKAGES[0] or not self.screen_on():
            return None
        from .waze_vision import cv2, screen_pins
        if cv2 is None:
            return None
        import numpy as np
        png = self._run("exec-out", "screencap", "-p", timeout=20.0, binary=True)
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR) if png else None
        del png
        if img is None:
            return None
        h, w = img.shape[:2]
        pins = screen_pins(img)
        del img
        self.shots += 1
        for p in self.alerts.update_pins(pins, min(w, h)):
            if self.on_pin:
                self.on_pin(p, w, h)
        return pins

    def _loop(self) -> None:
        from .waze_vision import pins_interval_s
        next_read = next_pins = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            pins_every = pins_interval_s(self.pins_s)   # 0 = off, also for a NaN or a negative value
            if now >= next_read:
                next_read = now + self.interval_s
                try:
                    self.read_once()
                except Exception:  # noqa: BLE001 - a missed read is not fatal; the counter shows it
                    self.errors += 1
            if pins_every > 0 and now >= next_pins:
                next_pins = now + pins_every
                try:
                    self.pins_once()
                except Exception:  # noqa: BLE001
                    self.errors += 1
            wake = next_read if pins_every <= 0 else min(next_read, next_pins)
            self._stop.wait(max(wake - time.monotonic(), 0.05))

    def start(self) -> "AdbWazeReader":
        self._thread = threading.Thread(target=self._loop, name="waze-reader", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
