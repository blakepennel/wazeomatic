"""The external camera path on one machine: the desktop pipeline on synthetic frames (the Pi's code path),
its ReportManager, TcpSink, and the app's listener (its Python twin) admitting each event through a second,
phone-side ReportManager. The lines on the wire are checked against what HazardEvent.fromJson in Schema.kt
reads, so a field renamed on one side fails here."""
import json
import re
import threading
from pathlib import Path

import numpy as np
import pytest

from wazeomatic.drive_log import DriveTally
from wazeomatic.pipeline import Pipeline
from wazeomatic.report_manager import ReportConfig, ReportManager
from wazeomatic.schema import SCHEMA_VERSION, Detection
from wazeomatic.sinks import TOKEN_FIELD, TcpSink
from wazeomatic.sources import Frame
from wazeomatic.tcp_listener import TcpEventListener, admit_event

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_KT = ROOT / "android/detector/app/src/main/java/com/wazeomatic/detector/Schema.kt"
SERVER_KT = ROOT / "android/detector/app/src/main/java/com/wazeomatic/detector/TcpEventServer.kt"


def kotlin_from_json_getters() -> dict[str, str]:
    """{json key: org.json getter} of HazardEvent.fromJson, e.g. {"frame_index": "Int", "bbox": "JSONArray"}."""
    src = SCHEMA_KT.read_text(encoding="utf-8")
    body = src[src.index("fun fromJson"):src.index("private fun num")]
    return dict((k, g) for g, k in re.findall(r'o\.get(\w+)\("(\w+)"\)', body))


def kotlin_hazard_types() -> set[str]:
    src = SCHEMA_KT.read_text(encoding="utf-8")
    return set(re.findall(r'HazardType\("([A-Z_]+)"', src))


class FakeDetector:
    """A cone and a police car in every frame, like a work zone with a patrol car beside it."""
    name = "fake"
    last_ms = 0.0

    def __call__(self, image):
        return [Detection("cone", 0.9, (0.5, 0.6, 0.05, 0.1), model="hazard"),
                Detection("police_vehicle", 0.92, (0.7, 0.55, 0.1, 0.1), model="vehicle")]


class RecordingListener(TcpEventListener):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.lines: list[str] = []

    def answer(self, line):
        self.lines.append(line)
        return super().answer(line)


@pytest.fixture
def phone():
    """The app side: listener + the phone's ReportManager on a clock that stands still (one minute never ends),
    with the phone's loss accounting in ``srv.tally`` (DetectorService.forward)."""
    rm = ReportManager(ReportConfig(), source="phone", clock=lambda: 1000.0)
    lock = threading.Lock()
    tally = DriveTally()

    def on_event(ev):
        with lock:
            srv.events.append(ev)
            return admit_event(rm, ev, tally)
    srv = RecordingListener(0, on_event, token="pi-secret-1", host="127.0.0.1")
    srv.tally = tally
    srv.events = []
    srv.start()
    assert srv.wait_listening() > 0
    yield srv, rm
    srv.stop()


def run_pi(port: int, token: str, frames: int = 30) -> tuple[TcpSink, Pipeline]:
    # the Pi's own cooldowns off, so it sends often and the phone's budget has to do the limiting
    t = {"now": 0.0}
    pi_rm = ReportManager(ReportConfig(cooldown_s=0, global_cooldown_s=0), source="pi", clock=lambda: t["now"])
    sink = TcpSink("127.0.0.1", port, token=token)
    pipe = Pipeline([FakeDetector()], pi_rm, [sink], parallel=False)
    img = np.zeros((360, 640, 3), np.uint8)
    for i in range(frames):
        t["now"] = i * 0.2
        pipe.process(Frame(img, i, i * 0.2))
    pipe.close()
    return sink, pipe


def test_pi_events_reach_the_phone_and_share_its_budget(phone):
    srv, rm = phone
    sink, pipe = run_pi(srv.local_port, "pi-secret-1")
    assert pipe.stats.events >= 10                          # the Pi reported again and again
    assert sink.sent == pipe.stats.events and sink.dropped == sink.rejected == 0
    # the phone admitted one report for the whole minute and answered every copy
    assert sink.replies["sent"] == 1
    assert sink.replies["cooldown"] + sink.replies["held_back"] == pipe.stats.events - 1
    assert rm.held_back == 1                                # police, once per window
    assert srv.accepted == pipe.stats.events and srv.rejected == 0
    # both ends account for every event: the Pi broadcast each one to its sink (the phone answered "ok"), and on
    # the phone the one sent and the one counted hold are what qualified. The rest are repeats: the cone again
    # within its type cooldown (not qualified) and the police again in the same window (counted once)
    assert pipe.stats.broadcast == pipe.stats.qualified == pipe.stats.events
    t = srv.tally
    assert (t.qualified, t.broadcast, t.held_back_by_reason) == (2, 1, {"cooldown": 1, "waze": 0, "send_error": 0})
    assert sink.replies["held_back"] > t.held_back_by_reason["cooldown"] == rm.held_back


def test_lines_on_the_wire_are_what_the_app_parses(phone):
    srv, _ = phone
    run_pi(srv.local_port, "pi-secret-1", frames=6)
    getters = kotlin_from_json_getters()
    # the fields the app reads; a new one on either side must be added to both (and here)
    assert set(getters) == {"hazard_type", "confidence", "source", "ts", "frame_index", "bbox", "label", "lat",
                            "lon", "since_first_seen_s", "speed_mps", "speed_source", "travelled_m", "schema"}
    kt_schema = int(re.search(r"SCHEMA_VERSION\s*=\s*(\d+)", SCHEMA_KT.read_text(encoding="utf-8")).group(1))
    hazard_types = kotlin_hazard_types()
    assert srv.lines
    for line in srv.lines:
        assert "\n" not in line and len(line.encode()) < 4096
        o = json.loads(line)
        assert o[TOKEN_FIELD] == "pi-secret-1"
        assert o["hazard_type"] in hazard_types
        assert o["source"] == "pi" and o["schema"] == SCHEMA_VERSION == kt_schema
        for key, getter in getters.items():
            v = o.get(key)
            if v is None:
                assert key != "hazard_type"
                continue
            if getter == "String":
                assert isinstance(v, str), key
            elif getter == "Int":
                assert isinstance(v, int) and not isinstance(v, bool), key
            elif getter == "Double":
                assert isinstance(v, (int, float)) and not isinstance(v, bool), key
            elif getter == "JSONArray":
                assert isinstance(v, list) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v), key
            else:
                raise AssertionError(f"Schema.kt reads {key} with get{getter}: teach this test that type")
        assert isinstance(o["bbox"], list) and isinstance(o["frame_index"], int)


def test_the_pis_report_offset_reaches_the_phone(phone):
    srv, _ = phone
    run_pi(srv.local_port, "pi-secret-1", frames=6)
    assert srv.events and len(srv.events) == len(srv.lines)
    offset = ("since_first_seen_s", "speed_mps", "speed_source", "travelled_m")
    for line, ev in zip(srv.lines, srv.events):
        o = json.loads(line)
        # the Pi times its own sightings; the phone keeps them as sent (its drive log shows the Pi's offset)
        assert o["since_first_seen_s"] is not None
        assert tuple(getattr(ev, k) for k in offset) == tuple(o.get(k) for k in offset)


def test_token_field_name_matches_the_app():
    assert f'TOKEN_FIELD = "{TOKEN_FIELD}"' in SERVER_KT.read_text(encoding="utf-8")


def test_a_pi_with_the_wrong_token_reports_nothing(phone):
    srv, rm = phone
    sink, pipe = run_pi(srv.local_port, "not-the-token", frames=12)
    assert pipe.stats.events > 0
    assert sink.sent == 0 and sink.rejected == pipe.stats.events and sink.last_error == "error token"
    assert srv.accepted == 0 and rm.held_back == 0 and rm.already_reported == 0
    # refused by the phone: held back for send_error on the Pi, and nothing qualified on the phone
    assert pipe.stats.held_back_by_reason["send_error"] == pipe.stats.events and pipe.stats.broadcast == 0
    assert srv.tally.qualified == 0
