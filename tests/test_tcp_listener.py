"""The desktop listener on an ephemeral loopback port; twin of TcpEventServerTest.kt."""
import io
import json
import socket
import threading
import time

import pytest

from wazeomatic.drive_log import DriveLog, DriveTally, read_log
from wazeomatic.report_manager import ADMIT_COOLDOWN, ADMIT_HELD_BACK, ADMIT_SENT, ReportConfig, ReportManager
from wazeomatic.schema import HazardEvent
from wazeomatic.tcp_listener import (IDLE_TIMEOUT_S, MAX_CLIENTS, MAX_LINE_BYTES, TOKEN_FIELD, TcpEventListener,
                                     _LineReader, LineTooLong, admit_event, build_parser, event_from_json,
                                     event_handler, is_local_peer, token_error)


@pytest.fixture
def harness():
    made = {"servers": [], "clients": []}
    got = []

    def server(token="", max_clients=MAX_CLIENTS, max_line_bytes=MAX_LINE_BYTES, idle_timeout_s=IDLE_TIMEOUT_S,
               on_event=None, on_error=lambda m: None):
        def default(ev):
            got.append(ev)
            return ADMIT_SENT
        s = TcpEventListener(0, on_event or default, token=token, max_clients=max_clients,
                             max_line_bytes=max_line_bytes, idle_timeout_s=idle_timeout_s, host="127.0.0.1",
                             on_error=on_error)
        made["servers"].append(s)
        s.start()
        assert s.wait_listening() > 0
        return s

    def client(port):
        c = Client(port)
        made["clients"].append(c)
        return c

    yield server, client, got
    for c in made["clients"]:
        c.close()
    for s in made["servers"]:
        s.stop()


class Client:
    def __init__(self, port):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=3)
        self.f = self.sock.makefile("rb")

    def send(self, line: str):
        self.sock.sendall((line + "\n").encode("utf-8"))

    def reply(self):
        """The next reply, None once the server closed the connection."""
        try:
            line = self.f.readline()
        except OSError:
            return None
        return line.decode().rstrip("\n") if line else None

    def ask(self, line: str):
        self.send(line)
        return self.reply()

    def close(self):
        self.f.close()
        self.sock.close()


def event(hazard="HAZARD_ON_ROAD_CONSTRUCTION", token=None) -> str:
    d = HazardEvent(hazard_type=hazard, confidence=0.8, source="pi", ts=5.0, frame_index=12, label="cone").to_dict()
    if token is not None:
        d[TOKEN_FIELD] = token
    return json.dumps(d)


def test_valid_line_is_parsed_and_answered_with_the_outcome(harness):
    server, client, got = harness
    s = server()
    c = client(s.local_port)
    assert c.ask(event()) == "ok sent"
    (ev,) = got
    assert (ev.hazard_type, ev.source, ev.frame_index, ev.label) == ("HAZARD_ON_ROAD_CONSTRUCTION", "pi", 12, "cone")
    assert (s.accepted, s.rejected) == (1, 0)


def test_bad_lines_get_an_error_and_the_connection_stays_open(harness):
    server, client, got = harness
    s = server()
    c = client(s.local_port)
    assert c.ask("not json").startswith("error ")
    unknown = c.ask('{"hazard_type": "UFO", "confidence": 0.9}')
    assert unknown.startswith("error ") and "UFO" in unknown
    assert c.ask('{"confidence": 0.9}').startswith("error ")
    c.send("")                                  # a blank line gets no reply
    assert c.ask(event()) == "ok sent"
    assert len(got) == 1
    assert (s.rejected, s.accepted) == (3, 1)


def test_crlf_line_endings_are_accepted(harness):
    server, client, _ = harness
    s = server()
    c = client(s.local_port)
    c.sock.sendall((event() + "\r\n").encode())
    assert c.reply() == "ok sent"


def test_missing_token_is_refused_and_the_connection_closed(harness):
    server, client, got = harness
    s = server(token="pi-secret-1")
    c = client(s.local_port)
    assert c.ask(event()) == "error token"
    assert c.reply() is None
    assert got == []


def test_wrong_token_is_refused_and_the_connection_closed(harness):
    server, client, got = harness
    s = server(token="pi-secret-1")
    c = client(s.local_port)
    assert c.ask(event(token="pi-secret-2")) == "error token"
    assert c.reply() is None
    assert got == [] and s.rejected == 1


def test_malformed_line_with_a_token_set_says_only_token(harness):
    server, client, _ = harness
    s = server(token="pi-secret-1")
    c = client(s.local_port)
    assert c.ask("hello") == "error token"
    assert c.reply() is None


def test_right_token_is_accepted(harness):
    server, client, got = harness
    s = server(token="pi-secret-1")
    c = client(s.local_port)
    assert c.ask(event(token="pi-secret-1")) == "ok sent"
    assert c.ask(event(hazard="POLICE", token="pi-secret-1")) == "ok sent"
    assert [e.hazard_type for e in got] == ["HAZARD_ON_ROAD_CONSTRUCTION", "POLICE"]
    # a right token does not excuse a bad event
    assert c.ask('{"hazard_type": "UFO", "token": "pi-secret-1"}').startswith("error unknown")


def test_a_token_field_is_ignored_when_no_token_is_set(harness):
    server, client, _ = harness
    s = server()
    c = client(s.local_port)
    assert c.ask(event(token="anything")) == "ok sent"


def test_overlong_line_is_refused_and_the_connection_closed(harness):
    server, client, got = harness
    s = server(max_line_bytes=64)
    c = client(s.local_port)
    assert c.ask("x" * 200) == "error line too long"
    assert c.reply() is None
    assert got == []
    assert len(event(token="pi-secret-1")) < MAX_LINE_BYTES / 4


def test_one_client_too_many_is_busy_until_a_slot_frees(harness):
    server, client, _ = harness
    s = server(max_clients=1)
    a = client(s.local_port)
    assert a.ask(event()) == "ok sent"
    b = client(s.local_port)
    assert b.reply() == "error busy"
    assert b.reply() is None
    a.close()
    deadline = time.monotonic() + 2
    reply = None
    while time.monotonic() < deadline:
        reply = client(s.local_port).ask(event())
        if reply == "ok sent":
            break
        time.sleep(0.05)
    assert reply == "ok sent"


def test_several_clients_are_served_at_once(harness):
    server, client, got = harness
    s = server()
    cs = [client(s.local_port) for _ in range(3)]
    for c in cs:
        c.send(event())
    assert [c.reply() for c in cs] == ["ok sent"] * 3
    assert len(got) == 3


def test_idle_connection_is_closed(harness):
    server, client, _ = harness
    s = server(idle_timeout_s=0.2)
    c = client(s.local_port)
    t0 = time.monotonic()
    assert c.reply() is None
    assert time.monotonic() - t0 < 2.5


def test_stop_closes_open_connections_and_the_port(harness):
    server, client, _ = harness
    s = server()
    c = client(s.local_port)
    assert c.ask(event()) == "ok sent"
    port = s.local_port
    s.stop()
    assert c.reply() is None
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=3).close()
    s.stop()                                    # twice is fine


def test_stop_waits_for_a_line_being_handled(harness):
    # main writes the drive log's summary right after stop(): a line in the handler must be done by then. Twin of
    # stopWaitsForALineBeingHandled
    server, client, _ = harness
    entered, done = threading.Event(), threading.Event()

    def slow(ev):
        entered.set()
        time.sleep(0.3)
        done.set()
        return ADMIT_SENT
    s = server(on_event=slow)
    c = client(s.local_port)
    c.send(event())
    assert entered.wait(3)
    s.stop()
    assert done.is_set(), "stop returned while the line was still being handled"


def test_stop_gives_up_on_a_stuck_handler_after_its_timeout(harness):
    server, client, _ = harness
    entered, release = threading.Event(), threading.Event()

    def stuck(ev):
        entered.set()
        release.wait(5)
        return ADMIT_SENT
    s = server(on_event=stuck)
    c = client(s.local_port)
    c.send(event())
    assert entered.wait(3)
    t0 = time.monotonic()
    s.stop(join_s=0.2)
    took = time.monotonic() - t0
    release.set()
    assert took < 1.5, took


def test_stop_before_start_is_safe():
    TcpEventListener(0, lambda ev: ADMIT_SENT).stop()


def test_port_in_use_is_reported_once():
    taken = socket.create_server(("127.0.0.1", 0))
    try:
        errors = []
        s = TcpEventListener(taken.getsockname()[1], lambda ev: ADMIT_SENT, host="127.0.0.1", on_error=errors.append)
        s.start()
        assert s.wait_listening() == -1
        assert len(errors) == 1 and errors[0].startswith(f"could not listen on {taken.getsockname()[1]}")
        s.stop()
    finally:
        taken.close()


def test_handler_outcome_and_failure_reach_the_sender(harness):
    server, client, _ = harness
    outcome = {"v": ADMIT_HELD_BACK}

    def on_event(ev):
        if outcome["v"] == "boom":
            raise RuntimeError("detector not running")
        return outcome["v"]
    s = server(on_event=on_event)
    c = client(s.local_port)
    assert c.ask(event()) == "ok held_back"
    outcome["v"] = ADMIT_COOLDOWN
    assert c.ask(event()) == "ok cooldown"
    outcome["v"] = "boom"
    assert c.ask(event()) == "error detector not running"
    assert (s.accepted, s.rejected) == (2, 1)


def test_events_share_the_report_budget():
    # what the app does: every TCP event goes through the phone's ReportManager.admit
    now = {"t": 1000.0}
    rm = ReportManager(ReportConfig(), source="phone", clock=lambda: now["t"])
    lock = threading.Lock()

    def on_event(ev):
        with lock:
            return rm.admit(ev)
    s = TcpEventListener(0, on_event, host="127.0.0.1")
    s.start()
    try:
        c = Client(s.wait_listening())
        assert c.ask(event()) == "ok sent"
        assert c.ask(event()) == "ok cooldown"
        assert c.ask(event(hazard="POLICE")) == "ok held_back"
        assert c.ask(event(hazard="POLICE")) == "ok held_back"
        assert rm.held_back == 1
        now["t"] += 61
        assert c.ask(event(hazard="POLICE")) == "ok sent"
        c.close()
    finally:
        s.stop()


def test_tcp_events_go_into_the_drive_log_like_the_phones_own(tmp_path):
    # what DetectorService.forward does through TcpEventServer.admitEvent: held back by reason, sent as broadcast
    # or send_error, a per-type cooldown refusal not counted; qualified = broadcast + held back
    now = {"t": 1000.0}
    rm = ReportManager(ReportConfig(), source="phone", clock=lambda: now["t"])
    log = DriveLog(tmp_path / "phone.jsonl", source="tcp", dry_run=True)
    lock = threading.Lock()
    broadcast_ok = {"v": True}

    def on_event(ev):
        with lock:
            return admit_event(rm, ev, log, send=lambda e: broadcast_ok["v"])
    s = TcpEventListener(0, on_event, host="127.0.0.1")
    s.start()
    try:
        c = Client(s.wait_listening())
        assert c.ask(event()) == "ok sent"
        assert c.ask(event()) == "ok cooldown"
        assert c.ask(event(hazard="POLICE")) == "ok held_back"
        assert c.ask(event(hazard="POLICE")) == "ok held_back"
        now["t"] += 61
        broadcast_ok["v"] = False
        assert c.ask(event(hazard="POLICE")) == "ok send_error"
        c.close()
    finally:
        s.stop()
    log.summary("stopped", 0)
    log.close()
    recs = [r for r in read_log(log.path) if r["record"] == "event"]
    assert [(r["outcome"], r["reason"], r["event"]["hazard_type"]) for r in recs] == [
        ("broadcast", None, "HAZARD_ON_ROAD_CONSTRUCTION"), ("held_back", "cooldown", "POLICE"),
        ("held_back", "send_error", "POLICE")]
    assert all(r["via"] == "tcp" and r["t"] is None and r["event"]["source"] == "pi" for r in recs)
    t = log.tally
    assert (t.qualified, t.broadcast, t.held_back_by_reason) == (3, 1, {"cooldown": 1, "waze": 0, "send_error": 1})
    assert t.held_back_by_reason["cooldown"] == rm.held_back
    assert t.status_text(dry_run=True) == "qualified 3 = broadcast 1 (dry run) + held back 2 (cooldown 1, send error 1)"


def test_a_senders_position_is_dropped_before_the_event_goes_on(tmp_path):
    # a line with lat / lon: neither the handler, the --jsonl file nor the drive log sees them. Twin of
    # aSendersPositionIsDroppedBeforeTheEventGoesOn
    rm = ReportManager(ReportConfig(), source="phone", clock=lambda: 1000.0)
    log = DriveLog(tmp_path / "phone.jsonl", source="tcp", dry_run=None)
    out = io.StringIO()
    handler = event_handler(rm, log, out)
    got = []

    def on_event(ev):
        got.append(ev)
        return handler(ev)

    def with_position(hazard):
        d = json.loads(event(hazard))
        d["lat"], d["lon"] = 12.3456, -45.6789
        return json.dumps(d)
    s = TcpEventListener(0, on_event, host="127.0.0.1")
    s.start()
    try:
        c = Client(s.wait_listening())
        assert c.ask(with_position("HAZARD_ON_ROAD_CONSTRUCTION")) == "ok sent"
        assert c.ask(with_position("POLICE")) == "ok held_back"
        c.close()
    finally:
        s.stop()
    log.close()
    assert len(got) == 2 and all(ev.lat is None and ev.lon is None for ev in got)
    recs = [r for r in read_log(log.path) if r["record"] == "event"]
    assert [r["event"]["hazard_type"] for r in recs] == ["HAZARD_ON_ROAD_CONSTRUCTION", "POLICE"]
    assert all(r["event"]["lat"] is None and r["event"]["lon"] is None for r in recs)
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [line["outcome"] for line in lines] == ["sent", "held_back"]
    assert all(line["event"]["lat"] is None and line["event"]["lon"] is None for line in lines)
    assert "12.34" not in log.path.read_text(encoding="utf-8") + out.getvalue()


def test_token_rule_matches_the_app(monkeypatch, capsys):
    # --token takes what the app's tcp_token setting takes; twin of
    # aTokenExtraTheSettingsScreenWouldRefuseKeepsTheOldToken
    monkeypatch.delenv("WAZEOMATIC_TCP_TOKEN", raising=False)
    for ok in ("", "   ", "12345678", "pi-hotspot-2026"):
        assert token_error(ok) is None
    assert token_error("short") == "At least 8 characters" and token_error("has a space") == "No spaces"
    assert build_parser().parse_args([]).token == ""
    assert build_parser().parse_args(["--token", "  pi-secret-1 "]).token == "pi-secret-1"
    for bad in ("short", "has a space", "tab\tinside1"):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["--token", bad])
    assert "the token is refused" in capsys.readouterr().err
    monkeypatch.setenv("WAZEOMATIC_TCP_TOKEN", "short")          # the environment default is checked the same way
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
    monkeypatch.setenv("WAZEOMATIC_TCP_TOKEN", "pi-secret-1")
    assert build_parser().parse_args([]).token == "pi-secret-1"


def test_drive_log_folder_keeps_its_trailing_separator():
    # Path("runs/phone/") would drop the "/" that marks a folder (drive_log.is_log_folder)
    assert build_parser().parse_args(["--drive-log", "runs/phone/"]).drive_log == "runs/phone/"


def test_admit_event_counts_a_send_that_raises_and_can_only_count():
    rm = ReportManager(ReportConfig(), source="phone", clock=lambda: 0.0)
    tally = DriveTally()

    def boom(ev):
        raise OSError("no receiver")
    assert admit_event(rm, event_from_json(event()), tally, send=boom) == "send_error"
    assert admit_event(rm, event_from_json(event()), tally) == ADMIT_COOLDOWN
    assert admit_event(rm, event_from_json(event(hazard="POLICE")), tally) == ADMIT_HELD_BACK
    assert tally.to_dict() == {"qualified": 2, "broadcast": 0,
                               "held_back_by_reason": {"cooldown": 1, "waze": 0, "send_error": 1}}


def test_local_peers():
    for a in ["127.0.0.1", "10.1.2.3", "172.16.0.9", "172.31.255.1", "192.168.43.1", "169.254.7.7",
              "::1", "fe80::1", "fe80::1%3", "fd12:3456::1", "fc00::5", "::ffff:192.168.1.5"]:
        assert is_local_peer(a), a
    for a in ["8.8.8.8", "172.32.0.1", "100.64.0.1", "2001:4860:4860::8888", "2607:f8b0::1", "::ffff:8.8.8.8",
              "", None, "not-an-address"]:
        assert not is_local_peer(a), a


class _FakeSock:
    def __init__(self, data: bytes, chunk=3):
        self.data, self.chunk = data, chunk

    def recv(self, n):
        out, self.data = self.data[:min(n, self.chunk)], self.data[min(n, self.chunk):]
        return out


def test_line_reader_splits_lines_and_keeps_the_last_one():
    r = _LineReader(_FakeSock(b"a\r\nbb\n\nccc"), 8)
    assert [r.read_line() for _ in range(5)] == ["a", "bb", "", "ccc", None]
    with pytest.raises(LineTooLong):
        _LineReader(_FakeSock(b"123456789\n"), 8).read_line()
    with pytest.raises(LineTooLong):
        _LineReader(_FakeSock(b"123456789", chunk=100), 8).read_line()
    assert _LineReader(_FakeSock(b"12345678\n"), 8).read_line() == "12345678"


def test_event_from_json_reads_what_the_app_reads():
    ev = HazardEvent(hazard_type="POLICE", confidence=0.91, source="pi", ts=12.5, frame_index=3,
                     bbox=(0.1, 0.2, 0.3, 0.4), label="police_vehicle", lat=38.9, lon=-95.2,
                     since_first_seen_s=1.25, speed_mps=13.4, speed_source="gps", travelled_m=16.8)
    assert event_from_json(ev.to_json()) == ev
    bare = event_from_json('{"hazard_type": "CRASH"}')
    assert (bare.confidence, bare.source, bare.frame_index, bare.bbox) == (1.0, "pi", None, None)
    # a sender from before the report offset: the four fields are simply absent
    old = event_from_json('{"hazard_type":"POLICE","confidence":0.9,"source":"pi","ts":5.0,"frame_index":3,'
                          '"bbox":null,"label":"police_vehicle","lat":null,"lon":null,"schema":1}')
    assert (old.frame_index, old.label) == (3, "police_vehicle")
    assert (old.since_first_seen_s, old.speed_mps, old.speed_source, old.travelled_m) == (None, None, None, None)
    for bad in ['[1]', '{"hazard_type": 5}', '{"hazard_type": "POLICE", "bbox": [1, 2]}',
                '{"hazard_type": "POLICE", "confidence": "high"}', '{"hazard_type": "POLICE", "speed_mps": "fast"}']:
        with pytest.raises(ValueError):
            event_from_json(bad)
