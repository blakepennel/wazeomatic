import json
import re
import shlex
import socket
import threading
import time

import pytest

from wazeomatic.schema import INTENT_ACTION, HazardEvent
from wazeomatic.sinks import (GATEWAY, TOKEN_FIELD, AdbBroadcastSink, HttpSink, JsonlSink, TcpSink, build_sinks,
                              default_gateway)


def ev():
    return HazardEvent(hazard_type="HAZARD_ON_ROAD_POTHOLE", confidence=0.91, source="sim", ts=1.5)


def test_adb_command_shape():
    cmd = AdbBroadcastSink(adb="adb", serial="emulator-5554", package="com.arlosoft.macrodroid", dry_run=True).command(ev())
    assert cmd[:4] == ["adb", "-s", "emulator-5554", "shell"]
    assert "-a" in cmd and cmd[cmd.index("-a") + 1] == INTENT_ACTION
    assert cmd[cmd.index("-p") + 1] == "com.arlosoft.macrodroid"
    es = {cmd[i + 1]: cmd[i + 2] for i, t in enumerate(cmd) if t == "--es"}
    assert es["hazard_type"] == "HAZARD_ON_ROAD_POTHOLE"
    assert es["dry_run"] == "true"
    assert es["waze_subcategory"] == "Pothole"


@pytest.mark.parametrize("hazard_type", ["WEATHER_FOG", "HAZARD_ON_ROAD_TRAFFIC_LIGHT", "POLICE_OTHER_SIDE",
                                         "BLOCKED_LANE_LEFT"])
def test_adb_values_with_spaces_stay_one_word_on_the_phone(hazard_type):
    # adb joins its arguments into one line for the phone's shell, which splits it again (shlex.split
    # stands in for it). A value split in two ends am's options and the second word becomes the target
    # package, so every value must come back whole and dry_run must still be there after it.
    e = HazardEvent(hazard_type=hazard_type, confidence=0.9, source="sim")
    cmd = AdbBroadcastSink(adb="adb", dry_run=True).command(e)
    remote = shlex.split(" ".join(cmd[cmd.index("shell") + 1:]))
    assert remote[:2] == ["am", "broadcast"]
    rest, es = remote[2:], {}
    while rest:
        opt = rest.pop(0)
        assert opt.startswith("-"), f"bare word {opt!r} would end am's options: {remote}"
        if opt == "--es":
            key = rest.pop(0)
            es[key] = rest.pop(0)
        else:
            rest.pop(0)
    extras = e.intent_extras()
    assert " " in extras["waze_category"] + extras["waze_subcategory"]
    assert es["waze_category"] == extras["waze_category"]
    assert es["waze_subcategory"] == extras["waze_subcategory"]
    assert es["dry_run"] == "true"


def test_jsonl_sink(tmp_path):
    p = tmp_path / "events.jsonl"
    s = JsonlSink(p)
    s.send(ev())
    s.close()
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    assert rows[0]["hazard_type"] == "HAZARD_ON_ROAD_POTHOLE"


def test_tcp_sink_roundtrip():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    got = []

    def accept():
        conn, _ = srv.accept()
        with conn:
            buf = b""
            while b"\n" not in buf:
                buf += conn.recv(4096)
            got.append(buf)

    t = threading.Thread(target=accept, daemon=True)
    t.start()
    s = TcpSink("127.0.0.1", port)
    s.send(ev())
    t.join(timeout=3)
    s.close()
    srv.close()
    assert got and json.loads(got[0].decode().strip())["confidence"] == 0.91


def test_tcp_sink_never_raises_when_down():
    s = TcpSink("127.0.0.1", 1, retry_s=0)  # nothing listens on port 1
    s.send(ev())
    assert s.dropped == 1


def test_build_sinks_specs(tmp_path):
    sinks = build_sinks(["stdout", f"jsonl:{tmp_path / 'e.jsonl'}", "tcp:10.0.0.5:9000", "adb:emulator-5554"])
    assert [type(s).__name__ for s in sinks] == ["StdoutSink", "JsonlSink", "TcpSink", "AdbBroadcastSink"]
    assert sinks[2].port == 9000 and sinks[3].serial == "emulator-5554"


def test_build_sinks_tcp_token_gateway_and_ipv6():
    a, b, c = build_sinks(["tcp:gateway", "tcp:[fd00::1]:9000", "tcp"], tcp_token="pi-secret-1")
    assert (a.host, a.port, a.token) == (GATEWAY, 8765, "pi-secret-1")
    assert (b.host, b.port) == ("fd00::1", 9000)
    assert (c.host, c.port) == ("127.0.0.1", 8765)
    assert build_sinks(["tcp:10.0.0.5"])[0].token == ""


# ---------------------------------------------------------------- HttpSink

@pytest.mark.parametrize("url", ["http:127.0.0.1:8080/hook", "http:/hook", "http:", "http://", "https:///hook",
                                 "http://:8080/hook"])
def test_http_sink_without_a_host_is_refused_when_made(url):
    # "http:host/path" has no host to urllib and used to fail on every event, quietly, during the run
    with pytest.raises(ValueError, match=r"full URL with a host, such as http://"):
        HttpSink(url)
    with pytest.raises(ValueError, match=re.escape(f"(got {url!r})")):
        build_sinks(["stdout", url])


def test_http_sink_with_a_host_is_made():
    a, b = build_sinks(["http://192.168.1.20:8080/hook", "https://trigger.macrodroid.com/abc/waze"])
    assert (type(a).__name__, a.url, a.method) == ("HttpSink", "http://192.168.1.20:8080/hook", "POST")
    assert b.url == "https://trigger.macrodroid.com/abc/waze"
    assert HttpSink("http://[fd00::1]:8080/x", method="get").method == "GET"


def test_http_sink_posts_the_event_to_a_local_server():
    from http.server import BaseHTTPRequestHandler, HTTPServer

    got = []

    class Hook(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append((self.path, self.headers["Content-Type"],
                        self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Hook)
    t = threading.Thread(target=srv.handle_request, daemon=True)
    t.start()
    (sink,) = build_sinks([f"http://127.0.0.1:{srv.server_address[1]}/hook"])
    try:
        assert sink.send(ev())
    finally:
        t.join(timeout=3)
        srv.server_close()
    path, ctype, body = got[0]
    assert (path, ctype) == ("/hook", "application/json")
    assert json.loads(body)["hazard_type"] == "HAZARD_ON_ROAD_POTHOLE"


def test_run_video_stops_on_an_http_sink_without_a_host_before_loading_models(monkeypatch, capsys):
    from wazeomatic import run_video

    def no_models(spec):
        raise AssertionError("the models were loaded before the sinks were checked")

    monkeypatch.setattr(run_video, "build_detectors", no_models)
    with pytest.raises(SystemExit) as e:
        run_video.main(["clip.mp4", "--sink", "http:127.0.0.1:8080/hook"])
    assert e.value.code == 2
    assert "--sink: http sink wants a full URL with a host, such as http://" in capsys.readouterr().err


# ---------------------------------------------------------------- TcpSink against a fake app listener

class FakeApp:
    """Stands in for the app's TcpEventServer on 127.0.0.1: every connection runs ``handle(app, i, conn, f)``."""

    def __init__(self, handle):
        self.handle = handle
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(8)
        self.port = self.srv.getsockname()[1]
        self.lines: list[list[dict]] = []       # the events received, per connection
        self.closed: list[threading.Event] = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                conn, _ = self.srv.accept()
            except OSError:
                return
            self.lines.append([])
            done = threading.Event()
            self.closed.append(done)
            threading.Thread(target=self._run, args=(len(self.lines) - 1, conn, done), daemon=True).start()

    def _run(self, i, conn, done):
        try:
            with conn, conn.makefile("rb") as f:
                self.handle(self, i, conn, f)
        except OSError:
            pass
        finally:
            done.set()

    def read(self, i, f):
        line = f.readline()
        if not line:
            return None
        assert line.endswith(b"\n")
        d = json.loads(line)
        self.lines[i].append(d)
        return d

    def close(self):
        self.srv.close()


def answer_all(reply="ok sent"):
    def handle(app, i, conn, f):
        while app.read(i, f) is not None:
            conn.sendall((reply + "\n").encode())
    return handle


@pytest.fixture
def fake_app():
    apps = []

    def make(handle):
        apps.append(FakeApp(handle))
        return apps[-1]

    yield make
    for a in apps:
        a.close()


def test_tcp_sink_sends_newline_json_and_counts_the_outcome(fake_app):
    app = fake_app(answer_all("ok sent"))
    s = TcpSink("127.0.0.1", app.port)
    s.send(ev())
    s.send(HazardEvent(hazard_type="POLICE", confidence=0.8, source="pi", ts=2.0, frame_index=7))
    s.close()
    assert (s.sent, s.rejected, s.dropped) == (2, 0, 0)
    assert s.replies == {"sent": 2}
    assert len(app.lines) == 1                           # one connection for both
    first, second = app.lines[0]
    assert first == json.loads(ev().to_json()) and "token" not in first
    assert second["hazard_type"] == "POLICE" and second["frame_index"] == 7
    assert "2 answered ok" in s.summary() and "sent 2" in s.summary()


def test_tcp_sink_adds_the_token(fake_app):
    app = fake_app(answer_all("ok sent"))
    s = TcpSink("127.0.0.1", app.port, token="pi-secret-1")
    s.send(ev())
    s.close()
    (got,) = app.lines[0]
    assert got[TOKEN_FIELD] == "pi-secret-1"
    assert {k: v for k, v in got.items() if k != TOKEN_FIELD} == json.loads(ev().to_json())


def test_tcp_sink_reconnects_after_the_app_drops_the_connection(fake_app):
    def handle(app, i, conn, f):
        while app.read(i, f) is not None:
            conn.sendall(b"ok sent\n")
            if i == 0:
                return          # the app restarted, or closed an idle connection
    app = fake_app(handle)
    s = TcpSink("127.0.0.1", app.port)
    s.send(ev())
    assert app.closed[0].wait(3)
    s.send(HazardEvent(hazard_type="POLICE", confidence=0.8, source="pi", ts=2.0))
    s.close()
    assert (s.sent, s.dropped) == (2, 0)
    assert len(app.lines) == 2
    assert [d["hazard_type"] for d in app.lines[1]] == ["POLICE"]


def test_tcp_sink_resends_once_when_a_kept_connection_stops_answering(fake_app):
    # a half-open connection: the first one goes quiet, the event goes again on a new one and the phone's
    # ReportManager answers the copy (here: the cooldown a duplicate would get)
    def handle(app, i, conn, f):
        n = 0
        while app.read(i, f) is not None:
            n += 1
            if i == 0 and n == 1:
                conn.sendall(b"ok sent\n")
            elif i > 0:
                conn.sendall(b"ok cooldown\n")
    app = fake_app(handle)
    s = TcpSink("127.0.0.1", app.port, reply_timeout=0.3)
    s.send(ev())
    s.send(ev())
    s.close()
    assert (s.sent, s.dropped) == (2, 0)
    assert s.replies == {"sent": 1, "cooldown": 1}
    assert [len(x) for x in app.lines] == [2, 1]


def test_tcp_sink_no_answer_on_a_new_connection_is_dropped_without_a_resend(fake_app):
    def handle(app, i, conn, f):
        while app.read(i, f) is not None:
            pass
    app = fake_app(handle)
    s = TcpSink("127.0.0.1", app.port, reply_timeout=0.2)
    s.send(ev())
    assert (s.sent, s.dropped) == (0, 1)
    assert len(app.lines) == 1
    s.send(ev())                                        # the quiet connection was closed: a new one
    s.close()
    assert len(app.lines) == 2 and s.dropped == 2


def test_tcp_sink_counts_an_error_answer_as_rejected(fake_app):
    def handle(app, i, conn, f):
        app.read(i, f)
        conn.sendall(b"error token\n")                  # and the app closes the connection
    app = fake_app(handle)
    s = TcpSink("127.0.0.1", app.port, token="wrong-token")
    s.send(ev())
    assert (s.sent, s.rejected, s.dropped) == (0, 1, 0)
    assert s.last_error == "error token" and s.replies == {"error token": 1}
    s.send(ev())                                        # not on the closed connection
    s.close()
    assert (s.rejected, s.dropped) == (2, 0)
    assert len(app.lines) == 2


def test_tcp_sink_reads_the_bare_ok_of_an_older_app(fake_app):
    app = fake_app(answer_all("ok"))
    s = TcpSink("127.0.0.1", app.port)
    s.send(ev())
    s.close()
    assert s.sent == 1 and s.replies == {"ok": 1}


def test_tcp_sink_backs_off_after_a_failed_connect():
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()                                       # nothing listens there now
    s = TcpSink("127.0.0.1", port, retry_s=60)
    s.send(ev())
    t0 = time.monotonic()
    for _ in range(5):
        s.send(ev())
    assert time.monotonic() - t0 < 0.5                  # no connect attempts inside retry_s
    assert s.dropped == 6 and "connect" in s.last_error


def write_route(tmp_path, rows):
    p = tmp_path / "route"
    head = "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT"
    p.write_text("\n".join([head] + ["\t".join(r) for r in rows]) + "\n")
    return p


def test_default_gateway_reads_proc_net_route(tmp_path):
    hotspot = ["wlan0", "00000000", "012BA8C0", "0003", "0", "0", "600", "00000000", "0", "0", "0"]
    wired = ["eth0", "00000000", "0101A8C0", "0003", "0", "0", "100", "00000000", "0", "0", "0"]
    subnet = ["wlan0", "002BA8C0", "00000000", "0001", "0", "0", "600", "00FFFFFF", "0", "0", "0"]
    assert default_gateway(write_route(tmp_path, [subnet, hotspot])) == "192.168.43.1"
    assert default_gateway(write_route(tmp_path, [hotspot, wired])) == "192.168.1.1"   # lowest metric
    assert default_gateway(write_route(tmp_path, [subnet])) is None
    assert default_gateway(tmp_path / "missing") is None


def test_tcp_sink_gateway_host(fake_app, tmp_path):
    app = fake_app(answer_all("ok sent"))
    lo = ["lo", "00000000", "0100007F", "0003", "0", "0", "0", "00000000", "0", "0", "0"]
    s = TcpSink(GATEWAY, app.port, route_file=write_route(tmp_path, [lo]))
    assert s.address() == "127.0.0.1"
    s.send(ev())
    s.close()
    assert s.sent == 1


def test_tcp_sink_without_a_gateway_never_raises(tmp_path):
    s = TcpSink(GATEWAY, 8765, route_file=tmp_path / "missing")
    s.send(ev())
    assert s.dropped == 1 and "no default gateway" in s.last_error
