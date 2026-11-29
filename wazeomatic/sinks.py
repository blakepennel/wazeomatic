"""Where HazardEvents go once the pipeline trusts them.

* ``StdoutSink`` / ``JsonlSink`` - for logs and tests.
* ``TcpSink`` - newline-delimited JSON to the phone app (port 8765). This is the
  Raspberry Pi transport: the app passes each line through its own ReportManager
  (one report a minute in total) and turns it into the same broadcast Intent it
  would send for its own camera detections (docs/raspberry-pi.md).
* ``AdbBroadcastSink`` - sends the Intent directly to an emulator/phone over adb,
  which lets the desktop simulator drive MacroDroid or the mock Waze app with no
  detector app installed.
* ``HttpSink`` - MacroDroid webhook fallback (needs internet) or any local HTTP endpoint.

``send`` returns False when the event did not get through (no TCP connection, adb or HTTP error); the pipeline then
counts it as held back for ``send_error`` (drive_log.py). None or True is success.
"""
from __future__ import annotations

import json
import shlex
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Optional

from .schema import INTENT_ACTION, HazardEvent


class StdoutSink:
    def send(self, ev: HazardEvent) -> bool:
        sys.stdout.write(ev.to_json() + "\n")
        sys.stdout.flush()
        return True

    def close(self) -> None:
        pass


class JsonlSink:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("a", encoding="utf-8")

    def send(self, ev: HazardEvent) -> bool:
        self._f.write(ev.to_json() + "\n")
        self._f.flush()
        return True

    def close(self) -> None:
        self._f.close()


# the JSON field the app's TcpEventServer compares with its tcp_token setting (TcpEventServer.TOKEN_FIELD)
TOKEN_FIELD = "token"
# host name for "this machine's default gateway": a Pi on the phone's hotspot reaches the phone there,
# whatever subnet Android picked for the hotspot this time
GATEWAY = "gateway"


def default_gateway(route_file: str | Path = "/proc/net/route") -> Optional[str]:
    """The IPv4 default gateway from the Linux routing table (lowest metric first), None when there is no
    default route or no such file (Windows, macOS)."""
    try:
        rows = Path(route_file).read_text().splitlines()[1:]
    except OSError:
        return None
    best: Optional[tuple[int, str]] = None
    for row in rows:
        f = row.split()
        if len(f) < 7:
            continue
        try:
            dest, gw, flags, metric = int(f[1], 16), int(f[2], 16), int(f[3], 16), int(f[6])
        except ValueError:
            continue
        # RTF_UP | RTF_GATEWAY; the addresses are written in the kernel's (little-endian) byte order
        if dest == 0 and gw and flags & 0x3 == 0x3 and (best is None or metric < best[0]):
            best = (metric, socket.inet_ntoa(gw.to_bytes(4, "little")))
    return best[1] if best else None


class TcpSink:
    """Newline JSON to the phone app's TcpEventServer, which answers every line.

    Each send waits up to ``reply_timeout`` for the answer: "ok <outcome>" counts in ``sent`` and in
    ``replies`` under the outcome the phone's ReportManager gave it (sent, cooldown, held_back, confirmed; an
    app from before the outcome words answers a bare "ok"); "error <reason>" counts in ``rejected``. No
    connection, a failed write or no answer counts in ``dropped``. A connection kept from an earlier event can
    be dead without either side knowing (the phone restarted, the hotspot dropped, the app closed it after five
    idle minutes), so when one fails before its answer the event goes once more on a new connection; if the
    first copy did reach the app, the second is answered "ok cooldown" and nothing is reported twice.
    After a failed connect, events within ``retry_s`` are dropped without waiting. Never raises.

    ``token``: added to every line as the "token" field; it must equal the app's tcp_token setting.
    ``host`` "gateway" is resolved at each connect with :func:`default_gateway`.
    """

    def __init__(self, host: str, port: int = 8765, timeout: float = 2.0, retry_s: float = 3.0,
                 token: str = "", reply_timeout: float = 2.0, route_file: str | Path = "/proc/net/route"):
        self.host, self.port, self.timeout, self.retry_s = host, port, timeout, retry_s
        self.token, self.reply_timeout, self.route_file = token, reply_timeout, route_file
        self._sock: Optional[socket.socket] = None
        self._buf = b""
        self._next_try = 0.0
        self.sent = 0                       # answered "ok ..."
        self.rejected = 0                   # answered "error ..."
        self.dropped = 0                    # not delivered, or no answer
        self.replies: Counter[str] = Counter()
        self.last_error = ""

    def address(self) -> Optional[str]:
        return default_gateway(self.route_file) if self.host == GATEWAY else self.host

    def _connect(self) -> bool:
        if self._sock is not None:
            return True
        if time.time() < self._next_try:
            return False
        host = self.address()
        try:
            if host is None:
                raise OSError(f"no default gateway in {self.route_file} (is this machine on the phone's hotspot?)")
            self._sock = socket.create_connection((host, self.port), timeout=self.timeout)
            self._buf = b""
            return True
        except OSError as e:
            self.last_error = f"connect {host or self.host}:{self.port} failed: {e}"
            print(f"[tcp] {self.last_error}", file=sys.stderr)
            self._next_try = time.time() + self.retry_s
            return False

    def line(self, ev: HazardEvent) -> bytes:
        """The bytes sent for ``ev``: schema.py's JSON, plus the token when one is set."""
        if not self.token:
            return (ev.to_json() + "\n").encode("utf-8")
        d = ev.to_dict()
        d[TOKEN_FIELD] = self.token
        return (json.dumps(d, separators=(",", ":")) + "\n").encode("utf-8")

    def _exchange(self, data: bytes) -> Optional[str]:
        """Write one line and read the answer; None (and the connection closed) when either fails."""
        sock = self._sock
        assert sock is not None
        try:
            sock.settimeout(self.timeout)
            sock.sendall(data)
            sock.settimeout(self.reply_timeout)
            while b"\n" not in self._buf:
                if len(self._buf) > 4096:
                    raise OSError("the answer is not a line (another program on this port?)")
                chunk = sock.recv(512)
                if not chunk:
                    raise OSError("connection closed before the answer")
                self._buf += chunk
        except OSError as e:
            self.last_error = f"{self.host}:{self.port}: {e or type(e).__name__}"
            self.close()
            return None
        reply, _, self._buf = self._buf.partition(b"\n")
        return reply.decode("utf-8", "replace").strip()

    def send(self, ev: HazardEvent) -> bool:
        """True when the app answered "ok ..." (whatever its outcome: what the phone did with the event is in its
        own drive log and in ``replies``); False when it answered "error ..." or nothing reached it, which the
        pipeline counts as held back for ``send_error``."""
        try:
            data = self.line(ev)
            for _ in range(2):
                reused = self._sock is not None
                if not self._connect():
                    break
                reply = self._exchange(data)
                if reply is not None:
                    return self._count(reply)
                if not reused:
                    break       # a new connection that gets no answer: the app is not answering
            print(f"[tcp] {ev.hazard_type} not delivered: {self.last_error}", file=sys.stderr)
            self.dropped += 1
        except Exception as e:  # noqa: BLE001 - never let a sink kill the pipeline
            print(f"[tcp] {self.host}:{self.port}: {e}", file=sys.stderr)
            self.close()
            self.dropped += 1
        return False

    def _count(self, reply: str) -> bool:
        if reply == "ok" or reply.startswith("ok "):
            self.sent += 1
            self.replies[reply[3:].strip() or "ok"] += 1
            return True
        self.rejected += 1
        self.replies[reply] += 1
        self.last_error = reply
        print(f"[tcp] {self.host}:{self.port} answered: {reply}", file=sys.stderr)
        # the app closes the connection after "error token", "error busy" and "error line too long"
        self.close()
        return False

    def summary(self) -> str:
        outcomes = ", ".join(f"{k} {v}" for k, v in sorted(self.replies.items()))
        return (f"tcp {self.host}:{self.port}: {self.sent} answered ok, {self.rejected} refused, "
                f"{self.dropped} not delivered" + (f" ({outcomes})" if outcomes else ""))

    def close(self) -> None:
        self._buf = b""
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            finally:
                self._sock = None


class AdbBroadcastSink:
    """``adb shell am broadcast -a com.wazeomatic.HAZARD_DETECTED --es hazard_type ...``

    ``dry_run`` defaults to True like every other sender: the macro then files nothing whatever
    its own DRY_RUN variable says (on real Waze it closes the report menu before any tile, on the
    mock it cancels the confirm sheet). A live broadcast has to be asked for.
    """

    def __init__(self, adb: str = "adb", serial: Optional[str] = None, package: Optional[str] = None,
                 dry_run: bool = True):
        self.adb, self.serial, self.package, self.dry_run = adb, serial, package, dry_run

    def command(self, ev: HazardEvent) -> list[str]:
        cmd = [self.adb]
        if self.serial:
            cmd += ["-s", self.serial]
        cmd += ["shell", "am", "broadcast", "-a", INTENT_ACTION, "-f", "0x00000020"]  # FLAG_INCLUDE_STOPPED_PACKAGES
        if self.package:
            cmd += ["-p", self.package]
        for k, v in ev.intent_extras().items():
            # adb joins the arguments into one remote shell line and the phone's shell splits it
            # again, so every value is quoted for that shell. Unquoted, "Bad weather" became two
            # words: am stopped reading options at "weather", took it for the target package
            # (pkg=weather) and the broadcast reached nobody. An empty value is left out: a missing
            # extra reads as empty on the receiving side (waze_subcategory is empty for Police,
            # Crash and plain Hazard).
            if v != "":
                cmd += ["--es", k, shlex.quote(v)]
        cmd += ["--es", "dry_run", "true" if self.dry_run else "false"]
        return cmd

    def send(self, ev: HazardEvent) -> bool:
        cmd = self.command(ev)
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if r.returncode != 0:
                print(f"[adb] broadcast failed: {r.stderr.strip() or r.stdout.strip()}", file=sys.stderr)
            return r.returncode == 0
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"[adb] {shlex.join(cmd)} -> {e}", file=sys.stderr)
            return False

    def close(self) -> None:
        pass


class HttpSink:
    """POST the event JSON, or GET a MacroDroid webhook URL with the extras as query params."""

    def __init__(self, url: str, method: str = "POST", timeout: float = 5.0):
        # "http:host/path" parses as a path without a host and would fail on every event, so refuse it here
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"http sink wants a full URL with a host, such as http://192.168.1.20:8080/hook "
                             f"(got {url!r})")
        self.url, self.method, self.timeout = url, method.upper(), timeout

    def send(self, ev: HazardEvent) -> bool:
        try:
            if self.method == "GET":
                q = urllib.parse.urlencode(ev.intent_extras())
                sep = "&" if "?" in self.url else "?"
                req = urllib.request.Request(self.url + sep + q, method="GET")
            else:
                req = urllib.request.Request(self.url, data=ev.to_json().encode("utf-8"), method="POST",
                                             headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=self.timeout).read()
            return True
        except Exception as e:  # noqa: BLE001 - never let a sink kill the pipeline
            print(f"[http] {self.url}: {e}", file=sys.stderr)
            return False

    def close(self) -> None:
        pass


def build_sinks(specs: list[str], **kw) -> list:
    """Parse CLI sink specs: stdout | jsonl:<path> | tcp:<host>[:port] | adb[:<serial>] | http://<url> | https://<url>

    tcp host: a name, an IPv4 address, ``[an IPv6 address]`` or ``gateway`` (see TcpSink); ``tcp_token=`` is
    the token every TCP line carries."""
    sinks = []
    for s in specs:
        kind, _, arg = s.partition(":")
        if kind == "stdout":
            sinks.append(StdoutSink())
        elif kind == "jsonl":
            sinks.append(JsonlSink(arg or "runs/events.jsonl"))
        elif kind == "tcp":
            if arg.startswith("["):
                host, _, rest = arg[1:].partition("]")
                port = rest.lstrip(":")
            else:
                host, _, port = arg.partition(":")
            sinks.append(TcpSink(host or "127.0.0.1", int(port or 8765), token=kw.get("tcp_token") or ""))
        elif kind == "adb":
            sinks.append(AdbBroadcastSink(adb=kw.get("adb", "adb"), serial=arg or None,
                                          package=kw.get("package"), dry_run=kw.get("dry_run", True)))
        elif kind in ("http", "https"):
            sinks.append(HttpSink(s, method=kw.get("http_method", "POST")))
        else:
            raise ValueError(f"unknown sink spec: {s}")
    return sinks
