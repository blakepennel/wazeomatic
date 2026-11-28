"""The phone app's TCP listener (TcpEventServer.kt) for a desktop or laptop.

It checks and answers every line exactly as the app does: token, line cap, client cap, idle timeout,
local peers only. Each event goes through a ReportManager's ``admit`` like the app's own (``admit_event``),
so the replies show what the phone would have reported, and ``--drive-log`` keeps the phone's drive log of
them. Use it to try a Pi, or ``run_video --sink tcp:...``, without the phone. It only prints; nothing is
broadcast or sent anywhere.

    python -m wazeomatic.tcp_listener --port 8765 --token pi-secret-1 --drive-log runs/phone/

Twin of TcpEventServer.kt: same defaults, same replies ("ok <outcome>" / "error <reason>").
"""
from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .drive_log import BROADCAST, HELD_BACK, DriveLog, DriveTally
from .report_manager import ADMIT_SEND_ERROR, ADMIT_SENT
from .schema import HAZARD_TYPES, SCHEMA_VERSION, HazardEvent

TOKEN_FIELD = "token"          # the JSON field that carries the shared token (TcpSink adds it)
MAX_LINE_BYTES = 4096          # an event line is about 300 bytes
MAX_CLIENTS = 4                # the Pi and a laptop, with room for a reconnect while a dead connection still counts
IDLE_TIMEOUT_S = 300.0         # a connection with no line for this long is closed (clears half-open sockets)
STOP_JOIN_S = 1.0              # how long stop() waits for the connection threads (a line takes milliseconds)
VIA = "tcp"                    # the drive log's "via" for an event that came through the listener

# Java's InetAddress isLoopbackAddress / isSiteLocalAddress / isLinkLocalAddress, plus IPv6 unique-local
_LOCAL_NETS = [ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
    "::1/128", "fe80::/10", "fec0::/10", "fc00::/7")]


def is_local_peer(addr: Optional[str]) -> bool:
    """Loopback, private IPv4, link-local, IPv6 unique-local (fc00::/7) or site-local. Twin of isLocalPeer."""
    if not addr:
        return False
    try:
        a = ipaddress.ip_address(str(addr).split("%")[0])
    except ValueError:
        return False
    if isinstance(a, ipaddress.IPv6Address) and a.ipv4_mapped is not None:
        a = a.ipv4_mapped
    return any(a in n for n in _LOCAL_NETS)


def event_from_json(line: str, default_source: str = "pi") -> HazardEvent:
    """One event line as the app reads it (HazardEvent.fromJson in Schema.kt): the same fields and defaults, the
    report offset fields included (an older sender without them gives None). Raises ValueError for anything the
    app answers with "error ..."."""
    try:
        o = json.loads(line)
    except json.JSONDecodeError as e:
        raise ValueError(f"not JSON: {e}") from None
    if not isinstance(o, dict):
        raise ValueError("not a JSON object")
    t = o.get("hazard_type")
    if not isinstance(t, str):
        raise ValueError("hazard_type missing")
    if t not in HAZARD_TYPES:
        raise ValueError(f"unknown hazard_type {t}")

    def has(k: str) -> bool:
        return o.get(k) is not None

    bbox = None
    if has("bbox"):
        b = o["bbox"]
        if not isinstance(b, list) or len(b) < 4:
            raise ValueError("bbox is not four numbers")
        bbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    try:
        return HazardEvent(
            hazard_type=t,
            confidence=float(o["confidence"]) if has("confidence") else 1.0,
            source=str(o["source"]) if has("source") else default_source,
            ts=float(o["ts"]) if has("ts") else time.time(),
            frame_index=int(o["frame_index"]) if has("frame_index") else None,
            bbox=bbox,
            label=str(o["label"]) if has("label") else None,
            lat=float(o["lat"]) if has("lat") else None,
            lon=float(o["lon"]) if has("lon") else None,
            since_first_seen_s=float(o["since_first_seen_s"]) if has("since_first_seen_s") else None,
            speed_mps=float(o["speed_mps"]) if has("speed_mps") else None,
            speed_source=str(o["speed_source"]) if has("speed_source") else None,
            travelled_m=float(o["travelled_m"]) if has("travelled_m") else None,
            schema=int(o["schema"]) if has("schema") else SCHEMA_VERSION,
        )
    except (TypeError, ValueError) as e:
        raise ValueError(f"bad field: {e}") from None


def admit_event(rm, ev: HazardEvent, log: DriveLog | DriveTally | None = None,
                send: Optional[Callable[[HazardEvent], object]] = None) -> str:
    """One TCP event through the phone's ReportManager ``rm`` and into the loss accounting, as the phone's own
    frames go (Pipeline.process): what ``admit`` held back is counted with its reason ("cooldown", "waze"), a
    sent one is handed to ``send`` and counted as broadcast, or held back for ``send_error`` when ``send``
    returns False or raises. ``log``: a DriveLog (lines with ``"via":"tcp"``) or a DriveTally that only counts.
    Returns the word for the reply: admit's outcome, or ``ADMIT_SEND_ERROR`` when the send failed, so the
    sender sees "ok send_error". ``ADMIT_COOLDOWN`` records nothing: not a qualified hazard (ReportManager.admit).
    The caller holds the manager's lock. Twin of TcpEventServer.admitEvent."""
    outcome = rm.admit(ev)
    for h in rm.last_held_back:
        _record(log, h.event, HELD_BACK, h.reason, h.waze)
    if outcome != ADMIT_SENT:
        return outcome
    try:
        ok = (send(ev) if send is not None else True) is not False
    except Exception as e:  # noqa: BLE001 - as the app's Reporter: a failed broadcast is counted, not raised
        _log(f"send failed: {e}")
        ok = False
    _record(log, ev, BROADCAST if ok else HELD_BACK, None if ok else "send_error")
    return outcome if ok else ADMIT_SEND_ERROR


def _record(log, ev: HazardEvent, outcome: str, reason: Optional[str], waze: Optional[dict] = None) -> None:
    if isinstance(log, DriveTally):
        log.add(outcome, reason)
    elif log is not None:
        log.event(ev, outcome, reason, waze=waze, via=VIA)


def _one_line(msg: object) -> str:
    return (str(msg) or "bad line").replace("\r", " ").replace("\n", " ")[:200]


def _log(msg: str) -> None:
    print(f"[tcp] {msg}", file=sys.stderr, flush=True)


class LineTooLong(OSError):
    pass


class _LineReader:
    """One line of at most ``max_bytes`` without its line break; a last line without one counts; None at the end."""

    def __init__(self, sock: socket.socket, max_bytes: int):
        self.sock, self.max = sock, max_bytes
        self.buf = b""

    def read_line(self) -> Optional[str]:
        while b"\n" not in self.buf:
            if len(self.buf) > self.max:
                raise LineTooLong("line too long")
            chunk = self.sock.recv(4096)
            if not chunk:
                if not self.buf:
                    return None
                line, self.buf = self.buf, b""
                return self._text(line)
            self.buf += chunk
        line, _, self.buf = self.buf.partition(b"\n")
        return self._text(line)

    def _text(self, line: bytes) -> str:
        if len(line) > self.max:
            raise LineTooLong("line too long")
        return line.decode("utf-8", "replace").rstrip("\r")


class TcpEventListener:
    """Newline JSON events in, one reply line per line out. See TcpEventServer.kt for the threat notes."""

    def __init__(self, port: int, on_event: Callable[[HazardEvent], str], token: str = "",
                 max_clients: int = MAX_CLIENTS, max_line_bytes: int = MAX_LINE_BYTES,
                 idle_timeout_s: float = IDLE_TIMEOUT_S, local_only: bool = True, host: str = "0.0.0.0",
                 on_error: Callable[[str], None] = lambda msg: None):
        self.port, self.on_event, self.token = port, on_event, token
        self.max_clients, self.max_line_bytes, self.idle_timeout_s = max_clients, max_line_bytes, idle_timeout_s
        self.local_only, self.host, self.on_error = local_only, host, on_error
        self.local_port = -1
        self._server: Optional[socket.socket] = None
        self._stopped = False
        self._clients: dict[socket.socket, threading.Thread] = {}     # each connection's thread
        self._lock = threading.Lock()
        self._listening = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._accepted = 0
        self._rejected = 0

    @property
    def accepted(self) -> int:
        """Lines answered "ok ..." since start."""
        return self._accepted

    @property
    def rejected(self) -> int:
        """Lines and connections answered "error ..."."""
        return self._rejected

    def _count(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._accepted += 1
            else:
                self._rejected += 1

    def start(self) -> None:
        self._thread = threading.Thread(target=self._accept_loop, name="tcp-accept", daemon=True)
        self._thread.start()

    def wait_listening(self, timeout: float = 2.0) -> int:
        """Waits until the port is open (or failed to open); returns ``local_port``."""
        self._listening.wait(timeout)
        return self.local_port

    def _accept_loop(self) -> None:
        try:
            # create_server sets SO_REUSEADDR on POSIX only: on Windows it would let another program share the port
            ss = socket.create_server((self.host, self.port))
        except OSError as e:
            _log(f"cannot listen on port {self.port}: {e}")
            try:
                self.on_error(f"could not listen on {self.port} ({_one_line(e)})")
            finally:
                self._listening.set()
            return
        ss.settimeout(0.25)        # accept() wakes up to see stop()
        self._server = ss
        self.local_port = ss.getsockname()[1]
        self._listening.set()
        _log(f"listener on port {self.local_port}" + (" (no token)" if not self.token else " (token required)"))
        try:
            while not self._stopped:
                try:
                    conn, peer = ss.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                self._welcome(conn, peer)
        finally:
            ss.close()

    def _welcome(self, conn: socket.socket, peer) -> None:
        if self.local_only and not is_local_peer(peer[0]):
            _log(f"refused {peer[0]}, not a local network address")
            self._refuse(conn, "error not local")
            return
        t = threading.Thread(target=self._handle, args=(conn, peer), name="tcp-client", daemon=True)
        with self._lock:
            full = len(self._clients) >= self.max_clients
            if not full:
                self._clients[conn] = t
        if full:
            _log(f"refused {peer[0]}, already {self.max_clients} connections")
            self._refuse(conn, "error busy")
            return
        t.start()

    def _refuse(self, conn: socket.socket, reply: str) -> None:
        self._count(False)
        try:
            conn.settimeout(1.0)
            conn.sendall((reply + "\n").encode("utf-8"))
        except OSError:
            pass
        finally:
            conn.close()

    def _handle(self, conn: socket.socket, peer) -> None:
        try:
            conn.settimeout(self.idle_timeout_s)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            lines = _LineReader(conn, self.max_line_bytes)
            while not self._stopped:
                try:
                    line = lines.read_line()
                except LineTooLong:
                    self._count(False)
                    _log(f"line over {self.max_line_bytes} bytes from {peer[0]}, closing")
                    self._send(conn, "error line too long")
                    break
                if line is None:
                    break
                text = line.strip()
                if not text:
                    continue
                reply, close = self.answer(text)
                ok = reply.startswith("ok")
                self._count(ok)
                if not ok:
                    _log(f"{reply} ({len(text)} chars from {peer[0]})")   # not the line: it may carry the token
                self._send(conn, reply)
                if close:
                    break
        except socket.timeout:
            _log(f"client {peer[0]} sent nothing for {self.idle_timeout_s:g} s, closing")
        except OSError:
            pass        # the peer went away or stop() closed the socket
        finally:
            with self._lock:
                self._clients.pop(conn, None)
            conn.close()

    def answer(self, line: str) -> tuple[str, bool]:
        """The reply to one line and whether the connection ends after it. Token first (an unknown sender
        learns nothing else), then the event itself, then ``on_event``."""
        try:
            o = json.loads(line)
            if not isinstance(o, dict):
                raise ValueError("not a JSON object")
        except ValueError as e:
            return ("error token", True) if self.token else (f"error {_one_line(e)}", False)
        if self.token:
            given = o.get(TOKEN_FIELD)
            # org.json's optString turns a number into its text; do the same
            given = "" if given is None else given if isinstance(given, str) else json.dumps(given)
            if not hmac.compare_digest(given.encode("utf-8"), self.token.encode("utf-8")):
                return "error token", True
        try:
            # positions a sender included are dropped here: none reach --jsonl or the drive log
            ev = event_from_json(line).without_position()
        except ValueError as e:
            return f"error {_one_line(e)}", False
        try:
            return f"ok {self.on_event(ev)}", False
        except Exception as e:  # noqa: BLE001 - the sender gets the reason, the listener keeps going
            return f"error {_one_line(str(e) or 'internal')}", False

    @staticmethod
    def _send(conn: socket.socket, reply: str) -> None:
        try:
            conn.sendall((reply + "\n").encode("utf-8"))
        except OSError:
            pass

    def stop(self, join_s: float = STOP_JOIN_S) -> None:
        """Closes the port and every connection, then waits up to ``join_s`` for the connection threads, so a
        line that was being handled is done (its outcome recorded) before the caller writes the summary. A line
        still in ``on_event`` after that is logged and left to finish. Safe to call more than once and before the
        port is open. Twin of TcpEventServer.stop."""
        self._stopped = True
        with self._lock:
            open_ = dict(self._clients)
            self._clients.clear()
        for c in open_:
            try:
                c.shutdown(socket.SHUT_RDWR)       # wakes a blocked recv() on Linux as well
            except OSError:
                pass
            c.close()
        deadline = time.monotonic() + join_s
        if self._thread is not None:
            self._thread.join(2.0)
        me = threading.current_thread()
        for t in open_.values():
            left = deadline - time.monotonic()
            if t is me or left <= 0:
                continue
            if t.ident is not None:
                t.join(left)
        busy = sum(1 for t in open_.values() if t is not me and t.is_alive())
        if busy:
            _log(f"{busy} connection(s) still handling a line {join_s:g} s after stop")


def event_handler(rm, log: DriveLog | DriveTally, out=None, lock: Optional[threading.Lock] = None
                  ) -> Callable[[HazardEvent], str]:
    """main's ``on_event``: each event through ``admit_event`` into ``log``, printed, and with ``out`` (the
    ``--jsonl`` file) one line of its outcome and event."""
    lock = lock or threading.Lock()

    def on_event(ev: HazardEvent) -> str:
        with lock:
            outcome = admit_event(rm, ev, log)
            print(f"{outcome:<9} {ev.hazard_type} from {ev.source} conf {ev.confidence:.2f}", flush=True)
            if out is not None:
                out.write(json.dumps({"outcome": outcome, "event": ev.to_dict()}) + "\n")
                out.flush()
        return outcome
    return on_event


def _stop_on_signal(signum, frame):
    # systemd stops a service with SIGTERM, Ctrl+Break sends SIGBREAK on Windows: end like Ctrl+C, so the drive
    # log gets its summary line
    raise KeyboardInterrupt


def token_error(s: str) -> Optional[str]:
    """Why ``s`` cannot be the token, or None when it can: empty (no token) or, once trimmed, at least 8
    characters without spaces, the rule of the app's tcp_token setting. Twin of Settings.tokenError."""
    t = s.strip()
    if not t:
        return None
    if any(c.isspace() for c in t):
        return "No spaces"
    return None if len(t) >= 8 else "At least 8 characters"


def _token_arg(s: str) -> str:
    err = token_error(s)
    if err is not None:
        raise argparse.ArgumentTypeError(f"the token is refused: {err.lower()} (empty = no token)")
    return s.strip()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="The app's TCP listener on this machine: answers like the phone, "
                                             "prints what it would report, sends nothing.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0", help="address to listen on (default all IPv4 interfaces)")
    # argparse runs a string default through the type as well, so a bad $WAZEOMATIC_TCP_TOKEN stops here too
    ap.add_argument("--token", type=_token_arg, default=os.environ.get("WAZEOMATIC_TCP_TOKEN", ""),
                    help="lines must carry this token (default $WAZEOMATIC_TCP_TOKEN, empty = none); like the app, "
                         "at least 8 characters without spaces")
    ap.add_argument("--any-peer", action="store_true",
                    help="also serve addresses outside the local network (the app never does)")
    ap.add_argument("--jsonl", type=Path, help="also append every event and its outcome here")
    # a string, not a Path: Path drops the trailing separator that marks a folder
    ap.add_argument("--drive-log", metavar="PATH",
                    help="keep the phone's drive log of the events here (drive_log.py, tools/drive_report.py): every "
                         "qualified one, broadcast or held back with the reason; a folder (made if missing; any "
                         "path not ending in .jsonl) gets a new drive_<start time>.jsonl")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    from .report_manager import ReportConfig, ReportManager

    args = build_parser().parse_args(argv)
    rm = ReportManager(ReportConfig(), source="phone")
    lock = threading.Lock()
    out = args.jsonl.open("a", encoding="utf-8") if args.jsonl else None
    # source "tcp" as the app's TCP-only run: no camera, so no light guard; nothing is broadcast, so no dry_run
    log = DriveLog(args.drive_log, source="tcp", dry_run=None) if args.drive_log else None
    tally = log.tally if log is not None else DriveTally()
    if log is not None:
        print(f"drive log: {log.path}", file=sys.stderr)

    on_event = event_handler(rm, log if log is not None else tally, out, lock)
    srv = TcpEventListener(args.port, on_event, token=args.token, local_only=not args.any_peer, host=args.host)
    srv.start()
    if srv.wait_listening() < 0:
        return 1
    print(f"listening on {args.host}:{srv.local_port}, " + ("token required" if args.token else "no token")
          + "; Ctrl+C to stop", file=sys.stderr)
    signal.signal(signal.SIGTERM, _stop_on_signal)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _stop_on_signal)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()
        if out is not None:
            out.close()
        if log is not None:
            with lock:
                log.summary("interrupted", 0)
                log.close()
    print(f"{srv.accepted} accepted, {srv.rejected} refused; " + (tally.status_text() or "none qualified"),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
