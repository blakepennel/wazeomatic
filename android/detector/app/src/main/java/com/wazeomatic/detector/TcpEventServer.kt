package com.wazeomatic.detector

import android.util.Log
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.Inet6Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketTimeoutException
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/**
 * Accepts newline-delimited HazardEvent JSON (schema.py shape) from the Raspberry Pi or the desktop simulator.
 * Each valid line goes to [onEvent] without the lat / lon a sender may have put in it ([HazardEvent.withoutPosition]),
 * which decides what happens to it and returns the outcome word
 * (DetectorService passes it through the phone's ReportManager.admit, so the Pi and the phone share one
 * report a minute); the sender gets one reply line per line: "ok <outcome>" or "error <reason>".
 *
 * Anyone who can reach the port can send events, so:
 * - [token] not empty: a line whose "token" field does not match gets "error token" and the connection is closed.
 *   The token travels in clear text: it keeps other devices on the network from injecting reports, it does not
 *   hide anything from someone who can read the traffic.
 * - [localOnly]: only loopback, private IPv4 (10/8, 172.16/12, 192.168/16), link-local and IPv6 unique-local
 *   peers are served ("error not local"), because the phone's mobile-data address can be public (IPv6 in particular).
 * - a line longer than [maxLineBytes] gets "error line too long" and the connection is closed;
 * - at most [maxClients] connections at a time, one more gets "error busy";
 * - a connection that sends no line for [idleTimeoutMs] is closed, which also clears a half-open socket left by a
 *   Pi that lost power or the hotspot (the Python TcpSink notices the close and reconnects at its next event).
 * Twin of wazeomatic/tcp_listener.py.
 */
class TcpEventServer(
    private val port: Int,
    private val token: String = "",
    private val maxClients: Int = MAX_CLIENTS,
    private val maxLineBytes: Int = MAX_LINE_BYTES,
    private val idleTimeoutMs: Int = IDLE_TIMEOUT_MS,
    private val localOnly: Boolean = true,
    /** Called once when the port cannot be opened (in use, no permission), for the status line. */
    private val onError: (String) -> Unit = {},
    private val onEvent: (HazardEvent) -> String,
) {
    @Volatile private var server: ServerSocket? = null
    @Volatile private var stopped = false
    private val clients = HashMap<Socket, Thread>()  // guarded by itself; each connection's thread
    private var thread: Thread? = null
    private val listening = CountDownLatch(1)

    /** The port actually bound (useful with port 0 in tests), -1 before that or after a failure. */
    @Volatile var localPort = -1
        private set

    private val acceptedCount = AtomicInteger()
    private val rejectedCount = AtomicInteger()

    /** Lines answered "ok ..." since start. */
    val accepted: Int get() = acceptedCount.get()
    /** Lines and connections answered "error ...". */
    val rejected: Int get() = rejectedCount.get()

    fun start() {
        // the bind happens on the new thread: the caller is the main thread of the service
        thread = Thread({ acceptLoop() }, "tcp-accept").apply { isDaemon = true; start() }
    }

    /** Waits until the port is open (or failed to open); returns [localPort]. */
    fun awaitListening(timeoutMs: Long = 2000): Int {
        listening.await(timeoutMs, TimeUnit.MILLISECONDS)
        return localPort
    }

    private fun acceptLoop() {
        val ss = try {
            ServerSocket().apply {
                reuseAddress = true
                bind(InetSocketAddress(port))
            }
        } catch (e: Exception) {
            Log.e(TAG, "tcp: cannot listen on port $port", e)
            try {
                onError("could not listen on $port (${oneLine(e.message)})")
            } finally {
                listening.countDown()
            }
            return
        }
        server = ss
        localPort = ss.localPort
        listening.countDown()
        if (stopped) {
            // stop() ran while the port was being opened
            try { ss.close() } catch (_: Exception) {}
            return
        }
        Log.i(TAG, "tcp listener on port ${ss.localPort}" + if (token.isEmpty()) " (no token)" else " (token required)")
        while (!ss.isClosed) {
            val s = try {
                ss.accept()
            } catch (e: Exception) {
                if (!ss.isClosed && !stopped) Log.e(TAG, "tcp listener stopped", e)
                break
            }
            welcome(s)
        }
    }

    /** Local-only check and the client cap, then one thread for the connection. */
    private fun welcome(s: Socket) {
        val peer = s.inetAddress
        if (localOnly && !isLocalPeer(peer)) {
            Log.w(TAG, "tcp: refused ${s.remoteSocketAddress}, not a local network address")
            refuse(s, "error not local")
            return
        }
        val t = Thread({ handle(s) }, "tcp-client").apply { isDaemon = true }
        val full = synchronized(clients) {
            if (clients.size >= maxClients) true else { clients[s] = t; false }
        }
        if (full) {
            Log.w(TAG, "tcp: refused ${s.remoteSocketAddress}, already $maxClients connections")
            refuse(s, "error busy")
            return
        }
        t.start()
    }

    private fun refuse(s: Socket, reply: String) {
        rejectedCount.incrementAndGet()
        try {
            s.soTimeout = 1000
            send(s.getOutputStream(), reply)
        } catch (_: Exception) {
        } finally {
            try { s.close() } catch (_: Exception) {}
        }
    }

    private fun handle(s: Socket) {
        Log.i(TAG, "tcp client ${s.remoteSocketAddress}")
        try {
            s.soTimeout = idleTimeoutMs
            s.tcpNoDelay = true
            val lines = LineReader(BufferedInputStream(s.getInputStream()), maxLineBytes)
            val out = s.getOutputStream()
            while (!stopped) {
                val line = try {
                    lines.readLine() ?: break
                } catch (e: LineReader.TooLong) {
                    rejectedCount.incrementAndGet()
                    Log.w(TAG, "tcp: line over $maxLineBytes bytes from ${s.remoteSocketAddress}, closing")
                    send(out, "error line too long")
                    break
                }
                val text = line.trim()
                if (text.isEmpty()) continue
                val r = answer(text)
                if (r.reply.startsWith("ok")) {
                    acceptedCount.incrementAndGet()
                } else {
                    rejectedCount.incrementAndGet()
                    // the line itself is not logged: it may carry the token
                    Log.w(TAG, "tcp: ${r.reply} (${text.length} chars from ${s.remoteSocketAddress})")
                }
                send(out, r.reply)
                if (r.close) break
            }
        } catch (e: SocketTimeoutException) {
            Log.i(TAG, "tcp client ${s.remoteSocketAddress} sent nothing for ${idleTimeoutMs / 1000} s, closing")
        } catch (_: Exception) {
            // the peer went away or stop() closed the socket
        } finally {
            synchronized(clients) { clients.remove(s) }
            try { s.close() } catch (_: Exception) {}
        }
    }

    /** The reply to one line and whether the connection ends after it. */
    class Answer(val reply: String, val close: Boolean = false)

    /** Token first (an unknown sender learns nothing else), then the event itself, then [onEvent]. */
    fun answer(line: String): Answer {
        val o = try {
            JSONObject(line)
        } catch (e: Exception) {
            return Answer(if (token.isEmpty()) "error ${oneLine(e.message)}" else "error token", close = token.isNotEmpty())
        }
        if (token.isNotEmpty() && !tokenMatches(o.optString(TOKEN_FIELD, ""))) return Answer("error token", close = true)
        val ev = try {
            // positions a sender included are dropped here: none reach events.jsonl or the drive log
            HazardEvent.fromJson(line).withoutPosition()
        } catch (e: Exception) {
            return Answer("error ${oneLine(e.message)}")
        }
        return try {
            Answer("ok ${onEvent(ev)}")
        } catch (e: Exception) {
            Log.e(TAG, "tcp: event handler failed", e)
            Answer("error ${oneLine(e.message ?: "internal")}")
        }
    }

    private fun tokenMatches(given: String): Boolean =
        MessageDigest.isEqual(given.toByteArray(Charsets.UTF_8), token.toByteArray(Charsets.UTF_8))

    private fun send(out: OutputStream, reply: String) {
        try {
            out.write((reply + "\n").toByteArray(Charsets.UTF_8))
            out.flush()
        } catch (_: Exception) {
        }
    }

    /**
     * Closes the port and every connection, then waits up to [joinMs] for the connection threads, so a line that
     * was being handled is done (its outcome recorded) before the caller closes the run behind [onEvent]. A line
     * still in [onEvent] after that is logged and left to finish. Safe to call more than once and before the port
     * is open.
     */
    fun stop(joinMs: Long = STOP_JOIN_MS) {
        stopped = true
        try { server?.close() } catch (_: Exception) {}
        val open = synchronized(clients) { HashMap(clients).also { clients.clear() } }
        open.keys.forEach { try { it.close() } catch (_: Exception) {} }
        val deadline = System.nanoTime() + joinMs * 1_000_000
        try {
            thread?.join(500)
            for (t in open.values) {
                if (t === Thread.currentThread()) continue
                val left = (deadline - System.nanoTime()) / 1_000_000
                if (left <= 0) break
                t.join(left)
            }
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        val busy = open.values.count { it.isAlive && it !== Thread.currentThread() }
        if (busy > 0) Log.w(TAG, "tcp: $busy connection(s) still handling a line ${joinMs} ms after stop")
    }

    /** One line of at most [max] bytes without its line break; a last line without one counts; null at the end. */
    class LineReader(private val input: InputStream, private val max: Int) {
        class TooLong : IOException("line too long")

        private val buf = ByteArrayOutputStream()

        fun readLine(): String? {
            buf.reset()
            while (true) {
                val b = input.read()
                if (b < 0) return if (buf.size() == 0) null else text()
                if (b == '\n'.code) return text()
                if (buf.size() >= max) throw TooLong()
                buf.write(b)
            }
        }

        private fun text() = String(buf.toByteArray(), Charsets.UTF_8).trimEnd('\r')
    }

    companion object {
        private const val TAG = "Wazeomatic"
        /** The JSON field that carries the shared token (TcpSink in wazeomatic/sinks.py adds it). */
        const val TOKEN_FIELD = "token"
        /** An event line is about 300 bytes. */
        const val MAX_LINE_BYTES = 4096
        /** The Pi and a laptop, with room for a reconnect while a dead connection is still counted. */
        const val MAX_CLIENTS = 4
        const val IDLE_TIMEOUT_MS = 300_000
        /** How long [stop] waits for the connection threads (a line is admitted and broadcast in milliseconds). */
        const val STOP_JOIN_MS = 1000L
        /** The drive log's "via" for an event that came through this listener. */
        const val VIA = "tcp"

        /** Loopback, private IPv4, link-local, IPv6 unique-local (fc00::/7) or site-local. Twin of is_local_peer. */
        fun isLocalPeer(a: InetAddress?): Boolean {
            if (a == null) return false
            if (a.isLoopbackAddress || a.isSiteLocalAddress || a.isLinkLocalAddress) return true
            return a is Inet6Address && (a.address[0].toInt() and 0xFE) == 0xFC
        }

        private fun oneLine(msg: String?): String =
            (msg ?: "bad line").replace('\r', ' ').replace('\n', ' ').take(200)

        /**
         * One TCP event through the phone's ReportManager [rm] and into the loss accounting, as the phone's own
         * frames go (Pipeline.feed): what [ReportManager.admit] held back goes to [held] (the drive log, reason
         * "cooldown" or "waze"), a sent one to [send] (the Reporter: broadcast, or held back for "send_error" when it
         * returns false). Returns the word for the reply: admit's outcome, or [Admit.SEND_ERROR] when the broadcast
         * failed, so the sender sees "ok send_error". [Admit.COOLDOWN] records nothing: not a qualified hazard
         * (ReportManager.admit). Twin of admit_event in wazeomatic/tcp_listener.py.
         */
        fun admitEvent(
            rm: ReportManager,
            ev: HazardEvent,
            held: (HeldBack) -> Unit,
            send: (HazardEvent) -> Boolean,
        ): String {
            val outcome: String
            val holds: List<HeldBack>
            synchronized(rm) {
                outcome = rm.admit(ev)
                holds = rm.lastHeldBack
            }
            holds.forEach(held)
            if (outcome == Admit.SENT && !send(ev)) return Admit.SEND_ERROR
            return outcome
        }
    }
}
