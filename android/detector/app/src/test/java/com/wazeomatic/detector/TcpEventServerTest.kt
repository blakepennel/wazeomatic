package com.wazeomatic.detector

import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.BufferedReader
import java.io.ByteArrayInputStream
import java.io.IOException
import java.io.InputStreamReader
import java.net.ConnectException
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.Collections

/** The listener on an ephemeral loopback port; twin of tests/test_tcp_listener.py. */
class TcpEventServerTest {
    private val servers = ArrayList<TcpEventServer>()
    private val clients = ArrayList<Socket>()
    private val got: MutableList<HazardEvent> = Collections.synchronizedList(ArrayList())

    @After
    fun tearDown() {
        clients.forEach { try { it.close() } catch (_: Exception) {} }
        servers.forEach { it.stop() }
    }

    private fun server(
        token: String = "",
        maxClients: Int = TcpEventServer.MAX_CLIENTS,
        maxLineBytes: Int = TcpEventServer.MAX_LINE_BYTES,
        idleTimeoutMs: Int = TcpEventServer.IDLE_TIMEOUT_MS,
        onError: (String) -> Unit = {},
        onEvent: (HazardEvent) -> String = { got.add(it); Admit.SENT },
    ): TcpEventServer {
        val s = TcpEventServer(0, token, maxClients, maxLineBytes, idleTimeoutMs, onError = onError, onEvent = onEvent)
        servers.add(s)
        s.start()
        assertTrue(s.awaitListening() > 0)
        return s
    }

    private inner class Client(port: Int) {
        val socket = Socket(InetAddress.getLoopbackAddress(), port).also { it.soTimeout = 3000; clients.add(it) }
        private val reader = BufferedReader(InputStreamReader(socket.getInputStream(), Charsets.UTF_8))

        fun send(line: String) {
            socket.getOutputStream().write((line + "\n").toByteArray(Charsets.UTF_8))
            socket.getOutputStream().flush()
        }

        /** The next reply, null once the server closed the connection. */
        fun reply(): String? = try { reader.readLine() } catch (_: IOException) { null }

        fun ask(line: String): String? { send(line); return reply() }
    }

    private fun event(hazard: String = "HAZARD_ON_ROAD_CONSTRUCTION", token: String? = null): String {
        val o = JSONObject(HazardEvent(hazard, 0.8, source = "pi", ts = 5.0, frameIndex = 12, label = "cone").toJson())
        if (token != null) o.put(TcpEventServer.TOKEN_FIELD, token)
        return o.toString()
    }

    @Test
    fun validLineIsParsedAndAnsweredWithTheOutcome() {
        val s = server()
        val c = Client(s.localPort)
        assertEquals("ok sent", c.ask(event()))
        assertEquals(1, got.size)
        assertEquals("HAZARD_ON_ROAD_CONSTRUCTION", got[0].hazardType)
        assertEquals("pi", got[0].source)
        assertEquals(12, got[0].frameIndex)
        assertEquals("cone", got[0].label)
        assertEquals(1, s.accepted)
        assertEquals(0, s.rejected)
    }

    @Test
    fun badLinesGetAnErrorAndTheConnectionStaysOpen() {
        val s = server()
        val c = Client(s.localPort)
        assertTrue(c.ask("not json")!!.startsWith("error "))
        val unknown = c.ask("""{"hazard_type": "UFO", "confidence": 0.9}""")!!
        assertTrue(unknown, unknown.startsWith("error ") && "UFO" in unknown)
        assertTrue(c.ask("""{"confidence": 0.9}""")!!.startsWith("error "))
        c.send("")          // a blank line gets no reply
        assertEquals("ok sent", c.ask(event()))
        assertEquals(1, got.size)
        assertEquals(3, s.rejected)
        assertEquals(1, s.accepted)
    }

    @Test
    fun crlfLineEndingsAreAccepted() {
        val s = server()
        val c = Client(s.localPort)
        c.socket.getOutputStream().write((event() + "\r\n").toByteArray())
        assertEquals("ok sent", c.reply())
    }

    @Test
    fun missingTokenIsRefusedAndTheConnectionClosed() {
        val s = server(token = "pi-secret-1")
        val c = Client(s.localPort)
        assertEquals("error token", c.ask(event()))
        assertNull(c.reply())
        assertTrue(got.isEmpty())
    }

    @Test
    fun wrongTokenIsRefusedAndTheConnectionClosed() {
        val s = server(token = "pi-secret-1")
        val c = Client(s.localPort)
        assertEquals("error token", c.ask(event(token = "pi-secret-2")))
        assertNull(c.reply())
        assertTrue(got.isEmpty())
        assertEquals(1, s.rejected)
    }

    @Test
    fun malformedLineWithATokenSetSaysOnlyToken() {
        // an unknown sender learns nothing about the format
        val s = server(token = "pi-secret-1")
        val c = Client(s.localPort)
        assertEquals("error token", c.ask("hello"))
        assertNull(c.reply())
    }

    @Test
    fun rightTokenIsAccepted() {
        val s = server(token = "pi-secret-1")
        val c = Client(s.localPort)
        assertEquals("ok sent", c.ask(event(token = "pi-secret-1")))
        assertEquals("ok sent", c.ask(event(hazard = "POLICE", token = "pi-secret-1")))
        assertEquals(listOf("HAZARD_ON_ROAD_CONSTRUCTION", "POLICE"), got.map { it.hazardType })
        // a right token does not excuse a bad event
        assertTrue(c.ask("""{"hazard_type": "UFO", "token": "pi-secret-1"}""")!!.startsWith("error unknown"))
    }

    @Test
    fun aTokenFieldIsIgnoredWhenNoTokenIsSet() {
        // an old app without a token keeps working with a sender that has one configured
        val s = server()
        val c = Client(s.localPort)
        assertEquals("ok sent", c.ask(event(token = "anything")))
    }

    @Test
    fun overlongLineIsRefusedAndTheConnectionClosed() {
        val s = server(maxLineBytes = 64)
        val c = Client(s.localPort)
        assertEquals("error line too long", c.ask("x".repeat(200)))
        assertNull(c.reply())
        assertTrue(got.isEmpty())
        // the default cap leaves room for a real event
        assertTrue(event(token = "pi-secret-1").length < TcpEventServer.MAX_LINE_BYTES / 4)
    }

    @Test
    fun oneClientTooManyIsBusyUntilASlotFrees() {
        val s = server(maxClients = 1)
        val a = Client(s.localPort)
        assertEquals("ok sent", a.ask(event()))
        val b = Client(s.localPort)
        assertEquals("error busy", b.reply())
        assertNull(b.reply())
        a.socket.close()
        // the slot frees when the server sees the close; retry for up to two seconds
        val deadline = System.currentTimeMillis() + 2000
        var reply: String? = null
        while (System.currentTimeMillis() < deadline) {
            reply = Client(s.localPort).ask(event())
            if (reply == "ok sent") break
            Thread.sleep(50)
        }
        assertEquals("ok sent", reply)
    }

    @Test
    fun severalClientsAreServedAtOnce() {
        val s = server()
        val cs = (1..3).map { Client(s.localPort) }
        cs.forEach { it.send(event()) }
        cs.forEach { assertEquals("ok sent", it.reply()) }
        assertEquals(3, got.size)
    }

    @Test
    fun idleConnectionIsClosed() {
        val s = server(idleTimeoutMs = 200)
        val c = Client(s.localPort)
        val t0 = System.currentTimeMillis()
        assertNull(c.reply())
        assertTrue(System.currentTimeMillis() - t0 < 2500)
    }

    @Test
    fun stopClosesOpenConnectionsAndThePort() {
        val s = server()
        val c = Client(s.localPort)
        assertEquals("ok sent", c.ask(event()))
        val port = s.localPort
        s.stop()
        assertNull(c.reply())
        try {
            Socket(InetAddress.getLoopbackAddress(), port).use { fail("port $port still open") }
        } catch (_: ConnectException) {
        }
        s.stop()   // twice is fine
    }

    @Test
    fun stopWaitsForALineBeingHandled() {
        // DetectorService writes the drive log's summary right after stop(): a line in the handler must be done by
        // then. Twin of test_stop_waits_for_a_line_being_handled
        val entered = java.util.concurrent.CountDownLatch(1)
        val done = java.util.concurrent.atomic.AtomicBoolean(false)
        val s = server(onEvent = { entered.countDown(); Thread.sleep(300); done.set(true); Admit.SENT })
        val c = Client(s.localPort)
        c.send(event())
        assertTrue(entered.await(3, java.util.concurrent.TimeUnit.SECONDS))
        s.stop()
        assertTrue("stop returned while the line was still being handled", done.get())
    }

    @Test
    fun stopGivesUpOnAStuckHandlerAfterItsTimeout() {
        val entered = java.util.concurrent.CountDownLatch(1)
        val release = java.util.concurrent.CountDownLatch(1)
        val s = server(onEvent = { entered.countDown(); release.await(); Admit.SENT })
        val c = Client(s.localPort)
        c.send(event())
        assertTrue(entered.await(3, java.util.concurrent.TimeUnit.SECONDS))
        val t0 = System.nanoTime()
        s.stop(joinMs = 200)
        val ms = (System.nanoTime() - t0) / 1_000_000
        release.countDown()
        assertTrue("stop took $ms ms", ms < 1500)
    }

    @Test
    fun stopBeforeStartIsSafe() {
        TcpEventServer(0) { Admit.SENT }.stop()
    }

    @Test
    fun portInUseIsReportedOnce() {
        ServerSocket(0).use { taken ->
            val errors = Collections.synchronizedList(ArrayList<String>())
            val s = TcpEventServer(taken.localPort, onError = { errors.add(it) }) { Admit.SENT }
            servers.add(s)
            s.start()
            assertEquals(-1, s.awaitListening())
            assertEquals(1, errors.size)
            assertTrue(errors[0], errors[0].startsWith("could not listen on ${taken.localPort}"))
        }
    }

    @Test
    fun handlerOutcomeAndFailureReachTheSender() {
        var outcome = Admit.HELD_BACK
        val s = server(onEvent = { if (outcome == "boom") throw IllegalStateException("detector not running") else outcome })
        val c = Client(s.localPort)
        assertEquals("ok held_back", c.ask(event()))
        outcome = Admit.COOLDOWN
        assertEquals("ok cooldown", c.ask(event()))
        outcome = "boom"
        assertEquals("error detector not running", c.ask(event()))
        assertEquals(2, s.accepted)
        assertEquals(1, s.rejected)
    }

    @Test
    fun eventsShareThePhonesReportBudget() {
        // what DetectorService does: every TCP event goes through the phone's ReportManager.admit
        var now = 1000.0
        val rm = ReportManager(ReportConfig(), "phone") { now }
        val s = server(onEvent = { ev -> synchronized(rm) { rm.admit(ev) } })
        val c = Client(s.localPort)
        assertEquals("ok sent", c.ask(event()))
        assertEquals("ok cooldown", c.ask(event()))
        assertEquals("ok held_back", c.ask(event(hazard = "POLICE")))
        assertEquals("ok held_back", c.ask(event(hazard = "POLICE")))
        assertEquals(1, rm.heldBack)
        now += 61
        assertEquals("ok sent", c.ask(event(hazard = "POLICE")))
    }

    @Test
    fun tcpEventsGoIntoTheDriveLogLikeThePhonesOwn() {
        // what DetectorService.forward does with the Reporter: held back by reason, sent as broadcast or send_error,
        // a per-type cooldown refusal not counted; qualified = broadcast + held back. Twin of
        // test_tcp_events_go_into_the_drive_log_like_the_phones_own
        var now = 1000.0
        val rm = ReportManager(ReportConfig(), "phone") { now }
        val f = java.nio.file.Files.createTempFile("drive", ".jsonl").toFile()
        val log = DriveLog(f, "tcp", dryRun = true)
        val broadcastOk = java.util.concurrent.atomic.AtomicBoolean(true)
        val via = TcpEventServer.VIA
        val s = server(onEvent = { ev ->
            TcpEventServer.admitEvent(rm, ev, { log.event(it.event, DriveTally.HELD_BACK, it.reason, waze = it.waze, via = via) }) {
                val ok = broadcastOk.get()
                log.event(it, if (ok) DriveTally.BROADCAST else DriveTally.HELD_BACK, if (ok) null else "send_error", via = via)
                ok
            }
        })
        val c = Client(s.localPort)
        assertEquals("ok sent", c.ask(event()))
        assertEquals("ok cooldown", c.ask(event()))
        assertEquals("ok held_back", c.ask(event(hazard = "POLICE")))
        assertEquals("ok held_back", c.ask(event(hazard = "POLICE")))
        now += 61
        broadcastOk.set(false)
        assertEquals("ok send_error", c.ask(event(hazard = "POLICE")))
        log.close()
        val recs = f.readLines().drop(1).map { JSONObject(it) }
        assertEquals(listOf("broadcast null HAZARD_ON_ROAD_CONSTRUCTION", "held_back cooldown POLICE", "held_back send_error POLICE"),
            recs.map { r ->
                val reason = if (r.isNull("reason")) "null" else r.getString("reason")
                "${r.getString("outcome")} $reason ${r.getJSONObject("event").getString("hazard_type")}"
            })
        assertTrue(recs.all { it.getString("via") == "tcp" && it.isNull("t") && it.getJSONObject("event").getString("source") == "pi" })
        val t = log.tally
        assertEquals(3, t.qualified); assertEquals(1, t.broadcast)
        assertEquals(mapOf("cooldown" to 1, "waze" to 0, "send_error" to 1), t.heldBackByReason)
        assertEquals(rm.heldBack, t.heldBackByReason["cooldown"])
        assertEquals("qualified 3 = broadcast 1 (dry run) + held back 2 (cooldown 1, send error 1)", t.statusText(dryRun = true))
        f.delete()
    }

    @Test
    fun aSendersPositionIsDroppedBeforeTheEventGoesOn() {
        // a line with lat / lon: the handler (DetectorService.forward: Reporter, events.jsonl, drive log) never sees
        // them. Twin of test_a_senders_position_is_dropped_before_the_event_goes_on
        val rm = ReportManager(ReportConfig(), "phone") { 1000.0 }
        val f = java.nio.file.Files.createTempFile("drive", ".jsonl").toFile()
        val log = DriveLog(f, "tcp", dryRun = true)
        val via = TcpEventServer.VIA
        val s = server(onEvent = { ev ->
            got.add(ev)
            TcpEventServer.admitEvent(rm, ev, { log.event(it.event, DriveTally.HELD_BACK, it.reason, waze = it.waze, via = via) }) {
                log.event(it, DriveTally.BROADCAST, via = via)
                true
            }
        })
        val c = Client(s.localPort)
        fun withPosition(hazard: String) = JSONObject(event(hazard)).put("lat", 12.3456).put("lon", -45.6789).toString()
        assertEquals("ok sent", c.ask(withPosition("HAZARD_ON_ROAD_CONSTRUCTION")))
        assertEquals("ok held_back", c.ask(withPosition("POLICE")))
        log.close()
        assertEquals(2, got.size)
        assertTrue(got.all { it.lat == null && it.lon == null })
        val events = f.readLines().drop(1).map { JSONObject(it).getJSONObject("event") }
        assertEquals(listOf("HAZARD_ON_ROAD_CONSTRUCTION", "POLICE"), events.map { it.getString("hazard_type") })
        assertTrue(events.all { it.isNull("lat") && it.isNull("lon") })
        assertFalse(f.readText().contains("12.34"))
        f.delete()
    }

    @Test
    fun theReportOffsetOfAPiEventReachesThePhone() {
        val s = server()
        val c = Client(s.localPort)
        val pi = HazardEvent("POLICE", 0.9, source = "pi", ts = 5.0, frameIndex = 3, label = "police_vehicle",
            sinceFirstSeenS = 1.25, speedMps = 13.4, speedSource = "gps", travelledM = 16.8)
        assertEquals("ok sent", c.ask(pi.toJson()))
        // a sender from before the report offset: the four fields are simply absent
        assertEquals("ok sent", c.ask("{\"hazard_type\":\"CRASH\",\"source\":\"pi\",\"ts\":6.0}"))
        assertEquals(2, got.size)
        assertEquals(pi, got[0])
        val old = got[1]
        assertNull(old.sinceFirstSeenS); assertNull(old.speedMps); assertNull(old.speedSource); assertNull(old.travelledM)
    }

    @Test
    fun localPeers() {
        fun local(a: String) = TcpEventServer.isLocalPeer(InetAddress.getByName(a))
        for (a in listOf("127.0.0.1", "10.1.2.3", "172.16.0.9", "172.31.255.1", "192.168.43.1", "169.254.7.7",
                "::1", "fe80::1", "fd12:3456::1", "fc00::5")) {
            assertTrue(a, local(a))
        }
        for (a in listOf("8.8.8.8", "172.32.0.1", "100.64.0.1", "2001:4860:4860::8888", "2607:f8b0::1")) {
            assertFalse(a, local(a))
        }
        assertFalse(TcpEventServer.isLocalPeer(null))
    }

    @Test
    fun lineReaderSplitsLinesAndKeepsTheLastOne() {
        val r = TcpEventServer.LineReader(ByteArrayInputStream("a\r\nbb\n\nccc".toByteArray()), 8)
        assertEquals("a", r.readLine())
        assertEquals("bb", r.readLine())
        assertEquals("", r.readLine())
        assertEquals("ccc", r.readLine())
        assertNull(r.readLine())
        val long = TcpEventServer.LineReader(ByteArrayInputStream("123456789\n".toByteArray()), 8)
        try {
            long.readLine()
            fail("no TooLong")
        } catch (_: TcpEventServer.LineReader.TooLong) {
        }
        // exactly the cap is fine
        assertEquals("12345678", TcpEventServer.LineReader(ByteArrayInputStream("12345678\n".toByteArray()), 8).readLine())
    }
}
