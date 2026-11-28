package com.wazeomatic.detector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.sin

class FlowTest {
    private fun scene(w: Int, h: Int, shiftX: Double, shiftY: Double, seed: Int): GreyImage {
        val r = java.util.Random(seed.toLong())
        val blobs = List(40) { doubleArrayOf(r.nextDouble() * w, r.nextDouble() * h, 3.0 + r.nextDouble() * 12, 40 + r.nextDouble() * 150) }
        val px = FloatArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            var v = 60.0 + 20 * sin((x + shiftX) * 0.07) * sin((y + shiftY) * 0.05)
            for (b in blobs) {
                val dx = x + shiftX - b[0]
                val dy = y + shiftY - b[1]
                v += b[3] * Math.exp(-(dx * dx + dy * dy) / (2 * b[2] * b[2]))
            }
            px[y * w + x] = v.coerceIn(0.0, 255.0).toFloat()
        }
        return GreyImage(w, h, px)
    }

    @Test
    fun fastLucasKanadeMatchesTheSampledOne() {
        val a = Flow.pyramid(scene(320, 180, 0.0, 0.0, 7), 4)
        val b = Flow.pyramid(scene(320, 180, 2.6, -1.3, 7), 4)
        val r = java.util.Random(3)
        var both = 0
        // points all over, edges included (those take the sampled path for the windows that stick out)
        val pts = List(300) { doubleArrayOf(r.nextDouble() * 319, r.nextDouble() * 179) } +
            listOf(doubleArrayOf(0.0, 0.0), doubleArrayOf(319.0, 179.0), doubleArrayOf(3.5, 90.25), doubleArrayOf(160.0, 1.0))
        for (win in listOf(15, 21)) for (p in pts) {
            val slow = Flow.lk(a, b, p[0], p[1], win, fast = false)
            val fast = Flow.lk(a, b, p[0], p[1], win, fast = true)
            assertEquals("lost on one path only at ${p.toList()}", slow == null, fast == null)
            if (slow != null && fast != null) {
                both++
                assertTrue("at ${p.toList()}: ${slow.toList()} vs ${fast.toList()}",
                    abs(slow[0] - fast[0]) < 1e-6 && abs(slow[1] - fast[1]) < 1e-6)
            }
        }
        assertTrue("too few tracked points ($both)", both > 300)
    }

    @Test
    fun trackOnHelperThreadsGivesTheSamePoints() {
        val a = Flow.pyramid(scene(320, 180, 0.0, 0.0, 7), 4)
        val r = java.util.Random(5)
        val pts = List(250) { doubleArrayOf(r.nextDouble() * 319, r.nextDouble() * 179) }
        // a small shift (the plain search keeps most points) and one beyond the pyramid's reach, where the lost
        // points are searched again from the guess
        for ((shift, guess) in listOf(9.0 to null, 90.0 to -86.0)) {
            val b = Flow.pyramid(scene(320, 180, shift, -2.5, 7), 4)
            val g = if (guess == null) null else pts.map { doubleArrayOf(guess, 2.5) }
            val one = Flow.track(a, b, pts, 21, guess = g, parallel = false)
            assertTrue("too few points kept at $shift px (${one.first.size})", one.first.size > 40)
            repeat(3) {
                val many = Flow.track(a, b, pts, 21, guess = g, parallel = true)
                assertEquals(one.first.map { it.toList() }, many.first.map { it.toList() })
                assertEquals(one.second.map { it.toList() }, many.second.map { it.toList() })
            }
        }
        val far = Flow.pyramid(scene(320, 180, 90.0, -2.5, 7), 4)
        assertTrue("the guess is used at 90 px", Flow.track(a, far, pts, 21, parallel = false).first.size <
            Flow.track(a, far, pts, 21, guess = pts.map { doubleArrayOf(-86.0, 2.5) }, parallel = false).first.size)
        if (Runtime.getRuntime().availableProcessors() > 1) {
            assertTrue("no helper thread ran", Thread.getAllStackTraces().keys.any { it.name == "flow" })
        }
    }

    @Test
    fun anInterruptDoesNotCutTheTrackShort() {
        val a = Flow.pyramid(scene(320, 180, 0.0, 0.0, 7), 4)
        val b = Flow.pyramid(scene(320, 180, 9.0, -2.5, 7), 4)
        val r = java.util.Random(5)
        val pts = List(250) { doubleArrayOf(r.nextDouble() * 319, r.nextDouble() * 179) }
        val one = Flow.track(a, b, pts, 21, parallel = false)
        Thread.currentThread().interrupt()
        val many = try {
            Flow.track(a, b, pts, 21, parallel = true)
        } finally {
            // the interrupt is kept for the caller (and cleared here so it does not reach the next test)
            assertTrue("the interrupt was lost", Thread.interrupted())
        }
        assertEquals(one.first.map { it.toList() }, many.first.map { it.toList() })
        assertEquals(one.second.map { it.toList() }, many.second.map { it.toList() })
    }
}
