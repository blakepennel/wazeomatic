package com.wazeomatic.detector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class RunHealthTest {
    @Test
    fun stallOnlyAfterFiveSeconds() {
        assertNull(RunHealth.stallNote(nowMs = 10_000, lastFrameMs = 9_800))
        assertNull(RunHealth.stallNote(nowMs = 10_000, lastFrameMs = 5_000))
        assertEquals("stalled 5s", RunHealth.stallNote(nowMs = 10_001, lastFrameMs = 5_000))
        assertEquals("stalled 42s", RunHealth.stallNote(nowMs = 52_500, lastFrameMs = 10_000))
    }

    @Test
    fun portraitFramesGetAWarning() {
        assertNull(RunHealth.frameWarning(1280, 720))
        assertNull(RunHealth.frameWarning(640, 640))
        assertEquals(true, RunHealth.frameWarning(720, 1280)?.startsWith("portrait frames 720x1280"))
    }

    @Test
    fun batteryNote() {
        assertEquals("battery: unrestricted", RunHealth.batteryNote(true))
        assertEquals("battery: restricted", RunHealth.batteryNote(false))
    }

    private val models = "hazard: 640 open rect 7 cls XNNPACK | coco: 416 open rect 80 cls XNNPACK | scene traffic"

    @Test
    fun theNotificationSaysWhenTheRunCannotDetect() {
        val notes = listOf(null, null, "Dark: pothole reports paused", "battery: unrestricted")
        assertEquals(RunHealth.WATCHING to "source: camera (dry run) | Dark: pothole reports paused | battery: unrestricted",
            RunHealth.notification(models, "camera", "source: camera (dry run)", notes))
        // the camera refused: the notification used to say "watching the road" over it
        assertEquals(RunHealth.NOT_DETECTING to "camera permission missing | source: camera (dry run) | battery: unrestricted",
            RunHealth.notification("$models | camera permission missing", "camera", "source: camera (dry run)", listOf(null, "battery: unrestricted")))
        assertEquals(RunHealth.NOT_DETECTING to "video error: Failed to instantiate extractor. | source: video",
            RunHealth.notification("$models | video error: Failed to instantiate extractor.", "video", "source: video", emptyList()))
        // a port that did not open stops only the TCP-only source
        val tcp = "tcp: could not listen on 8765 (in use)"
        assertEquals(RunHealth.NOT_DETECTING,
            RunHealth.notification("tcp only, listening on 8765, no token | $tcp", "tcp", "source: tcp", emptyList()).first)
        assertEquals(RunHealth.WATCHING, RunHealth.notification("$models | $tcp", "camera", "source: camera", emptyList()).first)
    }
}
