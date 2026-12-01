package com.wazeomatic.detector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class ClipsTest {
    @Test
    fun safeNames() {
        assertEquals("drive_01.mp4", Clips.safeName("drive 01.mp4"))
        assertEquals("evil.mp4", Clips.safeName("../../evil.mp4"))
        assertEquals("clip.mp4", Clips.safeName(null))
        assertEquals("clip.mp4", Clips.safeName("   "))
        assertEquals("notes.txt.mp4", Clips.safeName("notes.txt"))
        assertEquals("dash_cam_.MOV", Clips.safeName("dash:cam?.MOV"))
        assertTrue(Clips.safeName("a".repeat(400) + ".mp4").length <= 120)
    }

    @Test
    fun uniqueNames() {
        val taken = setOf("a.mp4", "a-2.mp4")
        assertEquals("b.mp4", Clips.uniqueName("b.mp4") { it in taken })
        assertEquals("a-3.mp4", Clips.uniqueName("a.mp4") { it in taken })
    }

    @Test
    fun videoNames() {
        assertTrue(Clips.isVideoName("x.MP4"))
        assertTrue(Clips.isVideoName("x.mkv"))
        assertFalse(Clips.isVideoName("x.mp4.part"))
        assertFalse(Clips.isVideoName("hazard.onnx"))
    }

    @Test
    fun formats() {
        assertEquals("512 B", Clips.formatSize(512))
        assertEquals("1.5 MB", Clips.formatSize(1536L * 1024))
        assertEquals("1:05", Clips.formatDuration(65_000))
        assertEquals("1:01:01", Clips.formatDuration(3_661_000))
    }

    @Test
    fun clipInfoOnOneOrTwoLines() {
        // the main screen's clip card: one line in portrait, the picture size on its own line in the landscape column
        val f = File.createTempFile("clip", ".mp4").apply { deleteOnExit(); writeBytes(ByteArray(512)) }
        val info = Clips.Info(19_400, 1280, 1098, null)
        assertEquals("512 B  ·  0:19  ·  1280×1098", Clips.describe(f, info))
        assertEquals("512 B  ·  0:19\n1280×1098", Clips.describe(f, info, twoLines = true))
        assertEquals("512 B", Clips.describe(f, null, twoLines = true))
    }

    @Test
    fun reportTitles() {
        assertEquals("Police", ReportFormat.title(HazardEvent("POLICE", 0.9)))
        assertEquals("Hazard › Pothole", ReportFormat.title(HazardEvent("HAZARD_ON_ROAD_POTHOLE", 0.7)))
        assertEquals("90%  ·  police vehicle", ReportFormat.detail(HazardEvent("POLICE", 0.9, label = "police_vehicle"), withTime = false))
    }

    @Test
    fun aReportReadsAsOneSentence() {
        val pothole = HazardEvent("HAZARD_ON_ROAD_POTHOLE", 0.873, label = "pothole")
        assertEquals("Hazard, Pothole", ReportFormat.spokenTitle(pothole))
        assertEquals("Police", ReportFormat.spokenTitle(HazardEvent("POLICE", 0.9)))
        val t = ReportFormat.time(pothole)
        assertEquals("Hazard, Pothole. 87%, pothole, $t. Dry run", ReportFormat.spoken(pothole, dryRun = true))
        val pi = HazardEvent("POLICE", 0.9, source = "pi", label = "police_vehicle")
        assertEquals("Police. 90%, police vehicle, from pi, ${ReportFormat.time(pi)}. Sent", ReportFormat.spoken(pi, dryRun = false))
    }

    @Test
    fun theLastReportCardReadsAsOneSentence() {
        // the main screen's card is one TalkBack stop, read like a row of the list
        assertEquals("Last report: none yet", ReportFormat.spokenLast(null))
        val pothole = HazardEvent("HAZARD_ON_ROAD_POTHOLE", 0.873, label = "pothole")
        assertEquals("Last report: Hazard, Pothole. 87%, pothole, ${ReportFormat.time(pothole)}. Dry run",
            ReportFormat.spokenLast(pothole to true))
    }

    @Test
    fun thePictureReadsItsBestBoxesFirst() {
        assertEquals("Analysed picture, nothing detected", OverlayText.describe(emptyList()))
        val box = BBox(0.5f, 0.5f, 0.1f, 0.1f)
        val dets = listOf(Detection("cone", 0.6f, box), Detection("pothole", 0.87f, box), Detection("scene_fog", 0.7f, box, "scene"),
            Detection("police_vehicle", 0.91f, box, "vehicle"), Detection("cone", 0.41f, box))
        // names only: the percentages change with every frame, and every new description is read out again
        assertEquals("Analysed picture: police vehicle, pothole, cone, cone, and 1 more", OverlayText.describe(dets))
        assertEquals("Analysed picture: pothole, fog", OverlayText.describe(dets.subList(1, 3)))
        val nextFrame = dets.map { it.copy(confidence = it.confidence * 0.97f) }
        assertEquals(OverlayText.describe(dets), OverlayText.describe(nextFrame))
    }

    @Test
    fun bundledClipsAreVideoFilesWithPlainNamesInOrder() {
        val names = arrayOf("us_police_b.mp4", "CREDITS.txt", "us_animal_a.mp4", "odd name.mp4", "notes.md")
        assertEquals(listOf("us_animal_a.mp4", "us_police_b.mp4"), Clips.bundledVideos(names))
        assertEquals(emptyList<String>(), Clips.bundledVideos(null))
    }
}
