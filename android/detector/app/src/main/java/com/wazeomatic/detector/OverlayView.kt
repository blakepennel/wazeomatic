package com.wazeomatic.detector

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import android.util.AttributeSet
import android.util.TypedValue
import android.view.View
import java.util.Locale

/**
 * Shows the last analysed frame (fit-center) with detection boxes on top, or a message while there is none. The
 * message and its hint wrap to the view's width; TalkBack reads them, or the boxes' labels while frames show.
 */
class OverlayView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    private var frame: Bitmap? = null
    private var dets: List<Detection> = emptyList()
    var message: String = ""
        set(v) { field = v; msgLayout = null; invalidate(); describe() }
    var hint: String = ""
        set(v) { field = v; hintLayout = null; invalidate(); describe() }

    private val dp = resources.displayMetrics.density
    private fun sp(v: Float) = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v, resources.displayMetrics)
    private val box = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 2.5f * dp; isAntiAlias = true }
    private val text = Paint().apply {
        color = Color.WHITE; textSize = 14f * dp; isAntiAlias = true; typeface = Typeface.DEFAULT_BOLD
    }
    private val textBg = Paint().apply { style = Paint.Style.FILL; isAntiAlias = true }
    private val msgPaint = TextPaint().apply {
        color = Color.WHITE; textSize = sp(22f); isAntiAlias = true; typeface = Typeface.DEFAULT_BOLD
    }
    private val hintPaint = TextPaint().apply {
        color = Color.rgb(190, 201, 197); textSize = sp(16f); isAntiAlias = true
    }
    private var msgLayout: StaticLayout? = null
    private var hintLayout: StaticLayout? = null
    private var layoutWidth = 0

    init {
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_YES
        describe()
    }
    private val bmpPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val dst = RectF()
    private val tag = RectF()
    private val placed = ArrayList<RectF>()
    private val sceneBg = Paint().apply { style = Paint.Style.FILL; isAntiAlias = true; color = Color.argb(200, 30, 90, 140) }

    fun show(bmp: Bitmap, detections: List<Detection>) {
        val had = frame != null
        frame = bmp
        dets = detections
        invalidate()
        if (!had || detections.isNotEmpty() || describedBoxes) describe()
    }

    /** Back to the message (the detector stopped). */
    fun clear() {
        frame = null
        dets = emptyList()
        invalidate()
        describe()
    }

    private var describedBoxes = false

    /** What TalkBack reads: the message and hint, or the labels on the picture; set only when it changes. */
    private fun describe() {
        val d = if (frame == null) listOf(message, hint).filter { it.isNotEmpty() }.joinToString(". ")
        else OverlayText.describe(dets)
        describedBoxes = frame != null && dets.isNotEmpty()
        if (d != contentDescription?.toString()) contentDescription = d
    }

    private fun wrapped(s: String, paint: TextPaint, width: Int): StaticLayout =
        StaticLayout.Builder.obtain(s, 0, s.length, paint, width).setAlignment(Layout.Alignment.ALIGN_CENTER).build()

    private fun colorFor(d: Detection): Int = when {
        d.label.startsWith("police") -> Color.rgb(90, 150, 255)
        d.model == "hazard" -> Color.rgb(255, 160, 40)
        else -> Color.rgb(60, 210, 200)
    }

    override fun onDraw(c: Canvas) {
        c.drawColor(Color.BLACK)
        val b = frame
        if (b == null) {
            // wrapped to the width with a margin, the pair centred: a long hint no longer runs off both edges
            val w = (width - 2 * (24f * dp)).toInt().coerceAtLeast(1)
            if (w != layoutWidth) { msgLayout = null; hintLayout = null; layoutWidth = w }
            val m = if (message.isEmpty()) null else msgLayout ?: wrapped(message, msgPaint, w).also { msgLayout = it }
            val h = if (hint.isEmpty()) null else hintLayout ?: wrapped(hint, hintPaint, w).also { hintLayout = it }
            val gap = if (m != null && h != null) 8f * dp else 0f
            var y = (height - (m?.height ?: 0) - gap - (h?.height ?: 0)) / 2f
            for (l in listOfNotNull(m, h)) {
                c.save()
                c.translate((width - w) / 2f, y)
                l.draw(c)
                c.restore()
                y += l.height + gap
            }
            return
        }
        val s = minOf(width.toFloat() / b.width, height.toFloat() / b.height)
        val w = b.width * s
        val h = b.height * s
        val ox = (width - w) / 2
        val oy = (height - h) / 2
        dst.set(ox, oy, ox + w, oy + h)
        c.drawBitmap(b, null, dst, bmpPaint)
        val pad = 5f * dp
        val th = text.textSize + 2 * pad
        // scene labels (fog, traffic ...) cover the whole frame: tags in the bottom-right corner, not a box
        val (scene, boxes) = dets.partition { it.model == "scene" }
        for (d in boxes) {
            box.color = colorFor(d)
            c.drawRoundRect(ox + (d.bbox.cx - d.bbox.w / 2) * w, oy + (d.bbox.cy - d.bbox.h / 2) * h,
                ox + (d.bbox.cx + d.bbox.w / 2) * w, oy + (d.bbox.cy + d.bbox.h / 2) * h, 4f * dp, 4f * dp, box)
        }
        // labels best first, and none on top of one already drawn (a row of cones would otherwise be unreadable)
        placed.clear()
        for (d in boxes.sortedByDescending { it.confidence }) {
            val label = String.format(Locale.US, "%s %.0f%%", d.label.replace('_', ' '), d.confidence * 100)
            val tw = text.measureText(label)
            val l = (ox + (d.bbox.cx - d.bbox.w / 2) * w).coerceAtMost(ox + w - tw - 2 * pad).coerceAtLeast(ox)
            val ty = maxOf(oy + (d.bbox.cy - d.bbox.h / 2) * h, oy + th)
            tag.set(l, ty - th, l + tw + 2 * pad, ty)
            if (placed.any { RectF.intersects(it, tag) }) continue
            placed.add(RectF(tag))
            textBg.color = colorFor(d)
            c.drawRoundRect(tag, 4f * dp, 4f * dp, textBg)
            c.drawText(label, l + pad, ty - pad - text.descent() / 2, text)
        }
        var by = oy + h - 10f * dp
        for (d in scene) {
            val label = String.format(Locale.US, "%s %.0f%%", d.label.removePrefix("scene_").replace('_', ' '), d.confidence * 100)
            val tw = text.measureText(label)
            val r = ox + w - 10f * dp
            tag.set(r - tw - 2 * pad, by - th, r, by)
            c.drawRoundRect(tag, th / 2, th / 2, sceneBg)
            c.drawText(label, tag.left + pad, by - pad - text.descent() / 2, text)
            by -= th + 4f * dp
        }
    }
}

/** What TalkBack reads for the picture while frames show (OverlayView), best boxes first, the scene labels last. */
object OverlayText {
    fun label(d: Detection): String =
        String.format(Locale.US, "%s %.0f%%", d.label.removePrefix("scene_").replace('_', ' '), d.confidence * 100)

    fun describe(dets: List<Detection>, limit: Int = 4): String {
        if (dets.isEmpty()) return "Analysed picture, nothing detected"
        val (scene, boxes) = dets.partition { it.model == "scene" }
        val names = boxes.sortedByDescending { it.confidence }.map { label(it) } + scene.map { label(it) }
        val more = names.size - limit
        return "Analysed picture: " + names.take(limit).joinToString(", ") + if (more > 0) ", and $more more" else ""
    }
}
