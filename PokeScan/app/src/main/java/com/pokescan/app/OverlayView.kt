package com.pokescan.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.max
import kotlin.math.min

/**
 * Draws the boxes and names on top of the camera preview. The preview uses FIT_CENTER and the
 * camera frame has the same aspect ratio, so we place the frame the same way here.
 */
class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    private var result: FrameResult? = null
    private val density = resources.displayMetrics.density

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f * density
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 13f * density
    }
    private val bgPaint = Paint().apply { style = Paint.Style.FILL }

    fun setResult(r: FrameResult?) {
        result = r
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val r = result ?: return
        if (r.frameW <= 0 || r.frameH <= 0) return

        val scale = min(width / r.frameW.toFloat(), height / r.frameH.toFloat())
        val ox = (width - r.frameW * scale) / 2f
        val oy = (height - r.frameH * scale) / 2f

        for (item in r.items) {
            val rect = RectF(
                ox + item.box.left * r.frameW * scale,
                oy + item.box.top * r.frameH * scale,
                ox + item.box.right * r.frameW * scale,
                oy + item.box.bottom * r.frameH * scale,
            )
            val color = if (item.known) Color.rgb(60, 220, 90) else Color.rgb(255, 170, 40)
            boxPaint.color = color
            canvas.drawRoundRect(rect, 8f * density, 8f * density, boxPaint)

            val text = if (item.label == "…") "…" else "${item.label}  ${"%.2f".format(item.sim)}"
            val pad = 4f * density
            val textW = textPaint.measureText(text)
            val textH = textPaint.textSize
            val left = max(0f, min(rect.left, width - textW - 2 * pad))
            val top = max(textH + 2 * pad, rect.top)
            bgPaint.color = Color.argb(200, Color.red(color) / 3, Color.green(color) / 3, Color.blue(color) / 3)
            canvas.drawRect(left, top - textH - 2 * pad, left + textW + 2 * pad, top, bgPaint)
            canvas.drawText(text, left + pad, top - pad - textPaint.descent(), textPaint)
        }
    }
}
