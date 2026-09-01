package org.pixelrefine.mobile.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.pixelrefine.genericui.badge
import org.pixelrefine.genericui.components.Variant
import org.pixelrefine.genericui.theme.LocalGenericTheme

@Composable
fun ImageViewport(
    imageName: String = "IMG_001.dng",
    imageCount: Int = 19,
    modifier: Modifier = Modifier,
) {
    val theme = LocalGenericTheme.current

    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(220.dp)
            .padding(horizontal = 12.dp, vertical = 4.dp)
            .clip(RoundedCornerShape(theme.radiusLg))
            .background(theme.bgCard)
            .border(1.5.dp, theme.borderColor, RoundedCornerShape(theme.radiusLg)),
    ) {
        // Mountain landscape canvas
        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .clip(RoundedCornerShape(theme.radiusLg)),
        ) {
            val w = size.width
            val h = size.height

            // Sun — warm amber
            drawCircle(color = Color(0xFFF59E0B), radius = 20f, center = Offset(w * 0.52f, h * 0.35f))

            // Sun rays
            for (angle in 0 until 5) {
                val a = Math.toRadians((180.0 + angle * 30.0))
                val r1 = 26.0; val r2 = 36.0
                val cx = w * 0.52f; val cy = h * 0.35f
                drawLine(
                    color = Color(0xFFD97706),
                    start = Offset((cx + r1 * Math.cos(a)).toFloat(), (cy + r1 * Math.sin(a)).toFloat()),
                    end = Offset((cx + r2 * Math.cos(a)).toFloat(), (cy + r2 * Math.sin(a)).toFloat()),
                    strokeWidth = 2f,
                )
            }

            // Left mountain — teal tones
            val ml = Path().apply { moveTo(0f, h * 0.85f); lineTo(w * 0.35f, h * 0.30f); lineTo(w * 0.62f, h * 0.88f); close() }
            drawPath(ml, Color(0xFF0D9488).copy(alpha = 0.15f))
            drawPath(ml, Color(0xFF0F766E), style = Stroke(width = 3f))

            // Right mountain
            val mr = Path().apply { moveTo(w * 0.50f, h * 0.50f); lineTo(w * 0.78f, h * 0.36f); lineTo(w, h * 0.82f) }
            drawPath(mr, Color(0xFF0F766E), style = Stroke(width = 3f))
        }

        // Overlay: top-left image name
        Box(
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(8.dp)
                .clip(RoundedCornerShape(theme.radiusSm))
                .background(theme.bgCard.copy(alpha = 0.88f))
                .padding(horizontal = 8.dp, vertical = 3.dp),
        ) {
            Text(text = imageName, color = theme.textPrimary, fontWeight = FontWeight.Bold, fontSize = 10.sp)
        }

        // Overlay: top-right image count
        Box(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(8.dp),
        ) {
            badge(
                text = "\uD83D\uDDBC\uFE0F $imageCount Images",
                variant = Variant.Primary,
                show_pulse = false,
                show_dot = true,
            )
        }
    }
}
