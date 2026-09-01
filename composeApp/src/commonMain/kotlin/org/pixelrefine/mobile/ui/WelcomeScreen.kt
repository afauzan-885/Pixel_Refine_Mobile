package org.pixelrefine.mobile.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.pixelrefine.genericui.components.Variant
import org.pixelrefine.genericui.progress_bar
import org.pixelrefine.genericui.theme.LocalGenericTheme

/**
 * Welcome / Splash Screen — tampil saat aplikasi pertama kali dijalankan.
 * Menampilkan logo PR dengan siluet gunung, progress bar animasi, lalu navigasi ke Home.
 *
 * Progress milestones:
 *   0–100% linear animation selama 5 detik, lalu onTimeout dipanggil.
 */
@Composable
fun WelcomeScreen(
    onTimeout: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val theme = LocalGenericTheme.current
    val progressAnim = remember { Animatable(0f) }

    LaunchedEffect(Unit) {
        progressAnim.animateTo(
            targetValue = 100f,
            animationSpec = tween(durationMillis = 10000, easing = LinearEasing),
        )
        onTimeout()
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(
                Brush.verticalGradient(
                    colors = listOf(
                        theme.bgPrimary,
                        theme.bgSecondary,
                    ),
                )
            ),
        contentAlignment = Alignment.Center,
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
            modifier = Modifier.padding(24.dp),
        ) {
            // 1. Logo — smaller, with subtle shadow feel
            Box(modifier = Modifier.size(160.dp)) {
                LogoCircle()
            }

            Spacer(Modifier.height(24.dp))

            // 2. Brand Name
            Text(
                text = "PIXEL REFINE",
                color = theme.textPrimary,
                fontSize = 22.sp,
                fontWeight = FontWeight.Black,
                letterSpacing = 4.sp,
            )

            Spacer(Modifier.height(6.dp))

            // 3. Subtitle
            Text(
                text = "Computational Photography Tools",
                color = theme.textMuted,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
            )

            Spacer(Modifier.height(80.dp))

            // 4. Animated Loading Bar
            Box(
                modifier = Modifier
                    .fillMaxWidth(0.7f)
                    .height(20.dp),
            ) {
                progress_bar(
                    value = progressAnim.value.toInt(),
                    max_value = 100,
                    variant = Variant.Primary,
                    show_label = false,
                    height = 8.dp,
                )
            }

            Spacer(Modifier.height(8.dp))

            Text(
                text = "Loading",
                color = theme.textMuted,
                fontSize = 12.sp,
                fontWeight = FontWeight.SemiBold,
            )
        }
    }
}

@Composable
private fun LogoCircle(modifier: Modifier = Modifier) {
    Box(
        modifier = modifier.size(190.dp),
        contentAlignment = Alignment.Center,
    ) {
        // Canvas: lingkaran + gunung + pohon
        Canvas(modifier = Modifier.fillMaxSize()) {
            val w = size.width
            val h = size.height
            val center = Offset(w / 2, h / 2)
            val radius = w * 0.46f

            // -- Background gradient lingkaran — deep teal to slate --
            drawCircle(
                brush = Brush.verticalGradient(
                    colors = listOf(
                        Color(0xFF0F2D3D),
                        Color(0xFF0D4A5C),
                        Color(0xFF0F3443),
                    ),
                ),
                radius = radius,
                center = center,
            )

            // -- Outer ring — teal accent --
            drawCircle(
                color = Color(0xFF0D9488).copy(alpha = 0.4f),
                radius = radius,
                center = center,
                style = Stroke(width = 3.5f),
            )

            // -- Gunung belakang (lebih tinggi, lebih gelap) --
            val mountainBack = Path().apply {
                moveTo(w * 0.08f, h * 0.78f)
                lineTo(w * 0.30f, h * 0.38f)
                lineTo(w * 0.42f, h * 0.52f)
                lineTo(w * 0.55f, h * 0.40f)
                lineTo(w * 0.72f, h * 0.55f)
                lineTo(w * 0.92f, h * 0.78f)
                close()
            }
            drawPath(
                path = mountainBack,
                brush = Brush.verticalGradient(
                    colors = listOf(
                        Color(0xFF1A3A4A),
                        Color(0xFF0F2530),
                    ),
                ),
            )

            // -- Puncak salju di gunung belakang --
            val snowPeak = Path().apply {
                moveTo(w * 0.42f, h * 0.52f)
                lineTo(w * 0.48f, h * 0.42f)
                lineTo(w * 0.55f, h * 0.40f)
                lineTo(w * 0.52f, h * 0.50f)
                close()
            }
            drawPath(
                path = snowPeak,
                color = Color(0xFFB0C4DE).copy(alpha = 0.35f),
            )

            // -- Gunung depan kiri --
            val mountainFrontLeft = Path().apply {
                moveTo(w * 0.0f, h * 0.85f)
                lineTo(w * 0.18f, h * 0.52f)
                lineTo(w * 0.35f, h * 0.75f)
                close()
            }
            drawPath(
                path = mountainFrontLeft,
                color = Color(0xFF0D2B3A),
            )

            // -- Gunung depan kanan --
            val mountainFrontRight = Path().apply {
                moveTo(w * 0.65f, h * 0.75f)
                lineTo(w * 0.82f, h * 0.50f)
                lineTo(w * 1.0f, h * 0.85f)
                close()
            }
            drawPath(
                path = mountainFrontRight,
                color = Color(0xFF0D2B3A),
            )

            // -- Pohon-pohon (siluet三角形 kecil di kiri & kanan) --
            fun drawTree(cx: Float, baseY: Float, treeH: Float, trunkW: Float) {
                val treePath = Path().apply {
                    moveTo(cx - trunkW / 2, baseY)
                    lineTo(cx, baseY - treeH)
                    lineTo(cx + trunkW / 2, baseY)
                    close()
                }
                drawPath(treePath, color = Color(0xFF0A1F2E))
            }

            // Pohon kiri
            drawTree(w * 0.10f, h * 0.80f, h * 0.22f, w * 0.06f)
            drawTree(w * 0.16f, h * 0.78f, h * 0.18f, w * 0.05f)
            drawTree(w * 0.22f, h * 0.82f, h * 0.14f, w * 0.04f)

            // Pohon kanan
            drawTree(w * 0.78f, h * 0.82f, h * 0.14f, w * 0.04f)
            drawTree(w * 0.84f, h * 0.78f, h * 0.20f, w * 0.05f)
            drawTree(w * 0.90f, h * 0.80f, h * 0.16f, w * 0.05f)
        }

        // "PR" text overlay — teal + warm accent
        Box(contentAlignment = Alignment.Center) {
            Text(
                text = "P",
                color = Color(0xFF5EEAD4),
                fontSize = 64.sp,
                fontWeight = FontWeight.Black,
                letterSpacing = 0.sp,
                modifier = Modifier.padding(end = 22.dp, bottom = 16.dp),
            )
        }
        Box(contentAlignment = Alignment.Center) {
            Text(
                text = "R",
                color = Color(0xFF2DD4BF),
                fontSize = 42.sp,
                fontWeight = FontWeight.Black,
                letterSpacing = 0.sp,
                modifier = Modifier.padding(start = 36.dp, bottom = 16.dp),
            )
        }
    }
}
