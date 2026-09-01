package org.pixelrefine.mobile.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.pixelrefine.genericui.bottom_action_bar
import org.pixelrefine.genericui.small_dropdown
import org.pixelrefine.genericui.components.BottomNavItem
import org.pixelrefine.genericui.progress_bar
import org.pixelrefine.genericui.components.Variant
import org.pixelrefine.genericui.domain.models.BatchItem
import org.pixelrefine.genericui.theme.LocalGenericTheme
import org.pixelrefine.mobile.ui.components.BatchProjectCard
import org.pixelrefine.mobile.ui.components.ImageViewport
import org.pixelrefine.mobile.ui.components.NewProjectCard

@Composable
fun WorkspaceScreen(
    batches: List<BatchItem>,
    selectedBatchIndex: Int,
    onSelectBatch: (Int) -> Unit,
    onNewBatch: () -> Unit,
    isProcessing: Boolean,
    progressPercent: Int,
    statusMessage: String,
    onToggleProcessing: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val theme = LocalGenericTheme.current
    val alignmentOptions = listOf("Average", "Median", "MFDenoiser")
    val matchingOptions = listOf("AKAZE", "ORB", "Farneback", "OFB")
    var selectedAlignment by remember { mutableStateOf("Average") }
    var selectedMatching by remember { mutableStateOf("AKAZE") }
    val activeBatch = batches.getOrNull(selectedBatchIndex)
    val imageName = activeBatch?.images?.firstOrNull()?.filename ?: "IMG_001.dng"
    val imageCount = activeBatch?.imageCount ?: 19

    val navItems = listOf(
        BottomNavItem("Home", "\uD83C\uDFE0"),
        BottomNavItem("Denoiser", "\uD83D\uDCDA"),
        BottomNavItem("MFResolution", "\uD83D\uDCC2"),
        BottomNavItem("Action Bar", "\uD83D\uDD0D"),
    )

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(theme.bgPrimary)
            .safeDrawingPadding(),
    ) {
        // ── 1. Batch Cards Row ──
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 12.dp, vertical = 6.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            NewProjectCard(onClick = onNewBatch, width = 75, height = 80)
            batches.forEachIndexed { index, batch ->
                BatchProjectCard(
                    name = batch.name,
                    algorithm = "FusionNet",
                    variant = Variant.Success,
                    isSelected = index == selectedBatchIndex,
                    onClick = { onSelectBatch(index) },
                    width = 75,
                    height = 80,
                )
            }
        }

        // ── 2. Image Viewport ──
        ImageViewport(imageName = imageName, imageCount = imageCount)

        Spacer(Modifier.height(6.dp))

        // ── 3. Algorithm Dropdowns ──
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            small_dropdown(
                selected = selectedAlignment,
                options = alignmentOptions,
                on_select = { selectedAlignment = it },
            )
            Spacer(Modifier.weight(1f))
            small_dropdown(
                selected = selectedMatching,
                options = matchingOptions,
                on_select = { selectedMatching = it },
            )
        }

        Spacer(Modifier.height(6.dp))

        // ── 4. Progress Bar ──
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text("\uD83D\uDD27", fontSize = 12.sp)
                Box(modifier = Modifier.weight(1f)) {
                    progress_bar(
                        value = progressPercent,
                        max_value = 100,
                        variant = Variant.Primary,
                        show_label = false,
                        height = 14.dp,
                    )
                }
                Text(
                    text = "$progressPercent%",
                    color = theme.textPrimary,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                )
            }
            Text(
                text = statusMessage,
                color = theme.textMuted,
                fontSize = 9.sp,
                modifier = Modifier.padding(start = 4.dp),
            )
        }

        Spacer(Modifier.weight(1f))

        // ── 5. Bottom Action Bar (dari LibraryKotlin) ──
        bottom_action_bar(
            items = navItems,
            active_item = "Denoiser",
            primary_label = if (isProcessing) "Stop" else "Start",
            primary_running = isProcessing,
            on_nav_click = {},
            on_primary_click = onToggleProcessing,
        )
    }
}
