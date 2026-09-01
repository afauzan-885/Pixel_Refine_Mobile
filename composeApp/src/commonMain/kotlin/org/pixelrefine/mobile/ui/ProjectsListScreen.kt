package org.pixelrefine.mobile.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.pixelrefine.genericui.components.Variant
import org.pixelrefine.genericui.theme.LocalGenericTheme
import org.pixelrefine.mobile.ui.components.BatchProjectCard
import org.pixelrefine.mobile.ui.components.NewProjectCard
import org.pixelrefine.mobile.ui.components.SectionHeader

@Composable
fun ProjectsListScreen(
    onBack: () -> Unit,
    onOpenProject: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val theme = LocalGenericTheme.current

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(theme.bgPrimary)
            .verticalScroll(rememberScrollState()),
    ) {
        // ── Top Bar ──
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(theme.radiusMd))
                    .clickable(onClick = onBack)
                    .padding(horizontal = 6.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Text("\u2190", fontSize = 15.sp, fontWeight = FontWeight.Bold, color = theme.textPrimary)
                Text("Back", fontSize = 12.sp, fontWeight = FontWeight.Bold, color = theme.textPrimary)
            }

            Text("Projects", fontSize = 14.sp, fontWeight = FontWeight.Bold, color = theme.textPrimary)

            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(theme.radiusMd))
                    .background(theme.primary.copy(alpha = 0.1f))
                    .padding(horizontal = 8.dp, vertical = 5.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Text("\u2197", fontSize = 12.sp, fontWeight = FontWeight.Bold, color = theme.primary)
                Text("Export", fontSize = 10.sp, fontWeight = FontWeight.Bold, color = theme.primary)
            }
        }

        // ── Recent Projects ──
        SectionHeader("RECENT PROJECT")

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 14.dp, vertical = 4.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            NewProjectCard(onClick = { onOpenProject("New") })
            BatchProjectCard("Batch 1", "FusionNet", Variant.Success, onClick = { onOpenProject("Batch 1") })
            BatchProjectCard("Batch 2", "Similarity", Variant.Info, onClick = { onOpenProject("Batch 2") })
        }

        Spacer(Modifier.height(10.dp))

        // ── Other Projects ──
        SectionHeader("OTHER PROJECT")

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 4.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            val others = listOf(
                "Batch 3" to "FusionNet",
                "Batch 4" to "FusionNet",
                "Batch 5" to "FusionNet",
                "Batch 6" to "FusionNet",
                "Batch 7" to "FusionNet",
                "Batch 8" to "FusionNet",
            )

            others.chunked(3).forEach { row ->
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    row.forEach { (name, algo) ->
                        Box(modifier = Modifier.weight(1f)) {
                            BatchProjectCard(name, algo, Variant.Success, onClick = { onOpenProject(name) })
                        }
                    }
                    repeat(3 - row.size) { Spacer(Modifier.weight(1f)) }
                }
            }
        }

        Spacer(Modifier.height(16.dp))
    }
}
