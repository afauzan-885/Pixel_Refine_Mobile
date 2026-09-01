package org.pixelrefine.mobile.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.pixelrefine.genericui.badge
import org.pixelrefine.genericui.components.Variant
import org.pixelrefine.genericui.theme.LocalGenericTheme

@Composable
fun BatchProjectCard(
    name: String,
    algorithm: String = "FusionNet",
    variant: Variant = Variant.Success,
    isSelected: Boolean = false,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    width: Int = 85,
    height: Int = 90,
) {
    val theme = LocalGenericTheme.current
    val borderColor = if (isSelected) theme.primary else theme.borderColor

    Column(
        modifier = modifier
            .width(width.dp)
            .height(height.dp)
            .clip(RoundedCornerShape(theme.radiusLg))
            .background(theme.bgCard)
            .border(if (isSelected) 2.dp else 1.dp, borderColor, RoundedCornerShape(theme.radiusLg))
            .clickable(onClick = onClick)
            .padding(5.dp),
        verticalArrangement = Arrangement.SpaceBetween,
    ) {
        // Top row: badge + checkbox
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.Top,
        ) {
            badge(
                text = algorithm,
                variant = variant,
                show_pulse = false,
                show_dot = false,
            )
            CheckboxIcon()
        }

        // Image placeholder
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .padding(vertical = 2.dp)
                .clip(RoundedCornerShape(theme.radiusSm))
                .background(theme.bgSecondary.copy(alpha = 0.5f))
                .border(1.dp, theme.borderColor.copy(alpha = 0.4f), RoundedCornerShape(theme.radiusSm)),
            contentAlignment = Alignment.Center,
        ) {
            Text(text = "\uD83D\uDDBC\uFE0F", fontSize = 16.sp)
        }

        // Batch name
        Text(
            text = name,
            color = theme.textPrimary,
            fontSize = 9.sp,
            fontWeight = FontWeight.Bold,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
private fun CheckboxIcon() {
    val theme = LocalGenericTheme.current

    Box(
        modifier = Modifier
            .size(14.dp)
            .clip(RoundedCornerShape(3.dp))
            .background(theme.primary.copy(alpha = 0.2f))
            .border(1.dp, theme.primary, RoundedCornerShape(3.dp)),
        contentAlignment = Alignment.Center,
    ) {
        Text(text = "\u2713", color = theme.primary, fontSize = 8.sp, fontWeight = FontWeight.Bold)
    }
}
