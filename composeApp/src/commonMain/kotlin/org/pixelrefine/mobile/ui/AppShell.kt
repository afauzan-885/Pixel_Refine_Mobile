package org.pixelrefine.mobile.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import org.pixelrefine.genericui.theme.LocalGenericTheme

/**
 * SPA Container — bungkus konten utama.
 * Setiap screen content tinggal ditaruh di dalam content lambda.
 */
@Composable
fun AppShell(
    modifier: Modifier = Modifier,
    content: @Composable () -> Unit,
) {
    val theme = LocalGenericTheme.current

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(theme.bgPrimary)
            .safeDrawingPadding(),
    ) {
        content()
    }
}
