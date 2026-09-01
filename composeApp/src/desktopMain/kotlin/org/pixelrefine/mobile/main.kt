package org.pixelrefine.mobile

import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberWindowState

fun main() = application {
    Window(
        onCloseRequest = ::exitApplication,
        title = "Pixel Refine Mobile",
        state = rememberWindowState(width = 360.dp, height = 640.dp),
    ) {
        App()
    }
}
