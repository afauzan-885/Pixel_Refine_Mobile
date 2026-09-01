package org.pixelrefine.mobile.state

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

enum class AppScreen {
    WELCOME,
    PROJECTS_LIST,
    WORKSPACE,
}

class NavigationState {
    var currentScreen by mutableStateOf(AppScreen.WELCOME)
    var activeBottomTab by mutableStateOf("Home")
    var selectedBatchIndex by mutableIntStateOf(0)
    var isProcessing by mutableStateOf(false)
    var progressPercent by mutableIntStateOf(0)
    var statusMessage by mutableStateOf("Ready")

    fun navigateTo(screen: AppScreen) {
        currentScreen = screen
    }
}
