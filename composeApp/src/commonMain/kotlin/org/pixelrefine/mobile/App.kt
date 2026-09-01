package org.pixelrefine.mobile

import androidx.compose.animation.Crossfade
import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.remember
import org.pixelrefine.genericui.domain.models.BatchItem
import org.pixelrefine.genericui.domain.models.BatchStatus
import org.pixelrefine.genericui.domain.models.ImageItem
import org.pixelrefine.genericui.theme.GenericThemeProvider
import org.pixelrefine.genericui.theme.LightTheme
import org.pixelrefine.mobile.data.BatchRepository
import org.pixelrefine.mobile.data.DatabaseManager
import org.pixelrefine.mobile.state.AppScreen
import org.pixelrefine.mobile.state.NavigationState
import org.pixelrefine.mobile.ui.AppShell
import org.pixelrefine.mobile.ui.ProjectsListScreen
import org.pixelrefine.mobile.ui.WelcomeScreen
import org.pixelrefine.mobile.ui.WorkspaceScreen
import java.io.File

@Composable
fun App() {
    val navState = remember { NavigationState() }

    // Initialize database (same pattern as desktop: session-scoped temp DB)
    val dbManager = remember {
        val dbPath = System.getProperty("java.io.tmpdir") +
            File.separator + "pixel_refine_session_${ProcessHandle.current().pid()}.sqlite"
        DatabaseManager(dbPath)
    }
    val batchRepo = remember { BatchRepository(dbManager.dbPath) }

    // Load batches from database
    val sampleBatches = remember {
        mutableStateListOf<BatchItem>().apply {
            val dbBatches = batchRepo.getAllWithImages()
            if (dbBatches.isEmpty()) {
                // Seed with demo data if database is empty
                add(
                    BatchItem(
                        id = 1L, name = "Batch 1", status = BatchStatus.IDLE,
                        images = (1..13).map { idx ->
                            ImageItem(id = idx.toLong(), path = "/storage/DCIM/IMG_${idx.toString().padStart(3, '0')}.dng", isReference = idx == 1)
                        },
                    )
                )
                add(
                    BatchItem(
                        id = 2L, name = "Batch 2", status = BatchStatus.IDLE,
                        images = (1..8).map { idx ->
                            ImageItem(id = (100 + idx).toLong(), path = "/storage/DCIM/RAW_${idx.toString().padStart(3, '0')}.dng", isReference = idx == 1)
                        },
                    )
                )
                add(
                    BatchItem(
                        id = 3L, name = "Batch 3", status = BatchStatus.IDLE,
                        images = (1..19).map { idx ->
                            ImageItem(id = (200 + idx).toLong(), path = "/storage/DCIM/PHOTO_${idx.toString().padStart(3, '0')}.dng", isReference = idx == 1)
                        },
                    )
                )
            } else {
                // Load from database
                dbBatches.forEach { (batchId, batchName, images) ->
                    add(
                        BatchItem(
                            id = batchId,
                            name = batchName,
                            status = BatchStatus.IDLE,
                            images = images.map { (imgId, path, isRef) ->
                                ImageItem(id = imgId, path = path, isReference = isRef)
                            },
                        )
                    )
                }
            }
        }
    }

    GenericThemeProvider(theme = LightTheme) {
        Crossfade(targetState = navState.currentScreen) { screen ->
            when (screen) {
                AppScreen.WELCOME -> {
                    WelcomeScreen(
                        onTimeout = {
                            navState.navigateTo(AppScreen.PROJECTS_LIST)
                        }
                    )
                }
                AppScreen.PROJECTS_LIST -> {
                    AppShell {
                        ProjectsListScreen(
                            onBack = {
                                navState.navigateTo(AppScreen.WELCOME)
                            },
                            onOpenProject = {
                                navState.navigateTo(AppScreen.WORKSPACE)
                            },
                        )
                    }
                }
                AppScreen.WORKSPACE -> {
                    AppShell {
                        WorkspaceScreen(
                            batches = sampleBatches,
                            selectedBatchIndex = navState.selectedBatchIndex,
                            onSelectBatch = { navState.selectedBatchIndex = it },
                            onNewBatch = {
                                val nextNum = sampleBatches.size + 1
                                val batchId = batchRepo.create("Batch $nextNum") ?: return@WorkspaceScreen
                                sampleBatches.add(
                                    BatchItem(
                                        id = batchId,
                                        name = "Batch $nextNum",
                                        status = BatchStatus.IDLE,
                                    )
                                )
                                navState.selectedBatchIndex = sampleBatches.lastIndex
                            },
                            isProcessing = navState.isProcessing,
                            progressPercent = 87,
                            statusMessage = "Removing Noise... 87%",
                            onToggleProcessing = { navState.isProcessing = !navState.isProcessing },
                        )
                    }
                }
            }
        }
    }
}
