package com.snyptr.translator

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.core.content.ContextCompat
import com.snyptr.translator.ui.AppId
import com.snyptr.translator.ui.HomeScreen
import com.snyptr.translator.ui.LiveScreen
import com.snyptr.translator.ui.RecState
import com.snyptr.translator.ui.SettingsScreen
import com.snyptr.translator.ui.SnyptrColors
import com.snyptr.translator.ui.SnyptrTheme
import com.snyptr.translator.ui.StorageScreen
import com.snyptr.translator.ui.TranslatorViewModel

class MainActivity : ComponentActivity() {
    private val viewModel: TranslatorViewModel by viewModels()

    private val micPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            viewModel.startRecording()
        } else {
            viewModel.showToast("MICROPHONE PERMISSION DENIED")
        }
    }

    private val folderPickerLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocumentTree()
    ) { uri ->
        if (uri != null) {
            viewModel.importModelsFolder(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            SnyptrTheme {
                val state by viewModel.state.collectAsState()

                LaunchedEffect(state.recState) {
                    if (state.recState == RecState.ACTIVE || state.recState == RecState.LOADING) {
                        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    } else {
                        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    }
                }

                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(SnyptrColors.Bg)
                        .safeDrawingPadding()
                ) {
                    SnyptrApp(
                        state = state,
                        viewModel = viewModel,
                        onStartRec = ::requestMicAndStart,
                        onPickModelsFolder = { folderPickerLauncher.launch(null) },
                        onShareFile = ::shareLogFile
                    )
                }
            }
        }
    }

    private fun requestMicAndStart() {
        val granted = ContextCompat.checkSelfPermission(
            this, Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED
        if (granted) {
            viewModel.startRecording()
        } else {
            micPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    private fun shareLogFile(fileId: Int) {
        val intent = viewModel.buildShareIntentForFile(fileId)
        if (intent != null) {
            startActivity(Intent.createChooser(intent, "Share $fileId.txt"))
        } else {
            viewModel.showToast("FILE NOT FOUND")
        }
    }
}

@Composable
private fun SnyptrApp(
    state: com.snyptr.translator.ui.UiState,
    viewModel: TranslatorViewModel,
    onStartRec: () -> Unit,
    onPickModelsFolder: () -> Unit,
    onShareFile: (Int) -> Unit
) {
    when (state.currentApp) {
        AppId.HOME -> HomeScreen(
            state = state,
            onOpenLive = { viewModel.switchApp(AppId.LIVE) },
            onOpenStorage = { viewModel.switchApp(AppId.STORAGE) },
            onOpenSettings = { viewModel.switchApp(AppId.SETTINGS) },
            onClearCache = { viewModel.clearAllCache() }
        )

        AppId.LIVE -> LiveScreen(
            state = state,
            onHome = { viewModel.switchApp(AppId.HOME) },
            onStartRec = onStartRec,
            onStopRec = { viewModel.stopRecording() },
            onTogglePause = { viewModel.togglePause() },
            onToggleMic = { viewModel.toggleMic() },
            onScrollHistory = { older -> viewModel.scrollHistory(older) },
            onJumpLive = { viewModel.jumpToLive() }
        )

        AppId.STORAGE -> StorageScreen(
            state = state,
            onHome = { viewModel.switchApp(AppId.HOME) },
            onToggleSelect = { id -> viewModel.toggleFileSelected(id) },
            onSelectAll = { viewModel.selectAllFiles() },
            onOpenFile = { id -> viewModel.openFile(id) },
            onCloseViewer = { viewModel.closeFileViewer() },
            onDeleteSelected = { viewModel.deleteSelectedFiles() },
            onDeleteViewed = { viewModel.deleteViewedFile() },
            onShareFile = onShareFile
        )

        AppId.SETTINGS -> SettingsScreen(
            state = state,
            onHome = { viewModel.switchApp(AppId.HOME) },
            onSelectTab = { tab -> viewModel.setSettingsTab(tab) },
            onPickModelsFolder = onPickModelsFolder,
            onRefreshModels = { viewModel.refreshModels() },
            onUpdateConfig = { fn -> viewModel.updatePipelineConfig(fn) },
            onRunSelfTest = { viewModel.runSelfTest() },
            onClearCache = { viewModel.clearAllCache() }
        )
    }
}
