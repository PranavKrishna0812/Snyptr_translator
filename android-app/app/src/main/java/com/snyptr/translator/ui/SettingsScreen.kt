package com.snyptr.translator.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.snyptr.translator.pipeline.TranslationPipeline

@Composable
fun SettingsScreen(
    state: UiState,
    onHome: () -> Unit,
    onSelectTab: (SettingsTab) -> Unit,
    onPickModelsFolder: () -> Unit,
    onRefreshModels: () -> Unit,
    onUpdateConfig: ((TranslationPipeline.Config) -> TranslationPipeline.Config) -> Unit,
    onRunSelfTest: () -> Unit,
    onClearCache: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(SnyptrColors.Bg)
    ) {
        SnyptrTopBar(state = state, onHome = onHome)

        // 4 Tabs: MODELS / PIPELINE / STORAGE / SYS (matching ESP32-P4 Settings)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(4.dp),
            horizontalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            listOf(
                SettingsTab.MODELS to "MODELS",
                SettingsTab.PIPELINE to "PIPE",
                SettingsTab.STORAGE to "STORE",
                SettingsTab.SYS to "SYS"
            ).forEach { (tab, label) ->
                val act = state.settingsTab == tab
                TacticalButton(
                    text = label,
                    bg = if (act) SnyptrColors.BtnAct else SnyptrColors.Card,
                    fg = if (act) SnyptrColors.Cyan else SnyptrColors.Silver,
                    border = if (act) SnyptrColors.Cyan else SnyptrColors.Divider,
                    modifier = Modifier.weight(1f),
                    heightDp = 38,
                    fontSizeSp = 12,
                    onClick = { onSelectTab(tab) }
                )
            }
        }

        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            when (state.settingsTab) {
                SettingsTab.MODELS -> ModelsTab(state, onPickModelsFolder, onRefreshModels)
                SettingsTab.PIPELINE -> PipelineTab(state, onUpdateConfig)
                SettingsTab.STORAGE -> StorageTab(state)
                SettingsTab.SYS -> SysTab(state, onRunSelfTest, onClearCache)
            }
        }
    }
}

@Composable
private fun ModelsTab(
    state: UiState,
    onPickModelsFolder: () -> Unit,
    onRefreshModels: () -> Unit
) {
    val ms = state.modelStatus
    InfoCard(
        title = "OFFLINE AI BUNDLE",
        border = if (ms?.allReady == true) SnyptrColors.Green else SnyptrColors.Amber
    ) {
        StatusRow("Silero VAD v4", ms?.vadReady == true)
        StatusRow("SenseVoice INT8", ms?.senseVoiceReady == true)
        StatusRow("Unified NLLB ONNX", ms?.nllbReady == true)
        StatusRow("NLLB KV Cache", ms?.nllbKvCacheReady == true)
        Text(
            text = "TOTAL: ${ms?.totalSizeMB ?: 0} MB",
            color = SnyptrColors.Cyan,
            fontSize = 12.sp,
            fontFamily = FontFamily.Monospace
        )
        Text(
            text = "PATH: ${ms?.rootPath ?: "-"}",
            color = SnyptrColors.Dim,
            fontSize = 10.sp,
            fontFamily = FontFamily.Monospace
        )
        if (!ms?.missingFiles.isNullOrEmpty()) {
            Text(
                text = "MISSING: ${ms!!.missingFiles.joinToString(", ")}",
                color = SnyptrColors.Amber,
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace
            )
        }
    }

    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        TacticalButton(
            text = if (state.modelBusy) "IMPORTING..." else "IMPORT FOLDER",
            bg = SnyptrColors.BtnAct,
            fg = SnyptrColors.White,
            border = SnyptrColors.Cyan,
            modifier = Modifier.weight(1.4f),
            heightDp = 46,
            onClick = { if (!state.modelBusy) onPickModelsFolder() }
        )
        TacticalButton(
            text = "REFRESH",
            bg = SnyptrColors.BtnBg,
            fg = SnyptrColors.Silver,
            border = SnyptrColors.Divider,
            modifier = Modifier.weight(1f),
            heightDp = 46,
            onClick = onRefreshModels
        )
    }

    if (state.modelMessage.isNotEmpty()) {
        Text(
            text = state.modelMessage,
            color = SnyptrColors.Cyan,
            fontSize = 11.sp,
            fontFamily = FontFamily.Monospace
        )
    }

    InfoCard(title = "HOW TO LOAD MODELS", border = SnyptrColors.Divider) {
        Text(
            text = "1. On PC run: python scripts/export_android_models.py\n" +
                "2. Connect phone USB & run with --adb-push, OR copy android_models/ to phone and tap IMPORT FOLDER.",
            color = SnyptrColors.Silver,
            fontSize = 11.sp,
            lineHeight = 16.sp,
            fontFamily = FontFamily.Monospace
        )
    }
}

@Composable
private fun PipelineTab(
    state: UiState,
    onUpdateConfig: ((TranslationPipeline.Config) -> TranslationPipeline.Config) -> Unit
) {
    val cfg = state.pipelineConfig
    InfoCard(title = "OUTPUT & LANGUAGE", border = SnyptrColors.Cyan) {
        ToggleRow(
            label = "Output Format",
            value = cfg.outMode.uppercase(),
            active = cfg.outMode == "hinglish",
            onClick = {
                onUpdateConfig { it.copy(outMode = if (it.outMode == "hinglish") "en" else "hinglish") }
            }
        )
        ToggleRow(
            label = "Input Filter",
            value = if (cfg.srcMode == "zh") "ZH/YUE ONLY" else "AUTO (ZH+EN)",
            active = cfg.srcMode == "zh",
            onClick = {
                onUpdateConfig { it.copy(srcMode = if (it.srcMode == "zh") "auto" else "zh") }
            }
        )
        ToggleRow(
            label = "Fast FFT Denoise",
            value = if (cfg.fastDenoise) "ON" else "OFF",
            active = cfg.fastDenoise,
            onClick = { onUpdateConfig { it.copy(fastDenoise = !it.fastDenoise) } }
        )
        ToggleRow(
            label = "Acoustic Gate",
            value = if (cfg.acousticGate) "ON" else "OFF",
            active = cfg.acousticGate,
            onClick = { onUpdateConfig { it.copy(acousticGate = !it.acousticGate) } }
        )
        ToggleRow(
            label = "English Pivot (ZH)",
            value = if (cfg.pivotZh) "ON (SLOWER)" else "OFF (FAST)",
            active = !cfg.pivotZh,
            onClick = { onUpdateConfig { it.copy(pivotZh = !it.pivotZh) } }
        )
    }

    InfoCard(title = "LOW-LATENCY TUNING", border = SnyptrColors.Divider) {
        ToggleRow(
            label = "Pause Cut (silence)",
            value = "%.2fs".format(cfg.silenceSec),
            active = true,
            onClick = {
                val next = when {
                    cfg.silenceSec <= 0.24f -> 0.36f
                    cfg.silenceSec <= 0.36f -> 0.50f
                    else -> 0.24f
                }
                onUpdateConfig { it.copy(silenceSec = next) }
            }
        )
        ToggleRow(
            label = "Max Chunk (rollover)",
            value = "%.1fs".format(cfg.maxUttSec),
            active = true,
            onClick = {
                val next = when {
                    cfg.maxUttSec <= 2.2f -> 3.0f
                    cfg.maxUttSec <= 3.0f -> 4.2f
                    else -> 2.2f
                }
                onUpdateConfig { it.copy(maxUttSec = next) }
            }
        )
    }
}

@Composable
private fun StorageTab(state: UiState) {
    val st = state.storageStats
    InfoCard(title = "5-MIN LOG STORAGE", border = SnyptrColors.Amber) {
        Text(
            text = "FILES: ${st?.fileCount ?: 0}/100 (no timestamps)",
            color = SnyptrColors.Cyan,
            fontSize = 13.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace
        )
        Text(
            text = "TOTAL: ${st?.totalMB ?: 0} MB  |  FREE: ${st?.freeMB ?: 0} MB",
            color = SnyptrColors.White,
            fontSize = 12.sp,
            fontFamily = FontFamily.Monospace
        )
        Text(
            text = "PATH: ${st?.path ?: "-"}",
            color = SnyptrColors.Dim,
            fontSize = 10.sp,
            fontFamily = FontFamily.Monospace
        )
    }
}

@Composable
private fun SysTab(
    state: UiState,
    onRunSelfTest: () -> Unit,
    onClearCache: () -> Unit
) {
    InfoCard(title = "SNYPTR PHONE OS v1.0", border = SnyptrColors.Blue) {
        Text(
            text = "REPLICA: Waveshare ESP32-P4 + Jetson Unified",
            color = SnyptrColors.Silver,
            fontSize = 11.sp,
            fontFamily = FontFamily.Monospace
        )
        Text(
            text = "MODEL: NLLB-200-distilled-600M (Audio LoRA)",
            color = SnyptrColors.Silver,
            fontSize = 11.sp,
            fontFamily = FontFamily.Monospace
        )
        Text(
            text = "BATTERY: ${if (state.batteryPct >= 0) "${state.batteryPct}%" else "UNKNOWN"}",
            color = SnyptrColors.Cyan,
            fontSize = 12.sp,
            fontFamily = FontFamily.Monospace
        )
    }

    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        TacticalButton(
            text = "RUN CHECK",
            bg = SnyptrColors.GreenBg,
            fg = SnyptrColors.White,
            border = SnyptrColors.Green,
            modifier = Modifier.weight(1f),
            heightDp = 46,
            onClick = onRunSelfTest
        )
        TacticalButton(
            text = "CLEAR CACHE",
            bg = SnyptrColors.BtnBg,
            fg = SnyptrColors.Amber,
            border = SnyptrColors.Divider,
            modifier = Modifier.weight(1f),
            heightDp = 46,
            onClick = onClearCache
        )
    }

    if (state.selfTestSummary.isNotEmpty()) {
        InfoCard(title = "CHECK: ${state.selfTestSummary}", border = SnyptrColors.Cyan) {
            state.selfTestLines.forEach { line ->
                val col = when {
                    line.startsWith("[PASS]") -> SnyptrColors.Green
                    line.startsWith("[FAIL]") -> SnyptrColors.Red
                    else -> SnyptrColors.Amber
                }
                Text(
                    text = line,
                    color = col,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace
                )
            }
        }
    }
}

@Composable
private fun InfoCard(
    title: String,
    border: Color,
    content: @Composable () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(SnyptrColors.Card, RoundedCornerShape(4.dp))
            .border(1.2.dp, border, RoundedCornerShape(4.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Text(
            text = title,
            color = SnyptrColors.Cyan,
            fontSize = 12.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace
        )
        content()
    }
}

@Composable
private fun StatusRow(label: String, ok: Boolean) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = label,
            color = SnyptrColors.White,
            fontSize = 12.sp,
            fontFamily = FontFamily.Monospace
        )
        Text(
            text = if (ok) "READY" else "MISSING",
            color = if (ok) SnyptrColors.Green else SnyptrColors.Amber,
            fontSize = 12.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace
        )
    }
}

@Composable
private fun ToggleRow(
    label: String,
    value: String,
    active: Boolean,
    onClick: () -> Unit
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = label,
            color = SnyptrColors.White,
            fontSize = 12.sp,
            fontFamily = FontFamily.Monospace,
            modifier = Modifier.padding(top = 8.dp)
        )
        TacticalButton(
            text = value,
            bg = if (active) SnyptrColors.BtnAct else SnyptrColors.BtnBg,
            fg = if (active) SnyptrColors.Cyan else SnyptrColors.Silver,
            border = if (active) SnyptrColors.Cyan else SnyptrColors.Divider,
            heightDp = 34,
            fontSizeSp = 11,
            onClick = onClick
        )
    }
}
