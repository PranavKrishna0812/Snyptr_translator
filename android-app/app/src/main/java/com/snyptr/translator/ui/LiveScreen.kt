package com.snyptr.translator.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable
fun LiveScreen(
    state: UiState,
    onHome: () -> Unit,
    onStartRec: () -> Unit,
    onStopRec: () -> Unit,
    onTogglePause: () -> Unit,
    onToggleMic: () -> Unit,
    onScrollHistory: (older: Boolean) -> Unit,
    onJumpLive: () -> Unit
) {
    if (state.recState == RecState.ACTIVE) {
        LiveFullscreenHud(
            state = state,
            onHome = onHome,
            onTogglePause = onTogglePause,
            onStopRec = onStopRec,
            onScrollHistory = onScrollHistory,
            onJumpLive = onJumpLive
        )
        return
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(SnyptrColors.Bg)
    ) {
        SnyptrTopBar(state = state, onHome = onHome)

        // Status strip
        val stripBg = when {
            state.toast.isNotEmpty() -> SnyptrColors.BtnAct
            state.recState == RecState.LOADING -> SnyptrColors.AmberBg
            else -> SnyptrColors.Card
        }
        val stripText = when {
            state.toast.isNotEmpty() -> state.toast
            state.recState == RecState.LOADING -> state.hudStatus.ifEmpty { "LOADING ON-DEVICE MODELS..." }
            state.modelStatus?.allReady == true -> "IDLE - TAP START REC (OFFLINE READY)"
            else -> "MISSING MODELS - TAP START REC OR SETTINGS"
        }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .background(stripBg)
                .padding(horizontal = 10.dp, vertical = 6.dp)
        ) {
            Text(
                text = stripText,
                color = SnyptrColors.White,
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                fontFamily = FontFamily.Monospace,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }

        // Main active translation box
        val accent = if (state.recState == RecState.LOADING) SnyptrColors.Amber else SnyptrColors.Cyan
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1.4f)
                .background(SnyptrColors.Black)
        ) {
            Box(
                modifier = Modifier
                    .width(5.dp)
                    .fillMaxHeight()
                    .background(accent)
            )
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                contentAlignment = Alignment.Center
            ) {
                if (state.activeText.isNotEmpty()) {
                    Text(
                        text = state.activeText,
                        color = SnyptrColors.White,
                        fontSize = adaptiveFontSp(state.activeText.length, fullscreen = false).sp,
                        lineHeight = (adaptiveFontSp(state.activeText.length, fullscreen = false) + 6).sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace,
                        textAlign = TextAlign.Center
                    )
                } else {
                    Text(
                        text = if (state.recState == RecState.LOADING) "WARMING UP AI..." else "TAP START REC BELOW",
                        color = SnyptrColors.Dim,
                        fontSize = 17.sp,
                        fontWeight = FontWeight.SemiBold,
                        fontFamily = FontFamily.Monospace,
                        textAlign = TextAlign.Center
                    )
                }
            }
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(2.dp)
                .background(SnyptrColors.Divider)
        )

        // History box (previous 2 sentences)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .weight(0.7f)
                .background(SnyptrColors.History)
                .padding(horizontal = 12.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.Center
        ) {
            if (state.hist0.isNotEmpty()) {
                Text(
                    text = state.hist0,
                    color = SnyptrColors.Silver,
                    fontSize = 14.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
                if (state.hist1.isNotEmpty()) {
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = state.hist1,
                        color = SnyptrColors.Dim,
                        fontSize = 13.sp,
                        fontFamily = FontFamily.Monospace,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            } else {
                Text(
                    text = "PREVIOUS TRANSLATIONS APPEAR HERE",
                    color = SnyptrColors.Dim,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace
                )
            }
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(2.dp)
                .background(SnyptrColors.Divider)
        )

        // 40-segment color-coded VU bar
        VuMeterRow(pct = state.micLevelPct, micOn = state.micEnabled)

        // Bottom action bar: START REC / MIC / EXIT
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            val isBusy = state.recState != RecState.IDLE
            TacticalButton(
                text = if (isBusy) "STOP REC" else "START REC",
                bg = if (isBusy) SnyptrColors.RedBg else SnyptrColors.GreenBg,
                fg = SnyptrColors.White,
                border = if (isBusy) SnyptrColors.Red else SnyptrColors.Green,
                modifier = Modifier.weight(2f),
                heightDp = 48,
                onClick = if (isBusy) onStopRec else onStartRec
            )
            TacticalButton(
                text = if (state.micEnabled) "MIC: ON" else "MIC: OFF",
                bg = if (state.micEnabled) SnyptrColors.BtnAct else SnyptrColors.RedBg,
                fg = SnyptrColors.White,
                border = if (state.micEnabled) SnyptrColors.Cyan else SnyptrColors.Red,
                modifier = Modifier.weight(1.25f),
                heightDp = 48,
                onClick = onToggleMic
            )
            TacticalButton(
                text = "EXIT",
                bg = SnyptrColors.BtnBg,
                fg = SnyptrColors.Silver,
                border = SnyptrColors.Divider,
                modifier = Modifier.weight(0.85f),
                heightDp = 48,
                onClick = onHome
            )
        }
    }
}

@Composable
private fun LiveFullscreenHud(
    state: UiState,
    onHome: () -> Unit,
    onTogglePause: () -> Unit,
    onStopRec: () -> Unit,
    onScrollHistory: (older: Boolean) -> Unit,
    onJumpLive: () -> Unit
) {
    val isHist = state.scrollOffset > 0 && state.recent.isNotEmpty()
    val displayText = if (isHist) {
        val idx = (state.recent.size - 1 - state.scrollOffset).coerceIn(0, state.recent.lastIndex)
        state.recent[idx]
    } else {
        state.activeText
    }
    var dragAccum by remember { mutableFloatStateOf(0f) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(SnyptrColors.Black)
    ) {
        // Compact top control strip (matches ESP32-P4 drawLiveCompactBar)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(48.dp)
                .background(SnyptrColors.TopBar)
                .padding(horizontal = 6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            TacticalButton(
                text = "<",
                bg = SnyptrColors.BtnBg,
                fg = SnyptrColors.White,
                border = SnyptrColors.Divider,
                heightDp = 36,
                fontSizeSp = 15,
                onClick = onHome
            )
            Spacer(Modifier.width(8.dp))

            Column(modifier = Modifier.weight(1f)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        modifier = Modifier
                            .size(9.dp)
                            .background(if (state.paused) SnyptrColors.Amber else SnyptrColors.Red)
                    )
                    Spacer(Modifier.width(6.dp))
                    val mm = state.recElapsedSec / 60
                    val ss = state.recElapsedSec % 60
                    val statusLabel = when {
                        isHist -> "HIST ${state.scrollOffset + 1}/${state.recent.size}"
                        state.paused -> "PAUSED #${state.currentFileId}"
                        else -> "%02d:%02d #%d %s".format(mm, ss, state.currentFileId, state.hudStatus)
                    }
                    val statusColor = when {
                        state.paused -> SnyptrColors.Amber
                        state.hudStatus.contains("SPEAK") -> SnyptrColors.Green
                        else -> SnyptrColors.Cyan
                    }
                    Text(
                        text = statusLabel,
                        color = statusColor,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                Spacer(Modifier.height(4.dp))
                // Responsive horizontal mic bar
                val pct = if (state.paused || !state.micEnabled) 0 else state.micLevelPct
                val barCol = when {
                    state.paused -> SnyptrColors.Amber
                    pct >= 80 -> SnyptrColors.Red
                    pct >= 45 -> SnyptrColors.Amber
                    else -> SnyptrColors.Green
                }
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(10.dp)
                        .background(SnyptrColors.Black)
                        .border(1.dp, SnyptrColors.Divider)
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxHeight()
                            .fillMaxWidth(fraction = (pct / 100f).coerceIn(0f, 1f))
                            .background(barCol)
                    )
                }
            }

            Spacer(Modifier.width(8.dp))
            TacticalButton(
                text = if (state.paused) "RESUME" else "PAUSE",
                bg = if (state.paused) SnyptrColors.AmberBg else SnyptrColors.BtnAct,
                fg = SnyptrColors.White,
                border = if (state.paused) SnyptrColors.Amber else SnyptrColors.Cyan,
                heightDp = 36,
                fontSizeSp = 11,
                onClick = onTogglePause
            )
            Spacer(Modifier.width(6.dp))
            TacticalButton(
                text = "STOP",
                bg = SnyptrColors.RedBg,
                fg = SnyptrColors.White,
                border = SnyptrColors.Red,
                heightDp = 36,
                fontSizeSp = 11,
                onClick = onStopRec
            )
        }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(2.dp)
                .background(SnyptrColors.Divider)
        )

        if (isHist) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(SnyptrColors.Card)
                    .padding(horizontal = 12.dp, vertical = 5.dp)
            ) {
                Text(
                    text = "RECENT ${state.scrollOffset + 1}/${state.recent.size}  (DRAG UP FOR LIVE)",
                    color = SnyptrColors.Cyan,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace
                )
            }
        }

        // Massive fullscreen translation canvas with drag-to-scroll history
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .pointerInput(state.recent.size) {
                    detectVerticalDragGestures(
                        onDragStart = { dragAccum = 0f },
                        onVerticalDrag = { _, dragAmount ->
                            dragAccum += dragAmount
                            if (dragAccum > 60f) {
                                onScrollHistory(true)
                                dragAccum = 0f
                            } else if (dragAccum < -60f) {
                                onScrollHistory(false)
                                dragAccum = 0f
                            }
                        }
                    )
                }
                .padding(horizontal = 18.dp, vertical = 12.dp),
            contentAlignment = Alignment.Center
        ) {
            if (displayText.isNotEmpty()) {
                val fSize = adaptiveFontSp(displayText.length, fullscreen = true)
                Text(
                    text = displayText,
                    color = if (isHist) SnyptrColors.Silver else SnyptrColors.White,
                    fontSize = fSize.sp,
                    lineHeight = (fSize + 8).sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace,
                    textAlign = TextAlign.Center
                )
            } else {
                Text(
                    text = if (state.paused) "PAUSED" else "LISTENING...",
                    color = if (state.paused) SnyptrColors.Amber else SnyptrColors.Dim,
                    fontSize = 24.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace
                )
            }
        }

        // Subtle footer hint / 1-tap LIVE return pill + telemetry
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            if (isHist) {
                Text(
                    text = "DRAG DOWN: OLDER | UP: NEWER",
                    color = SnyptrColors.Dim,
                    fontSize = 10.sp,
                    fontFamily = FontFamily.Monospace
                )
                TacticalButton(
                    text = "LIVE",
                    bg = SnyptrColors.GreenBg,
                    fg = SnyptrColors.White,
                    border = SnyptrColors.Green,
                    heightDp = 34,
                    fontSizeSp = 12,
                    onClick = onJumpLive
                )
            } else {
                Text(
                    text = state.lastTelemetry.take(56),
                    color = SnyptrColors.Dim,
                    fontSize = 10.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
                if (state.recent.size > 1) {
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = "v SCROLL (${state.recent.size})",
                        color = SnyptrColors.Dim,
                        fontSize = 10.sp,
                        fontFamily = FontFamily.Monospace
                    )
                }
            }
        }
    }
}

@Composable
private fun VuMeterRow(pct: Int, micOn: Boolean) {
    val totalBars = 40
    val litBars = if (micOn) ((pct / 100f) * totalBars).toInt().coerceIn(0, totalBars) else 0

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(SnyptrColors.VuBg)
            .padding(horizontal = 8.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = if (micOn) "MIC" else "MUTE",
            color = if (micOn) SnyptrColors.Cyan else SnyptrColors.Red,
            fontSize = 10.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace,
            modifier = Modifier.width(36.dp)
        )
        Row(
            modifier = Modifier
                .weight(1f)
                .height(12.dp),
            horizontalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            for (i in 0 until totalBars) {
                val color = when {
                    !micOn -> SnyptrColors.RedBg.copy(alpha = 0.45f)
                    i < litBars && i < 22 -> SnyptrColors.Green
                    i < litBars && i < 33 -> SnyptrColors.Amber
                    i < litBars -> SnyptrColors.Red
                    else -> SnyptrColors.CardHi
                }
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .background(color, RoundedCornerShape(1.dp))
                )
            }
        }
    }
}

private fun adaptiveFontSp(len: Int, fullscreen: Boolean): Int {
    return if (fullscreen) {
        when {
            len <= 24 -> 36
            len <= 55 -> 28
            len <= 110 -> 22
            else -> 18
        }
    } else {
        when {
            len <= 32 -> 24
            len <= 70 -> 19
            else -> 15
        }
    }
}
