package com.snyptr.translator.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable
fun SnyptrTopBar(
    state: UiState,
    onHome: () -> Unit
) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(48.dp)
                .background(SnyptrColors.TopBar)
                .padding(horizontal = 10.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            if (state.currentApp == AppId.HOME) {
                Text(
                    text = "SNYPTR PHONE",
                    color = SnyptrColors.Cyan,
                    fontSize = 15.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace
                )
            } else {
                TacticalButton(
                    text = "< HOME",
                    bg = SnyptrColors.BtnBg,
                    fg = SnyptrColors.White,
                    border = SnyptrColors.Divider,
                    heightDp = 34,
                    onClick = onHome
                )
            }

            Spacer(Modifier.weight(1f))

            val ready = state.modelStatus?.allReady == true
            Text(
                text = if (ready) "OFFLINE AI OK" else "MODELS NEEDED",
                color = if (ready) SnyptrColors.Green else SnyptrColors.Amber,
                fontSize = 10.sp,
                fontWeight = FontWeight.SemiBold,
                fontFamily = FontFamily.Monospace,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )

            if (state.recState != RecState.IDLE) {
                Spacer(Modifier.width(8.dp))
                val rBg = if (state.recState == RecState.ACTIVE) SnyptrColors.RedBg else SnyptrColors.AmberBg
                val rBd = if (state.recState == RecState.ACTIVE) SnyptrColors.Red else SnyptrColors.Amber
                Box(
                    modifier = Modifier
                        .background(rBg, RoundedCornerShape(3.dp))
                        .border(1.dp, rBd, RoundedCornerShape(3.dp))
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                ) {
                    Text(
                        text = if (state.recState == RecState.ACTIVE) "REC" else "LOAD",
                        color = SnyptrColors.White,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace
                    )
                }
            }

            Spacer(Modifier.width(8.dp))
            val batTxt = if (state.batteryPct >= 0) "${state.batteryPct}%" else "PWR"
            val batCol = if (state.batteryPct in 0..20) SnyptrColors.Red else SnyptrColors.Cyan
            Box(
                modifier = Modifier
                    .background(SnyptrColors.CardHi, RoundedCornerShape(3.dp))
                    .border(1.dp, SnyptrColors.Divider, RoundedCornerShape(3.dp))
                    .padding(horizontal = 10.dp, vertical = 4.dp)
            ) {
                Text(
                    text = batTxt,
                    color = batCol,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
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
    }
}

@Composable
fun HomeScreen(
    state: UiState,
    onOpenLive: () -> Unit,
    onOpenStorage: () -> Unit,
    onOpenSettings: () -> Unit,
    onClearCache: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(SnyptrColors.Bg)
    ) {
        SnyptrTopBar(state = state, onHome = {})

        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .padding(14.dp),
            verticalArrangement = Arrangement.SpaceBetween
        ) {
            // 2 expanded primary cards matching ESP32-P4 Home layout
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                val c1Border = when {
                    state.recState == RecState.ACTIVE -> SnyptrColors.Red
                    state.liveCached -> SnyptrColors.Cyan
                    else -> SnyptrColors.Divider
                }
                val c1Sub = when {
                    state.recState == RecState.ACTIVE -> "RECORDING"
                    state.recState == RecState.LOADING -> "LOADING"
                    state.liveCached -> "CACHED"
                    state.modelStatus?.allReady == true -> "READY"
                    else -> "SETUP"
                }
                LauncherCard(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxSize(),
                    accent = if (state.recState == RecState.ACTIVE) SnyptrColors.Red else SnyptrColors.Green,
                    border = c1Border,
                    title = "LIVE",
                    subtitle = "TRANSLATE",
                    badge = c1Sub,
                    badgeColor = if (state.recState == RecState.ACTIVE) SnyptrColors.Red else SnyptrColors.Green,
                    onClick = onOpenLive
                )

                val c2Border = if (state.storageCached) SnyptrColors.Cyan else SnyptrColors.Divider
                val c2Sub = "${state.storageFiles.size}/100 ${if (state.storageCached) "CACHED" else "FILES"}"
                LauncherCard(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxSize(),
                    accent = SnyptrColors.Amber,
                    border = c2Border,
                    title = "STORE",
                    subtitle = "5-MIN LOGS",
                    badge = c2Sub,
                    badgeColor = SnyptrColors.Amber,
                    onClick = onOpenStorage
                )
            }

            Spacer(Modifier.height(14.dp))

            if (state.toast.isNotEmpty()) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(SnyptrColors.BtnAct)
                        .padding(horizontal = 10.dp, vertical = 6.dp)
                ) {
                    Text(
                        text = state.toast,
                        color = SnyptrColors.White,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace
                    )
                }
                Spacer(Modifier.height(10.dp))
            }

            // Bottom bar: CLEAR CACHE + hint + compact Settings gear icon (bottom-right)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(52.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                TacticalButton(
                    text = "CLEAR CACHE",
                    bg = SnyptrColors.BtnBg,
                    fg = SnyptrColors.Amber,
                    border = SnyptrColors.Divider,
                    heightDp = 48,
                    onClick = onClearCache
                )

                Spacer(Modifier.width(12.dp))

                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "100% ON-DEVICE OFFLINE",
                        color = SnyptrColors.Dim,
                        fontSize = 10.sp,
                        fontFamily = FontFamily.Monospace,
                        maxLines = 1
                    )
                    Text(
                        text = "NO JETSON NEEDED",
                        color = SnyptrColors.Dim,
                        fontSize = 10.sp,
                        fontFamily = FontFamily.Monospace,
                        maxLines = 1
                    )
                }

                // Compact 48x48 bottom-right Settings Gear Icon (matching ESP32-P4)
                val sBorder = if (state.settingsCached) SnyptrColors.Cyan else SnyptrColors.Blue
                Box(
                    modifier = Modifier
                        .size(48.dp)
                        .background(SnyptrColors.BtnBg, RoundedCornerShape(4.dp))
                        .border(1.5.dp, sBorder, RoundedCornerShape(4.dp))
                        .clickable(onClick = onOpenSettings),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Default.Settings,
                        contentDescription = "Settings",
                        tint = SnyptrColors.Cyan,
                        modifier = Modifier.size(26.dp)
                    )
                    val dotColor = when {
                        state.modelStatus?.allReady == true -> SnyptrColors.Green
                        state.settingsCached -> SnyptrColors.Amber
                        else -> SnyptrColors.Red
                    }
                    Box(
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(5.dp)
                            .size(6.dp)
                            .background(dotColor, RoundedCornerShape(1.dp))
                    )
                }
            }
        }
    }
}

@Composable
private fun LauncherCard(
    modifier: Modifier,
    accent: Color,
    border: Color,
    title: String,
    subtitle: String,
    badge: String,
    badgeColor: Color,
    onClick: () -> Unit
) {
    Column(
        modifier = modifier
            .background(SnyptrColors.Card, RoundedCornerShape(4.dp))
            .border(1.5.dp, border, RoundedCornerShape(4.dp))
            .clickable(onClick = onClick),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(8.dp)
                .background(accent)
        )
        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .padding(14.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.SpaceEvenly
        ) {
            Text(
                text = title,
                color = SnyptrColors.White,
                fontSize = 28.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.Monospace
            )
            Text(
                text = subtitle,
                color = SnyptrColors.Silver,
                fontSize = 15.sp,
                fontWeight = FontWeight.Medium,
                fontFamily = FontFamily.Monospace
            )
            Box(
                modifier = Modifier
                    .fillMaxWidth(0.85f)
                    .background(SnyptrColors.CardHi, RoundedCornerShape(3.dp))
                    .border(1.dp, border, RoundedCornerShape(3.dp))
                    .padding(vertical = 8.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = badge,
                    color = badgeColor,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace
                )
            }
        }
    }
}

@Composable
fun TacticalButton(
    text: String,
    bg: Color,
    fg: Color,
    border: Color,
    modifier: Modifier = Modifier,
    heightDp: Int = 44,
    fontSizeSp: Int = 13,
    onClick: () -> Unit
) {
    Box(
        modifier = modifier
            .height(heightDp.dp)
            .background(bg, RoundedCornerShape(3.dp))
            .border(1.2.dp, border, RoundedCornerShape(3.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 12.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text = text,
            color = fg,
            fontSize = fontSizeSp.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace,
            maxLines = 1
        )
    }
}
