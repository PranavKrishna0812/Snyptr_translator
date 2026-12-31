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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable
fun StorageScreen(
    state: UiState,
    onHome: () -> Unit,
    onToggleSelect: (Int) -> Unit,
    onSelectAll: () -> Unit,
    onOpenFile: (Int) -> Unit,
    onCloseViewer: () -> Unit,
    onDeleteSelected: () -> Unit,
    onDeleteViewed: () -> Unit,
    onShareFile: (Int) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(SnyptrColors.Bg)
    ) {
        SnyptrTopBar(state = state, onHome = onHome)

        val viewingId = state.viewingFileId
        if (viewingId != null) {
            // File Viewer Mode
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(SnyptrColors.Card)
                    .padding(horizontal = 10.dp, vertical = 6.dp)
            ) {
                Text(
                    text = "FILE $viewingId.txt  |  ${state.viewingFileText.toByteArray().size} B",
                    color = SnyptrColors.Cyan,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace
                )
            }

            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .padding(8.dp)
                    .background(SnyptrColors.Black, RoundedCornerShape(3.dp))
                    .border(1.dp, SnyptrColors.Divider, RoundedCornerShape(3.dp))
                    .padding(12.dp)
                    .verticalScroll(rememberScrollState())
            ) {
                Text(
                    text = state.viewingFileText.ifEmpty { "(empty file)" },
                    color = SnyptrColors.White,
                    fontSize = 15.sp,
                    lineHeight = 22.sp,
                    fontFamily = FontFamily.Monospace
                )
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 8.dp, vertical = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                TacticalButton(
                    text = "< LIST",
                    bg = SnyptrColors.BtnBg,
                    fg = SnyptrColors.White,
                    border = SnyptrColors.Divider,
                    modifier = Modifier.weight(1f),
                    heightDp = 46,
                    onClick = onCloseViewer
                )
                TacticalButton(
                    text = "SHARE",
                    bg = SnyptrColors.BtnAct,
                    fg = SnyptrColors.Cyan,
                    border = SnyptrColors.Cyan,
                    modifier = Modifier.weight(1.2f),
                    heightDp = 46,
                    onClick = { onShareFile(viewingId) }
                )
                TacticalButton(
                    text = "DEL",
                    bg = SnyptrColors.RedBg,
                    fg = SnyptrColors.White,
                    border = SnyptrColors.Red,
                    modifier = Modifier.weight(1f),
                    heightDp = 46,
                    onClick = onDeleteViewed
                )
            }
            return@Column
        }

        // List Mode (1.txt..100.txt)
        if (state.toast.isNotEmpty()) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(SnyptrColors.BtnAct)
                    .padding(horizontal = 10.dp, vertical = 5.dp)
            ) {
                Text(
                    text = state.toast,
                    color = SnyptrColors.White,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace
                )
            }
        }

        if (state.storageFiles.isEmpty()) {
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
                contentAlignment = Alignment.Center
            ) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(
                        text = "NO TRANSLATION FILES YET",
                        color = SnyptrColors.Dim,
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace
                    )
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = "START RECORDING IN LIVE APP",
                        color = SnyptrColors.Silver,
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace
                    )
                }
            }
        } else {
            LazyColumn(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .padding(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                items(state.storageFiles, key = { it.id }) { entry ->
                    val selected = entry.id in state.selectedFileIds
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Box(
                            modifier = Modifier
                                .size(40.dp)
                                .background(
                                    if (selected) SnyptrColors.BtnAct else SnyptrColors.Card,
                                    RoundedCornerShape(3.dp)
                                )
                                .border(
                                    1.dp,
                                    if (selected) SnyptrColors.Cyan else SnyptrColors.Divider,
                                    RoundedCornerShape(3.dp)
                                )
                                .clickable { onToggleSelect(entry.id) },
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = if (selected) "X" else " ",
                                color = SnyptrColors.Cyan,
                                fontSize = 15.sp,
                                fontWeight = FontWeight.Bold,
                                fontFamily = FontFamily.Monospace
                            )
                        }
                        Spacer(Modifier.width(6.dp))
                        Column(
                            modifier = Modifier
                                .weight(1f)
                                .background(
                                    if (selected) SnyptrColors.CardHi else SnyptrColors.Card,
                                    RoundedCornerShape(3.dp)
                                )
                                .border(1.dp, SnyptrColors.Divider, RoundedCornerShape(3.dp))
                                .clickable { onOpenFile(entry.id) }
                                .padding(horizontal = 10.dp, vertical = 7.dp)
                        ) {
                            Text(
                                text = "%3d.txt   %6d B".format(entry.id, entry.sizeBytes),
                                color = SnyptrColors.Cyan,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Bold,
                                fontFamily = FontFamily.Monospace
                            )
                            Text(
                                text = entry.preview.ifEmpty { "(empty)" },
                                color = SnyptrColors.White,
                                fontSize = 12.sp,
                                fontFamily = FontFamily.Monospace,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }
            }
        }

        // Bottom Action Bar
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            TacticalButton(
                text = "SEL ALL",
                bg = SnyptrColors.BtnBg,
                fg = SnyptrColors.White,
                border = SnyptrColors.Divider,
                modifier = Modifier.weight(1f),
                heightDp = 46,
                fontSizeSp = 12,
                onClick = onSelectAll
            )
            TacticalButton(
                text = "DELETE",
                bg = SnyptrColors.RedBg,
                fg = SnyptrColors.White,
                border = SnyptrColors.Red,
                modifier = Modifier.weight(1f),
                heightDp = 46,
                fontSizeSp = 12,
                onClick = onDeleteSelected
            )
            TacticalButton(
                text = "SHARE",
                bg = SnyptrColors.BtnAct,
                fg = SnyptrColors.Cyan,
                border = SnyptrColors.Cyan,
                modifier = Modifier.weight(1f),
                heightDp = 46,
                fontSizeSp = 12,
                onClick = {
                    val firstId = state.selectedFileIds.firstOrNull()
                        ?: state.storageFiles.firstOrNull()?.id
                    if (firstId != null) onShareFile(firstId)
                }
            )
        }
    }
}
