package com.snyptr.translator.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

/**
 * Exact 1:1 RGB565 tactical color palette ported from firmware/esp32p4_udp_translator/config.h.
 */
object SnyptrColors {
    val Bg = Color(0xFF070B12)
    val Black = Color(0xFF000000)
    val White = Color(0xFFFFFFFF)
    val TopBar = Color(0xFF101824)
    val Card = Color(0xFF111A28)
    val CardHi = Color(0xFF18263A)
    val History = Color(0xFF0B1017)
    val VuBg = Color(0xFF0D141F)
    val Divider = Color(0xFF223044)
    val BtnBg = Color(0xFF162234)
    val BtnAct = Color(0xFF18446C)
    val GreenBg = Color(0xFF146C43)
    val RedBg = Color(0xFF911C26)
    val AmberBg = Color(0xFF996300)
    val Cyan = Color(0xFF00D4FF)
    val Green = Color(0xFF00E676)
    val Amber = Color(0xFFFFCA28)
    val Red = Color(0xFFFF5252)
    val Blue = Color(0xFF3898FF)
    val Silver = Color(0xFF94A3B8)
    val Dim = Color(0xFF607288)
}

private val SnyptrDarkScheme = darkColorScheme(
    primary = SnyptrColors.Cyan,
    secondary = SnyptrColors.Green,
    tertiary = SnyptrColors.Amber,
    background = SnyptrColors.Bg,
    surface = SnyptrColors.Card,
    onPrimary = SnyptrColors.Black,
    onSecondary = SnyptrColors.Black,
    onBackground = SnyptrColors.White,
    onSurface = SnyptrColors.White,
    error = SnyptrColors.Red
)

@Composable
fun SnyptrTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = SnyptrDarkScheme,
        content = content
    )
}
