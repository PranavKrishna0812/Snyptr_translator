#pragma once

#include <Arduino.h>
#include <math.h>
#include <string.h>

#include "config.h"
#include "display_st7796.h"
#include "ui_keyboard.h"

// ============================================================
// 3-App Touchscreen OS Renderer & Touch Dispatcher (Core 0)
// Views: APP_HOME, APP_LIVE, APP_STORAGE, APP_SETTINGS
// Exit Gesture: Swipe UP from bottom edge OR tap < HOME / EXIT
// ============================================================
namespace UiApps {

static inline void switchApp(AppId next) {
  if (gCurrentApp == next) return;
  gCurrentApp = next;
  if (next == APP_LIVE)     gLive.cached = true;
  if (next == APP_STORAGE)  { gStorage.cached = true; gStorage.dirtyList = true; }
  if (next == APP_SETTINGS) gSettings.cached = true;
  uiDirtyFull = true;
  if (next == APP_STORAGE) sendSysCmd(CMD_SD_REFRESH_LIST);
}

static inline bool isLiveFullscreen() {
  return (gCurrentApp == APP_LIVE && gLive.recState == REC_ACTIVE && !gKb.active);
}

static inline void clearAllCache() {
  // Clears cached RAM views ONLY — never deletes SD files or saved Wi-Fi!
  bool keepRec = (gLive.recState != REC_IDLE);
  if (!keepRec) {
    gLive.activeText[0] = '\0';
    gLive.hist[0][0] = '\0';
    gLive.hist[1][0] = '\0';
    memset(gLive.recent, 0, sizeof(gLive.recent));
    gLive.recentCount = 0;
    gLive.scrollOffset = 0;
    gLive.paused = false;
    gLive.hudStatus[0] = '\0';
    gLive.cached = false;
  }
  gLive.toast[0] = '\0';

  memset(gStorage.selected, 0, sizeof(gStorage.selected));
  gStorage.scrollIdx = 0;
  gStorage.viewingFile = false;
  gStorage.viewBuf[0] = '\0';
  gStorage.cached = false;
  gStorage.dirtyList = true;

  gSettings.scanCount = 0;
  gSettings.scanScroll = 0;
  gSettings.showSavedList = false;
  gSettings.cached = false;

  gKb.active = false;
  uiDirtyFull = true;
  Serial.println("[UI] App cache cleared (SD & saved Wi-Fi preserved)");
}

// ---------------- Top Status Bar (y=0..34) ----------------
static inline void drawTopBar(St7796Display &d) {
  d.fillRect(0, 0, HUD_W, 34, COL_TOPBAR);
  d.fillRect(0, 34, HUD_W, 2, COL_DIVIDER);

  if (gCurrentApp == APP_HOME) {
    d.drawText(10, 10, "SNYPTR P4", 2, COL_CYAN, COL_TOPBAR, 10);
  } else {
    d.drawButton(4, 4, 80, 26, "< HOME", 2, COL_BTN_BG, COL_WHITE, COL_DIVIDER);
  }

  // Wi-Fi status
  uint16_t wfCol = apModeActive ? COL_AMBER : (staConnected ? COL_GREEN : COL_SILVER);
  d.drawText(130, 11, wifiStatusText, 1, wfCol, COL_TOPBAR, 24);

  // BLE badge
  if (bleEnabled) {
    uint16_t bBg = bleConnected ? COL_BTN_ACT : COL_CARD_HI;
    d.drawButton(284, 5, 44, 24, "BT", 1, bBg, bleConnected ? COL_CYAN : COL_SILVER, bleConnected ? COL_CYAN : COL_DIVIDER);
  }

  // Active Recording badge (visible even on Home / other apps)
  if (gLive.recState != REC_IDLE) {
    uint16_t rBg = (gLive.recState == REC_ACTIVE) ? COL_RED_BG : COL_AMBER_BG;
    const char *rTxt = (gLive.recState == REC_ACTIVE) ? "REC" : "WAIT";
    d.drawButton(334, 5, 62, 24, rTxt, 2, rBg, COL_WHITE, (gLive.recState == REC_ACTIVE) ? COL_RED : COL_AMBER);
  }

  // Battery / USB badge
  char batBuf[10];
  int bp = uiBatPct;
  if (bp >= 0) snprintf(batBuf, sizeof(batBuf), "%d%%", bp);
  else snprintf(batBuf, sizeof(batBuf), "USB");
  uint16_t batCol = (bp >= 0 && bp <= 20) ? COL_RED : COL_CYAN;
  d.drawButton(404, 5, 70, 24, batBuf, 2, COL_CARD_HI, batCol, COL_DIVIDER);
}

// ---------------- Compact Settings Gear Icon (8-tooth pixel gear) ----------------
static inline void drawSettingsGearIcon(St7796Display &d, int16_t cx, int16_t cy, uint16_t fg, uint16_t bg) {
  // Cardinal teeth
  d.fillRect(cx - 3, cy - 13, 6, 4, fg);
  d.fillRect(cx - 3, cy + 9,  6, 4, fg);
  d.fillRect(cx - 13, cy - 3, 4, 6, fg);
  d.fillRect(cx + 9,  cy - 3, 4, 6, fg);
  // Diagonal teeth
  d.fillRect(cx - 10, cy - 10, 4, 4, fg);
  d.fillRect(cx + 6,  cy - 10, 4, 4, fg);
  d.fillRect(cx - 10, cy + 6,  4, 4, fg);
  d.fillRect(cx + 6,  cy + 6,  4, 4, fg);
  // Outer ring body (rounded octagon)
  d.fillRect(cx - 8, cy - 10, 16, 20, fg);
  d.fillRect(cx - 10, cy - 8, 20, 16, fg);
  // Inner center hole
  d.fillRect(cx - 4, cy - 5, 8, 10, bg);
  d.fillRect(cx - 5, cy - 4, 10, 8, bg);
}

// ---------------- Home Launcher (APP_HOME) ----------------
static inline void drawHome(St7796Display &d) {
  d.fillRect(0, 36, HUD_W, HUD_H - 36, COL_BG);

  // Card 1: LIVE TRANSLATE (expanded primary card)
  uint16_t c1Border = (gLive.recState == REC_ACTIVE) ? COL_RED : (gLive.cached ? COL_CYAN : COL_DIVIDER);
  d.fillRect(14, 50, 220, 184, COL_CARD);
  d.drawRectOutline(14, 50, 220, 184, c1Border);
  d.fillRect(14, 50, 220, 8, (gLive.recState == REC_ACTIVE) ? COL_RED : COL_GREEN);
  d.drawTextCentered(14, 78, 220, 32, "LIVE", 3, COL_WHITE, COL_CARD);
  d.drawTextCentered(14, 118, 220, 24, "TRANSLATE", 2, COL_SILVER, COL_CARD);
  const char *c1Sub = (gLive.recState == REC_ACTIVE) ? "RECORDING" :
                      (gLive.recState == REC_WAIT_JETSON) ? "WAIT JETSON" :
                      (gLive.cached ? "CACHED" : "READY");
  d.drawButton(38, 188, 172, 30, c1Sub, 1, COL_CARD_HI, (gLive.recState == REC_ACTIVE) ? COL_RED : COL_GREEN, c1Border);

  // Card 2: STORAGE (1..100 files, expanded primary card)
  uint16_t c2Border = gStorage.cached ? COL_CYAN : COL_DIVIDER;
  d.fillRect(246, 50, 220, 184, COL_CARD);
  d.drawRectOutline(246, 50, 220, 184, c2Border);
  d.fillRect(246, 50, 220, 8, COL_AMBER);
  d.drawTextCentered(246, 78, 220, 32, "STORE", 3, COL_WHITE, COL_CARD);
  d.drawTextCentered(246, 118, 220, 24, "5-MIN LOGS", 2, COL_SILVER, COL_CARD);
  char c2Sub[22];
  if (!sdMounted) snprintf(c2Sub, sizeof(c2Sub), "NO SD CARD");
  else snprintf(c2Sub, sizeof(c2Sub), "%d/100 %s", gStorage.fileCount, gStorage.cached ? "CACHED" : "FILES");
  d.drawButton(270, 188, 172, 30, c2Sub, 1, COL_CARD_HI, sdMounted ? COL_AMBER : COL_RED, c2Border);

  // Bottom bar: CLEAR CACHE + gesture hint + compact Settings gear icon (bottom-right)
  d.drawButton(14, 252, 156, 44, "CLEAR CACHE", 2, COL_BTN_BG, COL_AMBER, COL_DIVIDER);
  d.drawText(184, 260, "SWIPE UP FROM BOTTOM", 1, COL_DIM, COL_BG);
  d.drawText(184, 276, "IN ANY APP TO EXIT", 1, COL_DIM, COL_BG);

  uint16_t sBorder = gSettings.cached ? COL_CYAN : COL_BLUE;
  d.fillRect(422, 252, 44, 44, COL_BTN_BG);
  d.drawRectOutline(422, 252, 44, 44, sBorder);
  drawSettingsGearIcon(d, 444, 274, COL_CYAN, COL_BTN_BG);
  if (apModeActive || staConnected || bleEnabled) {
    d.fillRect(458, 256, 5, 5, COL_GREEN);
  } else if (gSettings.cached) {
    d.fillRect(458, 256, 5, 5, COL_AMBER);
  }

  d.drawHomePill();
}

// ---------------- App 1: Live Translation ----------------
static inline void drawLiveVuBar(St7796Display &d, int32_t peak, bool micOn, bool force = false) {
  static int32_t lastBars = -1;
  static bool lastMic = true;
  const int32_t totalBars = 40;
  int32_t bars = 0;
  if (micOn) {
    float norm = min(1.0f, sqrtf((float)peak / 18000.0f));
    bars = (int32_t)(norm * totalBars);
  }
  if (!force && bars == lastBars && micOn == lastMic) return;
  lastBars = bars;
  lastMic = micOn;

  d.fillRect(0, 242, HUD_W, 16, COL_VU_BG);
  d.drawText(6, 246, micOn ? "MIC" : "MUTE", 1, micOn ? COL_CYAN : COL_RED, COL_VU_BG);
  for (int32_t i = 0; i < totalBars; i++) {
    uint16_t col = rgb565(28, 38, 52);
    if (!micOn) col = rgb565(75, 22, 26);
    else if (i < bars) col = (i < 22) ? COL_GREEN : (i < 33 ? COL_AMBER : COL_RED);
    d.fillRect(50 + i * 10, 245, 8, 10, col);
  }
}

static inline void drawLiveStatusStrip(St7796Display &d) {
  // Status strip (y=36..58) — repainted independently for 1s clock & toast updates
  uint16_t stripBg = COL_CARD;
  char stripTxt[48];
  bool showToast = (gLive.toast[0] && millis() < gLive.toastUntilMs);
  if (showToast) {
    stripBg = COL_BTN_ACT;
    strncpy(stripTxt, gLive.toast, sizeof(stripTxt) - 1);
    stripTxt[sizeof(stripTxt) - 1] = '\0';
  } else if (gLive.recState == REC_WAIT_JETSON) {
    stripBg = COL_AMBER_BG;
    if (!staConnected) {
      snprintf(stripTxt, sizeof(stripTxt), "JOINING WIFI %s...", JETSON_SSID);
    } else {
      snprintf(stripTxt, sizeof(stripTxt), "LINKING JETSON (%s:%u)...", JETSON_IP_STR, (unsigned)UDP_PORT);
    }
  } else if (gLive.recState == REC_ACTIVE) {
    stripBg = COL_GREEN_BG;
    uint32_t elSec = (millis() - gLive.recChunkStartMs) / 1000UL;
    if (sdMounted && gLive.currentFileId > 0) {
      snprintf(stripTxt, sizeof(stripTxt), "REC %02lu:%02lu -> %u.txt (%luB) | %s",
               (unsigned long)(elSec / 60), (unsigned long)(elSec % 60),
               gLive.currentFileId, (unsigned long)gLive.savedBytesThisFile,
               gLive.hudStatus[0] ? gLive.hudStatus : "LIVE");
    } else {
      snprintf(stripTxt, sizeof(stripTxt), "REC %02lu:%02lu (NO SD) | %s",
               (unsigned long)(elSec / 60), (unsigned long)(elSec % 60),
               gLive.hudStatus[0] ? gLive.hudStatus : "LIVE");
    }
  } else {
    snprintf(stripTxt, sizeof(stripTxt), "IDLE - TAP START REC TO LINK JETSON");
  }
  d.fillRect(0, 36, HUD_W, 22, stripBg);
  d.drawText(8, 43, stripTxt, 1, COL_WHITE, stripBg, 76);
}

// Compact 30px top control strip for fullscreen Jetson live translation
static inline void drawLiveCompactMicBar(St7796Display &d, bool force = false) {
  static uint8_t lastPct = 255;
  static bool lastPaused = false;
  uint8_t micPct = 0;
  if (!gLive.paused && gLive.micEnabled) {
    float norm = min(1.0f, sqrtf((float)liveMicPeak / 12000.0f));
    micPct = (uint8_t)(norm * 100.0f);
  }
  if (!force && micPct == lastPct && gLive.paused == lastPaused) return;
  lastPct = micPct;
  lastPaused = gLive.paused;
  uint16_t fillCol = gLive.paused ? COL_AMBER : (micPct >= 80 ? COL_RED : (micPct >= 45 ? COL_AMBER : COL_GREEN));
  d.drawProgressBar(46, 16, 176, 10, micPct, fillCol, COL_BLACK, COL_DIVIDER);
}

static inline void drawLiveCompactBar(St7796Display &d) {
  d.fillRect(0, 0, HUD_W, 30, COL_TOPBAR);
  d.fillRect(0, 30, HUD_W, 2, COL_DIVIDER);

  // [<] Home exit button
  d.drawButton(2, 2, 40, 26, "<", 2, COL_BTN_BG, COL_WHITE, COL_DIVIDER);

  // Solid REC indicator dot (red when live, amber when paused)
  d.fillRect(46, 5, 8, 8, gLive.paused ? COL_AMBER : COL_RED);

  // Compact timer + live HUD status (SPEAKING / LISTENING / HIST)
  char st[36];
  uint16_t stCol = COL_CYAN;
  if (gLive.scrollOffset > 0 && gLive.recentCount > 0) {
    snprintf(st, sizeof(st), "HIST %d/%d", gLive.scrollOffset + 1, gLive.recentCount);
    stCol = COL_CYAN;
  } else if (gLive.paused) {
    if (sdMounted && gLive.currentFileId > 0) {
      snprintf(st, sizeof(st), "PAUSED #%u", gLive.currentFileId);
    } else {
      snprintf(st, sizeof(st), "PAUSED");
    }
    stCol = COL_AMBER;
  } else {
    uint32_t elSec = (millis() - gLive.recChunkStartMs) / 1000UL;
    const bool isSpk = (gLive.hudStatus[0] && strstr(gLive.hudStatus, "SPEAK") != nullptr);
    const char *stTag = isSpk ? "SPEAKING" : (gLive.hudStatus[0] ? gLive.hudStatus : "LISTENING");
    if (sdMounted && gLive.currentFileId > 0) {
      snprintf(st, sizeof(st), "%02lu:%02lu #%u %.14s",
               (unsigned long)(elSec / 60), (unsigned long)(elSec % 60), gLive.currentFileId, stTag);
    } else {
      snprintf(st, sizeof(st), "%02lu:%02lu %.18s",
               (unsigned long)(elSec / 60), (unsigned long)(elSec % 60), stTag);
    }
    stCol = isSpk ? COL_GREEN : COL_CYAN;
  }
  d.drawText(58, 4, st, 1, stCol, COL_TOPBAR, 27);

  // Prominent responsive live mic level bar under status text
  drawLiveCompactMicBar(d, true);

  // [PAUSE] / [RESUME] button
  d.drawButton(230, 2, 120, 26, gLive.paused ? "RESUME" : "PAUSE", 2,
               gLive.paused ? COL_AMBER_BG : COL_BTN_ACT, COL_WHITE,
               gLive.paused ? COL_AMBER : COL_CYAN);

  // [STOP] button
  d.drawButton(354, 2, 122, 26, "STOP", 2, COL_RED_BG, COL_WHITE, COL_RED);
}

static inline void drawLiveFullscreenBody(St7796Display &d) {
  // Full dedicated translation canvas: y=32..310 (480x278)
  d.fillRect(0, 32, HUD_W, 279, COL_BLACK);

  const bool isHist = (gLive.scrollOffset > 0 && gLive.recentCount > 0);
  const char *displayTxt = gLive.activeText;
  if (isHist) {
    int idx = gLive.recentCount - 1 - gLive.scrollOffset;
    if (idx < 0) idx = 0;
    if (idx >= gLive.recentCount) idx = gLive.recentCount - 1;
    displayTxt = gLive.recent[idx];

    // Subtle history header strip
    char hdr[48];
    snprintf(hdr, sizeof(hdr), "RECENT %d/%d  (SCROLL UP FOR LIVE)",
             gLive.scrollOffset + 1, gLive.recentCount);
    d.fillRect(0, 32, HUD_W, 22, COL_CARD);
    d.drawText(10, 39, hdr, 1, COL_CYAN, COL_CARD, 60);
  }

  const int16_t topY = isHist ? 58 : 38;
  const int16_t botY = isHist ? 270 : 292;
  const int16_t boxH = botY - topY;

  if (displayTxt && displayTxt[0]) {
    char lines[12][48];
    bool drawn = false;

    if (!isHist) {
      int n4 = St7796Display::wrapText(displayTxt, 19, lines, 8);
      if (n4 <= 7) {
        int lineH = 36;
        int sy = topY + max(4, (boxH - n4 * lineH) / 2);
        for (int i = 0; i < n4; i++) {
          d.drawText(12, sy + i * lineH, lines[i], 4, COL_WHITE, COL_BLACK, 19);
        }
        drawn = true;
      }
    }

    if (!drawn) {
      int n3 = St7796Display::wrapText(displayTxt, 25, lines, 10);
      if (n3 <= (isHist ? 7 : 9)) {
        int lineH = 27;
        int sy = topY + max(4, (boxH - n3 * lineH) / 2);
        for (int i = 0; i < n3; i++) {
          d.drawText(14, sy + i * lineH, lines[i], 3, isHist ? COL_SILVER : COL_WHITE, COL_BLACK, 25);
        }
        drawn = true;
      }
    }

    if (!drawn) {
      int n2 = St7796Display::wrapText(displayTxt, 38, lines, 12);
      int maxL = isHist ? 10 : 12;
      if (n2 > maxL) n2 = maxL;
      int lineH = 20;
      int sy = topY + max(4, (boxH - n2 * lineH) / 2);
      for (int i = 0; i < n2; i++) {
        d.drawText(12, sy + i * lineH, lines[i], 2, isHist ? COL_SILVER : COL_WHITE, COL_BLACK, 38);
      }
    }
  } else {
    const char *ph = gLive.paused ? "PAUSED" : "LISTENING...";
    d.drawTextCentered(10, topY, 460, boxH, ph, 3, gLive.paused ? COL_AMBER : COL_DIM, COL_BLACK);
  }

  // Subtle bottom cue / 1-tap [LIVE] return pill
  if (isHist) {
    d.drawButton(388, 274, 86, 32, "LIVE", 2, COL_GREEN_BG, COL_WHITE, COL_GREEN);
    d.drawText(10, 286, "DRAG DOWN: OLDER | UP: NEWER", 1, COL_DIM, COL_BLACK);
  } else if (gLive.recentCount > 1) {
    char hint[24];
    snprintf(hint, sizeof(hint), "v SCROLL (%d)", gLive.recentCount);
    d.drawText(384, 296, hint, 1, COL_DIM, COL_BLACK);
  }

  d.drawHomePill();
}

static inline void drawLive(St7796Display &d) {
  if (gLive.recState == REC_ACTIVE) {
    drawLiveCompactBar(d);
    drawLiveFullscreenBody(d);
    return;
  }

  d.fillRect(0, 36, HUD_W, 206, COL_BG);
  d.fillRect(0, 258, HUD_W, 62, COL_BG);

  drawLiveStatusStrip(d);

  // Main active translation box (y=60..172)
  uint16_t accent = (gLive.recState == REC_ACTIVE) ? COL_GREEN :
                    (gLive.recState == REC_WAIT_JETSON ? COL_AMBER : COL_CYAN);
  d.fillRect(0, 60, HUD_W, 112, COL_BLACK);
  d.fillRect(0, 60, 5, 112, accent);
  d.fillRect(0, 172, HUD_W, 2, COL_DIVIDER);

  if (gLive.activeText[0]) {
    char lines[6][48];
    int n3 = St7796Display::wrapText(gLive.activeText, 25, lines, 5);
    if (n3 <= 4) {
      int lineH = 25;
      int sy = 60 + max(6, (112 - n3 * lineH) / 2);
      for (int i = 0; i < n3; i++) {
        d.drawText(14, sy + i * lineH, lines[i], 3, COL_WHITE, COL_BLACK, 25);
      }
    } else {
      int n2 = St7796Display::wrapText(gLive.activeText, 38, lines, 5);
      int lineH = 19;
      int sy = 60 + max(6, (112 - n2 * lineH) / 2);
      for (int i = 0; i < n2; i++) {
        d.drawText(12, sy + i * lineH, lines[i], 2, COL_WHITE, COL_BLACK, 38);
      }
    }
  } else {
    const char *ph = (gLive.recState == REC_WAIT_JETSON) ?
                     (staConnected ? "LINKING TO JETSON..." : "JOINING JETSON WIFI...") :
                     (gLive.recState == REC_ACTIVE ? "LISTENING..." : "TAP START REC BELOW");
    d.drawTextCentered(10, 60, 460, 112, ph, 2, COL_DIM, COL_BLACK);
  }

  // History box (y=174..240)
  d.fillRect(0, 174, HUD_W, 66, COL_HISTORY);
  d.fillRect(0, 240, HUD_W, 2, COL_DIVIDER);
  char hlines[4][48];
  int hy = 179;
  if (gLive.hist[0][0]) {
    int n0 = St7796Display::wrapText(gLive.hist[0], 38, hlines, 2);
    for (int i = 0; i < n0 && hy + 15 <= 238; i++) {
      d.drawText(10, hy, hlines[i], 2, COL_SILVER, COL_HISTORY, 38);
      hy += 17;
    }
    if (gLive.hist[1][0] && hy + 15 <= 238) {
      int n1 = St7796Display::wrapText(gLive.hist[1], 38, hlines, 1);
      for (int i = 0; i < n1 && hy + 15 <= 238; i++) {
        d.drawText(10, hy, hlines[i], 2, COL_DIM, COL_HISTORY, 38);
        hy += 17;
      }
    }
  } else {
    d.drawText(12, 202, "PREVIOUS TRANSLATIONS APPEAR HERE", 1, COL_DIM, COL_HISTORY);
  }

  // Live VU Bar
  drawLiveVuBar(d, liveMicPeak, gLive.micEnabled, true);

  // Action buttons (y=262..306)
  bool isRec = (gLive.recState != REC_IDLE);
  d.drawButton(6, 262, 228, 44, isRec ? "STOP REC" : "START REC", 2,
               isRec ? COL_RED_BG : COL_GREEN_BG, COL_WHITE, isRec ? COL_RED : COL_GREEN);
  d.drawButton(240, 262, 138, 44, gLive.micEnabled ? "MIC: ON" : "MIC: OFF", 2,
               gLive.micEnabled ? COL_BTN_ACT : COL_RED_BG, COL_WHITE, gLive.micEnabled ? COL_CYAN : COL_RED);
  d.drawButton(384, 262, 90, 44, "EXIT", 2, COL_BTN_BG, COL_SILVER, COL_DIVIDER);
  d.drawHomePill();
}

// ---------------- App 2: Storage (1..100 Files) ----------------
static inline void drawStorage(St7796Display &d) {
  d.fillRect(0, 36, HUD_W, HUD_H - 36, COL_BG);

  if (!sdMounted) {
    d.drawTextCentered(0, 80, HUD_W, 30, "NO SD CARD DETECTED", 2, COL_RED, COL_BG);
    d.drawTextCentered(0, 120, HUD_W, 20, "INSERT FAT32 MICROSD & TAP REMOUNT", 1, COL_SILVER, COL_BG);
    d.drawButton(140, 165, 200, 44, "REMOUNT SD", 2, COL_BTN_ACT, COL_WHITE, COL_CYAN);
    d.drawHomePill();
    return;
  }

  if (gStorage.viewingFile) {
    char hdr[48];
    uint32_t pages = (gStorage.viewFileSize > 0) ? ((gStorage.viewFileSize + 319) / 320) : 1;
    snprintf(hdr, sizeof(hdr), "FILE %u.txt | %luB | P%d/%lu",
             gStorage.viewFileId, (unsigned long)gStorage.viewFileSize,
             gStorage.viewPage + 1, (unsigned long)pages);
    d.fillRect(0, 36, HUD_W, 22, COL_CARD);
    d.drawText(10, 43, hdr, 1, COL_CYAN, COL_CARD, 70);

    d.fillRect(6, 62, 468, 194, COL_BLACK);
    d.drawRectOutline(6, 62, 468, 194, COL_DIVIDER);
    char lines[12][48];
    int nl = St7796Display::wrapText(gStorage.viewBuf, 37, lines, 10);
    for (int i = 0; i < nl; i++) {
      d.drawText(14, 70 + i * 18, lines[i], 2, COL_WHITE, COL_BLACK, 37);
    }

    d.drawButton(4, 262, 90, 44, "< LIST", 2, COL_BTN_BG, COL_WHITE, COL_DIVIDER);
    d.drawButton(98, 262, 86, 44, "PREV", 2, COL_BTN_BG, COL_SILVER, COL_DIVIDER);
    d.drawButton(188, 262, 86, 44, "NEXT", 2, COL_BTN_BG, COL_SILVER, COL_DIVIDER);
    d.drawButton(278, 262, 106, 44, "BT SEND", 2, COL_BTN_ACT, COL_CYAN, COL_CYAN);
    d.drawButton(388, 262, 88, 44, "DEL", 2, COL_RED_BG, COL_WHITE, COL_RED);
    d.drawHomePill();
    return;
  }

  // List mode: 6 visible rows
  const int visRows = 6;
  if (gStorage.fileCount == 0) {
    d.drawTextCentered(0, 100, HUD_W, 30, "NO TRANSLATION FILES YET", 2, COL_DIM, COL_BG);
    d.drawTextCentered(0, 138, HUD_W, 20, "START RECORDING IN LIVE APP", 1, COL_SILVER, COL_BG);
  } else {
    for (int r = 0; r < visRows; r++) {
      int idx = gStorage.scrollIdx + r;
      if (idx >= gStorage.fileCount) break;
      int16_t ry = 40 + r * 36;
      const StorageFileEntry &e = gStorage.files[idx];
      bool sel = gStorage.selected[idx];

      // Checkbox
      d.drawButton(4, ry + 2, 40, 31, sel ? "X" : " ", 2,
                   sel ? COL_BTN_ACT : COL_CARD, sel ? COL_CYAN : COL_DIM, sel ? COL_CYAN : COL_DIVIDER);

      // Row body
      uint16_t rowBg = sel ? COL_CARD_HI : COL_CARD;
      d.fillRect(48, ry + 2, 428, 31, rowBg);
      d.drawRectOutline(48, ry + 2, 428, 31, COL_DIVIDER);

      char line[60];
      snprintf(line, sizeof(line), "%3u.txt  %6luB  %s",
               e.id, (unsigned long)e.size, e.preview[0] ? e.preview : "(empty)");
      d.drawText(56, ry + 13, line, 1, COL_WHITE, rowBg, 68);
    }
  }

  // Action bar
  d.drawButton(4, 262, 90, 44, "SEL ALL", 1, COL_BTN_BG, COL_WHITE, COL_DIVIDER);
  d.drawButton(98, 262, 90, 44, "DELETE", 2, COL_RED_BG, COL_WHITE, COL_RED);
  d.drawButton(192, 262, 106, 44, "BT SEND", 2, COL_BTN_ACT, COL_CYAN, COL_CYAN);
  d.drawButton(302, 262, 84, 44, "UP", 2, COL_BTN_BG, COL_SILVER, COL_DIVIDER);
  d.drawButton(390, 262, 86, 44, "DN", 2, COL_BTN_BG, COL_SILVER, COL_DIVIDER);
  d.drawHomePill();
}

// ---------------- App 3: Settings (WIFI / BT / SD / SYS) ----------------
static inline void drawSettings(St7796Display &d) {
  d.fillRect(0, 36, HUD_W, HUD_H - 36, COL_BG);

  // 4 Top Tabs (y=36..68)
  const char *tabs[4] = {"WIFI", "BT", "SD", "SYS"};
  for (int i = 0; i < 4; i++) {
    bool act = ((int)gSettings.tab == i);
    d.drawButton(2 + i * 119, 36, 117, 32, tabs[i], 2,
                 act ? COL_BTN_ACT : COL_CARD, act ? COL_CYAN : COL_SILVER, act ? COL_CYAN : COL_DIVIDER);
  }

  if (gSettings.tab == TAB_WIFI) {
    char st[64];
    if (apModeActive) {
      snprintf(st, sizeof(st), "LOCKED IN JETSON AP MODE (%s)", AP_SSID);
    } else if (staConnected) {
      snprintf(st, sizeof(st), "CONNECTED: %s (%s)", activeWifiSsid, staIpStr);
    } else {
      snprintf(st, sizeof(st), "DISCONNECTED | SAVED: %d/%d", savedWifiCount, MAX_SAVED_WIFI);
    }
    d.drawText(8, 75, st, 1, apModeActive ? COL_AMBER : (staConnected ? COL_GREEN : COL_SILVER), COL_BG, 76);

    d.drawButton(6, 94, 122, 32, gSettings.scanning ? "SCANNING..." : "SCAN WIFI", 1,
                 COL_BTN_ACT, COL_WHITE, COL_CYAN);
    d.drawButton(132, 94, 124, 32, gSettings.showSavedList ? "SCANNED" : "SAVED", 1,
                 COL_BTN_BG, COL_AMBER, COL_DIVIDER);
    d.drawButton(260, 94, 108, 32, "DISC", 1,
                 COL_BTN_BG, COL_SILVER, COL_DIVIDER);
    d.drawButton(372, 94, 48, 32, "<", 2,
                 COL_BTN_BG, COL_WHITE, COL_DIVIDER);
    d.drawButton(424, 94, 50, 32, ">", 2,
                 COL_BTN_BG, COL_WHITE, COL_DIVIDER);

    const int vis = 5;
    if (gSettings.showSavedList) {
      if (savedWifiCount == 0) {
        d.drawTextCentered(0, 160, HUD_W, 30, "NO SAVED NETWORKS", 2, COL_DIM, COL_BG);
      } else {
        for (int r = 0; r < vis; r++) {
          int idx = gSettings.scanScroll + r;
          if (idx >= savedWifiCount) break;
          int16_t ry = 132 + r * 35;
          bool isAct = (strcmp(savedWifiList[idx].ssid, activeWifiSsid) == 0);
          d.fillRect(6, ry, 422, 31, isAct ? COL_CARD_HI : COL_CARD);
          d.drawRectOutline(6, ry, 422, 31, isAct ? COL_GREEN : COL_DIVIDER);
          char rowTxt[52];
          snprintf(rowTxt, sizeof(rowTxt), "%s %s", isAct ? "*" : " ", savedWifiList[idx].ssid);
          d.drawText(14, ry + 11, rowTxt, 1, isAct ? COL_GREEN : COL_WHITE, isAct ? COL_CARD_HI : COL_CARD, 60);
          d.drawButton(432, ry, 42, 31, "X", 2, COL_RED_BG, COL_WHITE, COL_RED);
        }
      }
    } else {
      if (gSettings.scanCount == 0) {
        d.drawTextCentered(0, 160, HUD_W, 30, gSettings.scanning ? "SCANNING..." : "TAP SCAN WIFI", 2, COL_DIM, COL_BG);
      } else {
        for (int r = 0; r < vis; r++) {
          int idx = gSettings.scanScroll + r;
          if (idx >= gSettings.scanCount) break;
          int16_t ry = 132 + r * 35;
          const WifiScanEntry &e = gSettings.scanList[idx];
          d.fillRect(6, ry, 468, 31, COL_CARD);
          d.drawRectOutline(6, ry, 468, 31, e.saved ? COL_GREEN : COL_DIVIDER);
          char rowTxt[64];
          snprintf(rowTxt, sizeof(rowTxt), "%-26.26s  %4ddBm  %s",
                   e.ssid, (int)e.rssi, e.saved ? "[SAVED]" : (e.open ? "[OPEN]" : "[LOCK]"));
          d.drawText(14, ry + 11, rowTxt, 1, e.saved ? COL_GREEN : COL_WHITE, COL_CARD, 70);
        }
      }
    }
  } else if (gSettings.tab == TAB_BT) {
    d.drawButton(40, 86, 400, 54, bleEnabled ? "STOP BLUETOOTH" : "START BLUETOOTH", 2,
                 bleEnabled ? COL_RED_BG : COL_GREEN_BG, COL_WHITE, bleEnabled ? COL_RED : COL_GREEN);

    d.fillRect(20, 152, 440, 72, COL_CARD);
    d.drawRectOutline(20, 152, 440, 72, COL_DIVIDER);
    char l1[48], l2[48];
    snprintf(l1, sizeof(l1), "DEVICE: %s (BLE 5.0)", BLE_DEVICE_NAME);
    snprintf(l2, sizeof(l2), "STATUS: %s", bleConnected ? "PEER CONNECTED" : (bleEnabled ? "ADVERTISING" : "STOPPED"));
    d.drawText(34, 168, l1, 2, COL_CYAN, COL_CARD, 34);
    d.drawText(34, 194, l2, 2, bleConnected ? COL_GREEN : COL_SILVER, COL_CARD, 34);

    d.drawText(20, 236, bleXferLabel, 2, COL_AMBER, COL_BG, 34);
    d.drawProgressBar(20, 264, 440, 24, bleXferPct, COL_CYAN, COL_CARD, COL_DIVIDER);
  } else if (gSettings.tab == TAB_SD) {
    d.fillRect(20, 84, 440, 128, COL_CARD);
    d.drawRectOutline(20, 84, 440, 128, sdMounted ? COL_GREEN : COL_RED);
    if (sdMounted) {
      char l1[48], l2[48], l3[48];
      snprintf(l1, sizeof(l1), "TYPE: %s   FILES: %d/100", sdCardType, gStorage.fileCount);
      snprintf(l2, sizeof(l2), "TOTAL: %llu MB   USED: %llu MB", (unsigned long long)sdTotalMB, (unsigned long long)sdUsedMB);
      snprintf(l3, sizeof(l3), "FREE SPACE: %llu MB", (unsigned long long)sdFreeMB);
      d.drawText(34, 98, l1, 2, COL_CYAN, COL_CARD, 34);
      d.drawText(34, 126, l2, 1, COL_SILVER, COL_CARD, 60);
      d.drawText(34, 148, l3, 2, COL_GREEN, COL_CARD, 34);
      uint8_t usedPct = (sdTotalMB > 0) ? (uint8_t)((sdUsedMB * 100ULL) / sdTotalMB) : 0;
      d.drawProgressBar(34, 178, 412, 22, usedPct, COL_AMBER, COL_BLACK, COL_DIVIDER);
    } else {
      d.drawTextCentered(20, 120, 440, 30, "NO MICROSD MOUNTED", 2, COL_RED, COL_CARD);
    }
    d.drawButton(110, 234, 260, 48, "REMOUNT SD CARD", 2, COL_BTN_ACT, COL_WHITE, COL_CYAN);
  } else {
    // TAB_SYS
    char brtLbl[16];
    snprintf(brtLbl, sizeof(brtLbl), "BRT: %u%%", BRT_STEPS[gBrtIdx]);
    d.drawButton(14, 82, 220, 46, "CLEAR CACHE", 2, COL_BTN_BG, COL_AMBER, COL_DIVIDER);
    d.drawButton(246, 82, 220, 46, gFlipped ? "ROTATE: 180" : "ROTATE: 0", 2, COL_BTN_BG, COL_WHITE, COL_DIVIDER);
    d.drawButton(14, 138, 220, 46, brtLbl, 2, COL_BTN_BG, COL_CYAN, COL_DIVIDER);
    d.drawButton(246, 138, 220, 46, "RUN CHECK", 2, COL_BTN_ACT, COL_WHITE, COL_CYAN);

    d.fillRect(14, 192, 452, 110, COL_CARD);
    d.drawRectOutline(14, 192, 452, 110, COL_DIVIDER);
    char d1[64], d2[64], d3[64], d4[64];
    snprintf(d1, sizeof(d1), "MCU: ESP32-P4 rev%d | PSRAM: %luMB | FLASH: %luMB",
             (int)ESP.getChipRevision(),
             (unsigned long)(ESP.getPsramSize() / (1024UL * 1024UL)),
             (unsigned long)(ESP.getFlashChipSize() / (1024UL * 1024UL)));
    snprintf(d2, sizeof(d2), "ES8311: %s | AXP2101: %s | OV5647: 0x%04X",
             gEs8311Ready ? "OK" : "ERR", gAxpReady ? "OK" : "NONE", gOv5647Id);
    snprintf(d3, sizeof(d3), "TOUCH: %s | UDP SEQ: %lu | MIC: %ld",
             gTouchName, (unsigned long)gUdpSeq, (long)liveMicPeak);
    if (gSelfTestSummary[0]) snprintf(d4, sizeof(d4), "CHECK: %s", gSelfTestSummary);
    else snprintf(d4, sizeof(d4), "TAP RUN CHECK FOR HARDWARE TEST");
    d.drawText(24, 202, d1, 1, COL_SILVER, COL_CARD, 70);
    d.drawText(24, 224, d2, 1, COL_SILVER, COL_CARD, 70);
    d.drawText(24, 246, d3, 1, COL_CYAN, COL_CARD, 70);
    d.drawText(24, 268, d4, 1, gSelfTestSummary[0] ? COL_GREEN : COL_AMBER, COL_CARD, 70);
  }

  d.drawHomePill();
}

static inline void handleScroll(bool scrollDown) {
  if (!isLiveFullscreen() || gLive.recentCount <= 1) return;
  if (scrollDown) {
    if (gLive.scrollOffset + 1 < gLive.recentCount) {
      gLive.scrollOffset++;
      uiDirtyLiveStrip = true;
      uiDirtyBody = true;
    }
  } else {
    if (gLive.scrollOffset > 0) {
      gLive.scrollOffset--;
      uiDirtyLiveStrip = true;
      uiDirtyBody = true;
    }
  }
}

// ---------------- Touch Dispatch ----------------
static inline void handleTap(int16_t x, int16_t y, St7796Display &d) {
  // Fullscreen Jetson Live view has its own compact top control bar
  if (isLiveFullscreen()) {
    if (y <= 32) {
      if (x <= 44) {
        switchApp(APP_HOME);
      } else if (x >= 228 && x <= 352) {
        gLive.paused = !gLive.paused;
        uiDirtyLiveStrip = true;
        if (!gLive.activeText[0] || gLive.scrollOffset == 0) uiDirtyBody = true;
      } else if (x >= 354) {
        sendSysCmd(CMD_STOP_REC);
      }
    } else if (gLive.scrollOffset > 0 && x >= 384 && y >= 270 && y <= 310) {
      gLive.scrollOffset = 0;
      uiDirtyLiveStrip = true;
      uiDirtyBody = true;
    }
    return;
  }

  // Top bar < HOME button inside any app
  if (gCurrentApp != APP_HOME && y <= 36 && x <= 88) {
    gKb.active = false;
    switchApp(APP_HOME);
    return;
  }

  // On-screen keyboard intercepts taps when active
  if (gKb.active) {
    KbResult res = TouchKeyboard::handleTap(x, y);
    if (res == KB_INPUT_ONLY) {
      TouchKeyboard::drawInputBox(d);
    } else if (res == KB_CHANGED) {
      uiDirtyBody = true;
    } else if (res == KB_CANCEL) {
      TouchKeyboard::close();
    } else if (res == KB_SUBMIT) {
      char ssid[33], pass[65];
      strncpy(ssid, gKb.targetSsid, sizeof(ssid));
      strncpy(pass, gKb.input, sizeof(pass));
      TouchKeyboard::close();
      sendSysCmd(CMD_WIFI_CONNECT_STA, 0, 0, ssid, pass);
    }
    return;
  }

  if (gCurrentApp == APP_HOME) {
    if (y >= 48 && y <= 236) {
      if (x >= 10 && x <= 238)       switchApp(APP_LIVE);
      else if (x >= 242 && x <= 470) switchApp(APP_STORAGE);
    } else if (y >= 246 && y <= 304) {
      if (x >= 10 && x <= 176)       clearAllCache();
      else if (x >= 412 && x <= 478) switchApp(APP_SETTINGS);
    }
    return;
  }

  if (gCurrentApp == APP_LIVE) {
    if (y >= 260 && y <= 308) {
      if (x <= 236) {
        if (gLive.recState == REC_IDLE) sendSysCmd(CMD_START_REC);
        else sendSysCmd(CMD_STOP_REC);
      } else if (x <= 380) {
        gLive.micEnabled = !gLive.micEnabled;
        uiDirtyBody = true;
      } else {
        switchApp(APP_HOME);
      }
    }
    return;
  }

  if (gCurrentApp == APP_STORAGE) {
    if (!sdMounted) {
      if (y >= 160 && y <= 215 && x >= 135 && x <= 345) {
        sendSysCmd(CMD_SD_REMOUNT);
      }
      return;
    }

    if (gStorage.viewingFile) {
      if (y >= 260 && y <= 308) {
        if (x < 96) {
          gStorage.viewingFile = false;
          uiDirtyBody = true;
        } else if (x < 186) {
          if (gStorage.viewPage > 0) {
            gStorage.viewPage--;
            sendSysCmd(CMD_SD_OPEN_FILE, gStorage.viewFileId, (uint8_t)gStorage.viewPage);
          }
        } else if (x < 276) {
          uint32_t pages = (gStorage.viewFileSize > 0) ? ((gStorage.viewFileSize + 319) / 320) : 1;
          if ((uint32_t)(gStorage.viewPage + 1) < pages) {
            gStorage.viewPage++;
            sendSysCmd(CMD_SD_OPEN_FILE, gStorage.viewFileId, (uint8_t)gStorage.viewPage);
          }
        } else if (x < 386) {
          sendSysCmd(CMD_BT_PUSH_FILES, 1, gStorage.viewFileId);
        } else {
          sendSysCmd(CMD_SD_DELETE_VIEWED, gStorage.viewFileId);
        }
      }
      return;
    }

    // List rows
    if (y >= 40 && y < 256) {
      int r = (y - 40) / 36;
      int idx = gStorage.scrollIdx + r;
      if (idx >= 0 && idx < gStorage.fileCount) {
        if (x < 46) {
          gStorage.selected[idx] = !gStorage.selected[idx];
          uiDirtyBody = true;
        } else {
          gStorage.viewingFile = true;
          gStorage.viewFileId = gStorage.files[idx].id;
          gStorage.viewPage = 0;
          sendSysCmd(CMD_SD_OPEN_FILE, gStorage.viewFileId, 0);
        }
      }
      return;
    }

    // Bottom buttons
    if (y >= 260 && y <= 308) {
      if (x < 96) {
        bool anyUn = false;
        for (int i = 0; i < gStorage.fileCount; i++) if (!gStorage.selected[i]) anyUn = true;
        for (int i = 0; i < gStorage.fileCount; i++) gStorage.selected[i] = anyUn;
        uiDirtyBody = true;
      } else if (x < 190) {
        sendSysCmd(CMD_SD_DELETE_SELECTED);
      } else if (x < 300) {
        sendSysCmd(CMD_BT_PUSH_FILES, 0, 0); // push all selected
      } else if (x < 388) {
        if (gStorage.scrollIdx >= 6) gStorage.scrollIdx -= 6;
        else gStorage.scrollIdx = 0;
        uiDirtyBody = true;
      } else {
        if (gStorage.scrollIdx + 6 < gStorage.fileCount) gStorage.scrollIdx += 6;
        uiDirtyBody = true;
      }
    }
    return;
  }

  if (gCurrentApp == APP_SETTINGS) {
    // Tabs
    if (y >= 34 && y <= 70) {
      int t = x / 120;
      if (t >= 0 && t < 4 && gSettings.tab != (SettingsTab)t) {
        gSettings.tab = (SettingsTab)t;
        gSettings.scanScroll = 0;
        uiDirtyBody = true;
      }
      return;
    }

    if (gSettings.tab == TAB_WIFI) {
      if (y >= 92 && y <= 128) {
        if (x < 130) sendSysCmd(CMD_WIFI_SCAN);
        else if (x < 258) { gSettings.showSavedList = !gSettings.showSavedList; gSettings.scanScroll = 0; uiDirtyBody = true; }
        else if (x < 370) sendSysCmd(CMD_WIFI_DISCONNECT);
        else if (x < 422) {
          if (gSettings.scanScroll >= 5) gSettings.scanScroll -= 5;
          else gSettings.scanScroll = 0;
          uiDirtyBody = true;
        } else {
          int total = gSettings.showSavedList ? savedWifiCount : gSettings.scanCount;
          if (gSettings.scanScroll + 5 < total) {
            gSettings.scanScroll += 5;
            uiDirtyBody = true;
          }
        }
        return;
      }
      if (y >= 132 && y <= 307) {
        int r = (y - 132) / 35;
        int idx = gSettings.scanScroll + r;
        if (gSettings.showSavedList) {
          if (idx >= 0 && idx < savedWifiCount) {
            if (x >= 430) {
              sendSysCmd(CMD_WIFI_FORGET, 0, 0, savedWifiList[idx].ssid);
            } else {
              sendSysCmd(CMD_WIFI_CONNECT_STA, 0, 0, savedWifiList[idx].ssid, savedWifiList[idx].pass);
            }
          }
        } else {
          if (idx >= 0 && idx < gSettings.scanCount) {
            const WifiScanEntry &e = gSettings.scanList[idx];
            if (e.saved) {
              sendSysCmd(CMD_WIFI_CONNECT_STA, 0, 0, e.ssid, nullptr); // lookup saved pass on Core 1
            } else if (e.open) {
              sendSysCmd(CMD_WIFI_CONNECT_STA, 0, 0, e.ssid, "");
            } else {
              TouchKeyboard::open(e.ssid);
            }
          }
        }
      }
    } else if (gSettings.tab == TAB_BT) {
      if (y >= 84 && y <= 142 && x >= 36 && x <= 444) {
        sendSysCmd(CMD_BT_SET, bleEnabled ? 0 : 1);
      }
    } else if (gSettings.tab == TAB_SD) {
      if (y >= 232 && y <= 284 && x >= 106 && x <= 374) {
        sendSysCmd(CMD_SD_REMOUNT);
      }
    } else {
      // TAB_SYS
      if (y >= 80 && y <= 130) {
        if (x < 240) clearAllCache();
        else {
          gFlipped = !gFlipped;
          d.setLandscape(gFlipped);
          uiDirtyFull = true;
        }
      } else if (y >= 136 && y <= 186) {
        if (x < 240) {
          gBrtIdx = (gBrtIdx + 1) % 3;
          d.setBrightness(BRT_STEPS[gBrtIdx]);
          uiDirtyBody = true;
        } else {
          sendSysCmd(CMD_SYS_SELF_TEST);
        }
      }
    }
  }
}

} // namespace UiApps
