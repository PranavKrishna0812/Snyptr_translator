#pragma once

#include <Arduino.h>
#include <string.h>

#include "config.h"
#include "display_st7796.h"

// ============================================================
// On-Screen Touch QWERTY Keyboard Overlay (Wi-Fi Password Entry)
// Covers y=36..319 cleanly with crisp 46px touch targets
// ============================================================
enum KbResult : uint8_t {
  KB_NONE = 0,
  KB_INPUT_ONLY = 1,
  KB_CHANGED = 2,
  KB_CANCEL = 3,
  KB_SUBMIT = 4
};

class TouchKeyboard {
public:
  static void open(const char *ssid, const char *title = nullptr) {
    gKb.active = true;
    gKb.mode = 0;
    gKb.input[0] = '\0';
    strncpy(gKb.targetSsid, ssid ? ssid : "", sizeof(gKb.targetSsid) - 1);
    gKb.targetSsid[sizeof(gKb.targetSsid) - 1] = '\0';
    if (title) {
      strncpy(gKb.title, title, sizeof(gKb.title) - 1);
    } else {
      snprintf(gKb.title, sizeof(gKb.title), "PASS: %.24s", gKb.targetSsid);
    }
    gKb.title[sizeof(gKb.title) - 1] = '\0';
    uiDirtyBody = true;
  }

  static void close() {
    gKb.active = false;
    gKb.input[0] = '\0';
    uiDirtyBody = true;
  }

  // Fast <2 ms repaint of just the password text field (no full 40-key flicker)
  static void drawInputBox(St7796Display &d) {
    d.fillRect(10, 68, 460, 38, COL_BLACK);
    d.drawRectOutline(10, 68, 460, 38, COL_CYAN);

    char shown[42];
    size_t len = strlen(gKb.input);
    const char *tail = (len > 35) ? (gKb.input + len - 35) : gKb.input;
    snprintf(shown, sizeof(shown), "%s_", tail);
    d.drawText(18, 80, shown, 2, COL_WHITE, COL_BLACK, 36);
  }

  static void draw(St7796Display &d) {
    d.fillRect(0, 36, HUD_W, HUD_H - 36, COL_BG);

    // Header + Input Box
    d.drawText(10, 44, gKb.title, 2, COL_CYAN, COL_BG, 38);
    drawInputBox(d);

    // 4 Keyboard Rows: y=114, 164, 214, 264 (height 46)
    const char *r0 = row0Chars(gKb.mode);
    const char *r1 = row1Chars(gKb.mode);
    const char *r2 = row2Chars(gKb.mode);

    // Row 0: 10 keys (x=4, w=46, gap=1)
    for (int i = 0; i < 10; i++) {
      char k[2] = {r0[i], '\0'};
      d.drawButton(4 + i * 47, 114, 46, 46, k, 2, COL_CARD_HI, COL_WHITE, COL_DIVIDER);
    }

    // Row 1: 9 or 10 keys
    int r1n = (int)strlen(r1);
    int r1x0 = (HUD_W - (r1n * 47 - 1)) / 2;
    for (int i = 0; i < r1n; i++) {
      char k[2] = {r1[i], '\0'};
      d.drawButton(r1x0 + i * 47, 164, 46, 46, k, 2, COL_CARD_HI, COL_WHITE, COL_DIVIDER);
    }

    // Row 2: [SHF/123] + 7/8 chars + [BK]
    const char *leftLbl = (gKb.mode == 0) ? "SHF" : (gKb.mode == 1 ? "abc" : "SYM");
    uint16_t leftBg = (gKb.mode == 1) ? COL_BTN_ACT : COL_BTN_BG;
    d.drawButton(4, 214, 62, 46, leftLbl, 2, leftBg, COL_CYAN, COL_DIVIDER);

    int r2n = (int)strlen(r2);
    int r2w = (476 - 68 - 66) / r2n;
    for (int i = 0; i < r2n; i++) {
      char k[2] = {r2[i], '\0'};
      d.drawButton(68 + i * r2w, 214, r2w - 1, 46, k, 2, COL_CARD_HI, COL_WHITE, COL_DIVIDER);
    }
    d.drawButton(414, 214, 62, 46, "DEL", 2, COL_RED_BG, COL_WHITE, COL_RED);

    // Row 3: [123/ABC] [SPACE] [CANCEL] [JOIN]
    const char *modeLbl = (gKb.mode == 2) ? "ABC" : "123";
    d.drawButton(4, 264, 72, 46, modeLbl, 2, COL_BTN_BG, COL_AMBER, COL_DIVIDER);
    d.drawButton(79, 264, 178, 46, "SPACE", 2, COL_CARD_HI, COL_WHITE, COL_DIVIDER);
    d.drawButton(260, 264, 104, 46, "CANCEL", 2, COL_BTN_BG, COL_SILVER, COL_DIVIDER);
    d.drawButton(367, 264, 109, 46, "JOIN", 2, COL_GREEN_BG, COL_WHITE, COL_GREEN);
  }

  static KbResult handleTap(int16_t x, int16_t y) {
    if (y < 114) return KB_NONE;

    // Row 0
    if (y < 160) {
      int idx = (x - 4) / 47;
      const char *r0 = row0Chars(gKb.mode);
      if (idx >= 0 && idx < 10) return appendChar(r0[idx]);
      return KB_NONE;
    }

    // Row 1
    if (y < 210) {
      const char *r1 = row1Chars(gKb.mode);
      int r1n = (int)strlen(r1);
      int r1x0 = (HUD_W - (r1n * 47 - 1)) / 2;
      int idx = (x - r1x0) / 47;
      if (idx >= 0 && idx < r1n) return appendChar(r1[idx]);
      return KB_NONE;
    }

    // Row 2
    if (y < 260) {
      if (x < 68) {
        if (gKb.mode == 0) gKb.mode = 1;
        else if (gKb.mode == 1) gKb.mode = 0;
        return KB_CHANGED;
      }
      if (x >= 412) {
        size_t len = strlen(gKb.input);
        if (len > 0) gKb.input[len - 1] = '\0';
        return KB_INPUT_ONLY;
      }
      const char *r2 = row2Chars(gKb.mode);
      int r2n = (int)strlen(r2);
      int r2w = (476 - 68 - 66) / r2n;
      int idx = (x - 68) / r2w;
      if (idx >= 0 && idx < r2n) return appendChar(r2[idx]);
      return KB_NONE;
    }

    // Row 3
    if (y <= 312) {
      if (x < 78) {
        gKb.mode = (gKb.mode == 2) ? 0 : 2;
        return KB_CHANGED;
      }
      if (x < 258) {
        return appendChar(' ');
      }
      if (x < 365) {
        return KB_CANCEL;
      }
      return KB_SUBMIT;
    }
    return KB_NONE;
  }

private:
  static const char *row0Chars(uint8_t m) {
    if (m == 1) return "QWERTYUIOP";
    if (m == 2) return "1234567890";
    return "qwertyuiop";
  }
  static const char *row1Chars(uint8_t m) {
    if (m == 1) return "ASDFGHJKL";
    if (m == 2) return "@#$_&-+()/";
    return "asdfghjkl";
  }
  static const char *row2Chars(uint8_t m) {
    if (m == 1) return "ZXCVBNM";
    if (m == 2) return "*\"':;!?,";
    return "zxcvbnm";
  }
  static KbResult appendChar(char c) {
    size_t len = strlen(gKb.input);
    if (len < 63) {
      gKb.input[len] = c;
      gKb.input[len + 1] = '\0';
      return KB_INPUT_ONLY;
    }
    return KB_NONE;
  }
};
