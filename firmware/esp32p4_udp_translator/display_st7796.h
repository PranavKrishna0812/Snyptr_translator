#pragma once

#include <Arduino.h>
#include <SPI.h>
#include <string.h>

#include "config.h"
#include "font5x7.h"

// ============================================================
// Built-in Zero-Dependency ST7796 SPI Display Driver
// Verified on Waveshare ESP32-P4-WIFI6-Touch-LCD-3.5 (SKU 33511)
//   Default upright un-mirrored landscape: MADCTL = 0x68 (MX|MV|BGR)
//   180-deg rotated un-mirrored landscape: MADCTL = 0xA8 (MY|MV|BGR)
// ============================================================
class St7796Display {
public:
  bool begin(uint8_t brightnessPct = 100) {
    pinMode(LCD_CS, OUTPUT);
    pinMode(LCD_DC, OUTPUT);
    pinMode(LCD_RST, OUTPUT);
    digitalWrite(LCD_CS, HIGH);
    digitalWrite(LCD_DC, HIGH);

    setBrightness(0);

    digitalWrite(LCD_RST, HIGH);
    delay(50);
    digitalWrite(LCD_RST, LOW);
    delay(120);
    digitalWrite(LCD_RST, HIGH);
    delay(120);

    SPI.begin(LCD_SCLK, -1, LCD_MOSI, -1);

    beginBus();
    writeC8D8(0x3A, 0x55); // 16-bit RGB565
    writeC8D8(0xF0, 0xC3);
    writeC8D8(0xF0, 0x96);
    writeC8D8(0xB4, 0x01);

    static const uint8_t b6[] = {0x80, 0x22, 0x3B};
    writeCmdData(0xB6, b6, sizeof(b6));

    static const uint8_t e8[] = {0x40, 0x8A, 0x00, 0x00, 0x29, 0x19, 0xA5, 0x33};
    writeCmdData(0xE8, e8, sizeof(e8));

    writeC8D8(0xC1, 0x06);
    writeC8D8(0xC2, 0xA7);
    writeC8D8(0xC5, 0x18);

    static const uint8_t e0[] = {
      0xF0, 0x09, 0x0B, 0x06, 0x04, 0x15, 0x2F,
      0x54, 0x42, 0x3C, 0x17, 0x14, 0x18, 0x1B
    };
    writeCmdData(0xE0, e0, sizeof(e0));

    static const uint8_t e1[] = {
      0xE0, 0x09, 0x0B, 0x06, 0x04, 0x03, 0x2B,
      0x43, 0x42, 0x3B, 0x16, 0x14, 0x17, 0x1B
    };
    writeCmdData(0xE1, e1, sizeof(e1));

    writeC8D8(0xF0, 0x3C);
    writeC8D8(0xF0, 0x69);
    writeCmd(0x11); // SLPOUT
    endBus();
    delay(120);

    beginBus();
    writeCmd(0x38); // IDMOFF
    writeCmd(0x29); // DISPON
    endBus();
    delay(120);

    beginBus();
    writeCmd(0x21); // INVON (IPS)
    endBus();

    setLandscape(false);
    fillScreen(COL_BG);
    setBrightness(brightnessPct);
    _ready = true;
    return true;
  }

  void setLandscape(bool flipped) {
    _flipped = flipped;
    beginBus();
    writeC8D8(0x36, flipped ? 0xA8 : 0x68); // 0x68 = default upright, 0xA8 = 180 deg
    endBus();
  }

  bool isFlipped() const { return _flipped; }
  bool isReady() const { return _ready; }

  void setBrightness(uint8_t pct) {
    if (pct > 100) pct = 100;
    if (!_blAttached) {
      _blAttached = ledcAttach(LCD_BL, BL_PWM_HZ, BL_PWM_BITS);
    }
    if (_blAttached) {
      const uint32_t duty = (((1UL << BL_PWM_BITS) - 1UL) * pct) / 100UL;
      ledcWrite(LCD_BL, duty);
    }
  }

  void fillScreen(uint16_t color) {
    fillRect(0, 0, HUD_W, HUD_H, color);
  }

  void fillRect(int16_t x, int16_t y, int16_t w, int16_t h, uint16_t color) {
    if (w <= 0 || h <= 0) return;
    if (x < 0) { w += x; x = 0; }
    if (y < 0) { h += y; y = 0; }
    if (x + w > HUD_W) w = HUD_W - x;
    if (y + h > HUD_H) h = HUD_H - y;
    if (w <= 0 || h <= 0) return;

    const uint8_t hi = color >> 8;
    const uint8_t lo = color & 0xFF;
    uint32_t total = (uint32_t)w * (uint32_t)h;
    const uint32_t chunkPx = min(total, (uint32_t)kLineBufPixels);
    for (uint32_t i = 0; i < chunkPx; i++) {
      _lineBuf[i * 2] = hi;
      _lineBuf[i * 2 + 1] = lo;
    }

    beginBus();
    setAddrWindow(x, y, x + w - 1, y + h - 1);
    while (total > 0) {
      const uint32_t n = min(total, (uint32_t)kLineBufPixels);
      SPI.writeBytes(_lineBuf, n * 2);
      total -= n;
    }
    endBus();
  }

  void drawRectOutline(int16_t x, int16_t y, int16_t w, int16_t h, uint16_t color) {
    fillRect(x, y, w, 1, color);
    fillRect(x, y + h - 1, w, 1, color);
    fillRect(x, y, 1, h, color);
    fillRect(x + w - 1, y, 1, h, color);
  }

  void drawButton(int16_t x, int16_t y, int16_t w, int16_t h, const char *label,
                  uint8_t scale, uint16_t bg, uint16_t fg, uint16_t border) {
    fillRect(x, y, w, h, bg);
    drawRectOutline(x, y, w, h, border);
    drawTextCentered(x, y, w, h, label, scale, fg, bg);
  }

  void drawProgressBar(int16_t x, int16_t y, int16_t w, int16_t h, uint8_t pct,
                       uint16_t fillCol, uint16_t trackCol, uint16_t borderCol) {
    if (pct > 100) pct = 100;
    fillRect(x, y, w, h, trackCol);
    const int16_t innerW = max((int16_t)0, (int16_t)(w - 2));
    const int16_t fw = (int16_t)(((uint32_t)innerW * pct) / 100U);
    if (fw > 0) fillRect(x + 1, y + 1, fw, max((int16_t)1, (int16_t)(h - 2)), fillCol);
    drawRectOutline(x, y, w, h, borderCol);
  }

  void drawHomePill() {
    fillRect(0, 311, HUD_W, 9, COL_BG);
    fillRect(180, 313, 120, 4, COL_SILVER);
  }

  void drawChar(int16_t x, int16_t y, char c, uint8_t scale, uint16_t fg, uint16_t bg) {
    if (scale == 0) return;
    if (scale > 4) scale = 4;
    if (c < 0x20 || c > 0x7E) c = '?';
    const uint8_t *glyph = FONT5X7[c - 0x20];
    const int16_t cw = 6 * scale;
    const int16_t ch = 8 * scale;
    if (x < 0 || y < 0 || x + cw > HUD_W || y + ch > HUD_H) return;

    const uint8_t fhi = fg >> 8, flo = fg & 0xFF;
    const uint8_t bhi = bg >> 8, blo = bg & 0xFF;
    uint32_t idx = 0;
    for (int16_t row = 0; row < 8; row++) {
      for (uint8_t sy = 0; sy < scale; sy++) {
        for (int16_t col = 0; col < 6; col++) {
          bool on = (col < 5 && row < 7) ? ((glyph[col] >> row) & 0x01) : false;
          const uint8_t hi = on ? fhi : bhi;
          const uint8_t lo = on ? flo : blo;
          for (uint8_t sx = 0; sx < scale; sx++) {
            _lineBuf[idx++] = hi;
            _lineBuf[idx++] = lo;
          }
        }
      }
    }

    beginBus();
    setAddrWindow(x, y, x + cw - 1, y + ch - 1);
    SPI.writeBytes(_lineBuf, idx);
    endBus();
  }

  void drawText(int16_t x, int16_t y, const char *str, uint8_t scale, uint16_t fg, uint16_t bg, int16_t maxChars = 0) {
    int16_t cx = x;
    int16_t count = 0;
    const int16_t step = 6 * scale;
    while (str && *str) {
      if (maxChars > 0 && count >= maxChars) break;
      if (cx + step > HUD_W) break;
      drawChar(cx, y, *str++, scale, fg, bg);
      cx += step;
      count++;
    }
  }

  void drawTextCentered(int16_t x, int16_t y, int16_t w, int16_t h, const char *str, uint8_t scale, uint16_t fg, uint16_t bg) {
    if (!str) return;
    const int16_t len = (int16_t)strlen(str);
    if (len == 0) return;
    const int16_t tw = len * 6 * scale - scale;
    const int16_t th = 7 * scale;
    const int16_t tx = x + (w - tw) / 2;
    const int16_t ty = y + (h - th) / 2;
    drawText(max(x, tx), max(y, ty), str, scale, fg, bg);
  }

  static int wrapText(const char *text, int maxCols, char outLines[][48], int maxLines) {
    int lineCount = 0;
    const char *p = text;
    if (maxCols > 47) maxCols = 47;
    while (p && *p && lineCount < maxLines) {
      while (*p == ' ') p++;
      if (!*p) break;
      if (*p == '\n') { p++; continue; }

      int len = 0;
      int lastSpace = -1;
      while (p[len] && p[len] != '\n' && len < maxCols) {
        if (p[len] == ' ') lastSpace = len;
        len++;
      }
      if (p[len] != '\0' && p[len] != '\n' && p[len] != ' ' && lastSpace > 0) {
        len = lastSpace;
      }
      memcpy(outLines[lineCount], p, len);
      outLines[lineCount][len] = '\0';
      lineCount++;
      p += len;
      if (*p == '\n') p++;
    }
    return lineCount;
  }

private:
  static constexpr uint32_t kLineBufPixels = 1024;
  uint8_t _lineBuf[kLineBufPixels * 2];
  bool _ready = false;
  bool _blAttached = false;
  bool _flipped = false;

  void beginBus() {
    SPI.beginTransaction(SPISettings(LCD_SPI_HZ, MSBFIRST, SPI_MODE3));
    digitalWrite(LCD_CS, LOW);
  }

  void endBus() {
    digitalWrite(LCD_CS, HIGH);
    SPI.endTransaction();
  }

  void writeCmd(uint8_t cmd) {
    digitalWrite(LCD_DC, LOW);
    SPI.transfer(cmd);
    digitalWrite(LCD_DC, HIGH);
  }

  void writeData8(uint8_t val) { SPI.transfer(val); }

  void writeC8D8(uint8_t cmd, uint8_t val) {
    writeCmd(cmd);
    writeData8(val);
  }

  void writeCmdData(uint8_t cmd, const uint8_t *data, size_t len) {
    writeCmd(cmd);
    if (len > 0) SPI.writeBytes(data, len);
  }

  void setAddrWindow(uint16_t x0, uint16_t y0, uint16_t x1, uint16_t y1) {
    uint8_t col[] = {(uint8_t)(x0 >> 8), (uint8_t)(x0 & 0xFF), (uint8_t)(x1 >> 8), (uint8_t)(x1 & 0xFF)};
    uint8_t row[] = {(uint8_t)(y0 >> 8), (uint8_t)(y0 & 0xFF), (uint8_t)(y1 >> 8), (uint8_t)(y1 & 0xFF)};
    writeCmdData(0x2A, col, sizeof(col));
    writeCmdData(0x2B, row, sizeof(row));
    writeCmd(0x2C);
  }
};
