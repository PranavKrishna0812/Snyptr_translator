#pragma once

#include <Arduino.h>
#include <Wire.h>
#include "config.h"

// ============================================================
// ES8311 Audio Codec (I2C0 @ 0x18)
// ============================================================
class Es8311Codec {
public:
  bool begin(uint8_t micGainVal = ES8311_MIC_GAIN_VAL) {
    if (!probe(ES8311_ADDR)) {
      Serial.println("[ES8311] ERROR: No I2C ACK at 0x18");
      return false;
    }
    uint8_t id1 = 0, id2 = 0;
    readReg(0xFD, &id1);
    readReg(0xFE, &id2);
    Serial.printf("[ES8311] Found at 0x18 (ID=0x%02X%02X)\n", id1, id2);

    if (!writeReg(0x00, 0x1F)) return false;
    delay(20);
    if (!writeReg(0x00, 0x00)) return false;
    if (!writeReg(0x00, 0x80)) return false;

    if (!writeReg(0x01, 0x3F)) return false;
    uint8_t r = 0;
    readReg(0x02, &r);
    if (!writeReg(0x02, (r & 0x07))) return false;
    if (!writeReg(0x03, 0x10)) return false;
    if (!writeReg(0x04, 0x10)) return false;
    if (!writeReg(0x05, 0x00)) return false;
    readReg(0x06, &r);
    if (!writeReg(0x06, (r & 0xC0) | 0x03)) return false;
    readReg(0x07, &r);
    if (!writeReg(0x07, (r & 0xC0) | 0x00)) return false;
    if (!writeReg(0x08, 0xFF)) return false;

    if (!writeReg(0x09, 0x0C)) return false;
    if (!writeReg(0x0A, 0x0C)) return false;
    if (!writeReg(0x0D, 0x01)) return false;
    if (!writeReg(0x0E, 0x02)) return false;
    if (!writeReg(0x12, 0x00)) return false;
    if (!writeReg(0x13, 0x10)) return false;
    if (!writeReg(0x1C, 0x6A)) return false;
    if (!writeReg(0x37, 0x08)) return false;

    if (micGainVal > 7) micGainVal = 7;
    if (!writeReg(0x17, 0xCC)) return false; // +6.5 dB ADC digital volume (clean, non-clipping)
    if (!writeReg(0x14, 0x1A)) return false;
    if (!writeReg(0x16, micGainVal)) return false;

    // Mute DAC so NS4150B speaker stays silent
    uint8_t r31 = 0;
    readReg(0x31, &r31);
    writeReg(0x31, r31 | 0x60);

    _ready = true;
    Serial.printf("[ES8311] Analog MIC ready (+%udB)\n", (unsigned)(micGainVal * 6));
    return true;
  }

  bool isReady() const { return _ready; }

private:
  bool _ready = false;

  static bool probe(uint8_t addr) {
    Wire.beginTransmission(addr);
    return Wire.endTransmission() == 0;
  }
  static bool writeReg(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(ES8311_ADDR);
    Wire.write(reg);
    Wire.write(val);
    return Wire.endTransmission() == 0;
  }
  static bool readReg(uint8_t reg, uint8_t *out) {
    Wire.beginTransmission(ES8311_ADDR);
    Wire.write(reg);
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom((uint8_t)ES8311_ADDR, (uint8_t)1) != 1) return false;
    *out = Wire.read();
    return true;
  }
};

// ============================================================
// AXP2101 PMIC Reader (I2C0 @ 0x34)
// ============================================================
class Axp2101Pmic {
public:
  bool begin() {
    Wire.beginTransmission(AXP2101_ADDR);
    if (Wire.endTransmission() != 0) {
      Serial.println("[AXP2101] Not detected at 0x34");
      return false;
    }
    _present = true;
    uint8_t reg18 = 0;
    if (readReg(0x18, &reg18, 1) && ((reg18 & 0x08) == 0)) {
      writeReg(0x18, reg18 | 0x08); // enable fuel gauge
    }
    // Configure PWRON long-press shutdown: 4s hold -> power OFF (not restart)
    uint8_t reg22 = 0;
    if (readReg(0x22, &reg22, 1)) {
      // bit 1 = pwroff_en (1=enable), bit 0 = pwroff_restart (0=power off, 1=restart)
      writeReg(0x22, (uint8_t)((reg22 & ~0x01) | 0x02));
    }
    uint8_t reg27 = 0;
    if (readReg(0x27, &reg27, 1)) {
      // bits [3:2] OFFLEVEL: 00=4s, 01=6s, 10=8s, 11=10s -> set 00 (4s)
      writeReg(0x27, (uint8_t)(reg27 & ~0x0C));
    }
    Serial.println("[AXP2101] Found at 0x34 (PWRON off=4s)");
    return true;
  }

  int readBatteryPercent(uint16_t *outMv = nullptr) {
    if (!_present) {
      if (outMv) *outMv = 0;
      return -1;
    }
    uint8_t vb[2] = {0, 0};
    uint16_t mv = 0;
    if (readReg(0x34, vb, 2)) {
      mv = ((uint16_t)(vb[0] & 0x3F) << 8) | vb[1];
    }
    if (outMv) *outMv = mv;
    if (mv < 2500 || mv > 5000) return -1;
    uint8_t soc = 0;
    if (!readReg(0xA4, &soc, 1)) return -1;
    return (soc > 100) ? 100 : (int)soc;
  }

  bool isPresent() const { return _present; }

private:
  bool _present = false;

  static bool writeReg(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(AXP2101_ADDR);
    Wire.write(reg);
    Wire.write(val);
    return Wire.endTransmission() == 0;
  }
  static bool readReg(uint8_t reg, uint8_t *buf, size_t len) {
    Wire.beginTransmission(AXP2101_ADDR);
    Wire.write(reg);
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom((uint8_t)AXP2101_ADDR, (uint8_t)len) != len) return false;
    for (size_t i = 0; i < len; i++) buf[i] = Wire.read();
    return true;
  }
};

// ============================================================
// Touch Controller (FT6336 @ 0x38, GT911 @ 0x5D/0x14, CST816 @ 0x15)
// Uses actual register reads (not just 0-byte ping) + TP_INT wake retry
// ============================================================
class TouchController {
public:
  enum Kind : uint8_t { NONE = 0, FT6336 = 1, GT911 = 2, CST816 = 3 };

  static void hardwareReset() {
    pinMode(TP_INT, OUTPUT);
    digitalWrite(TP_INT, LOW);
    pinMode(TP_RST, OUTPUT);
    digitalWrite(TP_RST, LOW);
    delay(20);
    digitalWrite(TP_RST, HIGH);
    delay(10);
    pinMode(TP_INT, INPUT_PULLUP);
    delay(300);
  }

  bool begin(bool silent = false) {
    uint8_t tmp[4] = {};
    if (readReg8(FT6336_ADDR, 0xA8, tmp, 1) || readReg8(FT6336_ADDR, 0x02, tmp, 1)) {
      _kind = FT6336;
      _addr = FT6336_ADDR;
    } else if (readReg16(GT911_ADDR_1, 0x8140, tmp, 4)) {
      _kind = GT911;
      _addr = GT911_ADDR_1;
    } else if (readReg16(GT911_ADDR_2, 0x8140, tmp, 4)) {
      _kind = GT911;
      _addr = GT911_ADDR_2;
    } else if (readReg8(CST816_ADDR, 0xA7, tmp, 1)) {
      _kind = CST816;
      _addr = CST816_ADDR;
    } else {
      _kind = NONE;
      _addr = 0;
      if (!silent) {
        Serial.println("[TOUCH] WARNING: No controller responded (0x38 FT6336 / 0x5D,0x14 GT911 / 0x15 CST816)");
      }
      return false;
    }
    Serial.printf("[TOUCH] %s ready at 0x%02X (id=0x%02X)\n", name(), _addr, tmp[0]);
    return true;
  }

  bool isReady() const { return _kind != NONE; }
  uint8_t address() const { return _addr; }

  bool readLandscape(int16_t *outX, int16_t *outY, bool flipped) {
    if (_kind == NONE) return false;
    uint16_t px = 0, py = 0;
    bool pressed = false;
    if (_kind == FT6336) pressed = readFt6336(&px, &py);
    else if (_kind == GT911) pressed = readGt911(&px, &py);
    else if (_kind == CST816) pressed = readCst816(&px, &py);
    if (!pressed) return false;

    _lastRawX = px;
    _lastRawY = py;

    // Pure 90-deg rotation matching verified ST7796 orientation (det = +1):
    //   flipped=false (0x68 MX|MV|BGR): x = py,       y = 319 - px
    //   flipped=true  (0xA8 MY|MV|BGR): x = 479 - py, y = px
    int16_t lx = flipped ? (int16_t)(479 - (int16_t)py) : (int16_t)py;
    int16_t ly = flipped ? (int16_t)px : (int16_t)(319 - (int16_t)px);
    if (lx < 0) lx = 0; else if (lx >= HUD_W) lx = HUD_W - 1;
    if (ly < 0) ly = 0; else if (ly >= HUD_H) ly = HUD_H - 1;
    *outX = lx;
    *outY = ly;
    return true;
  }

  uint16_t lastRawX() const { return _lastRawX; }
  uint16_t lastRawY() const { return _lastRawY; }

  const char *name() const {
    if (_kind == FT6336) return "FT6336";
    if (_kind == GT911)  return "GT911";
    if (_kind == CST816) return "CST816";
    return "NONE";
  }

private:
  Kind     _kind = NONE;
  uint8_t  _addr = 0;
  uint16_t _lastRawX = 0;
  uint16_t _lastRawY = 0;

  bool readFt6336(uint16_t *px, uint16_t *py) {
    uint8_t buf[5] = {};
    if (!readReg8(_addr, 0x02, buf, 5)) return false;
    uint8_t td = buf[0] & 0x0F;
    if (td == 0 || td > 5) return false;
    uint8_t evFlag = buf[1] >> 6; // 0=Press Down, 1=Lift Up, 2=Contact, 3=No Event
    if (evFlag == 1 || evFlag == 3) return false;
    uint16_t rx = (uint16_t)(((buf[1] & 0x0F) << 8) | buf[2]);
    uint16_t ry = (uint16_t)(((buf[3] & 0x0F) << 8) | buf[4]);
    if (rx >= 320 || ry >= 480) return false;
    *px = rx;
    *py = ry;
    return true;
  }

  bool readCst816(uint16_t *px, uint16_t *py) {
    uint8_t buf[5] = {};
    if (!readReg8(_addr, 0x02, buf, 5)) return false;
    if ((buf[0] & 0x0F) == 0) return false;
    *px = (uint16_t)(((buf[1] & 0x0F) << 8) | buf[2]);
    *py = (uint16_t)(((buf[3] & 0x0F) << 8) | buf[4]);
    return true;
  }

  bool readGt911(uint16_t *px, uint16_t *py) {
    uint8_t status = 0;
    if (!readReg16(_addr, 0x814E, &status, 1)) return false;
    uint8_t count = status & 0x0F;
    if ((status & 0x80) == 0 || count == 0 || count > 5) {
      if (status & 0x80) writeReg16(_addr, 0x814E, 0);
      return false;
    }
    uint8_t buf[8] = {};
    bool ok = readReg16(_addr, 0x814F, buf, 8);
    writeReg16(_addr, 0x814E, 0);
    if (!ok) return false;
    *px = (uint16_t)(buf[1] | (buf[2] << 8));
    *py = (uint16_t)(buf[3] | (buf[4] << 8));
    return true;
  }

  static bool readReg8(uint8_t addr, uint8_t reg, uint8_t *buf, size_t len) {
    Wire.beginTransmission(addr);
    Wire.write(reg);
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom(addr, (uint8_t)len) != len) return false;
    for (size_t i = 0; i < len; i++) buf[i] = Wire.read();
    return true;
  }

  static bool readReg16(uint8_t addr, uint16_t reg, uint8_t *buf, size_t len) {
    Wire.beginTransmission(addr);
    Wire.write((uint8_t)(reg >> 8));
    Wire.write((uint8_t)(reg & 0xFF));
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom(addr, (uint8_t)len) != len) return false;
    for (size_t i = 0; i < len; i++) buf[i] = Wire.read();
    return true;
  }

  static bool writeReg16(uint8_t addr, uint16_t reg, uint8_t val) {
    Wire.beginTransmission(addr);
    Wire.write((uint8_t)(reg >> 8));
    Wire.write((uint8_t)(reg & 0xFF));
    Wire.write(val);
    return Wire.endTransmission() == 0;
  }
};

// ============================================================
// Touch Gesture Tracker (Tap + Swipe-Up Exit Gesture)
// ============================================================
enum GestureType : uint8_t {
  GESTURE_NONE = 0,
  GESTURE_TAP = 1,
  GESTURE_SWIPE_UP = 2,
  GESTURE_SCROLL_UP = 3,
  GESTURE_SCROLL_DOWN = 4
};

struct GestureEvent {
  GestureType type;
  int16_t     x;
  int16_t     y;
};

class GestureTracker {
public:
  GestureEvent update(bool pressed, int16_t x, int16_t y, uint32_t nowMs) {
    GestureEvent ev = {GESTURE_NONE, 0, 0};

    if (pressed) {
      _releaseCount = 0;
      if (!_down) {
        _down = true;
        _swipeFired = false;
        _dragged = false;
        _startX = _lastX = x;
        _startY = _lastY = y;
        _downMs = nowMs;
      } else {
        _lastX = x;
        _lastY = y;
        const int16_t dy     = _lastY - _startY;
        const int16_t dx     = _lastX - _startX;
        const int16_t upDist = -dy;
        const int16_t horiz  = abs(dx);
        // Bottom-edge swipe-up -> exit app to Home (fires once per press)
        if (!_swipeFired && !_dragged && _startY >= 280 && upDist >= 50 && upDist > horiz) {
          _swipeFired = true;
          _lastEmitMs = nowMs;
          ev.type = GESTURE_SWIPE_UP;
          ev.x = _lastX;
          ev.y = _lastY;
        } else if (!_swipeFired && _startY >= 32 && _startY < 280 && abs(dy) >= 45 && abs(dy) > horiz) {
          // Canvas vertical scroll (finger down -> older recent, finger up -> live)
          _dragged = true;
          _startX = _lastX;
          _startY = _lastY;
          _lastEmitMs = nowMs;
          ev.type = (dy > 0) ? GESTURE_SCROLL_DOWN : GESTURE_SCROLL_UP;
          ev.x = _lastX;
          ev.y = _lastY;
        }
      }
    } else if (_down) {
      // Hysteresis: require 2 consecutive unpressed polls before ending a touch
      _releaseCount++;
      if (_releaseCount < 2) {
        return ev;
      }
      _down = false;
      _releaseCount = 0;
      if (!_swipeFired && !_dragged) {
        const int16_t dx     = abs(_lastX - _startX);
        const int16_t dy     = abs(_lastY - _startY);
        const int16_t upDist = _startY - _lastY;
        if (_startY >= 280 && upDist >= 50 && upDist > dx) {
          if (nowMs - _lastEmitMs >= 150) {
            _lastEmitMs = nowMs;
            ev.type = GESTURE_SWIPE_UP;
            ev.x = _lastX;
            ev.y = _lastY;
          }
        } else if (dx < 45 && dy < 45 && (nowMs - _lastEmitMs) >= 150) {
          _lastEmitMs = nowMs;
          ev.type = GESTURE_TAP;
          ev.x = _startX;
          ev.y = _startY;
        }
      }
      _swipeFired = false;
      _dragged = false;
    }

    return ev;
  }

private:
  bool     _down = false;
  bool     _swipeFired = false;
  bool     _dragged = false;
  uint8_t  _releaseCount = 0;
  int16_t  _startX = 0, _startY = 0;
  int16_t  _lastX = 0, _lastY = 0;
  uint32_t _downMs = 0;
  uint32_t _lastEmitMs = 0;
};

// ============================================================
// I2C0 Diagnostic Bus Scan (checks OV5647 ID on 0x36 as well)
// ============================================================
static inline uint16_t probeOv5647Id() {
  uint8_t hi = 0, lo = 0;
  Wire.beginTransmission(OV5647_ADDR);
  Wire.write(0x30);
  Wire.write(0x0A);
  if (Wire.endTransmission(false) != 0) return 0;
  if (Wire.requestFrom((uint8_t)OV5647_ADDR, (uint8_t)2) != 2) return 0;
  hi = Wire.read();
  lo = Wire.read();
  return ((uint16_t)hi << 8) | lo;
}

static inline void scanI2CBus() {
  Serial.printf("[I2C] Scanning SDA=%d, SCL=%d...\n", I2C_SDA, I2C_SCL);
  int found = 0;
  for (uint8_t addr = 0x08; addr < 0x78; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      if (addr == OV5647_ADDR) {
        uint16_t cid = probeOv5647Id();
        gOv5647Id = cid;
        Serial.printf("[I2C]   0x36 (OV5647 Camera, ID=0x%04X)\n", cid);
      } else if (addr == ES8311_ADDR) {
        Serial.println("[I2C]   0x18 (ES8311 Audio Codec)");
      } else if (addr == AXP2101_ADDR) {
        Serial.println("[I2C]   0x34 (AXP2101 PMIC)");
      } else if (addr == FT6336_ADDR) {
        Serial.println("[I2C]   0x38 (FT6336 Touch)");
      } else if (addr == CST816_ADDR) {
        Serial.println("[I2C]   0x15 (CST816 Touch)");
      } else if (addr == GT911_ADDR_1 || addr == GT911_ADDR_2) {
        Serial.printf("[I2C]   0x%02X (GT911 Touch)\n", addr);
      } else {
        Serial.printf("[I2C]   0x%02X\n", addr);
      }
      found++;
    }
  }
  Serial.printf("[I2C] Scan complete (%d device(s))\n", found);
}
