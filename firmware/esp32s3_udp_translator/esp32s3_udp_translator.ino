/* ============================================================
   WEARABLE POD - FINAL WIRING (ESP32-S3)
   Power off and unplug USB before changing any wire.

   --- LCD 20x4 (I2C backpack PCF8574T) ---
   LCD GND  -> ESP32-S3 GND
   LCD VCC  -> ESP32-S3 5V     (NOT 3V3)
   LCD SDA  -> ESP32-S3 GPIO 8
   LCD SCL  -> ESP32-S3 GPIO 9
   Contrast: turn the blue pot on the backpack until text is clear.

   --- INMP441 DUAL MICS (Dual Hardware I2S Buses) ---
   MIC 1 (I2S0)  VDD/GND -> 3V3 / GND  (NOT 5V, it can damage the mic)
                 L/R     -> GND        (or 3V3, auto-detected at boot)
                 SCK     -> ESP32-S3 GPIO 4
                 WS      -> ESP32-S3 GPIO 5
                 SD      -> ESP32-S3 GPIO 6
   MIC 2 (I2S1)  VDD/GND -> 3V3 / GND
                 L/R     -> GND        (or 3V3, auto-detected at boot)
                 SCK     -> ESP32-S3 GPIO 15
                 WS      -> ESP32-S3 GPIO 16
                 SD      -> ESP32-S3 GPIO 17

   --- POWER (battery stage, after USB testing works) ---
   LiPo battery -> 134N3P module B+ / B-
   134N3P OUT+  -> SWITCH -> ESP32-S3 5V    (switch on + wire only)
   134N3P OUT-  -> ESP32-S3 GND
   Never connect USB and the battery boost at the same time.
   ============================================================ */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>

#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  #include <ESP_I2S.h>
#else
  #include <driver/i2s.h>
#endif

// ---- LCD (16x2 / 1602A with PCF8574T I2C backpack) ----
#define LCD_SDA   8
#define LCD_SCL   9
#define LCD_ADDR  0x27     // auto-scanned at boot; falls back to detected PCF8574 address
#define LCD_COLS  16
#define LCD_ROWS  2

// ---- INMP441 microphones ----
#define DUAL_I2S_BUS 1    // 1 = Mic1 on I2S0 (4,5,6) + Mic2 on I2S1 (15,16,17); 0 = shared bus
#define MIC1_BCLK    4
#define MIC1_WS      5
#define MIC1_SD      6
#define MIC2_BCLK    15
#define MIC2_WS      16
#define MIC2_SD      17
#define MIC_BCLK     MIC1_BCLK
#define MIC_WS       MIC1_WS
#define MIC_SD       MIC1_SD

// ---- Audio settings (must match the laptop code) ----
#define DUAL_MIC       1   // 1 = 2x INMP441; 0 = legacy 1x mic
#define SR             16000
#define MONO_SAMPLES        512                     // 32 ms mono packet at 16 kHz
#define MONO_PKT_BYTES      (2 + MONO_SAMPLES * 2)  // seq(2) + 1024B = 1026B
#define MAX_AUDIO_PKT_BYTES 1028
#if DUAL_MIC
  #define STEREO_FRAMES   256                     // 16 ms per packet (256 L/R pairs = 1024 audio bytes)
  #define I2S_RAW_WORDS   (STEREO_FRAMES * 2)
  #define AUDIO_PKT_BYTES (4 + STEREO_FRAMES * 4) // 'S','2' + seq(2) + 1024B = 1028B (< 1472B MTU)
#else
  #define SAMPLES         MONO_SAMPLES
  #define I2S_RAW_WORDS   SAMPLES
  #define AUDIO_PKT_BYTES MONO_PKT_BYTES
#endif

// Digital mic gain shift (32-bit I2S frame -> 16-bit signed PCM):
// 13 = +18 dB gain (ideal for 30 cm - 2m speech on INMP441).
// Use 14 for +12 dB, or 15-16 if close speech clips.
#define MIC_GAIN_SHIFT   13

// ---- Wi-Fi UDP settings (matches src/esp32_mic.py & src/lcd_main.py) ----
#define WIFI_AP_MODE     1
const char *AP_SSID    = "Translator-Pod";
const char *AP_PASS    = "12345678";          // WPA2 password (min 8 chars)

const char *STA_SSID   = "YourHotspotName";   // Only used if WIFI_AP_MODE == 0
const char *STA_PASS   = "YourHotspotPass";

const uint16_t UDP_PORT         = 5005;
const uint32_t HELLO_TIMEOUT_MS = 5000UL;

// ============================================================
// Built-in Zero-Dependency PCF8574T I2C 20x4 HD44780 Driver
// ============================================================
class Pcf8574Lcd {
public:
  void begin(uint8_t addr) {
    _addr = addr;
    _backlight = 0x08;
    delay(60);
    writeExpander(_backlight);
    delay(20);

    // HD44780 4-bit initialization sequence
    write4bits(0x30);
    delayMicroseconds(4500);
    write4bits(0x30);
    delayMicroseconds(4500);
    write4bits(0x30);
    delayMicroseconds(150);
    write4bits(0x20);  // 4-bit interface
    delayMicroseconds(150);

    command(0x28);     // 4-bit, 2/4-line mode, 5x8 font
    command(0x0C);     // Display ON, Cursor OFF, Blink OFF
    clear();
    command(0x06);     // Entry mode: left-to-right, no shift
  }

  void clear() {
    command(0x01);
    delayMicroseconds(2000);
  }

  void setCursor(uint8_t col, uint8_t row) {
    static const uint8_t rowOffsets[4] = {0x00, 0x40, 0x14, 0x54};
    if (row >= LCD_ROWS) row = LCD_ROWS - 1;
    command(0x80 | (col + rowOffsets[row]));
  }

  void printRow(uint8_t row, const char *str) {
    setCursor(0, row);
    for (uint8_t i = 0; i < LCD_COLS; i++) {
      char c = str[i];
      if (c == '\0') {
        for (; i < LCD_COLS; i++) send(static_cast<uint8_t>(' '), 0x01);
        break;
      }
      send(static_cast<uint8_t>(c), 0x01);
    }
  }

  uint8_t address() const { return _addr; }

private:
  uint8_t _addr = LCD_ADDR;
  uint8_t _backlight = 0x08;

  void command(uint8_t val) { send(val, 0x00); }

  void send(uint8_t val, uint8_t rsMode) {
    uint8_t hi = (val & 0xF0) | rsMode | _backlight;
    uint8_t lo = ((val << 4) & 0xF0) | rsMode | _backlight;
    write4bits(hi);
    write4bits(lo);
  }

  void write4bits(uint8_t val) {
    writeExpander(val | 0x04);   // EN = 1
    delayMicroseconds(2);
    writeExpander(val & ~0x04);  // EN = 0 (latches nibble)
    delayMicroseconds(45);       // HD44780 command settle time (>37 us)
  }

  void writeExpander(uint8_t data) {
    Wire.beginTransmission(_addr);
    Wire.write(data);
    Wire.endTransmission();
  }
};

// ============================================================
// State & Buffers
// ============================================================
struct LcdFrame {
  char rows[LCD_ROWS][LCD_COLS + 1];
};

static Pcf8574Lcd lcd;
static bool lcdAckedAtBoot = false;
static WiFiUDP udp;
static QueueHandle_t lcdQueue = nullptr;

#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  #if DUAL_MIC && DUAL_I2S_BUS
static I2SClass i2sMic0(I2S_NUM_0);
static I2SClass i2sMic1(I2S_NUM_1);
  #else
static I2SClass i2sMic;
  #endif
#endif

static IPAddress laptopIP;
static uint16_t  laptopPort   = 0;
static uint32_t  lastHelloMs  = 0;
static bool      clientActive = false;
static uint16_t  pktSeq       = 0;

enum StreamMode { STREAM_STEREO = 0, STREAM_MONO_L = 1, STREAM_MONO_R = 2 };
static StreamMode streamMode = STREAM_STEREO;

#if DUAL_MIC && DUAL_I2S_BUS
static int32_t   i2sRaw0[I2S_RAW_WORDS];
static int32_t   i2sRaw1[I2S_RAW_WORDS];
static uint8_t   mic1Slot = 0;
static uint8_t   mic2Slot = 0;
#else
static int32_t   i2sRaw[I2S_RAW_WORDS];
#endif
static uint8_t   txPkt[MAX_AUDIO_PKT_BYTES];
static char      rxBuf[256];

static const char *streamModeName(StreamMode m) {
  switch (m) {
    case STREAM_MONO_L: return "MONO_L";
    case STREAM_MONO_R: return "MONO_R";
    default:            return "STEREO";
  }
}

static uint8_t scanBusOnce(int sdaPin, int sclPin) {
  Wire.end();
  Wire.begin(sdaPin, sclPin, 100000UL);
  Wire.setTimeOut(5);
  uint8_t detected = 0;
  for (uint8_t addr = 0x08; addr < 0x78; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("[I2C] Found device at 0x%02X (SDA=%d, SCL=%d)\n", addr, sdaPin, sclPin);
      if (addr == LCD_ADDR) {
        detected = addr;
      } else if (detected == 0 && ((addr >= 0x20 && addr <= 0x27) || (addr >= 0x38 && addr <= 0x3F))) {
        detected = addr;
      } else if (detected == 0) {
        detected = addr;
      }
    }
  }
  return detected;
}

static uint8_t scanLcdAddress() {
  pinMode(LCD_SDA, INPUT_PULLUP);
  pinMode(LCD_SCL, INPUT_PULLUP);
  delay(5);
  int sdaIdle = digitalRead(LCD_SDA);
  int sclIdle = digitalRead(LCD_SCL);
  Serial.printf("[I2C] Idle pullup check: GPIO%d(SDA)=%d, GPIO%d(SCL)=%d\n",
                LCD_SDA, sdaIdle, LCD_SCL, sclIdle);

  Serial.printf("[I2C] Scanning SDA=%d, SCL=%d...\n", LCD_SDA, LCD_SCL);
  uint8_t detected = scanBusOnce(LCD_SDA, LCD_SCL);
  if (detected != 0) {
    lcdAckedAtBoot = true;
    Serial.printf("[I2C] Using LCD backpack address 0x%02X (SDA=%d, SCL=%d)\n", detected, LCD_SDA, LCD_SCL);
    return detected;
  }

  // Automatic fallback if SDA and SCL wires were swapped (GPIO 9 & GPIO 8)
  Serial.printf("[I2C] No ACK on (%d,%d); trying swapped pins SDA=%d, SCL=%d...\n",
                LCD_SDA, LCD_SCL, LCD_SCL, LCD_SDA);
  detected = scanBusOnce(LCD_SCL, LCD_SDA);
  if (detected != 0) {
    lcdAckedAtBoot = true;
    Serial.printf("[I2C] Found LCD on SWAPPED pins (SDA=%d, SCL=%d) at 0x%02X!\n", LCD_SCL, LCD_SDA, detected);
    return detected;
  }

  // Restore configured pins
  Wire.end();
  Wire.begin(LCD_SDA, LCD_SCL, 100000UL);
  Wire.setTimeOut(5);
  Serial.printf("[I2C] WARNING: No I2C ACK found! Defaulting to 0x%02X (check 5V power/jumper, GND, SDA=8, SCL=9)\n", LCD_ADDR);
  return LCD_ADDR;
}

static void enqueueLcdText(const char *text) {
  if (!lcdQueue) return;
  LcdFrame frame;
  const char *p = text;

  for (int r = 0; r < LCD_ROWS; r++) {
    int c = 0;
    while (*p && *p != '|' && *p != '\r' && *p != '\n') {
      if (c < LCD_COLS) {
        char ch = *p;
        frame.rows[r][c++] = (ch >= 32 && ch <= 126) ? ch : ' ';
      }
      p++;
    }
    while (c < LCD_COLS) {
      frame.rows[r][c++] = ' ';
    }
    frame.rows[r][LCD_COLS] = '\0';
    if (*p == '|') p++;
  }

  xQueueOverwrite(lcdQueue, &frame);
}

// Runs on Core 0 so I2C LCD writes never stall I2S audio or UDP packets on Core 1
static void lcdTask(void *param) {
  char shown[LCD_ROWS][LCD_COLS + 1];
  memset(shown, 0, sizeof(shown));
  LcdFrame current = {};
  bool hasFrame = false;

  for (;;) {
    LcdFrame incoming;
    if (xQueueReceive(lcdQueue, &incoming, pdMS_TO_TICKS(2000)) == pdTRUE) {
      current = incoming;
      hasFrame = true;
    }

    if (!lcdAckedAtBoot) {
      for (uint8_t probe : { (uint8_t)LCD_ADDR, (uint8_t)0x3F }) {
        Wire.beginTransmission(probe);
        if (Wire.endTransmission() == 0) {
          Serial.printf("[I2C] LCD came online at 0x%02X! Initializing display...\n", probe);
          lcd.begin(probe);
          lcdAckedAtBoot = true;
          memset(shown, 0, sizeof(shown));
          break;
        }
      }
    }

    if (hasFrame && lcdAckedAtBoot) {
      for (int r = 0; r < LCD_ROWS; r++) {
        if (memcmp(shown[r], current.rows[r], LCD_COLS) != 0) {
          lcd.printRow(r, current.rows[r]);
          memcpy(shown[r], current.rows[r], LCD_COLS + 1);
        }
      }
    }
  }
}

static bool initI2SBus(
#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  I2SClass &bus,
#else
  i2s_port_t port,
#endif
  int bclkPin, int wsPin, int sdPin, bool stereo
) {
#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  bus.setPins(bclkPin, wsPin, -1, sdPin);
  return bus.begin(
    I2S_MODE_STD,
    SR,
    I2S_DATA_BIT_WIDTH_32BIT,
    stereo ? I2S_SLOT_MODE_STEREO : I2S_SLOT_MODE_MONO,
    stereo ? I2S_STD_SLOT_BOTH : I2S_STD_SLOT_LEFT
  );
#else
  i2s_config_t cfg = {};
  cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
  cfg.sample_rate = SR;
  cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT;
  cfg.channel_format = stereo ? I2S_CHANNEL_FMT_RIGHT_LEFT : I2S_CHANNEL_FMT_ONLY_LEFT;
  cfg.dma_buf_count = stereo ? 8 : 6;
  cfg.dma_buf_len = 256;
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  cfg.use_apll = false;

  i2s_pin_config_t pins = {};
  pins.bck_io_num = bclkPin;
  pins.ws_io_num = wsPin;
  pins.data_out_num = I2S_PIN_NO_CHANGE;
  pins.data_in_num = sdPin;

  if (i2s_driver_install(port, &cfg, 0, nullptr) != ESP_OK) return false;
  if (i2s_set_pin(port, &pins) != ESP_OK) return false;
  i2s_zero_dma_buffer(port);
  return true;
#endif
}

static bool readI2SBus(
#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  I2SClass &bus,
#else
  i2s_port_t port,
#endif
  int32_t *buf, size_t targetBytes
) {
  size_t got = 0;
  uint8_t *dst = reinterpret_cast<uint8_t *>(buf);

  while (got < targetBytes) {
#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
    size_t n = bus.readBytes(reinterpret_cast<char *>(dst + got), targetBytes - got);
    if (n == 0) return false;
    got += n;
#else
    size_t n = 0;
    if (i2s_read(port, dst + got, targetBytes - got, &n, portMAX_DELAY) != ESP_OK || n == 0) {
      return false;
    }
    got += n;
#endif
  }
  return true;
}

static bool initI2SMic() {
#if DUAL_MIC && DUAL_I2S_BUS
  #if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  return initI2SBus(i2sMic0, MIC1_BCLK, MIC1_WS, MIC1_SD, true) &&
         initI2SBus(i2sMic1, MIC2_BCLK, MIC2_WS, MIC2_SD, true);
  #else
  return initI2SBus(I2S_NUM_0, MIC1_BCLK, MIC1_WS, MIC1_SD, true) &&
         initI2SBus(I2S_NUM_1, MIC2_BCLK, MIC2_WS, MIC2_SD, true);
  #endif
#else
  bool stereo = (DUAL_MIC != 0);
  #if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  return initI2SBus(i2sMic, MIC_BCLK, MIC_WS, MIC_SD, stereo);
  #else
  return initI2SBus(I2S_NUM_0, MIC_BCLK, MIC_WS, MIC_SD, stereo);
  #endif
#endif
}

static bool readMicBlock() {
#if DUAL_MIC && DUAL_I2S_BUS
  #if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  return readI2SBus(i2sMic0, i2sRaw0, sizeof(i2sRaw0)) &&
         readI2SBus(i2sMic1, i2sRaw1, sizeof(i2sRaw1));
  #else
  return readI2SBus(I2S_NUM_0, i2sRaw0, sizeof(i2sRaw0)) &&
         readI2SBus(I2S_NUM_1, i2sRaw1, sizeof(i2sRaw1));
  #endif
#else
  #if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  return readI2SBus(i2sMic, i2sRaw, sizeof(i2sRaw));
  #else
  return readI2SBus(I2S_NUM_0, i2sRaw, sizeof(i2sRaw));
  #endif
#endif
}

static void handleUdpControl() {
  int pktLen;
  while ((pktLen = udp.parsePacket()) > 0) {
    int n = udp.read(rxBuf, sizeof(rxBuf) - 1);
    if (n <= 0) continue;
    rxBuf[n] = '\0';

    if (rxBuf[0] == 'H') {
      bool wasActive = clientActive;
      laptopIP     = udp.remoteIP();
      laptopPort   = udp.remotePort();
      lastHelloMs  = millis();
      clientActive = true;

      if (!wasActive) {
        pktSeq = 0;
        Serial.printf("[UDP] Laptop linked: %s:%u\n", laptopIP.toString().c_str(), laptopPort);
        enqueueLcdText("LAPTOP LINKED!|SPEAK CHINESE..");
      }
    } else if (rxBuf[0] == 'T') {
      lastHelloMs = millis();
      Serial.printf("[LCD] %s\n", rxBuf + 1);
      enqueueLcdText(rxBuf + 1);
    }
  }

  if (clientActive && (millis() - lastHelloMs > HELLO_TIMEOUT_MS)) {
    clientActive = false;
    Serial.println("[UDP] Laptop heartbeat timeout; pausing audio stream.");
    String ipLine = "IP:" + (WIFI_AP_MODE ? WiFi.softAPIP().toString() : WiFi.localIP().toString());
    String msg = "WAIT FOR LAPTOP|" + ipLine;
    enqueueLcdText(msg.c_str());
  }
}

// Independent per-channel DC-blocking state (0 = Left, 1 = Right)
static int32_t hpPrevX[2] = {0, 0};
static int32_t hpPrevY[2] = {0, 0};

static void resetDcBlockers() {
  hpPrevX[0] = hpPrevX[1] = 0;
  hpPrevY[0] = hpPrevY[1] = 0;
}

static inline int16_t dcBlockSample(int32_t raw32, uint8_t ch) {
  int32_t x = raw32 >> MIC_GAIN_SHIFT;
  int32_t y = x - hpPrevX[ch] + ((hpPrevY[ch] * 252) >> 8);
  hpPrevX[ch] = x;
  hpPrevY[ch] = y;
  if (y > 32767) return 32767;
  if (y < -32768) return -32768;
  return static_cast<int16_t>(y);
}

static void checkI2SPins(const char *tag, int bclk, int ws, int sd) {
  pinMode(bclk, INPUT_PULLUP); pinMode(ws, INPUT_PULLUP); pinMode(sd, INPUT_PULLUP);
  delay(2);
  int puB = digitalRead(bclk), puW = digitalRead(ws), puD = digitalRead(sd);
  pinMode(bclk, INPUT_PULLDOWN); pinMode(ws, INPUT_PULLDOWN); pinMode(sd, INPUT_PULLDOWN);
  delay(2);
  int pdB = digitalRead(bclk), pdW = digitalRead(ws), pdD = digitalRead(sd);
  Serial.printf("[%s] Pin check PULLUP(B=%d,W=%d,D=%d) PULLDOWN(B=%d,W=%d,D=%d)\n",
                tag, puB, puW, puD, pdB, pdW, pdD);
}

#if DUAL_MIC
  #if DUAL_I2S_BUS
static void probeDualBuses(int &nz0L, int &nz0R, int &nz1L, int &nz1R,
                           int32_t &peak1, int32_t &peak2) {
  nz0L = nz0R = nz1L = nz1R = 0;
  for (int warm = 0; warm < 8; warm++) {
    readMicBlock();
    for (int i = 0; i < STEREO_FRAMES; i++) {
      if (i2sRaw0[2 * i]     != 0) nz0L++;
      if (i2sRaw0[2 * i + 1] != 0) nz0R++;
      if (i2sRaw1[2 * i]     != 0) nz1L++;
      if (i2sRaw1[2 * i + 1] != 0) nz1R++;
    }
  }
  mic1Slot = (nz0R > nz0L) ? 1 : 0;
  mic2Slot = (nz1R > nz1L) ? 1 : 0;

  resetDcBlockers();
  peak1 = peak2 = 0;
  for (int warm = 0; warm < 8; warm++) {
    readMicBlock();
    for (int i = 0; i < STEREO_FRAMES; i++) {
      if (i2sRaw0[2 * i]     != 0) nz0L++;
      if (i2sRaw0[2 * i + 1] != 0) nz0R++;
      if (i2sRaw1[2 * i]     != 0) nz1L++;
      if (i2sRaw1[2 * i + 1] != 0) nz1R++;
      int16_t y1 = dcBlockSample(i2sRaw0[2 * i + mic1Slot], 0);
      int16_t y2 = dcBlockSample(i2sRaw1[2 * i + mic2Slot], 1);
      if (warm == 7) {
        int32_t mag1 = (y1 < 0) ? -y1 : y1;
        int32_t mag2 = (y2 < 0) ? -y2 : y2;
        if (mag1 > peak1) peak1 = mag1;
        if (mag2 > peak2) peak2 = mag2;
      }
    }
  }
  mic1Slot = (nz0R > nz0L) ? 1 : 0;
  mic2Slot = (nz1R > nz1L) ? 1 : 0;
}
  #else
static void probeStereoChannels(int &nzL, int &nzR, int32_t &peakL, int32_t &peakR) {
  resetDcBlockers();
  nzL = 0;
  nzR = 0;
  peakL = 0;
  peakR = 0;
  for (int warm = 0; warm < 16; warm++) {
    readMicBlock();
    for (int i = 0; i < STEREO_FRAMES; i++) {
      if (i2sRaw[2 * i] != 0) nzL++;
      if (i2sRaw[2 * i + 1] != 0) nzR++;
      int16_t yL = dcBlockSample(i2sRaw[2 * i], 0);
      int16_t yR = dcBlockSample(i2sRaw[2 * i + 1], 1);
      if (warm == 15) {
        int32_t magL = (yL < 0) ? -yL : yL;
        int32_t magR = (yR < 0) ? -yR : yR;
        if (magL > peakL) peakL = magL;
        if (magR > peakR) peakR = magR;
      }
    }
  }
}
  #endif
#endif

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== ESP32-S3 Wearable Translator Pod Booting ===");

  // 1. Initialize I2C + auto-detect PCF8574T 20x4 LCD
  uint8_t activeAddr = scanLcdAddress();
  lcd.begin(activeAddr);

  lcdQueue = xQueueCreate(1, sizeof(LcdFrame));
  xTaskCreatePinnedToCore(lcdTask, "lcdTask", 4096, nullptr, 1, nullptr, 0);
#if DUAL_MIC
  enqueueLcdText("BOOTING S3 POD..|INIT 2x INMP441");
#else
  enqueueLcdText("BOOTING S3 POD..|INIT INMP441 MIC");
#endif

  // 2. Initialize INMP441 I2S Microphone(s)
#if DUAL_MIC && DUAL_I2S_BUS
  checkI2SPins("MIC1", MIC1_BCLK, MIC1_WS, MIC1_SD);
  checkI2SPins("MIC2", MIC2_BCLK, MIC2_WS, MIC2_SD);
#else
  checkI2SPins("MIC", MIC_BCLK, MIC_WS, MIC_SD);
#endif

  if (!initI2SMic()) {
    Serial.println("[MIC] ERROR: I2S init failed! Check BCLK/WS/SD pins");
    enqueueLcdText("I2S MIC ERROR!|CHECK I2S PINS");
    for (;;) delay(1000);
  }

  // Warm up I2S & DC blockers (~256 ms) and probe microphone channels
#if DUAL_MIC
  #if DUAL_I2S_BUS
  int nz0L = 0, nz0R = 0, nz1L = 0, nz1R = 0;
  int32_t initAcPeak1 = 0, initAcPeak2 = 0;
  probeDualBuses(nz0L, nz0R, nz1L, nz1R, initAcPeak1, initAcPeak2);
  bool hasL = (max(nz0L, nz0R) > 2000);
  bool hasR = (max(nz1L, nz1R) > 2000);
  Serial.printf("[MIC1] I2S0(4,5,6)  slot=%s | L0=0x%08lX R0=0x%08lX | nzL=%d nzR=%d | ac_peak=%ld\n",
                mic1Slot ? "R" : "L", (unsigned long)i2sRaw0[0], (unsigned long)i2sRaw0[1],
                nz0L, nz0R, (long)initAcPeak1);
  Serial.printf("[MIC2] I2S1(15,16,17) slot=%s | L0=0x%08lX R0=0x%08lX | nzL=%d nzR=%d | ac_peak=%ld\n",
                mic2Slot ? "R" : "L", (unsigned long)i2sRaw1[0], (unsigned long)i2sRaw1[1],
                nz1L, nz1R, (long)initAcPeak2);
  #else
  int32_t initAcPeakL = 0, initAcPeakR = 0;
  int nonZeroL = 0, nonZeroR = 0;
  probeStereoChannels(nonZeroL, nonZeroR, initAcPeakL, initAcPeakR);
  Serial.printf("[MIC] Dual I2S raw L0=0x%08lX R0=0x%08lX L1=0x%08lX R1=0x%08lX | ac_peak_L=%ld ac_peak_R=%ld | nzL=%d nzR=%d\n",
                (unsigned long)i2sRaw[0], (unsigned long)i2sRaw[1],
                (unsigned long)i2sRaw[2], (unsigned long)i2sRaw[3],
                (long)initAcPeakL, (long)initAcPeakR, nonZeroL, nonZeroR);

    #if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  if (!(nonZeroL > 2000 && nonZeroR > 2000)) {
    i2sMic.end();
    i2sMic.setPins(MIC_BCLK, MIC_WS, -1, MIC_SD);
    i2sMic.setInverted(false, true, false);
    if (initI2SMic()) {
      int32_t invPeakL = 0, invPeakR = 0;
      int invNzL = 0, invNzR = 0;
      probeStereoChannels(invNzL, invNzR, invPeakL, invPeakR);
      Serial.printf("[MIC] Inverted-WS probe: nzL=%d nzR=%d ac_peak_L=%ld ac_peak_R=%ld\n",
                    invNzL, invNzR, (long)invPeakL, (long)invPeakR);
      if (invNzL > 2000 && invNzR > 2000) {
        nonZeroL = invNzL;
        nonZeroR = invNzR;
        initAcPeakL = invPeakL;
        initAcPeakR = invPeakR;
      } else {
        i2sMic.end();
        i2sMic.setPins(MIC_BCLK, MIC_WS, -1, MIC_SD);
        i2sMic.setInverted(false, false, false);
        initI2SMic();
        probeStereoChannels(nonZeroL, nonZeroR, initAcPeakL, initAcPeakR);
      }
    } else {
      i2sMic.setInverted(false, false, false);
      initI2SMic();
    }
  }
    #endif

  bool hasL = (nonZeroL > 2000);
  bool hasR = (nonZeroR > 2000);
  #endif
  if (hasL && hasR) {
    streamMode = STREAM_STEREO;
  } else if (hasR) {
    streamMode = STREAM_MONO_R;
  } else if (hasL) {
    streamMode = STREAM_MONO_L;
  } else {
    streamMode = STREAM_STEREO;
  }
  Serial.printf("[MIC] Active stream mode: %s\n", streamModeName(streamMode));
#else
  int32_t initAcPeak = 0;
  for (int warm = 0; warm < 8; warm++) {
    readMicBlock();
    for (int i = 0; i < SAMPLES; i++) {
      int16_t y = dcBlockSample(i2sRaw[i], 0);
      if (warm == 7) {
        int32_t mag = (y < 0) ? -y : y;
        if (mag > initAcPeak) initAcPeak = mag;
      }
    }
  }
  Serial.printf("[MIC] Raw32 sample[0..3]: 0x%08lX 0x%08lX 0x%08lX 0x%08lX | ac_peak=%ld\n",
                (unsigned long)i2sRaw[0], (unsigned long)i2sRaw[1],
                (unsigned long)i2sRaw[2], (unsigned long)i2sRaw[3], (long)initAcPeak);
#endif

  // 3. Initialize Low-Latency Wi-Fi + UDP
  IPAddress podIP;
#if WIFI_AP_MODE
  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false);   // CRITICAL: keeps UDP latency at 2-6 ms
  WiFi.softAP(AP_SSID, AP_PASS, 1, 0, 2);
  delay(100);
  podIP = WiFi.softAPIP();
#else
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(STA_SSID, STA_PASS);
  enqueueLcdText("JOINING WIFI...|PLEASE WAIT||");
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
  }
  podIP = WiFi.localIP();
#endif

  udp.begin(UDP_PORT);
  Serial.printf("[WIFI] Ready! SSID=%s | IP=%s | UDP_PORT=%u\n",
                WIFI_AP_MODE ? AP_SSID : STA_SSID, podIP.toString().c_str(), UDP_PORT);

  String bootScreen = String(WIFI_AP_MODE ? "AP:" : "WF:") +
                      String(WIFI_AP_MODE ? AP_SSID : STA_SSID) +
                      "|IP:" + podIP.toString();
  enqueueLcdText(bootScreen.c_str());
}

void loop() {
  static uint32_t lastDiagMs = 0;
#if DUAL_MIC
  static int32_t  windowPeakL = 0;
  static int32_t  windowPeakR = 0;
  static int16_t  monoStage[MONO_SAMPLES];
  static int      monoCount = 0;
#else
  static int32_t  windowPeak = 0;
#endif

  // 1. Poll incoming 'H' keepalives and 'T' LCD frames from laptop
  handleUdpControl();

  // 2. Read one audio block from INMP441 I2S mic(s)
  if (!readMicBlock()) {
    return;
  }

#if DUAL_MIC
  size_t pktBytes = 0;
  int16_t *pcmStereo = (streamMode == STREAM_STEREO) ? reinterpret_cast<int16_t *>(txPkt + 4) : nullptr;
  for (int i = 0; i < STEREO_FRAMES; i++) {
  #if DUAL_I2S_BUS
    int16_t sL = dcBlockSample(i2sRaw0[2 * i + mic1Slot], 0);
    int16_t sR = dcBlockSample(i2sRaw1[2 * i + mic2Slot], 1);
  #else
    int16_t sL = dcBlockSample(i2sRaw[2 * i], 0);
    int16_t sR = dcBlockSample(i2sRaw[2 * i + 1], 1);
  #endif
    int32_t magL = (sL < 0) ? -sL : sL;
    int32_t magR = (sR < 0) ? -sR : sR;
    if (magL > windowPeakL) windowPeakL = magL;
    if (magR > windowPeakR) windowPeakR = magR;

    if (pcmStereo != nullptr) {
      pcmStereo[2 * i]     = sL;
      pcmStereo[2 * i + 1] = sR;
    } else if (monoCount < MONO_SAMPLES) {
      monoStage[monoCount++] = (streamMode == STREAM_MONO_L) ? sL : sR;
    }
  }
  if (pcmStereo != nullptr) {
    pktBytes = AUDIO_PKT_BYTES;
  }

  // Print periodic hardware health check over USB Serial
  if (millis() - lastDiagMs >= 2000) {
    lastDiagMs = millis();
  #if DUAL_I2S_BUS
    Serial.printf("[DIAG] lcd=0x%02X | mode=%s | mic1_peak=%ld mic2_peak=%ld/32767 | wifi_stations=%d | udp_client=%s | seq=%u\n",
  #else
    Serial.printf("[DIAG] lcd=0x%02X | mode=%s | micL_peak=%ld micR_peak=%ld/32767 | wifi_stations=%d | udp_client=%s | seq=%u\n",
  #endif
                  lcd.address(), streamModeName(streamMode),
                  (long)windowPeakL, (long)windowPeakR,
                  WiFi.softAPgetStationNum(),
                  clientActive ? "ACTIVE" : "WAITING", pktSeq);
    windowPeakL = 0;
    windowPeakR = 0;
  }

  // 3. Stream UDP audio packet when laptop is active
  if (!clientActive) {
    monoCount = 0;
    return;
  }

  if (streamMode == STREAM_STEREO) {
    txPkt[0] = 'S';
    txPkt[1] = '2';
    txPkt[2] = static_cast<uint8_t>(pktSeq & 0xFF);
    txPkt[3] = static_cast<uint8_t>((pktSeq >> 8) & 0xFF);
    pktSeq++;
  } else {
    if (monoCount < MONO_SAMPLES) {
      return;
    }
    memcpy(txPkt + 2, monoStage, MONO_SAMPLES * sizeof(int16_t));
    monoCount = 0;
    txPkt[0] = static_cast<uint8_t>(pktSeq & 0xFF);
    txPkt[1] = static_cast<uint8_t>((pktSeq >> 8) & 0xFF);
    pktSeq++;
    pktBytes = MONO_PKT_BYTES;
  }
#else
  size_t pktBytes = AUDIO_PKT_BYTES;
  // Convert 32-bit I2S samples -> DC-blocked 16-bit signed PCM with saturation
  int16_t *pcmOut = reinterpret_cast<int16_t *>(txPkt + 2);
  for (int i = 0; i < SAMPLES; i++) {
    int16_t s = dcBlockSample(i2sRaw[i], 0);
    pcmOut[i] = s;

    int32_t mag = (s < 0) ? -s : s;
    if (mag > windowPeak) windowPeak = mag;
  }

  // Print periodic hardware health check over USB Serial
  if (millis() - lastDiagMs >= 2000) {
    lastDiagMs = millis();
    Serial.printf("[DIAG] lcd=0x%02X | mic_peak=%ld/32767 | wifi_stations=%d | udp_client=%s | seq=%u\n",
                  lcd.address(), (long)windowPeak, WiFi.softAPgetStationNum(),
                  clientActive ? "ACTIVE" : "WAITING", pktSeq);
    windowPeak = 0;
  }

  // 3. Stream UDP audio packet when laptop is active
  if (!clientActive) {
    return;
  }

  txPkt[0] = static_cast<uint8_t>(pktSeq & 0xFF);
  txPkt[1] = static_cast<uint8_t>((pktSeq >> 8) & 0xFF);
  pktSeq++;
#endif

  udp.beginPacket(laptopIP, laptopPort);
  udp.write(txPkt, pktBytes);
  udp.endPacket();
}
