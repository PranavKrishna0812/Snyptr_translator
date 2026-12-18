/* ============================================================
   WEARABLE POD - FINAL WIRING (ESP32-S3)
   Power off and unplug USB before changing any wire.

   --- LCD 20x4 (I2C backpack PCF8574T) ---
   LCD GND  -> ESP32-S3 GND
   LCD VCC  -> ESP32-S3 5V     (NOT 3V3)
   LCD SDA  -> ESP32-S3 GPIO 8
   LCD SCL  -> ESP32-S3 GPIO 9
   Contrast: turn the blue pot on the backpack until text is clear.

   --- INMP441 MIC (I2S) ---
   MIC VDD  -> ESP32-S3 3V3    (NOT 5V, it can damage the mic)
   MIC GND  -> ESP32-S3 GND
   MIC SCK  -> ESP32-S3 GPIO 4   (bit clock)
   MIC WS   -> ESP32-S3 GPIO 5   (word select / L-R clock)
   MIC SD   -> ESP32-S3 GPIO 6   (data out of the mic)
   MIC L/R  -> ESP32-S3 GND      (left channel)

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

// ---- INMP441 microphone ----
#define MIC_BCLK  4
#define MIC_WS    5
#define MIC_SD    6

// ---- Audio settings (must match the laptop code) ----
#define SAMPLES   512      // 32 ms per packet at 16 kHz
#define SR        16000

// Digital mic gain shift (32-bit I2S frame -> 16-bit signed PCM):
// 14 = +12 dB gain (ideal for 0.3m - 2m speech on INMP441).
// Use 13 for louder far-field sensitivity, or 15-16 if close speech clips.
#define MIC_GAIN_SHIFT   14

// ---- Wi-Fi UDP settings (matches src/esp32_mic.py & src/lcd_main.py) ----
#define WIFI_AP_MODE     1
const char *AP_SSID    = "Translator-Pod";
const char *AP_PASS    = "12345678";          // WPA2 password (min 8 chars)

const char *STA_SSID   = "YourHotspotName";   // Only used if WIFI_AP_MODE == 0
const char *STA_PASS   = "YourHotspotPass";

const uint16_t UDP_PORT         = 5005;
const uint32_t HELLO_TIMEOUT_MS = 5000UL;
#define AUDIO_PKT_BYTES  (2 + SAMPLES * 2)    // 1026 bytes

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
static I2SClass i2sMic;
#endif

static IPAddress laptopIP;
static uint16_t  laptopPort   = 0;
static uint32_t  lastHelloMs  = 0;
static bool      clientActive = false;
static uint16_t  pktSeq       = 0;

static int32_t   i2sRaw[SAMPLES];
static uint8_t   txPkt[AUDIO_PKT_BYTES];
static char      rxBuf[256];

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

static bool initI2SMic() {
#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  i2sMic.setPins(MIC_BCLK, MIC_WS, -1, MIC_SD);
  return i2sMic.begin(
    I2S_MODE_STD,
    SR,
    I2S_DATA_BIT_WIDTH_32BIT,
    I2S_SLOT_MODE_MONO,
    I2S_STD_SLOT_LEFT
  );
#else
  i2s_config_t cfg = {};
  cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
  cfg.sample_rate = SR;
  cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT;
  cfg.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  cfg.dma_buf_count = 6;
  cfg.dma_buf_len = 256;
  cfg.use_apll = false;

  i2s_pin_config_t pins = {};
  pins.bck_io_num = MIC_BCLK;
  pins.ws_io_num = MIC_WS;
  pins.data_out_num = I2S_PIN_NO_CHANGE;
  pins.data_in_num = MIC_SD;

  if (i2s_driver_install(I2S_NUM_0, &cfg, 0, nullptr) != ESP_OK) return false;
  if (i2s_set_pin(I2S_NUM_0, &pins) != ESP_OK) return false;
  i2s_zero_dma_buffer(I2S_NUM_0);
  return true;
#endif
}

static bool readMicBlock() {
  const size_t targetBytes = SAMPLES * sizeof(int32_t);
  size_t got = 0;
  uint8_t *dst = reinterpret_cast<uint8_t *>(i2sRaw);

  while (got < targetBytes) {
#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
    size_t n = i2sMic.readBytes(reinterpret_cast<char *>(dst + got), targetBytes - got);
    if (n == 0) return false;
    got += n;
#else
    size_t n = 0;
    if (i2s_read(I2S_NUM_0, dst + got, targetBytes - got, &n, portMAX_DELAY) != ESP_OK || n == 0) {
      return false;
    }
    got += n;
#endif
  }
  return true;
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

static int32_t hpPrevX = 0;
static int32_t hpPrevY = 0;

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== ESP32-S3 Wearable Translator Pod Booting ===");

  // 1. Initialize I2C + auto-detect PCF8574T 20x4 LCD
  uint8_t activeAddr = scanLcdAddress();
  lcd.begin(activeAddr);

  lcdQueue = xQueueCreate(1, sizeof(LcdFrame));
  xTaskCreatePinnedToCore(lcdTask, "lcdTask", 4096, nullptr, 1, nullptr, 0);
  enqueueLcdText("BOOTING S3 POD..|INIT INMP441 MIC");

  // 2. Initialize INMP441 I2S Microphone
  if (!initI2SMic()) {
    Serial.println("[MIC] ERROR: I2S init failed! Check BCLK=4, WS=5, SD=6");
    enqueueLcdText("I2S MIC ERROR!|BCLK4 WS5 SD6");
    for (;;) delay(1000);
  }

  // Warm up I2S & DC blocker (~250 ms) and inspect raw I2S words
  int32_t initAcPeak = 0;
  for (int warm = 0; warm < 8; warm++) {
    readMicBlock();
    for (int i = 0; i < SAMPLES; i++) {
      int32_t x = i2sRaw[i] >> MIC_GAIN_SHIFT;
      int32_t y = x - hpPrevX + ((hpPrevY * 252) >> 8);
      hpPrevX = x;
      hpPrevY = y;
      if (warm == 7) {
        int32_t mag = (y < 0) ? -y : y;
        if (mag > initAcPeak) initAcPeak = mag;
      }
    }
  }
  Serial.printf("[MIC] Raw32 sample[0..3]: 0x%08lX 0x%08lX 0x%08lX 0x%08lX | ac_peak=%ld\n",
                (unsigned long)i2sRaw[0], (unsigned long)i2sRaw[1],
                (unsigned long)i2sRaw[2], (unsigned long)i2sRaw[3], (long)initAcPeak);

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
  static int32_t  windowPeak = 0;

  // 1. Poll incoming 'H' keepalives and 'T' LCD frames from laptop
  handleUdpControl();

  // 2. Read one 32 ms block (512 samples @ 16 kHz) from INMP441
  if (!readMicBlock()) {
    return;
  }

  // Convert 32-bit I2S samples -> DC-blocked 16-bit signed PCM with saturation
  int16_t *pcmOut = reinterpret_cast<int16_t *>(txPkt + 2);
  for (int i = 0; i < SAMPLES; i++) {
    int32_t x = i2sRaw[i] >> MIC_GAIN_SHIFT;
    int32_t y = x - hpPrevX + ((hpPrevY * 252) >> 8);
    hpPrevX = x;
    hpPrevY = y;

    int32_t clamped = y;
    if (clamped > 32767) clamped = 32767;
    else if (clamped < -32768) clamped = -32768;
    pcmOut[i] = static_cast<int16_t>(clamped);

    int32_t mag = (clamped < 0) ? -clamped : clamped;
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

  udp.beginPacket(laptopIP, laptopPort);
  udp.write(txPkt, AUDIO_PKT_BYTES);
  udp.endPacket();
}
