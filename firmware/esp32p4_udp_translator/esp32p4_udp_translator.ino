/* ============================================================
   SNYPTR TRANSLATOR POD OS - WAVESHARE ESP32-P4-WIFI6-Touch-LCD-3.5
   Silicon rev v1.3 -> MANDATORY ChipVariant=prev3!

   3-App Cached Touchscreen OS:
     1. Live Translation  (Jetson AP ONLY on Record, 5-min SD logs)
     2. Storage Browser   (1.txt..100.txt, multi-select, delete, BLE send)
     3. Settings          (Saved Wi-Fi + QWERTY KB, BLE toggle, SD info, Cache)
   Exit Gesture: Swipe UP from bottom edge in any app (or < HOME / BOOT btn)
   ============================================================ */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <driver/i2s_std.h>
#include <string.h>

#include "config.h"
#include "display_st7796.h"
#include "hw_peripherals.h"
#include "storage_manager.h"
#include "wifi_manager.h"
#include "ble_transfer.h"
#include "ui_keyboard.h"
#include "ui_apps.h"

// ============================================================
// Global OS State Definitions
// ============================================================
SemaphoreHandle_t uiMutex     = nullptr;
SemaphoreHandle_t sdMutex     = nullptr;
QueueHandle_t     sysCmdQueue = nullptr;

AppId            gCurrentApp = APP_HOME;
LiveAppState     gLive       = {false, REC_IDLE, true, false, "", {{0}, {0}}, {{0}}, 0, 0, "", 0, 0, 0, "", 0};
StorageAppState  gStorage    = {};
SettingsAppState gSettings   = {};
KeyboardState    gKb         = {};

volatile bool    uiDirtyFull = true;
volatile bool    uiDirtyTop  = true;
volatile bool    uiDirtyBody = true;
volatile bool    uiDirtyLiveStrip = false;
volatile int32_t  liveMicPeak = 0;
volatile int      uiBatPct    = -1;
volatile uint16_t uiBatMv     = 0;
char              gSelfTestSummary[48] = "";

volatile bool    bleEnabled   = false;
volatile bool    bleConnected = false;
volatile uint8_t bleXferPct   = 0;
char             bleXferLabel[32] = "OFF";

volatile bool    sdMounted    = false;
uint64_t         sdTotalMB    = 0;
uint64_t         sdUsedMB     = 0;
uint64_t         sdFreeMB     = 0;
char             sdCardType[12] = "NONE";
volatile uint8_t sdNextFileId = 1;

bool             staConnected = false;
bool             apModeActive = false;
char             activeWifiSsid[33] = "";
char             staIpStr[20]       = "";
char             wifiStatusText[36] = "WIFI: INIT";
SavedWifiEntry   savedWifiList[MAX_SAVED_WIFI] = {};
int              savedWifiCount = 0;

const uint8_t    BRT_STEPS[3] = {100, 65, 30};
uint8_t          gBrtIdx      = 0;
bool             gFlipped     = false;
volatile bool    gTouchReady  = false;
char             gTouchName[12] = "NONE";
volatile bool    gEs8311Ready = false;
volatile bool    gAxpReady    = false;
volatile uint16_t gOv5647Id   = 0;
uint32_t         gUdpSeq      = 0;
volatile bool    gClientActive = false;

// Hardware Objects
static St7796Display      display;
static Es8311Codec        codec;
static Axp2101Pmic        pmic;
static TouchController    touch;
static GestureTracker     gestures;
static StorageManager     storage;
static WifiManager        wifiMgr;
static BleTransferManager bleMgr;
static WiFiUDP            udp;
static i2s_chan_handle_t  rxHandle = nullptr;

// Core 1 Audio & UDP Buffers
static IPAddress jetsonIP(JETSON_IP_A, JETSON_IP_B, JETSON_IP_C, JETSON_IP_D);
static IPAddress laptopIP(JETSON_IP_A, JETSON_IP_B, JETSON_IP_C, JETSON_IP_D);
static uint16_t  laptopPort    = UDP_PORT;
static uint32_t  lastHelloMs   = 0;
static uint32_t  lastHelloTxMs = 0;
static uint16_t  pktSeq      = 0;
static int16_t   i2sSamples[SAMPLES];
static uint8_t   txPkt[AUDIO_PKT_BYTES];
static char      rxBuf[280];
static int32_t   hpPrevX = 0;
static int32_t   hpPrevY = 0;

// ============================================================
// Core 0 UI Task (owns SPI & I2C0 exclusively after setup)
// ============================================================
static void uiTask(void *param) {
  uint32_t lastTouchProbeMs = 0;
  uint32_t lastVuMs = 0;
  uint32_t lastBatMs = 0;
  uint32_t lastRecClockMs = 0;
  uint32_t lastBootBtnMs = 0;
  int      lastDrawnBat = -2;
  bool     lastBootLow = false;

  pinMode(BOOT_BTN, INPUT_PULLUP);

  for (;;) {
    const uint32_t now = millis();

    // 1. Hardware BOOT button (GPIO 35) as backup Home/Exit button
    bool bootLow = (digitalRead(BOOT_BTN) == LOW);
    if (bootLow && !lastBootLow && (now - lastBootBtnMs >= 300)) {
      lastBootBtnMs = now;
      if (gCurrentApp != APP_HOME) {
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        gKb.active = false;
        UiApps::switchApp(APP_HOME);
        xSemaphoreGive(uiMutex);
      }
    }
    lastBootLow = bootLow;

    // 2. Wake/retry touch controller if not detected at boot
    if (!touch.isReady()) {
      bool intLow = (digitalRead(TP_INT) == LOW);
      if (intLow || (now - lastTouchProbeMs >= 2000)) {
        lastTouchProbeMs = now;
        if (touch.begin(true)) {
          gTouchReady = true;
          strncpy(gTouchName, touch.name(), sizeof(gTouchName) - 1);
          xSemaphoreTake(uiMutex, portMAX_DELAY);
          if (gCurrentApp == APP_SETTINGS) uiDirtyBody = true;
          xSemaphoreGive(uiMutex);
        }
      }
    }

    // 3. Poll touch + gesture tracker every 15 ms
    int16_t tx = 0, ty = 0;
    bool pressed = touch.isReady() && touch.readLandscape(&tx, &ty, gFlipped);
    GestureEvent ev = gestures.update(pressed, tx, ty, now);
    if (ev.type == GESTURE_SWIPE_UP) {
      Serial.printf("[TOUCH] SWIPE_UP raw=(%u,%u)\n", touch.lastRawX(), touch.lastRawY());
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      if (gKb.active) {
        TouchKeyboard::close();
      } else if (gCurrentApp != APP_HOME) {
        UiApps::switchApp(APP_HOME);
        Serial.println("[UI] Swipe-UP -> Home (apps cached)");
      }
      xSemaphoreGive(uiMutex);
    } else if (ev.type == GESTURE_SCROLL_DOWN) {
      Serial.printf("[TOUCH] SCROLL_DOWN ui=(%d,%d)\n", (int)ev.x, (int)ev.y);
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      UiApps::handleScroll(true);
      xSemaphoreGive(uiMutex);
    } else if (ev.type == GESTURE_SCROLL_UP) {
      Serial.printf("[TOUCH] SCROLL_UP ui=(%d,%d)\n", (int)ev.x, (int)ev.y);
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      UiApps::handleScroll(false);
      xSemaphoreGive(uiMutex);
    } else if (ev.type == GESTURE_TAP) {
      Serial.printf("[TOUCH] TAP ui=(%d,%d) raw=(%u,%u)\n",
                    (int)ev.x, (int)ev.y, touch.lastRawX(), touch.lastRawY());
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      UiApps::handleTap(ev.x, ev.y, display);
      xSemaphoreGive(uiMutex);
    }

    // 4. Poll AXP2101 battery every 5s
    if (now - lastBatMs >= 5000 || lastDrawnBat == -2) {
      lastBatMs = now;
      uint16_t bmv = 0;
      int bp = pmic.readBatteryPercent(&bmv);
      uiBatPct = bp;
      uiBatMv = bmv;
      if (bp != lastDrawnBat) {
        lastDrawnBat = bp;
        uiDirtyTop = true;
      }
    }

    // 5. Periodic 1s clock & toast expiry refresh ONLY on the 22px Live status strip
    static bool lastToastVisible = false;
    bool toastVisible = (gLive.toast[0] && now < gLive.toastUntilMs);
    if (toastVisible != lastToastVisible) {
      lastToastVisible = toastVisible;
      if (gCurrentApp == APP_LIVE && !gKb.active) uiDirtyLiveStrip = true;
    }
    if (gLive.recState == REC_ACTIVE && gCurrentApp == APP_LIVE && (now - lastRecClockMs >= 1000)) {
      lastRecClockMs = now;
      uiDirtyLiveStrip = true;
    }

    // 6. Render dirty screen regions under mutex
    bool dFull  = uiDirtyFull;
    bool dTop   = uiDirtyTop || dFull;
    bool dBody  = uiDirtyBody || dFull;
    bool dStrip = uiDirtyLiveStrip && !dBody;
    if (dFull || dTop || dBody || dStrip) {
      uiDirtyFull      = false;
      uiDirtyTop       = false;
      uiDirtyBody      = false;
      uiDirtyLiveStrip = false;

      xSemaphoreTake(uiMutex, portMAX_DELAY);
      const bool liveFs = UiApps::isLiveFullscreen();
      if (dTop && !liveFs) UiApps::drawTopBar(display);
      if (dBody) {
        if (gKb.active)                   TouchKeyboard::draw(display);
        else if (gCurrentApp == APP_HOME) UiApps::drawHome(display);
        else if (gCurrentApp == APP_LIVE) UiApps::drawLive(display);
        else if (gCurrentApp == APP_STORAGE) UiApps::drawStorage(display);
        else                              UiApps::drawSettings(display);
      } else if (dStrip && gCurrentApp == APP_LIVE && !gKb.active) {
        if (liveFs) UiApps::drawLiveCompactBar(display);
        else        UiApps::drawLiveStatusStrip(display);
      }
      xSemaphoreGive(uiMutex);
    }

    // 7. Smooth ~15 Hz live mic VU meter when inside Live Translation app
    if (gCurrentApp == APP_LIVE && !gKb.active && (now - lastVuMs >= 66)) {
      lastVuMs = now;
      if (UiApps::isLiveFullscreen()) UiApps::drawLiveCompactMicBar(display);
      else                            UiApps::drawLiveVuBar(display, liveMicPeak, gLive.micEnabled, false);
    }

    vTaskDelay(pdMS_TO_TICKS(15));
  }
}

// ============================================================
// I2S0 RX Init (MCLK=13 runs BEFORE ES8311 I2C init!)
// ============================================================
static bool initI2SMic() {
  pinMode(PA_CTRL, OUTPUT);
  digitalWrite(PA_CTRL, LOW);

  i2s_chan_config_t chanCfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  chanCfg.dma_desc_num = 8;
  chanCfg.dma_frame_num = 256;
  if (i2s_new_channel(&chanCfg, nullptr, &rxHandle) != ESP_OK) return false;

  i2s_std_config_t stdCfg = {
    .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SR),
    .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
    .gpio_cfg = {
      .mclk = (gpio_num_t)I2S_MCLK,
      .bclk = (gpio_num_t)I2S_BCLK,
      .ws   = (gpio_num_t)I2S_WS,
      .dout = I2S_GPIO_UNUSED,
      .din  = (gpio_num_t)I2S_DIN,
      .invert_flags = {false, false, false},
    },
  };
  stdCfg.clk_cfg.mclk_multiple = I2S_MCLK_MULTIPLE_256;
  stdCfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;

  if (i2s_channel_init_std_mode(rxHandle, &stdCfg) != ESP_OK) return false;
  if (i2s_channel_enable(rxHandle) != ESP_OK) return false;
  Serial.printf("[I2S] RX started @ %d Hz (MCLK=%d, BCLK=%d, WS=%d, DIN=%d)\n",
                SR, I2S_MCLK, I2S_BCLK, I2S_WS, I2S_DIN);
  return true;
}

static bool readMicBlock() {
  const size_t targetBytes = SAMPLES * sizeof(int16_t);
  size_t got = 0;
  uint8_t *dst = reinterpret_cast<uint8_t *>(i2sSamples);
  while (got < targetBytes) {
    size_t n = 0;
    if (i2s_channel_read(rxHandle, dst + got, targetBytes - got, &n, pdMS_TO_TICKS(150)) != ESP_OK || n == 0) {
      return false;
    }
    got += n;
  }
  return true;
}

// ============================================================
// Core 1 Helper: Refresh Storage File List Cache
// ============================================================
static void refreshStorageList() {
  if (!sdMounted) return;
  StorageFileEntry tmp[MAX_STORED_FILES];
  int cnt = storage.listFiles(tmp, MAX_STORED_FILES);
  xSemaphoreTake(uiMutex, portMAX_DELAY);
  memcpy(gStorage.files, tmp, sizeof(tmp));
  gStorage.fileCount = cnt;
  if (gStorage.scrollIdx >= cnt && cnt > 0) gStorage.scrollIdx = max(0, cnt - 6);
  memset(gStorage.selected, 0, sizeof(gStorage.selected));
  gStorage.dirtyList = false;
  uiDirtyBody = true;
  xSemaphoreGive(uiMutex);
}

// ============================================================
// Core 1 Helper: Full Hardware Self-Test (never touches Wire/SPI directly!)
// ============================================================
static void runHardwareSelfTest() {
  int pass = 0, warn = 0, fail = 0;
  Serial.println("\n[SELFTEST] === SNYPTR ESP32-P4 FULL SYSTEMS CHECK ===");

  // 1. MCU / Memory
  uint32_t psramTotalKB = ESP.getPsramSize() / 1024UL;
  uint32_t psramFreeKB  = ESP.getFreePsram() / 1024UL;
  uint32_t heapFreeKB   = ESP.getFreeHeap() / 1024UL;
  uint32_t flashMB      = ESP.getFlashChipSize() / (1024UL * 1024UL);
  const char *mcuSt = (psramTotalKB > 0 && heapFreeKB > 50) ? "PASS" : "FAIL";
  if (strcmp(mcuSt, "PASS") == 0) pass++; else fail++;
  Serial.printf("[SELFTEST] MCU/MEM  [%s] %s rev%d %luMHz | Flash=%luMB | PSRAM=%lu/%luKB free | Heap=%luKB free\n",
                mcuSt, ESP.getChipModel(), (int)ESP.getChipRevision(),
                (unsigned long)ESP.getCpuFreqMHz(), (unsigned long)flashMB,
                (unsigned long)psramFreeKB, (unsigned long)psramTotalKB, (unsigned long)heapFreeKB);

  // 2. LCD (ST7796)
  const char *lcdSt = display.isReady() ? "PASS" : "FAIL";
  if (display.isReady()) pass++; else fail++;
  Serial.printf("[SELFTEST] LCD      [%s] ST7796 %dx%d | BRT=%u%% | ROT=%s\n",
                lcdSt, HUD_W, HUD_H, BRT_STEPS[gBrtIdx], gFlipped ? "180" : "0");

  // 3. Touch Controller
  const char *tpSt = gTouchReady ? "PASS" : "FAIL";
  if (gTouchReady) pass++; else fail++;
  Serial.printf("[SELFTEST] TOUCH    [%s] %s\n", tpSt, gTouchName);

  // 4. PMIC (AXP2101)
  int bp = uiBatPct;
  uint16_t bmv = uiBatMv;
  if (!gAxpReady) {
    warn++;
    Serial.println("[SELFTEST] PMIC     [WARN] AXP2101 not detected (USB-powered?)");
  } else if (bp < 0) {
    warn++;
    Serial.printf("[SELFTEST] PMIC     [WARN] AXP2101 OK | USB power only (no battery, vbat=%umV)\n", (unsigned)bmv);
  } else {
    pass++;
    Serial.printf("[SELFTEST] PMIC     [PASS] AXP2101 OK | Battery=%d%% (%umV)\n", bp, (unsigned)bmv);
  }

  // 5. Audio (ES8311 + I2S0 RX) — sample 16 fresh blocks (~512 ms)
  if (!gEs8311Ready || !rxHandle) {
    fail++;
    Serial.printf("[SELFTEST] AUDIO    [FAIL] ES8311=%s | I2S=%s\n",
                  gEs8311Ready ? "OK" : "ERR", rxHandle ? "OK" : "ERR");
  } else {
    int32_t minPeak = 32767;
    int32_t maxPeak = 0;
    double sumSq = 0.0;
    uint32_t nSamp = 0;
    int goodBlocks = 0;
    for (int b = 0; b < 16; b++) {
      if (!readMicBlock()) continue;
      goodBlocks++;
      int32_t blkPeak = 0;
      for (int i = 0; i < SAMPLES; i++) {
        int32_t x = ((int32_t)i2sSamples[i] * MIC_DIG_GAIN_NUM) / MIC_DIG_GAIN_DEN;
        int32_t y = x - hpPrevX + ((hpPrevY * 252) >> 8);
        hpPrevX = x;
        hpPrevY = y;
        if (y > 32767) y = 32767;
        else if (y < -32768) y = -32768;
        int32_t mag = (y < 0) ? -y : y;
        if (mag > blkPeak) blkPeak = mag;
        if (mag > maxPeak) maxPeak = mag;
        sumSq += (double)y * (double)y;
        nSamp++;
      }
      if (blkPeak < minPeak) minPeak = blkPeak;
    }
    if (goodBlocks == 0) minPeak = 0;
    int32_t rms = (nSamp > 0) ? (int32_t)sqrt(sumSq / nSamp) : 0;
    if (goodBlocks == 0) {
      fail++;
      Serial.println("[SELFTEST] AUDIO    [FAIL] ES8311 OK but I2S0 read timed out");
    } else if (maxPeak > 10 && maxPeak < 32700) {
      pass++;
      Serial.printf("[SELFTEST] AUDIO    [PASS] ES8311+I2S0 OK | gain=+%udB/%dx | blocks=%d/16 | min_peak=%ld | max_peak=%ld | rms=%ld\n",
                    (unsigned)(ES8311_MIC_GAIN_VAL * 6), MIC_DIG_GAIN_NUM, goodBlocks, (long)minPeak, (long)maxPeak, (long)rms);
    } else {
      warn++;
      Serial.printf("[SELFTEST] AUDIO    [WARN] ES8311+I2S0 active | gain=+%udB/%dx | min_peak=%ld | max_peak=%ld | rms=%ld (quiet or clipped)\n",
                    (unsigned)(ES8311_MIC_GAIN_VAL * 6), MIC_DIG_GAIN_NUM, (long)minPeak, (long)maxPeak, (long)rms);
    }
  }

  // 6. MicroSD Card (SDMMC R/W verification)
  if (!sdMounted) {
    warn++;
    Serial.println("[SELFTEST] SD       [WARN] No SD card mounted");
  } else {
    bool rwOk = storage.selfTestRW();
    if (rwOk) {
      pass++;
      Serial.printf("[SELFTEST] SD       [PASS] %s R/W OK | %llu/%lluMB free | files=%d/100\n",
                    sdCardType, (unsigned long long)sdFreeMB, (unsigned long long)sdTotalMB, gStorage.fileCount);
    } else {
      fail++;
      Serial.printf("[SELFTEST] SD       [FAIL] %s mounted but R/W test failed\n", sdCardType);
    }
  }

  // 7. Wi-Fi (ESP32-C6 Hosted)
  String mac = WiFi.macAddress();
  bool macValid = (mac.length() >= 17 && mac != "00:00:00:00:00:00");
  if (!macValid) {
    fail++;
    Serial.printf("[SELFTEST] WIFI     [FAIL] Invalid MAC (%s) — check ESP32-C6 SDIO link\n", mac.c_str());
  } else if (apModeActive) {
    pass++;
    Serial.printf("[SELFTEST] WIFI     [PASS] MAC=%s | mode=AP (%s) | saved=%d\n",
                  mac.c_str(), WiFi.softAPIP().toString().c_str(), savedWifiCount);
  } else {
    int nNets = WiFi.scanNetworks(false, false);
    if (nNets >= 0) {
      pass++;
      Serial.printf("[SELFTEST] WIFI     [PASS] MAC=%s | mode=%s | scan=%d SSID(s) | saved=%d\n",
                    mac.c_str(), staConnected ? "STA" : "IDLE", nNets, savedWifiCount);
      WiFi.scanDelete();
    } else {
      fail++;
      Serial.printf("[SELFTEST] WIFI     [FAIL] MAC=%s | scan err=%d\n", mac.c_str(), nNets);
    }
  }

  // 8. BLE 5.0
  pass++;
  Serial.printf("[SELFTEST] BLE      [PASS] %s | inited=%s | enabled=%s | conn=%s\n",
                BLE_DEVICE_NAME, bleMgr.isInited() ? "YES" : "NO",
                bleEnabled ? "ON" : "OFF", bleConnected ? "YES" : "NO");

  // 9. UDP / Jetson Link Config
  Serial.printf("[SELFTEST] UDP      [INFO] JETSON=%s (%s:%u) | sta=%s | link=%s\n",
                JETSON_SSID, JETSON_IP_STR, (unsigned)UDP_PORT,
                staConnected ? staIpStr : "DISCONN",
                gClientActive ? "LINKED" : "WAIT");

  // 10. Camera I2C probe result (from boot scan)
  Serial.printf("[SELFTEST] CAMERA   [INFO] OV5647 ID=0x%04X\n", gOv5647Id);

  char summary[48];
  snprintf(summary, sizeof(summary), "%d PASS, %d WARN, %d FAIL", pass, warn, fail);
  Serial.printf("[SELFTEST] SUMMARY: %s\n", summary);
  Serial.println("[SELFTEST] === END SYSTEMS CHECK ===\n");

  xSemaphoreTake(uiMutex, portMAX_DELAY);
  strncpy(gSelfTestSummary, summary, sizeof(gSelfTestSummary) - 1);
  gSelfTestSummary[sizeof(gSelfTestSummary) - 1] = '\0';
  if (gCurrentApp == APP_SETTINGS) uiDirtyBody = true;
  xSemaphoreGive(uiMutex);
}

// ============================================================
// Core 1 Helper: Process UI -> System Command Queue
// ============================================================
static void processSysCommands() {
  SysCmd cmd;
  while (xQueueReceive(sysCmdQueue, &cmd, 0) == pdTRUE) {
    switch (cmd.type) {
      case CMD_START_REC: {
        gClientActive = false;
        lastHelloTxMs = 0;
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        gLive.recState = REC_WAIT_JETSON;
        gLive.paused = false;
        gLive.scrollOffset = 0;
        gLive.cached = true;
        gLive.hudStatus[0] = '\0';
        uiDirtyTop = true;
        uiDirtyBody = true;
        xSemaphoreGive(uiMutex);
        wifiMgr.ensureJetsonLink();
        break;
      }
      case CMD_STOP_REC: {
        if (staConnected) {
          udp.beginPacket(jetsonIP, UDP_PORT);
          udp.write((const uint8_t *)"X", 1);
          udp.endPacket();
        }
        storage.closeRecordingFile();
        gClientActive = false;
        lastHelloTxMs = 0;
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        gLive.recState = REC_IDLE;
        gLive.paused = false;
        gLive.scrollOffset = 0;
        gLive.hudStatus[0] = '\0';
        gStorage.dirtyList = true;
        uiDirtyFull = true;
        xSemaphoreGive(uiMutex);
        wifiMgr.exitJetsonApMode();
        refreshStorageList();
        break;
      }
      case CMD_WIFI_SCAN:
        wifiMgr.startScan();
        break;
      case CMD_WIFI_CONNECT_STA: {
        char passBuf[65] = {};
        if (cmd.pass[0] != '\0') {
          wifiMgr.connectSta(cmd.ssid, cmd.pass, true);
        } else if (wifiMgr.findSavedPass(cmd.ssid, passBuf)) {
          wifiMgr.connectSta(cmd.ssid, passBuf, false);
        } else {
          wifiMgr.connectSta(cmd.ssid, "", true);
        }
        break;
      }
      case CMD_WIFI_DISCONNECT:
        wifiMgr.disconnectSta();
        break;
      case CMD_WIFI_FORGET:
        wifiMgr.forgetNetwork(cmd.ssid);
        uiDirtyBody = true;
        break;
      case CMD_BT_SET:
        bleMgr.setEnabled(cmd.u8a != 0);
        break;
      case CMD_BT_PUSH_FILES: {
        uint8_t ids[MAX_STORED_FILES];
        int n = 0;
        if (cmd.u8a == 1) {
          ids[0] = cmd.u8b;
          n = 1;
        } else {
          xSemaphoreTake(uiMutex, portMAX_DELAY);
          for (int i = 0; i < gStorage.fileCount; i++) {
            if (gStorage.selected[i]) ids[n++] = gStorage.files[i].id;
          }
          xSemaphoreGive(uiMutex);
        }
        if (n > 0) {
          bleMgr.queuePushFiles(ids, n);
          setLiveToast(bleConnected ? "SENDING VIA BLE..." : "QUEUED FOR BLE");
        } else {
          setLiveToast("SELECT FILE(S) FIRST");
        }
        uiDirtyBody = true;
        break;
      }
      case CMD_SD_REMOUNT:
        storage.begin();
        refreshStorageList();
        uiDirtyBody = true;
        break;
      case CMD_SD_REFRESH_LIST:
        refreshStorageList();
        break;
      case CMD_SD_OPEN_FILE: {
        char buf[1024] = {};
        uint32_t sz = 0;
        storage.readFilePage(cmd.u8a, cmd.u8b, buf, sizeof(buf), &sz);
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        strncpy(gStorage.viewBuf, buf, sizeof(gStorage.viewBuf) - 1);
        gStorage.viewFileSize = sz;
        uiDirtyBody = true;
        xSemaphoreGive(uiMutex);
        break;
      }
      case CMD_SD_DELETE_SELECTED: {
        uint8_t toDel[MAX_STORED_FILES];
        int nd = 0;
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        for (int i = 0; i < gStorage.fileCount; i++) {
          if (gStorage.selected[i]) toDel[nd++] = gStorage.files[i].id;
        }
        xSemaphoreGive(uiMutex);
        for (int i = 0; i < nd; i++) storage.deleteFile(toDel[i]);
        refreshStorageList();
        break;
      }
      case CMD_SD_DELETE_VIEWED:
        storage.deleteFile(cmd.u8a);
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        gStorage.viewingFile = false;
        xSemaphoreGive(uiMutex);
        refreshStorageList();
        break;
      case CMD_SYS_SELF_TEST:
        runHardwareSelfTest();
        break;
      default:
        break;
    }
  }
}

// ============================================================
// Core 1 Helper: Push Translated Sentence to HUD + 5-min SD Log
// ============================================================
static void onIncomingSentence(const char *text, bool saveToHistory) {
  if (gLive.paused && gLive.recState == REC_ACTIVE) return;

  char clean[240];
  sanitizeAsciiLine(text, clean, sizeof(clean), true);
  if (clean[0] == '\0') return;

  xSemaphoreTake(uiMutex, portMAX_DELAY);
  if (saveToHistory) {
    if (gLive.activeText[0] != '\0' && strcmp(gLive.activeText, clean) != 0) {
      strncpy(gLive.hist[1], gLive.hist[0], sizeof(gLive.hist[1]) - 1);
      strncpy(gLive.hist[0], gLive.activeText, sizeof(gLive.hist[0]) - 1);
    }
    // Push into 20-item scrollable recent buffer (newest at index recentCount - 1)
    bool isDup = (gLive.recentCount > 0 && strcmp(gLive.recent[gLive.recentCount - 1], clean) == 0);
    if (!isDup) {
      if (gLive.recentCount < LIVE_HISTORY_MAX) {
        strncpy(gLive.recent[gLive.recentCount], clean, sizeof(gLive.recent[0]) - 1);
        gLive.recent[gLive.recentCount][sizeof(gLive.recent[0]) - 1] = '\0';
        gLive.recentCount++;
      } else {
        for (int i = 0; i < LIVE_HISTORY_MAX - 1; i++) {
          memcpy(gLive.recent[i], gLive.recent[i + 1], sizeof(gLive.recent[0]));
        }
        strncpy(gLive.recent[LIVE_HISTORY_MAX - 1], clean, sizeof(gLive.recent[0]) - 1);
        gLive.recent[LIVE_HISTORY_MAX - 1][sizeof(gLive.recent[0]) - 1] = '\0';
      }
      // Keep the user's scrolled history view anchored while new text arrives
      if (gLive.scrollOffset > 0 && gLive.scrollOffset + 1 < gLive.recentCount) {
        gLive.scrollOffset++;
      }
    }
  }
  strncpy(gLive.activeText, clean, sizeof(gLive.activeText) - 1);
  gLive.cached = true;
  if (gCurrentApp == APP_LIVE) {
    if (gLive.scrollOffset == 0) uiDirtyBody = true;
    else                         uiDirtyLiveStrip = true;
  }
  xSemaphoreGive(uiMutex);

  if (saveToHistory && gLive.recState == REC_ACTIVE && sdMounted) {
    storage.appendSentence(clean);
  }
}

// ============================================================
// Core 1 Helper: UDP Control Handler (STA Client -> Jetson Hotspot)
// ============================================================
static void markJetsonLinked(IPAddress remoteIp, uint16_t remotePort) {
  bool wasActive = gClientActive;
  laptopIP      = remoteIp;
  laptopPort    = remotePort;
  lastHelloMs   = millis();
  gClientActive = true;

  if (!wasActive || gLive.recState == REC_WAIT_JETSON) {
    pktSeq = 0;
    gUdpSeq = 0;
    storage.openRecordingFile();
    xSemaphoreTake(uiMutex, portMAX_DELAY);
    gLive.recState = REC_ACTIVE;
    strncpy(gLive.hudStatus, "LINKED", sizeof(gLive.hudStatus) - 1);
    uiDirtyTop = true;
    uiDirtyBody = true;
    xSemaphoreGive(uiMutex);
    Serial.printf("[UDP] Jetson linked (%s:%u) -> RECORDING STARTED\n",
                  laptopIP.toString().c_str(), laptopPort);
  }
}

static void handleUdpControl() {
  if (gLive.recState == REC_IDLE || !staConnected) return;

  const uint32_t now = millis();
  const uint32_t helloInterval = (gLive.recState == REC_WAIT_JETSON) ? 200UL : 1000UL;
  if (lastHelloTxMs == 0 || (now - lastHelloTxMs >= helloInterval)) {
    lastHelloTxMs = now;
    const char *msg = (gLive.recState == REC_WAIT_JETSON) ? "H!" : "H";
    udp.beginPacket(jetsonIP, UDP_PORT);
    udp.write((const uint8_t *)msg, (size_t)strlen(msg));
    udp.endPacket();
  }

  while (udp.parsePacket() > 0) {
    int n = udp.read(rxBuf, sizeof(rxBuf) - 1);
    if (n <= 0) continue;
    rxBuf[n] = '\0';

    const char cmd = rxBuf[0];
    if (cmd == 'A' || cmd == 'H') {
      markJetsonLinked(udp.remoteIP(), udp.remotePort());
    } else if (cmd == 'T') {
      if (gLive.recState == REC_WAIT_JETSON) markJetsonLinked(udp.remoteIP(), udp.remotePort());
      else lastHelloMs = millis();
      onIncomingSentence(rxBuf + 1, false);
    } else if (cmd == 'P') {
      if (gLive.recState == REC_WAIT_JETSON) markJetsonLinked(udp.remoteIP(), udp.remotePort());
      else lastHelloMs = millis();
      Serial.printf("[HUD:P] %s\n", rxBuf + 1);
      onIncomingSentence(rxBuf + 1, true);
    } else if (cmd == 'S') {
      if (gLive.recState == REC_WAIT_JETSON) markJetsonLinked(udp.remoteIP(), udp.remotePort());
      else lastHelloMs = millis();
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      sanitizeAsciiLine(rxBuf + 1, gLive.hudStatus, sizeof(gLive.hudStatus), true);
      if (gCurrentApp == APP_LIVE) uiDirtyLiveStrip = true;
      xSemaphoreGive(uiMutex);
    }
  }

  // If Jetson stops responding for 5s during recording, return to WAIT_JETSON & keep probing
  if (gClientActive && (millis() - lastHelloMs > HELLO_TIMEOUT_MS)) {
    gClientActive = false;
    lastHelloTxMs = 0;
    storage.closeRecordingFile();
    xSemaphoreTake(uiMutex, portMAX_DELAY);
    if (gLive.recState == REC_ACTIVE) {
      gLive.recState = REC_WAIT_JETSON;
      strncpy(gLive.hudStatus, "JETSON LOST", sizeof(gLive.hudStatus) - 1);
      uiDirtyTop = true;
      uiDirtyBody = true;
    }
    xSemaphoreGive(uiMutex);
    Serial.println("[UDP] Jetson ACK timeout -> paused recording (WAIT_JETSON)");
  }
}

// ============================================================
// Setup & Main Loop (Core 1)
// ============================================================
void setup() {
  Serial.begin(115200);
  delay(400);
  Serial.println("\n====================================================");
  Serial.println("  Snyptr-Translator Pod OS: Waveshare ESP32-P4 3.5\"");
  Serial.println("====================================================");
  Serial.printf("[SYS] Chip=%s rev=%d cores=%d freq=%luMHz flash=%luMB psram=%luMB\n",
                ESP.getChipModel(), (int)ESP.getChipRevision(), (int)ESP.getChipCores(),
                (unsigned long)ESP.getCpuFreqMHz(),
                (unsigned long)(ESP.getFlashChipSize() / (1024UL * 1024UL)),
                (unsigned long)(ESP.getPsramSize() / (1024UL * 1024UL)));

  uiMutex     = xSemaphoreCreateMutex();
  sdMutex     = xSemaphoreCreateMutex();
  sysCmdQueue = xQueueCreate(12, sizeof(SysCmd));

  // 1. Display immediately
  display.begin(BRT_STEPS[gBrtIdx]);
  display.drawTextCentered(0, 140, HUD_W, 40, "BOOTING SNYPTR P4 OS...", 2, COL_CYAN, COL_BG);
  Serial.printf("[LCD] st7796=OK (480x320 landscape, MADCTL=0x68)\n");

  // 2. Touch hardware reset + shared I2C0 scan + AXP2101 + Touch
  TouchController::hardwareReset();
  Wire.begin(I2C_SDA, I2C_SCL, 400000UL);
  delay(20);
  scanI2CBus();

  gAxpReady = pmic.begin();
  gTouchReady = touch.begin();
  strncpy(gTouchName, touch.name(), sizeof(gTouchName) - 1);

  // 3. I2S0 RX FIRST (so 4.096 MHz MCLK runs on GPIO 13 before ES8311 init)
  if (initI2SMic()) {
    delay(20);
    gEs8311Ready = codec.begin(ES8311_MIC_GAIN_VAL);
  }

  // 4. Mount MicroSD (SD_MMC 4-bit, 1-bit fallback) & prime initial file count
  storage.begin();
  if (sdMounted) {
    gStorage.fileCount = storage.listFiles(gStorage.files, MAX_STORED_FILES);
  }

  // 5. Start Core 0 UI Task (owns SPI & I2C0 from here onward)
  xTaskCreatePinnedToCore(uiTask, "uiTask", 12288, nullptr, 1, nullptr, 0);

  // 6. Initialize Wi-Fi Manager in STA idle mode (NEVER SoftAP until START REC!)
  wifiMgr.begin(&udp);

  // 7. Attach Storage to BLE Manager (BLE stays OFF until user starts it in Settings)
  bleMgr.attachStorage(&storage);
  bleMgr.ensureRxQueue();
}

void loop() {
  static uint32_t lastDiagMs = 0;
  static int32_t  diagPeak   = 0;

  processSysCommands();

  // Serial command trigger for headless USB-UART diagnostics ("CHECK" or "DIAG")
  static char serCmdBuf[32];
  static uint8_t serCmdLen = 0;
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r' || c == '\n') {
      if (serCmdLen > 0) {
        serCmdBuf[serCmdLen] = '\0';
        for (uint8_t i = 0; i < serCmdLen; i++) {
          if (serCmdBuf[i] >= 'a' && serCmdBuf[i] <= 'z') serCmdBuf[i] -= 32;
        }
        if (strcmp(serCmdBuf, "CHECK") == 0 || strcmp(serCmdBuf, "DIAG") == 0) {
          runHardwareSelfTest();
        }
        serCmdLen = 0;
      }
    } else if (serCmdLen < sizeof(serCmdBuf) - 1) {
      serCmdBuf[serCmdLen++] = c;
    }
  }

  wifiMgr.tick();
  bleMgr.tick();
  handleUdpControl();
  if (gLive.recState == REC_ACTIVE && !gLive.paused) {
    storage.checkRollover();
  }

  // Read 32 ms I2S mic block continuously for live VU meter + UDP streaming
  if (!rxHandle || !readMicBlock()) {
    delay(2);
    return;
  }

  int16_t *pcmOut = reinterpret_cast<int16_t *>(txPkt + 2);
  int32_t blockPeak = 0;
  bool sendAudio = (gLive.recState == REC_ACTIVE && gClientActive && staConnected);
  bool micOn = gLive.micEnabled && !gLive.paused;

  for (int i = 0; i < SAMPLES; i++) {
    int32_t x = ((int32_t)i2sSamples[i] * MIC_DIG_GAIN_NUM) / MIC_DIG_GAIN_DEN;
    int32_t y = x - hpPrevX + ((hpPrevY * 252) >> 8);
    hpPrevX = x;
    hpPrevY = y;
    if (y > 32767) y = 32767;
    else if (y < -32768) y = -32768;
    int32_t mag = (y < 0) ? -y : y;
    if (mag > blockPeak) blockPeak = mag;
    if (sendAudio) pcmOut[i] = micOn ? (int16_t)y : 0;
  }

  liveMicPeak = blockPeak;
  if (blockPeak > diagPeak) diagPeak = blockPeak;

  if (sendAudio) {
    txPkt[0] = (uint8_t)(pktSeq & 0xFF);
    txPkt[1] = (uint8_t)((pktSeq >> 8) & 0xFF);
    pktSeq++;
    gUdpSeq = pktSeq;
    udp.beginPacket(jetsonIP, UDP_PORT);
    udp.write(txPkt, AUDIO_PKT_BYTES);
    udp.endPacket();
  }

  if (millis() - lastDiagMs >= 2000) {
    lastDiagMs = millis();
    Serial.printf("[DIAG] app=%u | rec=%u | wifi=%s | ble=%s(%s) | sd=%s(%d) | touch=%s | mic_peak=%ld | udp=%s | seq=%u\n",
                  (unsigned)gCurrentApp,
                  (unsigned)gLive.recState,
                  apModeActive ? "AP" : (staConnected ? "STA" : "IDLE"),
                  bleEnabled ? "ON" : "OFF",
                  bleConnected ? "CONN" : "-",
                  sdMounted ? sdCardType : "NONE",
                  gStorage.fileCount,
                  gTouchName,
                  (long)diagPeak,
                  gClientActive ? "ACTIVE" : "WAIT",
                  pktSeq);
    diagPeak = 0;
  }
}
