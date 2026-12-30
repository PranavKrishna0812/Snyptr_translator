#pragma once

#include <Arduino.h>
#include <stdint.h>

// ============================================================
// Hardware Pin Mapping (Waveshare ESP32-P4-WIFI6-Touch-LCD-3.5)
// Verified against official schematic & live COM11 (rev v1.3)
// ============================================================

// ST7796 3.5" IPS SPI LCD
#define LCD_MOSI      20
#define LCD_SCLK      21
#define LCD_CS        23
#define LCD_DC        26
#define LCD_RST       27
#define LCD_BL        28
#define HUD_W         480
#define HUD_H         320
#define LCD_SPI_HZ    40000000UL
#define BL_PWM_HZ     5000UL
#define BL_PWM_BITS   10

// Shared I2C Bus 0
#define I2C_SDA       7
#define I2C_SCL       8
#define TP_RST        50
#define TP_INT        29
#define BOOT_BTN      35

#define ES8311_ADDR   0x18
#define AXP2101_ADDR  0x34
#define OV5647_ADDR   0x36
#define FT6336_ADDR   0x38
#define CST816_ADDR   0x15
#define GT911_ADDR_1  0x5D
#define GT911_ADDR_2  0x14

// ES8311 Audio Codec I2S0
#define I2S_MCLK      13
#define I2S_BCLK      12
#define I2S_WS        10
#define I2S_DIN       11
#define I2S_DOUT      9
#define PA_CTRL       53

// MicroSD Card (SDMMC 4-bit, SDIO 3.0)
#define SD_CLK        43
#define SD_CMD        44
#define SD_D0         39
#define SD_D1         40
#define SD_D2         41
#define SD_D3         42

// ============================================================
// Audio, Network, Storage & BLE Constants
// ============================================================
#define SR                  16000
#define SAMPLES             512
#define AUDIO_PKT_BYTES     (2 + SAMPLES * 2) // 1026 bytes

// ES8311 analog mic PGA gain: 0=0dB .. 5=+30dB .. 7=+42dB
#define ES8311_MIC_GAIN_VAL 5
#define MIC_DIG_GAIN_NUM    2
#define MIC_DIG_GAIN_DEN    1

// Jetson Hotspot credentials (ESP32-P4 connects as STA client from boot)
static const char    *JETSON_SSID      = "Snyptr-Jetson";
static const char    *JETSON_PASS      = "12345678";
static const uint8_t  JETSON_IP_A      = 10;
static const uint8_t  JETSON_IP_B      = 42;
static const uint8_t  JETSON_IP_C      = 0;
static const uint8_t  JETSON_IP_D      = 1;
static const char    *JETSON_IP_STR    = "10.42.0.1";
static const uint16_t UDP_PORT         = 5005;
static const uint32_t HELLO_TIMEOUT_MS = 5000UL;
// Legacy alias for diagnostic labels
static const char    *AP_SSID          = JETSON_SSID;
static const char    *AP_PASS          = JETSON_PASS;

// SD Storage (5-minute rolling logs numbered 1.txt..100.txt)
static const char    *TRANS_DIR        = "/translations";
static const uint32_t ROLLOVER_MS      = 300000UL; // 5 minutes
static const int      MAX_STORED_FILES = 100;
static const int      MAX_SAVED_WIFI   = 10;
static const int      MAX_SCAN_NETS    = 16;
static const int      LIVE_HISTORY_MAX = 20;

// BLE Nordic UART GATT UUIDs (for Web Bluetooth + Python receivers)
static const char *BLE_DEVICE_NAME   = "Snyptr-P4-Pod";
static const char *BLE_SVC_UUID      = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E";
static const char *BLE_RX_CHAR_UUID  = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"; // Write (Client -> Pod)
static const char *BLE_TX_CHAR_UUID  = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"; // Notify (Pod -> Client)

// ============================================================
// RGB565 Theme Palette
// ============================================================
static constexpr uint16_t rgb565(uint8_t r, uint8_t g, uint8_t b) {
  return ((uint16_t)(r & 0xF8) << 8) | ((uint16_t)(g & 0xFC) << 3) | (b >> 3);
}

static constexpr uint16_t COL_BG        = rgb565(7, 11, 18);     // #070B12
static constexpr uint16_t COL_BLACK     = 0x0000;
static constexpr uint16_t COL_WHITE     = 0xFFFF;
static constexpr uint16_t COL_TOPBAR    = rgb565(16, 24, 36);    // #101824
static constexpr uint16_t COL_CARD      = rgb565(17, 26, 40);    // #111A28
static constexpr uint16_t COL_CARD_HI   = rgb565(24, 38, 58);    // #18263A
static constexpr uint16_t COL_HISTORY   = rgb565(11, 16, 23);    // #0B1017
static constexpr uint16_t COL_VU_BG     = rgb565(13, 20, 31);    // #0D141F
static constexpr uint16_t COL_DIVIDER   = rgb565(34, 48, 68);    // #223044
static constexpr uint16_t COL_BTN_BG    = rgb565(22, 34, 52);    // #162234
static constexpr uint16_t COL_BTN_ACT   = rgb565(24, 68, 108);   // #18446C
static constexpr uint16_t COL_GREEN_BG  = rgb565(20, 108, 67);   // #146C43
static constexpr uint16_t COL_RED_BG    = rgb565(145, 28, 38);   // #911C26
static constexpr uint16_t COL_AMBER_BG  = rgb565(153, 99, 0);    // #996300
static constexpr uint16_t COL_CYAN      = rgb565(0, 212, 255);   // #00D4FF
static constexpr uint16_t COL_GREEN     = rgb565(0, 230, 118);   // #00E676
static constexpr uint16_t COL_AMBER     = rgb565(255, 202, 40);  // #FFCA28
static constexpr uint16_t COL_RED       = rgb565(255, 82, 82);   // #FF5252
static constexpr uint16_t COL_BLUE      = rgb565(56, 152, 255);  // #3898FF
static constexpr uint16_t COL_SILVER    = rgb565(148, 163, 184); // #94A3B8
static constexpr uint16_t COL_DIM       = rgb565(96, 114, 136);  // #607288

// ============================================================
// OS Enums & Core 0 -> Core 1 Command Queue
// ============================================================
enum AppId : uint8_t {
  APP_HOME = 0,
  APP_LIVE = 1,
  APP_STORAGE = 2,
  APP_SETTINGS = 3
};

enum RecState : uint8_t {
  REC_IDLE = 0,
  REC_WAIT_JETSON = 1,
  REC_ACTIVE = 2
};

enum SettingsTab : uint8_t {
  TAB_WIFI = 0,
  TAB_BT = 1,
  TAB_SD = 2,
  TAB_SYS = 3
};

enum SysCmdType : uint8_t {
  CMD_NONE = 0,
  CMD_START_REC,
  CMD_STOP_REC,
  CMD_WIFI_SCAN,
  CMD_WIFI_CONNECT_STA,
  CMD_WIFI_DISCONNECT,
  CMD_WIFI_FORGET,
  CMD_BT_SET,
  CMD_BT_PUSH_FILES,
  CMD_SD_REMOUNT,
  CMD_SD_REFRESH_LIST,
  CMD_SD_DELETE_SELECTED,
  CMD_SD_OPEN_FILE,
  CMD_SD_DELETE_VIEWED,
  CMD_SYS_SELF_TEST
};

struct SysCmd {
  SysCmdType type;
  uint8_t    u8a;
  uint8_t    u8b;
  char       ssid[33];
  char       pass[65];
};

// ============================================================
// Cached App State Structs (kept in RAM until CLEAR CACHE)
// ============================================================
struct LiveAppState {
  bool     cached;
  RecState recState;
  bool     micEnabled;
  bool     paused;
  char     activeText[240];
  char     hist[2][240];
  char     recent[LIVE_HISTORY_MAX][240];
  int      recentCount;
  int      scrollOffset; // 0 = live real-time view, 1..recentCount-1 = scrolled recent text
  char     hudStatus[40];
  uint8_t  currentFileId;
  uint32_t recChunkStartMs;
  uint32_t savedBytesThisFile;
  char     toast[48];
  uint32_t toastUntilMs;
};

struct StorageFileEntry {
  uint8_t  id;
  uint32_t size;
  char     preview[28];
};

struct StorageAppState {
  bool             cached;
  StorageFileEntry files[MAX_STORED_FILES];
  int              fileCount;
  bool             selected[MAX_STORED_FILES];
  int              scrollIdx;
  bool             viewingFile;
  uint8_t          viewFileId;
  int              viewPage;
  char             viewBuf[1024];
  uint32_t         viewFileSize;
  bool             dirtyList;
};

struct WifiScanEntry {
  char   ssid[33];
  int8_t rssi;
  bool   open;
  bool   saved;
};

struct SettingsAppState {
  bool          cached;
  SettingsTab   tab;
  WifiScanEntry scanList[MAX_SCAN_NETS];
  int           scanCount;
  int           scanScroll;
  bool          scanning;
  bool          showSavedList;
};

struct KeyboardState {
  bool    active;
  char    title[36];
  char    targetSsid[33];
  char    input[65];
  uint8_t mode; // 0=lower, 1=upper, 2=num/sym
};

struct SavedWifiEntry {
  char ssid[33];
  char pass[65];
};

// Shared OS State (defined in esp32p4_udp_translator.ino)
extern SemaphoreHandle_t uiMutex;
extern SemaphoreHandle_t sdMutex;
extern QueueHandle_t     sysCmdQueue;

extern AppId            gCurrentApp;
extern LiveAppState     gLive;
extern StorageAppState  gStorage;
extern SettingsAppState gSettings;
extern KeyboardState    gKb;

extern volatile bool    uiDirtyFull;
extern volatile bool    uiDirtyTop;
extern volatile bool    uiDirtyBody;
extern volatile bool    uiDirtyLiveStrip;
extern volatile int32_t  liveMicPeak;
extern volatile int      uiBatPct;
extern volatile uint16_t uiBatMv;
extern char              gSelfTestSummary[48];

extern volatile bool    bleEnabled;
extern volatile bool    bleConnected;
extern volatile uint8_t bleXferPct;
extern char             bleXferLabel[32];

extern volatile bool    sdMounted;
extern uint64_t         sdTotalMB;
extern uint64_t         sdUsedMB;
extern uint64_t         sdFreeMB;
extern char             sdCardType[12];
extern volatile uint8_t sdNextFileId;

extern bool             staConnected;
extern bool             apModeActive;
extern char             activeWifiSsid[33];
extern char             staIpStr[20];
extern char             wifiStatusText[36];
extern SavedWifiEntry   savedWifiList[MAX_SAVED_WIFI];
extern int              savedWifiCount;

extern const uint8_t    BRT_STEPS[3];
extern uint8_t          gBrtIdx;
extern bool             gFlipped;
extern volatile bool    gTouchReady;
extern char             gTouchName[12];
extern volatile bool    gEs8311Ready;
extern volatile bool    gAxpReady;
extern volatile uint16_t gOv5647Id;
extern uint32_t         gUdpSeq;
extern volatile bool    gClientActive;

static inline bool sendSysCmd(SysCmdType t, uint8_t a = 0, uint8_t b = 0, const char *ssid = nullptr, const char *pass = nullptr) {
  if (!sysCmdQueue) return false;
  SysCmd cmd = {};
  cmd.type = t;
  cmd.u8a = a;
  cmd.u8b = b;
  if (ssid) { strncpy(cmd.ssid, ssid, sizeof(cmd.ssid) - 1); }
  if (pass) { strncpy(cmd.pass, pass, sizeof(cmd.pass) - 1); }
  return xQueueSend(sysCmdQueue, &cmd, 0) == pdTRUE;
}

static inline void sanitizeAsciiLine(const char *src, char *dst, size_t maxLen, bool pipeToSpace = true) {
  size_t i = 0;
  while (src && *src && i + 1 < maxLen) {
    char c = *src++;
    if (c == '\r' || c == '\n' || (pipeToSpace && c == '|')) {
      if (i > 0 && dst[i - 1] != ' ') dst[i++] = ' ';
      continue;
    }
    if (c >= 32 && c <= 126) dst[i++] = c;
  }
  while (i > 0 && dst[i - 1] == ' ') i--;
  dst[i] = '\0';
}

static inline void setLiveToast(const char *msg, uint32_t ms = 2500) {
  if (!uiMutex) return;
  xSemaphoreTake(uiMutex, portMAX_DELAY);
  sanitizeAsciiLine(msg, gLive.toast, sizeof(gLive.toast), true);
  gLive.toastUntilMs = millis() + ms;
  uiDirtyLiveStrip = true;
  xSemaphoreGive(uiMutex);
}
