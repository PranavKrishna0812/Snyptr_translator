#pragma once

#include <Arduino.h>
#include <Preferences.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <string.h>

#include "config.h"

// ============================================================
// Wi-Fi Manager: STA Client -> Always-On Jetson Hotspot + Saved Networks
// Auto-joins "Snyptr-Jetson" (10.42.0.1, UDP 5005) from boot so tapping
// Live -> Start Rec connects instantaneously with zero Wi-Fi mode switch.
// ============================================================
class WifiManager {
public:
  void begin(WiFiUDP *udpRef) {
    _udp = udpRef;
    loadSavedFromNvs();

    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    apModeActive = false;
    _udpOpen = false;
    _wantJetson = true;

    if (activeWifiSsid[0] != '\0') {
      char pass[65] = {};
      if (findSavedPass(activeWifiSsid, pass)) {
        Serial.printf("[WIFI] Auto-connecting to saved STA: %s\n", activeWifiSsid);
        connectSta(activeWifiSsid, pass, false);
        return;
      }
    }
    Serial.printf("[WIFI] Auto-connecting to Jetson hotspot: %s\n", JETSON_SSID);
    connectJetsonHotspot();
  }

  void loadSavedFromNvs() {
    Preferences prefs;
    savedWifiCount = 0;
    activeWifiSsid[0] = '\0';
    if (!prefs.begin("snyptr_wifi", true)) return;

    int cnt = prefs.getInt("count", 0);
    if (cnt < 0) cnt = 0;
    if (cnt > MAX_SAVED_WIFI) cnt = MAX_SAVED_WIFI;
    for (int i = 0; i < cnt; i++) {
      char ks[12], kp[12];
      snprintf(ks, sizeof(ks), "ssid%d", i);
      snprintf(kp, sizeof(kp), "pass%d", i);
      String s = prefs.getString(ks, "");
      String p = prefs.getString(kp, "");
      if (s.length() > 0) {
        strncpy(savedWifiList[savedWifiCount].ssid, s.c_str(), 32);
        savedWifiList[savedWifiCount].ssid[32] = '\0';
        strncpy(savedWifiList[savedWifiCount].pass, p.c_str(), 64);
        savedWifiList[savedWifiCount].pass[64] = '\0';
        savedWifiCount++;
      }
    }
    String act = prefs.getString("active_ssid", "");
    strncpy(activeWifiSsid, act.c_str(), 32);
    activeWifiSsid[32] = '\0';
    prefs.end();
    Serial.printf("[WIFI] Loaded %d saved network(s), active='%s'\n", savedWifiCount, activeWifiSsid);
  }

  void persistToNvs() {
    Preferences prefs;
    if (!prefs.begin("snyptr_wifi", false)) return;
    prefs.putInt("count", savedWifiCount);
    for (int i = 0; i < MAX_SAVED_WIFI; i++) {
      char ks[12], kp[12];
      snprintf(ks, sizeof(ks), "ssid%d", i);
      snprintf(kp, sizeof(kp), "pass%d", i);
      if (i < savedWifiCount) {
        prefs.putString(ks, savedWifiList[i].ssid);
        prefs.putString(kp, savedWifiList[i].pass);
      } else {
        prefs.remove(ks);
        prefs.remove(kp);
      }
    }
    prefs.putString("active_ssid", activeWifiSsid);
    prefs.end();
  }

  bool findSavedPass(const char *ssid, char *outPass) const {
    for (int i = 0; i < savedWifiCount; i++) {
      if (strcmp(savedWifiList[i].ssid, ssid) == 0) {
        if (outPass) {
          strncpy(outPass, savedWifiList[i].pass, 64);
          outPass[64] = '\0';
        }
        return true;
      }
    }
    return false;
  }

  bool isSaved(const char *ssid) const {
    return findSavedPass(ssid, nullptr);
  }

  void saveNetwork(const char *ssid, const char *pass) {
    if (!ssid || !ssid[0]) return;
    int idx = -1;
    for (int i = 0; i < savedWifiCount; i++) {
      if (strcmp(savedWifiList[i].ssid, ssid) == 0) {
        idx = i;
        break;
      }
    }
    if (idx < 0) {
      if (savedWifiCount < MAX_SAVED_WIFI) {
        idx = savedWifiCount++;
      } else {
        // Shift oldest out
        for (int i = 0; i < MAX_SAVED_WIFI - 1; i++) savedWifiList[i] = savedWifiList[i + 1];
        idx = MAX_SAVED_WIFI - 1;
      }
    }
    strncpy(savedWifiList[idx].ssid, ssid, 32);
    savedWifiList[idx].ssid[32] = '\0';
    strncpy(savedWifiList[idx].pass, pass ? pass : "", 64);
    savedWifiList[idx].pass[64] = '\0';
    strncpy(activeWifiSsid, ssid, 32);
    activeWifiSsid[32] = '\0';
    persistToNvs();
  }

  void forgetNetwork(const char *ssid) {
    if (!ssid || !ssid[0]) return;
    int found = -1;
    for (int i = 0; i < savedWifiCount; i++) {
      if (strcmp(savedWifiList[i].ssid, ssid) == 0) {
        found = i;
        break;
      }
    }
    if (found < 0) return;
    for (int i = found; i < savedWifiCount - 1; i++) {
      savedWifiList[i] = savedWifiList[i + 1];
    }
    savedWifiCount--;
    if (strcmp(activeWifiSsid, ssid) == 0) {
      activeWifiSsid[0] = '\0';
      if (WiFi.status() == WL_CONNECTED) WiFi.disconnect(false);
      staConnected = false;
      staIpStr[0] = '\0';
    }
    persistToNvs();
    Serial.printf("[WIFI] Forgot saved network '%s'\n", ssid);
  }

  void connectSta(const char *ssid, const char *pass, bool save = true) {
    if (!ssid || !ssid[0]) return;
    if (apModeActive) {
      Serial.println("[WIFI] Cannot change STA while in Jetson AP recording mode");
      return;
    }
    if (save) saveNetwork(ssid, pass ? pass : "");
    else {
      strncpy(activeWifiSsid, ssid, 32);
      activeWifiSsid[32] = '\0';
    }

    WiFi.disconnect(false);
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    if (pass && pass[0]) WiFi.begin(ssid, pass);
    else WiFi.begin(ssid);

    _staConnecting = true;
    _staConnectStartMs = millis();
    staConnected = false;
    staIpStr[0] = '\0';
    char nextTxt[36];
    snprintf(nextTxt, sizeof(nextTxt), "CONN: %.14s", ssid);
    markWifiUiDirty(setWifiStatusText(nextTxt));
    Serial.printf("[WIFI] Connecting STA to '%s'...\n", ssid);
  }

  void disconnectSta() {
    if (apModeActive) return;
    WiFi.disconnect(false);
    _staConnecting = false;
    staConnected = false;
    staIpStr[0] = '\0';
    markWifiUiDirty(setWifiStatusText("WIFI: DISCONN"));
  }

  void startScan() {
    if (apModeActive) {
      setLiveToast("STOP REC TO SCAN WIFI");
      return;
    }
    if (_scanning) return;
    WiFi.mode(WIFI_STA);
    WiFi.scanDelete();
    int res = WiFi.scanNetworks(true /* async */, false /* hidden */);
    if (res == WIFI_SCAN_RUNNING || res >= 0) {
      _scanning = true;
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      gSettings.scanning = true;
      uiDirtyBody = true;
      xSemaphoreGive(uiMutex);
      Serial.println("[WIFI] Async scan started...");
    }
  }

  void connectJetsonHotspot() {
    if (_udp && _udpOpen) {
      _udp->stop();
      _udpOpen = false;
    }
    _wantJetson = true;
    apModeActive = false;
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.begin(JETSON_SSID, JETSON_PASS);

    _staConnecting = true;
    _staConnectStartMs = millis();
    _lastRetryMs = millis();
    staConnected = false;
    staIpStr[0] = '\0';
    char nextTxt[36];
    snprintf(nextTxt, sizeof(nextTxt), "CONN: %.14s", JETSON_SSID);
    markWifiUiDirty(setWifiStatusText(nextTxt));
    Serial.printf("[WIFI] Joining Jetson hotspot '%s'...\n", JETSON_SSID);
  }

  void ensureJetsonLink() {
    _wantJetson = true;
    apModeActive = false;
    if (staConnected && WiFi.status() == WL_CONNECTED && WiFi.SSID() == JETSON_SSID) {
      if (_udp && !_udpOpen) {
        _udp->begin(UDP_PORT);
        _udpOpen = true;
      }
      Serial.printf("[WIFI] Already linked to '%s' (%s) -> instant UDP!\n", JETSON_SSID, staIpStr);
      return;
    }
    if (_staConnecting && (millis() - _staConnectStartMs) < 6000UL) {
      return;
    }
    if (WiFi.status() == WL_CONNECTED && WiFi.SSID() != JETSON_SSID) {
      WiFi.disconnect(false);
      delay(40);
    }
    connectJetsonHotspot();
  }

  void enterJetsonApMode() {
    ensureJetsonLink();
  }

  void exitJetsonApMode() {
    // Stay connected to Snyptr-Jetson STA so the next Start Rec is instant!
    apModeActive = false;
    _wantJetson = true;
    Serial.println("[WIFI] Recording stopped (staying linked to Jetson hotspot)");
    markWifiUiDirty(false);
  }

  void tick() {
    if (apModeActive) return;

    // 1. Poll async Wi-Fi scan completion
    if (_scanning) {
      int n = WiFi.scanComplete();
      if (n >= 0) {
        _scanning = false;
        int outCnt = 0;
        // Collect unique SSIDs sorted by RSSI (scanNetworks returns strongest first usually)
        for (int i = 0; i < n && outCnt < MAX_SCAN_NETS; i++) {
          String s = WiFi.SSID(i);
          if (s.length() == 0) continue;
          bool dup = false;
          for (int j = 0; j < outCnt; j++) {
            if (strcmp(gSettings.scanList[j].ssid, s.c_str()) == 0) { dup = true; break; }
          }
          if (dup) continue;
          xSemaphoreTake(uiMutex, portMAX_DELAY);
          strncpy(gSettings.scanList[outCnt].ssid, s.c_str(), 32);
          gSettings.scanList[outCnt].ssid[32] = '\0';
          gSettings.scanList[outCnt].rssi = (int8_t)WiFi.RSSI(i);
          gSettings.scanList[outCnt].open = (WiFi.encryptionType(i) == WIFI_AUTH_OPEN);
          gSettings.scanList[outCnt].saved = isSaved(s.c_str());
          xSemaphoreGive(uiMutex);
          outCnt++;
        }
        WiFi.scanDelete();
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        gSettings.scanCount = outCnt;
        gSettings.scanScroll = 0;
        gSettings.scanning = false;
        gSettings.cached = true;
        uiDirtyBody = true;
        xSemaphoreGive(uiMutex);
        Serial.printf("[WIFI] Scan done: %d unique network(s)\n", outCnt);
      } else if (n == WIFI_SCAN_FAILED) {
        _scanning = false;
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        gSettings.scanning = false;
        uiDirtyBody = true;
        xSemaphoreGive(uiMutex);
      }
    }

    // 2. Poll STA connection state
    wl_status_t st = WiFi.status();
    if (st == WL_CONNECTED && !staConnected) {
      staConnected = true;
      _staConnecting = false;
      String ip = WiFi.localIP().toString();
      strncpy(staIpStr, ip.c_str(), sizeof(staIpStr) - 1);
      staIpStr[sizeof(staIpStr) - 1] = '\0';
      char nextTxt[36];
      snprintf(nextTxt, sizeof(nextTxt), "%.14s", WiFi.SSID().c_str());
      if (_udp && !_udpOpen) {
        _udp->begin(UDP_PORT);
        _udpOpen = true;
      }
      markWifiUiDirty(setWifiStatusText(nextTxt));
      Serial.printf("[WIFI] STA connected: %s (%s) UDP=%u\n", WiFi.SSID().c_str(), staIpStr, UDP_PORT);
    } else if (st != WL_CONNECTED && staConnected) {
      staConnected = false;
      staIpStr[0] = '\0';
      if (_udp && _udpOpen) {
        _udp->stop();
        _udpOpen = false;
      }
      _lastRetryMs = millis();
      markWifiUiDirty(setWifiStatusText("WIFI: LOST"));
    } else if (_staConnecting && (millis() - _staConnectStartMs) > 6000UL) {
      // Keep status text steady (avoid top-bar/body flicker) while retrying for Jetson
      _staConnecting = false;
      _lastRetryMs = millis();
    } else if (!staConnected && !_scanning && !_staConnecting && (millis() - _lastRetryMs) >= 4000UL) {
      if (_wantJetson || activeWifiSsid[0] == '\0' || strcmp(activeWifiSsid, JETSON_SSID) == 0) {
        _lastRetryMs = millis();
        connectJetsonHotspot();
      }
    }
  }

private:
  static bool setWifiStatusText(const char *txt) {
    if (strcmp(wifiStatusText, txt) == 0) return false;
    strncpy(wifiStatusText, txt, sizeof(wifiStatusText) - 1);
    wifiStatusText[sizeof(wifiStatusText) - 1] = '\0';
    return true;
  }

  static void markWifiUiDirty(bool textChanged) {
    const bool inWifiTab = (gCurrentApp == APP_SETTINGS && gSettings.tab == TAB_WIFI);
    const bool inWaitStrip = (gCurrentApp == APP_LIVE && gLive.recState == REC_WAIT_JETSON);
    if (!textChanged && !inWifiTab && !inWaitStrip) return;
    xSemaphoreTake(uiMutex, portMAX_DELAY);
    if (textChanged) uiDirtyTop = true;
    if (inWifiTab) {
      uiDirtyBody = true;
    } else if (inWaitStrip) {
      uiDirtyLiveStrip = true;
    }
    xSemaphoreGive(uiMutex);
  }

  WiFiUDP *_udp = nullptr;
  bool     _udpOpen = false;
  bool     _wantJetson = true;
  bool     _scanning = false;
  bool     _staConnecting = false;
  uint32_t _staConnectStartMs = 0;
  uint32_t _lastRetryMs = 0;
};
