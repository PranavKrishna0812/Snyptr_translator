#pragma once

#include <Arduino.h>
#include <Preferences.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <string.h>

#include "config.h"

// ============================================================
// Wi-Fi Manager: NVS Saved Networks + Async Scan + Jetson AP Switch
// Idle mode = STA (connects to selected saved Wi-Fi automatically)
// Recording mode = SoftAP "Translator-Pod" (192.168.4.1, UDP 5005)
// ============================================================
class WifiManager {
public:
  void begin(WiFiUDP *udpRef) {
    _udp = udpRef;
    loadSavedFromNvs();

    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    apModeActive = false;

    if (activeWifiSsid[0] != '\0') {
      char pass[65] = {};
      if (findSavedPass(activeWifiSsid, pass)) {
        Serial.printf("[WIFI] Auto-connecting to saved STA: %s\n", activeWifiSsid);
        connectSta(activeWifiSsid, pass, false);
        return;
      }
    }
    snprintf(wifiStatusText, sizeof(wifiStatusText), "WIFI: IDLE");
    Serial.println("[WIFI] STA idle (no active saved network)");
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
    snprintf(wifiStatusText, sizeof(wifiStatusText), "CONN: %.14s", ssid);
    xSemaphoreTake(uiMutex, portMAX_DELAY);
    uiDirtyTop = true;
    uiDirtyBody = true;
    xSemaphoreGive(uiMutex);
    Serial.printf("[WIFI] Connecting STA to '%s'...\n", ssid);
  }

  void disconnectSta() {
    if (apModeActive) return;
    WiFi.disconnect(false);
    _staConnecting = false;
    staConnected = false;
    staIpStr[0] = '\0';
    snprintf(wifiStatusText, sizeof(wifiStatusText), "WIFI: DISCONN");
    xSemaphoreTake(uiMutex, portMAX_DELAY);
    uiDirtyTop = true;
    uiDirtyBody = true;
    xSemaphoreGive(uiMutex);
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

  void enterJetsonApMode() {
    if (_udp) _udp->stop();
    _staConnecting = false;
    staConnected = false;
    staIpStr[0] = '\0';
    WiFi.disconnect(true);
    delay(80);
    WiFi.mode(WIFI_AP);
    WiFi.setSleep(false);
    bool ok = WiFi.softAP(AP_SSID, AP_PASS, 1, 0, 2);
    delay(150);
    apModeActive = true;
    IPAddress ip = WiFi.softAPIP();
    snprintf(wifiStatusText, sizeof(wifiStatusText), "AP %s", ip.toString().c_str());
    if (_udp) _udp->begin(UDP_PORT);
    xSemaphoreTake(uiMutex, portMAX_DELAY);
    gSettings.scanning = false;
    _scanning = false;
    uiDirtyTop = true;
    uiDirtyBody = true;
    xSemaphoreGive(uiMutex);
    Serial.printf("[WIFI] Jetson AP=%s | SSID=%s | IP=%s | UDP=%u\n",
                  ok ? "OK" : "FAIL", AP_SSID, ip.toString().c_str(), UDP_PORT);
  }

  void exitJetsonApMode() {
    if (_udp) _udp->stop();
    WiFi.softAPdisconnect(true);
    delay(80);
    apModeActive = false;
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    snprintf(wifiStatusText, sizeof(wifiStatusText), "WIFI: IDLE");
    Serial.println("[WIFI] Exited Jetson AP mode");

    if (activeWifiSsid[0] != '\0') {
      char pass[65] = {};
      if (findSavedPass(activeWifiSsid, pass)) {
        connectSta(activeWifiSsid, pass, false);
        return;
      }
    }
    xSemaphoreTake(uiMutex, portMAX_DELAY);
    uiDirtyTop = true;
    uiDirtyBody = true;
    xSemaphoreGive(uiMutex);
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
      snprintf(wifiStatusText, sizeof(wifiStatusText), "%.14s", WiFi.SSID().c_str());
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      uiDirtyTop = true;
      uiDirtyBody = true;
      xSemaphoreGive(uiMutex);
      Serial.printf("[WIFI] STA connected: %s (%s)\n", WiFi.SSID().c_str(), staIpStr);
    } else if (st != WL_CONNECTED && staConnected) {
      staConnected = false;
      staIpStr[0] = '\0';
      snprintf(wifiStatusText, sizeof(wifiStatusText), "WIFI: LOST");
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      uiDirtyTop = true;
      uiDirtyBody = true;
      xSemaphoreGive(uiMutex);
    } else if (_staConnecting && (millis() - _staConnectStartMs) > 15000UL) {
      _staConnecting = false;
      snprintf(wifiStatusText, sizeof(wifiStatusText), "WIFI: TIMEOUT");
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      uiDirtyTop = true;
      uiDirtyBody = true;
      xSemaphoreGive(uiMutex);
    }
  }

private:
  WiFiUDP *_udp = nullptr;
  bool     _scanning = false;
  bool     _staConnecting = false;
  uint32_t _staConnectStartMs = 0;
};
