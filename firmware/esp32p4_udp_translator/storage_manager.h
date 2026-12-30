#pragma once

#include <Arduino.h>
#include <FS.h>
#include <SD_MMC.h>
#include <Preferences.h>
#include <algorithm>
#include <stdlib.h>
#include <string.h>

#include "config.h"

// ============================================================
// Crash-Safe MicroSD Manager (/translations/1.txt .. 100.txt)
// Rolls over every 5 minutes (ROLLOVER_MS = 300,000 ms)
// ============================================================
class StorageManager {
public:
  bool begin() {
    Preferences prefs;
    if (prefs.begin("snyptr_sd", true)) {
      uint8_t fid = prefs.getUChar("next_fid", 1);
      if (fid < 1 || fid > MAX_STORED_FILES) fid = 1;
      sdNextFileId = fid;
      prefs.end();
    }

    if (!sdMutex) return false;
    xSemaphoreTake(sdMutex, portMAX_DELAY);

    SD_MMC.end();
    SD_MMC.setPins(SD_CLK, SD_CMD, SD_D0, SD_D1, SD_D2, SD_D3);
    bool ok = SD_MMC.begin("/sdcard", false /* 4-bit */);
    if (!ok) {
      Serial.println("[SD] 4-bit mount failed; trying 1-bit fallback...");
      SD_MMC.end();
      ok = SD_MMC.begin("/sdcard", true /* 1-bit */);
    }

    if (!ok) {
      sdMounted = false;
      sdTotalMB = sdUsedMB = sdFreeMB = 0;
      strncpy(sdCardType, "NONE", sizeof(sdCardType));
      Serial.println("[SD] No SD card detected (graceful offline mode)");
      xSemaphoreGive(sdMutex);
      return false;
    }

    sdMounted = true;
    uint8_t ct = SD_MMC.cardType();
    if (ct == CARD_MMC)       strncpy(sdCardType, "MMC", sizeof(sdCardType));
    else if (ct == CARD_SD)   strncpy(sdCardType, "SDSC", sizeof(sdCardType));
    else if (ct == CARD_SDHC) strncpy(sdCardType, "SDHC/XC", sizeof(sdCardType));
    else                      strncpy(sdCardType, "UNKNOWN", sizeof(sdCardType));

    if (!SD_MMC.exists(TRANS_DIR)) {
      SD_MMC.mkdir(TRANS_DIR);
    }
    updateStatsLocked();
    xSemaphoreGive(sdMutex);

    Serial.printf("[SD] Mounted %s | total=%lluMB used=%lluMB free=%lluMB | next_id=%u\n",
                  sdCardType,
                  (unsigned long long)sdTotalMB,
                  (unsigned long long)sdUsedMB,
                  (unsigned long long)sdFreeMB,
                  (unsigned)sdNextFileId);
    return true;
  }

  void refreshStats() {
    if (!sdMounted || !sdMutex) return;
    xSemaphoreTake(sdMutex, portMAX_DELAY);
    updateStatsLocked();
    xSemaphoreGive(sdMutex);
  }

  // Open a new chunk file (1.txt..100.txt) when Jetson links during Recording
  bool openRecordingFile() {
    if (!sdMounted) return false;
    xSemaphoreTake(sdMutex, portMAX_DELAY);
    if (_recOpen) {
      _recFile.flush();
      _recFile.close();
      _recOpen = false;
    }

    _activeId = sdNextFileId;
    if (_activeId < 1 || _activeId > MAX_STORED_FILES) _activeId = 1;
    char path[40];
    snprintf(path, sizeof(path), "%s/%u.txt", TRANS_DIR, _activeId);
    if (SD_MMC.exists(path)) SD_MMC.remove(path);

    _recFile = SD_MMC.open(path, FILE_WRITE);
    if (!_recFile) {
      Serial.printf("[SD] ERROR opening %s\n", path);
      xSemaphoreGive(sdMutex);
      return false;
    }

    char hdr[64];
    snprintf(hdr, sizeof(hdr), "--- SNYPTR TRANSLATION LOG #%u ---\n", _activeId);
    _recFile.print(hdr);
    _recFile.flush();
    _recBytes = strlen(hdr);
    _chunkStartMs = millis();
    _wroteSentence = false;
    _recOpen = true;
    xSemaphoreGive(sdMutex);

    xSemaphoreTake(uiMutex, portMAX_DELAY);
    gLive.currentFileId = _activeId;
    gLive.recChunkStartMs = _chunkStartMs;
    gLive.savedBytesThisFile = _recBytes;
    xSemaphoreGive(uiMutex);

    Serial.printf("[SD] Opened recording log %s\n", path);
    return true;
  }

  void appendSentence(const char *sentence) {
    if (!sentence || !sentence[0] || !sdMounted) return;

    // Auto-rollover if 5 minutes elapsed
    if (_recOpen && (millis() - _chunkStartMs) >= ROLLOVER_MS) {
      closeRecordingFile(true);
      openRecordingFile();
    }
    if (!_recOpen && !openRecordingFile()) return;

    const uint32_t elSec = (millis() - _chunkStartMs) / 1000UL;
    const uint32_t mm = elSec / 60UL;
    const uint32_t ss = elSec % 60UL;

    char line[280];
    snprintf(line, sizeof(line), "[%02lu:%02lu] %s\n", (unsigned long)mm, (unsigned long)ss, sentence);

    xSemaphoreTake(sdMutex, portMAX_DELAY);
    size_t written = _recFile.print(line);
    _recFile.flush(); // crash-safe immediate flush
    _recBytes += written;
    _wroteSentence = true;
    updateStatsLocked();
    xSemaphoreGive(sdMutex);

    xSemaphoreTake(uiMutex, portMAX_DELAY);
    gLive.savedBytesThisFile = _recBytes;
    xSemaphoreGive(uiMutex);
  }

  void checkRollover() {
    if (!_recOpen) return;
    if ((millis() - _chunkStartMs) >= ROLLOVER_MS) {
      if (_wroteSentence) {
        Serial.printf("[SD] 5-min rollover from #%u.txt\n", _activeId);
        closeRecordingFile(true);
        openRecordingFile();
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        gStorage.dirtyList = true;
        xSemaphoreGive(uiMutex);
      } else {
        // Keep reusing empty chunk window without wasting 1..100 slots
        _chunkStartMs = millis();
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        gLive.recChunkStartMs = _chunkStartMs;
        xSemaphoreGive(uiMutex);
      }
    }
  }

  void closeRecordingFile(bool forceKeep = false) {
    if (!_recOpen) return;
    xSemaphoreTake(sdMutex, portMAX_DELAY);
    _recFile.flush();
    _recFile.close();
    _recOpen = false;

    char path[40];
    snprintf(path, sizeof(path), "%s/%u.txt", TRANS_DIR, _activeId);
    if (_wroteSentence || forceKeep) {
      uint8_t next = (_activeId % MAX_STORED_FILES) + 1;
      sdNextFileId = next;
      saveNextFileId(next);
      Serial.printf("[SD] Closed %s (%lu B), next_id=%u\n", path, (unsigned long)_recBytes, next);
    } else {
      SD_MMC.remove(path);
      Serial.printf("[SD] Removed empty log %s\n", path);
    }
    updateStatsLocked();
    xSemaphoreGive(sdMutex);
  }

  int listFiles(StorageFileEntry *out, int maxOut) {
    if (!sdMounted || !out || maxOut <= 0) return 0;
    xSemaphoreTake(sdMutex, portMAX_DELAY);

    int count = 0;
    File root = SD_MMC.open(TRANS_DIR);
    if (root && root.isDirectory()) {
      File entry = root.openNextFile();
      while (entry && count < maxOut) {
        if (!entry.isDirectory()) {
          const char *full = entry.name();
          const char *base = strrchr(full, '/');
          base = base ? (base + 1) : full;
          int id = parseFileId(base);
          if (id >= 1 && id <= MAX_STORED_FILES) {
            out[count].id = (uint8_t)id;
            out[count].size = (uint32_t)entry.size();
            out[count].preview[0] = '\0';

            // Read brief preview snippet from first content line
            char tmp[128] = {};
            size_t nr = entry.read((uint8_t *)tmp, sizeof(tmp) - 1);
            tmp[nr] = '\0';
            const char *nl = strchr(tmp, '\n');
            const char *snip = (nl && strncmp(tmp, "---", 3) == 0) ? (nl + 1) : tmp;
            sanitizeAsciiLine(snip, out[count].preview, sizeof(out[count].preview), true);
            count++;
          }
        }
        entry.close();
        entry = root.openNextFile();
      }
      root.close();
    }

    updateStatsLocked();
    xSemaphoreGive(sdMutex);

    // Sort numerically 1..100
    std::sort(out, out + count, [](const StorageFileEntry &a, const StorageFileEntry &b) {
      return a.id < b.id;
    });
    return count;
  }

  bool readFilePage(uint8_t id, int pageIdx, char *outBuf, size_t outCap, uint32_t *outSize) {
    if (!sdMounted || !outBuf || outCap < 16) return false;
    outBuf[0] = '\0';
    char path[40];
    snprintf(path, sizeof(path), "%s/%u.txt", TRANS_DIR, id);

    xSemaphoreTake(sdMutex, portMAX_DELAY);
    File f = SD_MMC.open(path, FILE_READ);
    if (!f) {
      xSemaphoreGive(sdMutex);
      return false;
    }
    uint32_t sz = (uint32_t)f.size();
    if (outSize) *outSize = sz;
    const size_t pageBytes = 320;
    size_t offset = (size_t)max(0, pageIdx) * pageBytes;
    if (offset >= sz && sz > 0) {
      offset = ((sz - 1) / pageBytes) * pageBytes;
    }
    if (offset < sz) f.seek(offset);
    size_t toRead = min(outCap - 1, (size_t)(sz > offset ? (sz - offset) : 0));
    if (toRead > pageBytes) toRead = pageBytes;
    size_t nr = f.read((uint8_t *)outBuf, toRead);
    outBuf[nr] = '\0';
    f.close();
    xSemaphoreGive(sdMutex);
    return true;
  }

  bool deleteFile(uint8_t id) {
    if (!sdMounted) return false;
    char path[40];
    snprintf(path, sizeof(path), "%s/%u.txt", TRANS_DIR, id);
    xSemaphoreTake(sdMutex, portMAX_DELAY);
    bool ok = false;
    if (SD_MMC.exists(path)) {
      ok = SD_MMC.remove(path);
    }
    updateStatsLocked();
    xSemaphoreGive(sdMutex);
    Serial.printf("[SD] Delete %s -> %s\n", path, ok ? "OK" : "FAIL");
    return ok;
  }

  bool getFileSize(uint8_t id, uint32_t *outSize) {
    if (!sdMounted) return false;
    char path[40];
    snprintf(path, sizeof(path), "%s/%u.txt", TRANS_DIR, id);
    xSemaphoreTake(sdMutex, portMAX_DELAY);
    if (!SD_MMC.exists(path)) {
      xSemaphoreGive(sdMutex);
      return false;
    }
    File f = SD_MMC.open(path, FILE_READ);
    if (!f) {
      xSemaphoreGive(sdMutex);
      return false;
    }
    if (outSize) *outSize = (uint32_t)f.size();
    f.close();
    xSemaphoreGive(sdMutex);
    return true;
  }

  size_t readFileChunk(uint8_t id, uint32_t offset, uint8_t *dst, size_t maxBytes) {
    if (!sdMounted || !dst || maxBytes == 0) return 0;
    char path[40];
    snprintf(path, sizeof(path), "%s/%u.txt", TRANS_DIR, id);
    xSemaphoreTake(sdMutex, portMAX_DELAY);
    File f = SD_MMC.open(path, FILE_READ);
    if (!f) {
      xSemaphoreGive(sdMutex);
      return 0;
    }
    f.seek(offset);
    size_t nr = f.read(dst, maxBytes);
    f.close();
    xSemaphoreGive(sdMutex);
    return nr;
  }

  bool selfTestRW() {
    if (!sdMounted || !sdMutex) return false;
    static const char *kTestPath = "/translations/.selftest";
    static const char *kPayload  = "SNYPTR_SD_OK_12345";
    const size_t kLen = strlen(kPayload);

    xSemaphoreTake(sdMutex, portMAX_DELAY);
    if (!SD_MMC.exists(TRANS_DIR)) {
      SD_MMC.mkdir(TRANS_DIR);
    }
    if (SD_MMC.exists(kTestPath)) {
      SD_MMC.remove(kTestPath);
    }
    File fw = SD_MMC.open(kTestPath, FILE_WRITE);
    if (!fw) {
      xSemaphoreGive(sdMutex);
      return false;
    }
    size_t nw = fw.print(kPayload);
    fw.flush();
    fw.close();

    bool ok = false;
    if (nw == kLen) {
      File fr = SD_MMC.open(kTestPath, FILE_READ);
      if (fr) {
        char buf[32] = {};
        size_t nr = fr.read((uint8_t *)buf, sizeof(buf) - 1);
        buf[nr] = '\0';
        fr.close();
        ok = (nr == kLen && strcmp(buf, kPayload) == 0);
      }
    }
    SD_MMC.remove(kTestPath);
    updateStatsLocked();
    xSemaphoreGive(sdMutex);
    return ok;
  }

  bool isRecordingOpen() const { return _recOpen; }
  uint8_t activeFileId() const { return _activeId; }

private:
  File     _recFile;
  bool     _recOpen = false;
  bool     _wroteSentence = false;
  uint8_t  _activeId = 1;
  uint32_t _chunkStartMs = 0;
  uint32_t _recBytes = 0;

  void updateStatsLocked() {
    sdTotalMB = SD_MMC.totalBytes() / (1024ULL * 1024ULL);
    sdUsedMB  = SD_MMC.usedBytes() / (1024ULL * 1024ULL);
    sdFreeMB  = (sdTotalMB > sdUsedMB) ? (sdTotalMB - sdUsedMB) : 0;
  }

  static void saveNextFileId(uint8_t fid) {
    Preferences prefs;
    if (prefs.begin("snyptr_sd", false)) {
      prefs.putUChar("next_fid", fid);
      prefs.end();
    }
  }

  static int parseFileId(const char *name) {
    if (!name) return -1;
    const char *dot = strrchr(name, '.');
    if (!dot || strcasecmp(dot, ".txt") != 0) return -1;
    if (dot == name) return -1;
    for (const char *p = name; p < dot; p++) {
      if (*p < '0' || *p > '9') return -1;
    }
    return atoi(name);
  }
};
