#pragma once

#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <string.h>

#include "config.h"
#include "storage_manager.h"

// ============================================================
// BLE 5.0 GATT File Transfer (Nordic UART Service)
// IMPORTANT: Calls BLEDevice::init() at most ONCE. Start/Stop
// Bluetooth toggles advertising & disconnects peers (never deinit).
// ============================================================
class BleTransferManager {
public:
  void attachStorage(StorageManager *st) { _storage = st; }

  void setEnabled(bool on) {
    if (on) {
      if (!_inited) {
        Serial.println("[BLE] Initializing NimBLE GATT server (one-time)...");
        BLEDevice::init(BLE_DEVICE_NAME);
        BLEDevice::setMTU(247);

        _server = BLEDevice::createServer();
        _server->setCallbacks(new ServerCallbacks(this));

        BLEService *svc = _server->createService(BLE_SVC_UUID);

        _txChar = svc->createCharacteristic(
          BLE_TX_CHAR_UUID,
          BLECharacteristic::PROPERTY_NOTIFY
        );
        _txChar->addDescriptor(new BLE2902());

        BLECharacteristic *rxChar = svc->createCharacteristic(
          BLE_RX_CHAR_UUID,
          BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_WRITE_NR
        );
        rxChar->setCallbacks(new RxCallbacks(this));

        svc->start();

        BLEAdvertising *adv = BLEDevice::getAdvertising();
        adv->addServiceUUID(BLE_SVC_UUID);
        adv->setScanResponse(true);
        _inited = true;
      }

      if (!bleConnected) {
        BLEDevice::getAdvertising()->start();
      }
      bleEnabled = true;
      setXferLabel("ADVERTISING...");
      Serial.printf("[BLE] Started advertising as '%s'\n", BLE_DEVICE_NAME);
    } else {
      if (_inited) {
        BLEDevice::getAdvertising()->stop();
        if (_server && bleConnected) {
          _server->disconnect(_server->getConnId());
        }
      }
      bleEnabled = false;
      bleConnected = false;
      cancelTransfer();
      setXferLabel("OFF");
      Serial.println("[BLE] Stopped (advertising off)");
    }

    if (uiMutex) {
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      uiDirtyTop = true;
      uiDirtyBody = true;
      xSemaphoreGive(uiMutex);
    }
  }

  void queuePushFiles(const uint8_t *ids, int count) {
    if (!ids || count <= 0) return;
    _pushCount = 0;
    for (int i = 0; i < count && _pushCount < MAX_STORED_FILES; i++) {
      _pushIds[_pushCount++] = ids[i];
    }
    _pushIdx = 0;

    if (!bleEnabled) {
      setEnabled(true);
    }
    if (bleConnected) {
      _pushActive = true;
      char msg[32];
      snprintf(msg, sizeof(msg), "SENDING %d FILE(S)", _pushCount);
      setXferLabel(msg);
    } else {
      _pushActive = false;
      char msg[32];
      snprintf(msg, sizeof(msg), "QUEUED %d (WAIT BT)", _pushCount);
      setXferLabel(msg);
    }
    bleXferPct = 0;
    Serial.printf("[BLE] Queued %d file(s) for transfer (connected=%d)\n", _pushCount, (int)bleConnected);
  }

  void onRxCommand(const String &raw) {
    String cmd = raw;
    cmd.trim();
    if (cmd.length() == 0) return;
    if (_rxQueue) {
      char buf[48] = {};
      strncpy(buf, cmd.c_str(), sizeof(buf) - 1);
      xQueueSend(_rxQueue, buf, 0);
    }
  }

  void ensureRxQueue() {
    if (!_rxQueue) _rxQueue = xQueueCreate(8, 48);
  }

  void onConnectEvent() {
    bleConnected = true;
    setXferLabel(_pushCount > 0 ? "QUEUED READY" : "CONNECTED");
    Serial.println("[BLE] Client connected");
    if (_pushCount > 0) {
      _pushActive = true;
      _pushIdx = 0;
    }
    if (uiMutex) {
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      uiDirtyTop = true;
      uiDirtyBody = true;
      xSemaphoreGive(uiMutex);
    }
  }

  void onDisconnectEvent() {
    bleConnected = false;
    cancelTransfer();
    if (bleEnabled && _inited) {
      BLEDevice::getAdvertising()->start();
      setXferLabel("ADVERTISING...");
    } else {
      setXferLabel("OFF");
    }
    Serial.println("[BLE] Client disconnected");
    if (uiMutex) {
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      uiDirtyTop = true;
      uiDirtyBody = true;
      xSemaphoreGive(uiMutex);
    }
  }

  void tick() {
    ensureRxQueue();
    if (!_inited || !bleEnabled || !bleConnected || !_storage) return;

    // 1. Handle incoming GATT commands when not busy streaming a file
    if (!_txActive) {
      char cmd[48] = {};
      if (xQueueReceive(_rxQueue, cmd, 0) == pdTRUE) {
        handleCommand(cmd);
        return;
      }

      // 2. Start next file in queued push batch
      if (_pushActive) {
        if (_pushIdx < _pushCount) {
          uint8_t fid = _pushIds[_pushIdx++];
          startFileTransfer(fid);
        } else {
          _pushActive = false;
          _pushCount = 0;
          _pushIdx = 0;
          bleXferPct = 100;
          setXferLabel("TRANSFER DONE");
          setLiveToast("BT TRANSFER COMPLETE");
          if (uiMutex) {
            xSemaphoreTake(uiMutex, portMAX_DELAY);
            uiDirtyBody = true;
            xSemaphoreGive(uiMutex);
          }
        }
      }
      return;
    }

    // 3. Stream active file in paced 180-byte raw chunks (every 15 ms)
    const uint32_t now = millis();
    if (now - _lastChunkMs < 15) return;
    _lastChunkMs = now;

    if (_txOffset < _txSize) {
      size_t want = min((uint32_t)180, _txSize - _txOffset);
      uint8_t chunk[180];
      size_t got = _storage->readFileChunk(_txFileId, _txOffset, chunk, want);
      if (got == 0) {
        // File read ended unexpectedly
        _txOffset = _txSize;
      } else {
        notifyRaw(chunk, got);
        _txOffset += got;
        bleXferPct = _txSize > 0 ? (uint8_t)((_txOffset * 100ULL) / _txSize) : 100;
      }
    } else {
      char endLine[36];
      snprintf(endLine, sizeof(endLine), "END:%u.txt\n", _txFileId);
      notifyText(endLine);
      Serial.printf("[BLE] Sent %u.txt (%lu B)\n", _txFileId, (unsigned long)_txSize);
      _txActive = false;
      bleXferPct = 100;
      if (!_pushActive) {
        setXferLabel("DONE");
      }
      if (uiMutex) {
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        uiDirtyBody = true;
        xSemaphoreGive(uiMutex);
      }
    }
  }

  bool isInited() const { return _inited; }

private:
  class ServerCallbacks : public BLEServerCallbacks {
  public:
    explicit ServerCallbacks(BleTransferManager *m) : _m(m) {}
    void onConnect(BLEServer *) override { _m->onConnectEvent(); }
    void onDisconnect(BLEServer *) override { _m->onDisconnectEvent(); }
  private:
    BleTransferManager *_m;
  };

  class RxCallbacks : public BLECharacteristicCallbacks {
  public:
    explicit RxCallbacks(BleTransferManager *m) : _m(m) {}
    void onWrite(BLECharacteristic *pChar) override {
      _m->onRxCommand(pChar->getValue());
    }
  private:
    BleTransferManager *_m;
  };

  StorageManager    *_storage = nullptr;
  BLEServer         *_server = nullptr;
  BLECharacteristic *_txChar = nullptr;
  QueueHandle_t      _rxQueue = nullptr;
  bool               _inited = false;

  // Queued push batch (from pod Storage app "BT SEND")
  uint8_t _pushIds[MAX_STORED_FILES] = {};
  int     _pushCount = 0;
  int     _pushIdx = 0;
  bool    _pushActive = false;

  // Active file transfer state
  bool     _txActive = false;
  uint8_t  _txFileId = 0;
  uint32_t _txSize = 0;
  uint32_t _txOffset = 0;
  uint32_t _lastChunkMs = 0;

  void cancelTransfer() {
    _txActive = false;
    _pushActive = false;
    _txOffset = 0;
    _txSize = 0;
  }

  void setXferLabel(const char *lbl) {
    if (uiMutex) xSemaphoreTake(uiMutex, portMAX_DELAY);
    strncpy(bleXferLabel, lbl, sizeof(bleXferLabel) - 1);
    bleXferLabel[sizeof(bleXferLabel) - 1] = '\0';
    if (uiMutex) xSemaphoreGive(uiMutex);
  }

  void notifyRaw(const uint8_t *data, size_t len) {
    if (!_txChar || !bleConnected || len == 0) return;
    _txChar->setValue(const_cast<uint8_t *>(data), len);
    _txChar->notify();
  }

  void notifyText(const char *s) {
    notifyRaw((const uint8_t *)s, strlen(s));
  }

  void handleCommand(const char *cmd) {
    Serial.printf("[BLE] RX cmd: '%s'\n", cmd);
    if (strcmp(cmd, "LIST") == 0) {
      StorageFileEntry entries[MAX_STORED_FILES];
      int n = _storage->listFiles(entries, MAX_STORED_FILES);
      for (int i = 0; i < n; i++) {
        char line[48];
        snprintf(line, sizeof(line), "FILE:%u.txt:%lu\n", entries[i].id, (unsigned long)entries[i].size);
        notifyText(line);
        delay(12);
      }
      notifyText("ENDLIST\n");
      return;
    }

    if (strncmp(cmd, "GET:", 4) == 0) {
      int id = atoi(cmd + 4);
      if (id >= 1 && id <= MAX_STORED_FILES) {
        startFileTransfer((uint8_t)id);
      } else {
        notifyText("ERR:BAD_ID\n");
      }
      return;
    }

    if (strncmp(cmd, "DEL:", 4) == 0) {
      int id = atoi(cmd + 4);
      if (id >= 1 && id <= MAX_STORED_FILES && _storage->deleteFile((uint8_t)id)) {
        char okLine[36];
        snprintf(okLine, sizeof(okLine), "OK:DEL:%d.txt\n", id);
        notifyText(okLine);
        xSemaphoreTake(uiMutex, portMAX_DELAY);
        gStorage.dirtyList = true;
        uiDirtyBody = true;
        xSemaphoreGive(uiMutex);
      } else {
        notifyText("ERR:DEL\n");
      }
      return;
    }

    if (strcmp(cmd, "PULL") == 0) {
      if (_pushCount > 0) {
        _pushActive = true;
        _pushIdx = 0;
      } else {
        notifyText("ERR:EMPTY_QUEUE\n");
      }
      return;
    }

    notifyText("ERR:UNKNOWN\n");
  }

  void startFileTransfer(uint8_t id) {
    uint32_t sz = 0;
    if (!_storage->getFileSize(id, &sz)) {
      char errLine[32];
      snprintf(errLine, sizeof(errLine), "ERR:NOFILE:%u.txt\n", id);
      notifyText(errLine);
      return;
    }
    _txFileId = id;
    _txSize = sz;
    _txOffset = 0;
    _txActive = true;
    _lastChunkMs = millis();
    bleXferPct = 0;

    char lbl[32];
    snprintf(lbl, sizeof(lbl), "TX %u.txt (%luB)", id, (unsigned long)sz);
    setXferLabel(lbl);

    char hdr[48];
    snprintf(hdr, sizeof(hdr), "BEGIN:%u.txt:%lu\n", id, (unsigned long)sz);
    notifyText(hdr);
    delay(15);

    if (uiMutex) {
      xSemaphoreTake(uiMutex, portMAX_DELAY);
      uiDirtyBody = true;
      xSemaphoreGive(uiMutex);
    }
  }
};
