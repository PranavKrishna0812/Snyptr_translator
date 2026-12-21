# Snyptr Translator — Real-time Speech Translator (ESP32-S3 Wi-Fi UDP / USB / PC Mic)

Offline, low-latency real-time speech transcription (**SenseVoice `int8`**) and machine translation (**Meta NLLB-200-distilled-600M `int8`** via CTranslate2), built to translate **spoken Chinese (or English) → Hinglish (Romanized Hindi) or English** and stream the result continuously line-by-line onto a **16×2 character LCD (`1602A`)** connected to an **ESP32-S3** over **Wi-Fi UDP** (or USB Serial).

---

## 1. Python Setup

Install dependencies from the repository root:

```powershell
python -m pip install numpy sounddevice pyserial sherpa-onnx onnxruntime-directml ctranslate2 transformers sentencepiece
```

*(Note: `onnxruntime-directml` enables GPU-accelerated 2-speaker speech separation on Windows GPUs. `torch` is only required once when running `ct2-transformers-converter` to build the CTranslate2 model.)*

---

## 2. Download & Prepare Model Files

`/models/` is excluded from Git due to file size (~850 MB total). Run from the repository root:

### SenseVoice `int8` ASR (`models/sensevoice/`)
```powershell
New-Item -ItemType Directory -Force -Path models\sensevoice | Out-Null
curl.exe -L -o sensevoice.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
tar.exe -xjf sensevoice.tar.bz2
Move-Item -Force sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17\model.int8.onnx models\sensevoice\
Move-Item -Force sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17\tokens.txt models\sensevoice\
Remove-Item -Recurse -Force sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17, sensevoice.tar.bz2
```

### NLLB-200-distilled-600M `int8` + Tokenizer (`models/nllb-ct2/`)
```powershell
ct2-transformers-converter --model facebook/nllb-200-distilled-600M --quantization int8 --output_dir models/nllb-ct2 --force
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M').save_pretrained('models/nllb-ct2')"
```

### Speech Noise Cancellation (`models/denoiser/dpdfnet4.onnx`)
```powershell
New-Item -ItemType Directory -Force -Path models\denoiser | Out-Null
curl.exe -L -o models\denoiser\dpdfnet4.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet4.onnx
```

### Neural Voice Activity Detection (`models/vad/silero_vad.onnx`)
```powershell
New-Item -ItemType Directory -Force -Path models\vad | Out-Null
curl.exe -L -o models\vad\silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
```

### GPU 2-Speaker Speech Separation (`models/separator/mossformer2_ss_16k.onnx`)
```powershell
New-Item -ItemType Directory -Force -Path models\separator | Out-Null
curl.exe -L -o models\separator\mossformer2_ss_16k.onnx https://huggingface.co/LaToucheCarre/LaToucheCarre-Reunions-Separation-MossFormer2-SS-16K-FP32-ONNX/resolve/main/latouchecarre-mossformer2-ss-16k-fp32.onnx
```

### Pre-ASR Spoken Language ID Gate (`models/lid/`)
```powershell
New-Item -ItemType Directory -Force -Path models\lid | Out-Null
curl.exe -L -o whisper-tiny.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.tar.bz2
tar.exe -xjf whisper-tiny.tar.bz2
Move-Item -Force sherpa-onnx-whisper-tiny\tiny-encoder.int8.onnx models\lid\
Move-Item -Force sherpa-onnx-whisper-tiny\tiny-decoder.int8.onnx models\lid\
Remove-Item -Recurse -Force sherpa-onnx-whisper-tiny, whisper-tiny.tar.bz2
```

---

## 3. ESP32-S3 Hardware & Firmware (`Wi-Fi UDP`)

Flash [`firmware/esp32s3_udp_translator/esp32s3_udp_translator.ino`](firmware/esp32s3_udp_translator/esp32s3_udp_translator.ino) using Arduino IDE:
- Install **esp32 by Espressif Systems** (compatible with both v2.x and v3.x) and select **ESP32S3 Dev Module** (`Flash Size: 8MB`, `PSRAM: Enabled`).
- Zero external libraries required (includes a built-in PCF8574T HD44780 I2C LCD driver with automatic I2C address scan & hot-plug recovery, plus a hardware I2S DC-blocking filter).

### Wiring (INMP441 / ICS-43434 + 16×2 I2C LCD)

| Peripheral | Pin | ESP32-S3 Pin | Notes |
| :--- | :--- | :--- | :--- |
| **INMP441 Mic** | `VDD` / `GND` | `3V3` / `GND` | 3.3V only (do not connect to 5V) |
| **INMP441 Mic** | `L/R` | `GND` | Selects Left mono channel |
| **INMP441 Mic** | `SCK` (BCLK) | `GPIO 4` | I2S Bit Clock |
| **INMP441 Mic** | `WS` (LRCLK) | `GPIO 5` | I2S Word Select |
| **INMP441 Mic** | `SD` (DOUT) | `GPIO 6` | I2S Data In |
| **16×2 I2C LCD** | `VCC` / `GND` | `5V` / `GND` | Auto-scans `0x27` / `0x3F` |
| **16×2 I2C LCD** | `SDA` / `SCL` | `GPIO 8` / `GPIO 9` | I2C bus |

By default (`WIFI_AP_MODE = 1`), the ESP32-S3 creates Wi-Fi network **`Translator-Pod`** (password: `12345678`) at **`192.168.4.1`** on UDP port **`5005`** with Wi-Fi modem sleep disabled (`2–6 ms` latency).

---

## 4. Running the System

Always run commands from the **repository root**:

### Connect to ESP32-S3 over Wi-Fi UDP
1. Connect your laptop Wi-Fi to **`Translator-Pod`** (`12345678`).
2. *(Optional)* Verify the 16×2 LCD link over UDP:
   ```powershell
   python src/esp32_mic.py --wifi 192.168.4.1 --lcd-test "16X2 LCD READY!|WIFI UDP LINK OK"
   ```
3. *(Optional)* Verify 5s mic streaming from the ESP32-S3 into `test_mic.wav`:
   ```powershell
   python src/esp32_mic.py --wifi 192.168.4.1 --seconds 5
   ```
4. **Launch continuous real-time speech translation (advances line-by-line on each sentence pause):**
   ```powershell
   # Chinese speech -> Hinglish on LCD:
   python src/lcd_main.py --wifi 192.168.4.1 --src zh --out hinglish

   # Both English & Chinese speech -> Hinglish on LCD:
   python src/lcd_main.py --wifi 192.168.4.1 --src auto --out hinglish

   # Continuous English speech -> English text on LCD:
   python src/lcd_test.py --wifi 192.168.4.1 --src en --out en
   ```
   *(Add `--silence 0.5` for faster end-of-sentence cutoff. Real-time **DPDFNet** noise cancellation, **Silero VAD** (`--vad silero|rms`, `--max-utt 4.0`), **MossFormer2** 2-speaker GPU separation (`--sep-mode auto|always|off`, `--no-separate`, `--sep-device auto|dml|cpu`), and the **Whisper-tiny** pre-ASR Chinese-only LID gate in `--src zh` mode (`--no-lid` to disable) are enabled by default. Run `python src/system_diagnostic.py` to benchmark all stages.)*

### Test Wi-Fi UDP Locally Without Hardware
Run the simulated ESP32-S3 UDP pod in Terminal 1 and `lcd_main.py` in Terminal 2:
```powershell
# Terminal 1:
python src/udp_pod_sim.py --bind 127.0.0.1 --port 5005

# Terminal 2:
python src/lcd_main.py --wifi 127.0.0.1 --src auto --out hinglish
```

---

## Included Files

- `src/lcd_main.py` — Primary continuous live translator (ESP32 Wi-Fi UDP, ESP32 USB Serial, or Laptop Mic → 16×2 LCD + terminal)
- `src/lcd_test.py` — Continuous speech-to-LCD test CLI (defaults to `--src auto --out en`)
- `src/denoiser.py` — Real-time streaming & offline 16 kHz speech noise cancellation wrapper (`sherpa-onnx` DPDFNet / GTCRN) + WAV benchmark CLI
- `src/vad.py` — Neural Silero VAD wrapper (`sherpa-onnx` `VoiceActivityDetector`)
- `src/separator.py` — GPU/DirectML 2-speaker speech separation (`MossFormer2_SS_16K` ONNX) + WAV benchmark CLI
- `src/lid.py` — Whisper-tiny `int8` pre-ASR Spoken Language Identification gate (`sherpa-onnx`) + WAV CLI
- `src/system_diagnostic.py` — Full end-to-end hardware, model, latency, and pipeline diagnostic suite
- `src/esp32_mic.py` — Audio/LCD driver (`WifiMic`, `SerialMic`, `MacMic`) + mic & LCD test CLI
- `src/hinglish_tr.py` — Hindi Devanagari → uppercase ASCII Hinglish transliterator + custom military/border lexicon
- `src/lcd_hinglish.py` — Standalone PC-mic Chinese → Hinglish/English translator & shared ASR/MT loader
- `src/lcd_live.py` — Live Chinese/English speech-to-text & English translator (PC mic)
- `src/farfield_test.py` — Far-field microphone distance benchmark (`0.5m`–`3m`)
- `src/udp_pod_sim.py` — Local ESP32-S3 UDP pod simulator for hardware-free testing
- `firmware/esp32s3_udp_translator/esp32s3_udp_translator.ino` — Dual-core ESP32-S3 firmware (INMP441 I2S + 16×2 I2C LCD + Wi-Fi UDP)
