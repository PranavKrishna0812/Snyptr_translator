# Snyptr Phone Translator (Android — `phone-translator` branch)

Standalone, 100% offline Android replica of the **Waveshare ESP32-P4 + Jetson Unified Translator**. Runs the entire pipeline directly on the phone with **no Jetson required**:

- **Audio:** 16 kHz mono `AudioRecord` (512-sample / 32 ms frames) + ESP32-P4 DC-blocking HPF
- **VAD:** On-device Silero VAD v4 (`silero_vad.onnx`, `silence=0.24s`, `max_utt=2.2s`)
- **Gate & Denoise:** Exact Kotlin port of `src/gates.py` (FFT bandpass + Wiener floor suppression + Chinese/filler gate)
- **ASR:** On-device SenseVoiceSmall INT8 (`model.int8.onnx` + `tokens.txt`)
- **Dialect & Hinglish:** Exact Kotlin ports of `src/dialect_normalizer.py` and `src/hinglish_tr.py`
- **MT:** Unified audio-trained `NLLB-200-distilled-600M` LoRA exported to ONNX INT8 (direct `ZH->HI` greedy decoding by default, optional `EN` pivot)
- **UI:** Exact 3-app Snyptr Pod OS theme (`HOME`, `LIVE` fullscreen HUD + 20-item scroll history, `STORE` 5-min logs `1.txt..100.txt` with no timestamps + Share Sheet, `SETTINGS` with `MODELS`, `PIPE`, `STORE`, `SYS` + `RUN CHECK`)

## 1. Export & Push Models (One Time)
Model binaries are git-ignored. On your PC:

```powershell
# Export VAD + SenseVoice + compact NLLB tokenizer + quantized NLLB ONNX
pip install optimum[onnxruntime] onnx onnxruntime
python scripts/export_android_models.py --adb-push
```

Or run without `--adb-push`, copy the generated `android_models/` folder to your phone, open **Settings → MODELS → IMPORT FOLDER**, and select it.

## 2. Build the Debug APK
```powershell
cd android-app
$env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
.\gradlew.bat :app:testDebugUnitTest :app:assembleDebug
```

APK output: `android-app/app/build/outputs/apk/debug/app-debug.apk`

Install over USB:
```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" install -r app\build\outputs\apk\debug\app-debug.apk
```

## 3. Keeping the Jetson + ESP32-P4 Version Safe
The working Jetson hotspot + ESP32-P4 build remains untouched on branch `main` (tagged **`v1.0-jetson-p4-working`**).
