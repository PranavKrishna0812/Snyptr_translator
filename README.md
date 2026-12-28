# Snyptr Translator

Offline, real-time speech translator that listens to **spoken Chinese (including regional dialects & Cantonese) or English**, translates it into **Hinglish (Romanized Hindi) or English**, and streams the text onto a **16×2 LCD** connected to an **ESP32-S3** over Wi-Fi UDP (or USB / PC mic).

**Pipeline:**
```text
Audio (16 kHz) → Noise Cancel & VAD → SenseVoice ASR → Dialect Normalizer → Unified NLLB Translator → Hinglish / 16×2 LCD
```

---

## 1. Setup

### Install Python packages
```powershell
python -m pip install numpy sounddevice pyserial sherpa-onnx onnxruntime-directml ctranslate2 transformers sentencepiece
```
*(To rebuild the trained translator or run training, also install `torch`, `peft`, `sacrebleu`, `zhconv`, `scipy`, and `soundfile`.)*

### Download base speech models
`/models/` is ignored by Git because of file size. Run from the repo root:

```powershell
# SenseVoice int8 ASR
New-Item -ItemType Directory -Force -Path models\sensevoice | Out-Null
curl.exe -L -o sensevoice.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
tar.exe -xjf sensevoice.tar.bz2
Move-Item -Force sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17\model.int8.onnx, sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17\tokens.txt models\sensevoice\
Remove-Item -Recurse -Force sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17, sensevoice.tar.bz2

# Denoiser (DPDFNet4) & VAD (Silero)
New-Item -ItemType Directory -Force -Path models\denoiser, models\vad, models\separator, models\lid | Out-Null
curl.exe -L -o models\denoiser\dpdfnet4.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet4.onnx
curl.exe -L -o models\vad\silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

# 2-speaker separator (MossFormer2)
curl.exe -L -o models\separator\mossformer2_ss_16k.onnx https://huggingface.co/LaToucheCarre/LaToucheCarre-Reunions-Separation-MossFormer2-SS-16K-FP32-ONNX/resolve/main/latouchecarre-mossformer2-ss-16k-fp32.onnx

# Pre-ASR Language ID (Whisper-tiny int8)
curl.exe -L -o whisper-tiny.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.tar.bz2
tar.exe -xjf whisper-tiny.tar.bz2
Move-Item -Force sherpa-onnx-whisper-tiny\tiny-encoder.int8.onnx, sherpa-onnx-whisper-tiny\tiny-decoder.int8.onnx models\lid\
Remove-Item -Recurse -Force sherpa-onnx-whisper-tiny, whisper-tiny.tar.bz2
```

### Build the trained unified translator (`models/nllb-ct2/`)
The trained LoRA adapter is included in `adapters/unified_audio_nllb_lora/`. Merge it into `facebook/nllb-200-distilled-600M` and export to CTranslate2 `int8` in one command:

```powershell
python scripts/merge_lora_nllb.py --adapter-dir adapters/unified_audio_nllb_lora
```

*(Fallback — stock base NLLB without LoRA:)*
```powershell
ct2-transformers-converter --model facebook/nllb-200-distilled-600M --quantization int8 --output_dir models/nllb-ct2 --force
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M').save_pretrained('models/nllb-ct2')"
```

---

## 2. How to Run

### With ESP32-S3 over Wi-Fi UDP
1. Connect your PC Wi-Fi to **`Translator-Pod`** (password: `12345678`, device IP: `192.168.4.1`, UDP port `5005`).
2. Start live translation:
   ```powershell
   # Chinese speech -> Hinglish on LCD
   python src/lcd_main.py --wifi 192.168.4.1 --src zh --out hinglish

   # English or Chinese speech -> Hinglish on LCD
   python src/lcd_main.py --wifi 192.168.4.1 --src auto --out hinglish

   # English speech -> English text on LCD
   python src/lcd_test.py --wifi 192.168.4.1 --src en --out en
   ```
   *(Quick hardware checks: `python src/esp32_mic.py --wifi 192.168.4.1 --lcd-test "LCD READY|WIFI OK"` or `python src/system_diagnostic.py`.)*

### Test locally without hardware
```powershell
# Terminal 1 (simulated ESP32 pod):
python src/udp_pod_sim.py --bind 127.0.0.1 --port 5005

# Terminal 2 (translator):
python src/lcd_main.py --wifi 127.0.0.1 --src auto --out hinglish
```

### Jetson Orin CUDA setup
On Jetson (JetPack 6), enable CUDA libraries and verify with:
```bash
bash deploy/jetson_enable_cuda.sh
python3 scripts/verify_jetson_cuda.py
```

---

## 3. ESP32-S3 Wiring

Flash [`firmware/esp32s3_udp_translator/esp32s3_udp_translator.ino`](firmware/esp32s3_udp_translator/esp32s3_udp_translator.ino) using Arduino IDE (**ESP32S3 Dev Module**, Flash: 8 MB, PSRAM: Enabled). No external Arduino libraries are required.

| Peripheral | Pin | ESP32-S3 Pin | Notes |
| :--- | :--- | :--- | :--- |
| **INMP441 Mic** | `VDD` / `GND` | `3V3` / `GND` | 3.3V only |
| **INMP441 Mic** | `L/R` | `GND` | Left mono channel |
| **INMP441 Mic** | `SCK` / `WS` / `SD` | `GPIO 4` / `GPIO 5` / `GPIO 6` | I2S audio |
| **16×2 I2C LCD** | `VCC` / `GND` | `5V` / `GND` | Auto-scans `0x27` / `0x3F` |
| **16×2 I2C LCD** | `SDA` / `SCL` | `GPIO 8` / `GPIO 9` | I2C bus |

---

## 4. Audio-Trained Unified Model

We fine-tuned **NLLB-200-distilled-600M** with LoRA so it handles real spoken transcripts (including dialect words, missing punctuation, Cantonese Simplified output, and SenseVoice ASR errors) in addition to clean text.

**Audio datasets used** *(transcribed locally with SenseVoice `int8`)*:
- **WenetSpeech-Chuan** (`ASLP-lab/WSC-Eval`) — Sichuanese / Southwestern Mandarin
- **WenetSpeech-Yue** (`ASLP-lab/WenetSpeech-Yue` & `ASLP-lab/WSYue-ASR-eval`) — Cantonese
- **ManDi Corpus** (`osf.io/fgv4w`) — Regional Mandarin across 6 cities
- Combined with clean parallel text corpora (`127,723` total training rows: `114,963` clean + `12,760` audio-ASR pairs)

**Benchmark highlights vs. previous text-only unified model:**
- `ZH → EN → HI` pivot (FLORES-200): **+0.66 BLEU** (`+0.60 chrF`)
- `YUE → EN → HI` pivot (FLORES-200): **+2.10 BLEU** (`+1.38 chrF`)
- Macro `HI`: **+0.94 BLEU** (`+0.31 chrF`)
- Macro `ZH → EN`: **+0.02 BLEU** (`-0.04 chrF`)
- Validation loss: `2.8222 → 1.5356` (2,000 LoRA steps)

### Reproduce training (3 steps)
```powershell
# 1. Download audio subsets & transcribe with local SenseVoice
python scripts/prepare_audio_asr_pairs.py --out-dir data/audio_data --cache-dir data/audio_datasets

# 2. Pair transcripts with teacher translations & merge with clean data
python scripts/build_audio_unified_dataset.py --audio-dir data/audio_data --out-dir data/audio_unified_data

# 3. Train LoRA & export CTranslate2 int8
python scripts/train_unified_nllb.py --train-file data/audio_unified_data/audio_unified_train.jsonl --val-file data/audio_unified_data/audio_unified_val.jsonl --out-adapter adapters/unified_audio_nllb_lora --out-ct2 models/nllb-ct2 --steps 2000 --audio-ratio 0.22 --val-max-rows 550
```

Evaluation scripts: `scripts/eval_unified_ct2.py` (clean text + FLORES + tactical) and `scripts/eval_audio_e2e.py` (held-out real audio + `test_samples/*.wav`).

---

## 5. Project Layout

- `src/` — Live translator (`lcd_main.py`), audio stages (`denoiser.py`, `vad.py`, `separator.py`, `lid.py`), dialect normalizer, Hinglish transliterator, ESP32 mic/LCD driver, and diagnostics
- `scripts/` — Audio prep, dataset builder, LoRA trainer, merger/exporter, evaluators, and Jetson CUDA verifier
- `adapters/unified_audio_nllb_lora/` — Trained LoRA weights (`adapter_model.safetensors`, ~18.9 MB) + config & training metrics
- `firmware/` — ESP32-S3 dual-core Wi-Fi UDP firmware
- `deploy/` — Jetson Orin CUDA setup scripts
- `test_samples/` — Sample clean and far-field test `.wav` files
