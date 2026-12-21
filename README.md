# Snyptr Translator — Unified Edge Speech-to-Hinglish System (ESP32-S3 / Jetson Orin Nano 8GB / PC)

Offline, low-latency real-time speech recognition and translation system (**Chinese Mandarin / Cantonese / 22 Dialects + Tibetan (`bo`) + English → Hinglish or English**), unified from `Chinese2Hinglish` and `mandarin-to-romanized-hindi-STT-model` (including the `jetson/qwen3-asr` border pipeline), streaming line-by-line onto an **ESP32-S3 16×2 character LCD (`1602A`)** over **Wi-Fi UDP** (or USB Serial / local mic).

See [JETSON_DEPLOY.md](JETSON_DEPLOY.md) for the dedicated **Jetson Orin Nano Super 8GB** memory budget, CUDA wheels, and air-gapped hardening guide.

---

## Unified Architecture & Larger-Dataset Models

| Stage | Model / Engine | Source & Notes |
| :--- | :--- | :--- |
| **Audio Cleanup** | `DualMicBeamformer` + `80/120 Hz` HPF + `DPDFNet4` + `Silero VAD` | Supports both 1-mic mono and `'S2'` dual-mic stereo ESP32-S3 pods (`sum`, `cardioid`, `nlms`, `left`, `right`) |
| **Language Routing** | `Whisper-tiny LID` / `VoxLingua107 ONNX` | Optional pre-ASR router; `VoxLingua107` filters non-border langs and routes Tibetan (`bo`) with Whisper rescue for Cantonese |
| **ASR (Edge Default)** | **`SenseVoiceSmall INT8`** (`239 MB`) | Ultra-fast single/3-stream batch decoding (`sherpa-onnx`) + `<\|bgm\|>/<\|cough\|>` noise event filtering |
| **ASR (Jetson 22-Dialect)** | **`Qwen3-ASR-0.6B INT8`** (`983 MB` ONNX, optional) | `sherpa-onnx` ONNX INT8 with border hotwords (`哨所`, `实控线`, `铁丝网`, etc.); fits cleanly in Jetson 8 GB alongside MT |
| **ASR (Heavy 18-Dialect)** | **`ASLP-lab/CN-MultiDialect-ASR`** (`1.7B`, optional `4.7 GB`) | Auto-selected on `>=5 GB` free CUDA (headless Jetson with `--mt ct2`) or `--asr multidialect` / `--asr hybrid` |
| **ASR (Tibetan Fallback)** | **`openpecha/op-whisper_small-ft-v2`** (`CTranslate2 INT8`) | Optional `--tibetan` / `--src bo` decoder with `pyewts` Wylie→Unicode + Tibetan Unicode gate |
| **Context & Dialects** | `ClauseContextMerger` (`<1 ms`) + `DialectNormalizer` + optional `Qwen2.5-0.5B` | Merges dangling mid-sentence pauses + normalizes Sichuan/Henan/Northwestern dialects & homophones (`稍所`/`稍作` → `哨所`) |
| **Translation (`--mt ct2`)** | **`opus-mt-zh-en-snyptr`** (`FP16`, `155 MB`) + **`NLLB-200 LoRA-v2`** (`INT8`, `623 MB`) | Fine-tuned Marian pivot + LoRA NLLB with batched multi-sentence splitting and Tibetan `bod_Tibt` support |
| **Translation (`--mt hymt3`)** | **`tencent/Hy-MT3-1.8B-Q4_K_M.gguf`** (`1.35 GB`, optional) | Direct `ZH`/`YUE`/`BO`/`EN → Hindi` via `llama.cpp` CUDA (`hunyuan-dense`) with tactical glossary & RAM-only context |
| **Hinglish & OpSec** | `hinglish_tr.py` + `security_offline.py` | Ohala schwa deletion, tactical LAC overrides (`CHOWKI`, `KANTEDAR TAAR`), `--airgap`, SHA-256 manifest, optional HMAC-SHA256 |

---

## 1. Setup

### Standard PC / Laptop
```powershell
python -m pip install -r requirements.txt
# Optional for DirectML 2-speaker MossFormer2 GPU acceleration on Windows:
# python -m pip install onnxruntime-directml
```

### NVIDIA Jetson Orin Nano Super 8GB (JetPack 6)
1. Install JetPack-matched `torch`, `onnxruntime-gpu`, and CUDA-enabled `ctranslate2`.
2. Install remaining dependencies (and `qwen-asr` if using `--asr multidialect` / `hybrid`):
   ```bash
   pip install -r requirements-gpu.txt
   ```
3. *(Recommended for 8 GB unified RAM)* Disable GNOME desktop (`sudo systemctl set-default multi-user.target`), enable 4 GB zram, set `MAXN` clocks (`sudo nvpmodel -m 0 && sudo jetson_clocks`), and keep `--context-engine` off (default).

---

## 2. Download & Build Unified Offline Models

Run from the repository root:

```powershell
# Core unified stack (~1.1 GB: Silero VAD, DPDFNet4, SenseVoice INT8, Whisper-tiny LID,
# fine-tuned Marian opus-mt-zh-en-snyptr CT2, and LoRA-v2 merged NLLB-200 CT2 INT8):
python download_models.py

# Include MossFormer2 2-speaker GPU separator (~223 MB):
python download_models.py --with-separator

# Optional JetPack/Jetson Dialect, Tibetan, and Hy-MT3 tiers:
python download_models.py --with-qwen3-asr         # Qwen3-ASR-0.6B INT8 (~879 MB tar.bz2, 22 dialects)
python download_models.py --with-multidialect-asr  # CN-MultiDialect-ASR 1.7B (~4.7 GB, headless Jetson >=5 GB CUDA)
python download_models.py --with-hymt3 --with-tibetan --with-voxlingua
python download_models.py --jetson-qwen3-bundle     # Qwen3-0.6B + Hy-MT3 + Tibetan CT2 + VoxLingua107 + manifest.json

# (Optional) Add Qwen2.5-0.5B context engine (~950 MB) or full NLLB v3 Tibetan/Border (~2.5 GB):
python download_models.py --with-qwen
python download_models.py --with-nllb-v3
```

You can also rebuild or customize just the fine-tuned CTranslate2 models anytime via:
```powershell
python scripts/merge_lora_nllb.py --all
```

---

## 3. Running the Unified System

Always run commands from the **repository root**:

```powershell
# Run end-to-end health, model, dialect WAV, and UDP loopback diagnostics:
python src/system_diagnostic.py

# Chinese speech -> Hinglish on ESP32-S3 LCD (auto device & ASR selection):
python src/lcd_main.py --wifi 192.168.4.1 --src zh --out hinglish

# Force 18-dialect CN-MultiDialect-ASR or Hybrid (SenseVoice gate + CN-MultiDialect-ASR) on Jetson 8GB:
python src/lcd_main.py --wifi 192.168.4.1 --src zh --out hinglish --asr multidialect
python src/lcd_main.py --wifi 192.168.4.1 --src zh --out hinglish --asr hybrid

# Both English & Chinese speech -> Hinglish on LCD:
python src/lcd_main.py --wifi 192.168.4.1 --src auto --out hinglish

# Local testing without hardware (Terminal 1 + Terminal 2):
python src/udp_pod_sim.py --bind 127.0.0.1 --port 5005
python src/lcd_main.py --wifi 127.0.0.1 --src auto --out hinglish
```

### Key CLI Flags (`src/lcd_main.py`)
- `--asr auto|sensevoice|qwen3-0.6b|multidialect|hybrid` — Selects ASR engine (`auto` uses `CN-MultiDialect-ASR` on `>=5 GB` free CUDA when `--mt ct2`, `Qwen3-ASR-0.6B` on CUDA when staged, or `SenseVoice`).
- `--mt auto|ct2|hymt3` — Selects translation backend (`ct2` Marian FP16 + NLLB LoRA-v2 INT8, or optional `Hy-MT3-1.8B` GGUF via `llama-cpp-python`).
- `--src zh|en|bo|auto` / `--tibetan` / `--lid-backend whisper|voxlingua|auto` — Enables optional Tibetan (`bo`) CT2 Whisper routing and VoxLingua107 border LID.
- `--airgap` / `--verify-manifest` / `--psk <hex>` — Locks offline env vars, verifies SHA-256 `models/manifest.json`, and signs optional companion wristband frames (`--udp-out-host`).
- `--device auto|cuda|cpu` — Auto-uses CUDA on Jetson/NVIDIA GPUs (with automatic missing-DLL fallback to CPU).
- `--mic-mode sum|cardioid|nlms|left|right` — Dual-mic beamformer mode when connected to a stereo `'S2'` ESP32-S3 pod (mono pods remain 100% compatible).
- `--highpass-cutoff 80|120` / `--no-clause-merge` / `--context-engine` — Controls wind filter cutoff, `<1 ms` dangling-clause merging, and optional `Qwen2.5-0.5B` disambiguation.

---

## Included Files

- `src/lcd_main.py` — Unified multi-threaded live pipeline (ESP32 UDP/Serial or host mic → 16×2 LCD)
- `src/asr_engine.py` — Unified ASR (`SenseVoiceEngine`, `Qwen3ASROnnxEngine`, `CNMultiDialectEngine`, `Hybrid`, and `stitch_chinese_transcripts`)
- `src/tibetan_asr.py` — Air-gapped Tibetan CT2 Whisper (`openpecha/op-whisper_small-ft-v2`) + `pyewts` Unicode decoder
- `src/translator_engine.py` — `UnifiedTranslator` (`opus-mt-zh-en-snyptr` CT2 + LoRA `NLLB-200` CT2 + optional `HyMT3Translator` + `ClauseContextMerger`)
- `src/security_offline.py` — `enforce_offline_env`, `verify_airgapped_bundle`, `SecureFrameAuth` (`HMAC-SHA256`), `EphemeralMemoryBuffer`
- `src/context_engine.py` — Optional `Qwen2.5-0.5B` rolling multi-turn dialect disambiguator
- `src/beamformer.py` — `DualMicBeamformer` (`sum`, `cardioid`, `nlms`, `left`, `right`)
- `src/gates.py` — `highpass_hz` (`80/120 Hz`), `passes_acoustic_gate`, `check_zh_gate` (Cantonese rescue), `check_tibetan_gate`
- `src/dialect_normalizer.py` — Regional Chinese dialect + border tactical + ASR homophone normalizer (`稍所`/`稍作` → `哨所`)
- `src/hinglish_tr.py` — Ohala Hindi schwa deletion + tactical Hinglish transliterator
- `src/esp32_mic.py` — Mono + `'S2'` stereo UDP/Serial mic & LCD driver
- `src/denoiser.py`, `src/vad.py`, `src/separator.py`, `src/lid.py` — DPDFNet4, Silero VAD, MossFormer2, Whisper-tiny LID + `VoxLinguaBorderRouter`
- `src/system_diagnostic.py`, `scripts/benchmark_jetson.py` — Full hardware/diagnostic suite & Jetson WAV benchmark harness
- `deploy/jetson_setup_airgap.sh`, `JETSON_DEPLOY.md` — Air-gapped Jetson Orin Nano Super 8GB hardening & setup guide
- `scripts/merge_lora_nllb.py` — Downloads & converts `nllb-dialect-lora-v2`/`v3` + `opus-mt-zh-en-snyptr` into CTranslate2
- `test_samples/` — Clean & 2.5 m far-field Sichuanese/Henan/border tactical audio test WAVs
- `firmware/esp32s3_udp_translator/esp32s3_udp_translator.ino` — ESP32-S3 firmware
