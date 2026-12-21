# Jetson Orin Nano Super 8 GB — Deployment & Compatibility Guide

Snyptr Translator unifies three edge ASR tiers and two translation backends so you can match memory and accuracy cleanly to your **Jetson Orin Nano Super 8 GB** (~7.4 GiB unified RAM/VRAM shared between OS, CPU, and GPU):

| ASR Tier (`--asr`) | Disk Size | Peak RAM / VRAM | Dialect Strength | 8 GB Jetson Guidance |
| :--- | :--- | :--- | :--- | :--- |
| **`sensevoice`** (`SenseVoiceSmall INT8`) | `~239 MB` | `~0.4 GB` | Fast edge Mandarin/Cantonese | Default everywhere; safest memory headroom |
| **`qwen3-0.6b`** (`Qwen3-ASR-0.6B INT8`) | `~983 MB` | `~1.2 GB` | 22 Chinese dialects + tactical `hotwords` | **Best 8 GB Jetson CUDA balance**; fits cleanly with `ct2` or `Hy-MT3-1.8B` |
| **`hybrid`** (`SenseVoice` + `Qwen3`) | Adds `239 MB` | `~1.4–5.0 GB` | Noise/non-ZH fast-reject + Qwen3 decode | Prevents Qwen3 hallucinations on Japanese/English/noise |
| **`multidialect`** (`CN-MultiDialect-ASR 1.7B`) | `~4.7 GB` | `>=5.0 GB` CUDA | Highest 18-dialect coverage | Headless Jetson only (`--mt ct2`, never stack with GPU `Hy-MT3`) |

| Translation Backend (`--mt`) | Disk Size | Peak RAM / VRAM | Capabilities |
| :--- | :--- | :--- | :--- |
| **`ct2`** (`Marian FP16` + `NLLB LoRA-v2 INT8`) | `~778 MB` | `~0.9 GB` | Fastest edge turn latency, batched multi-sentence split, Tibetan `bod_Tibt` included |
| **`hymt3`** (`Hy-MT3-1.8B Q4_K_M GGUF`) | `~1.35 GB` | `~1.7 GB` | Direct `ZH`/`YUE`/`BO`/`EN -> Hindi` via `hunyuan-dense` with glossary & RAM-only context |

---

## 1. Install JetPack 6 CUDA Dependencies

```bash
# Install JetPack-matched PyTorch & onnxruntime-gpu first, then CUDA sherpa-onnx:
pip install sherpa-onnx==2.0.4+cuda -f https://k2-fsa.github.io/sherpa/onnx/cuda.html

# Build llama-cpp-python >= 0.3.16 with CUDA for Hy-MT3-1.8B (older <=0.3.14 lacks hunyuan-dense):
CMAKE_ARGS="-DGGML_CUDA=on" pip install "llama-cpp-python>=0.3.16" --no-binary llama-cpp-python

# Install remaining Python packages:
pip install -r requirements-gpu.txt
```

## 2. Stage Offline Models Before Air-Gapping

```bash
# Core stack (~1.1 GB: Silero VAD, DPDFNet4, SenseVoice, Whisper-tiny LID, Marian + NLLB LoRA-v2):
python download_models.py

# Recommended Jetson dialect stack (+879 MB Qwen3-ASR-0.6B INT8):
python download_models.py --with-qwen3-asr

# Full air-gapped border bundle (+ Qwen3-0.6B + Hy-MT3-1.8B GGUF + Tibetan CT2 + VoxLingua107 + SHA-256 manifest):
python download_models.py --jetson-qwen3-bundle
```

## 3. Harden & Benchmark Offline

```bash
# Lock Jetson to MAXN clocks, strict offline env vars, and pod-only firewall (keeps SSH open by default; --lock-ssh closes SSH):
bash deploy/jetson_setup_airgap.sh

# Benchmark SenseVoice vs Qwen3-ASR-0.6B vs Hy-MT3 against test_samples/:
python scripts/benchmark_jetson.py test_samples/ --asr qwen3-0.6b --mt ct2 --device cuda

# Live ESP32-S3 UDP translator with air-gap & manifest verification:
python src/lcd_main.py --wifi 192.168.4.1 --src zh --out hinglish --asr qwen3-0.6b --airgap --verify-manifest

# With Tibetan routing + VoxLingua107 + 120 Hz mountain wind filter:
python src/lcd_main.py --wifi 192.168.4.1 --src auto --tibetan --lid-backend voxlingua --highpass-cutoff 120 --asr qwen3-0.6b --airgap
```
