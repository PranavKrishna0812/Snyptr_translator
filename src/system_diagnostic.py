import importlib
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

# Ensure src/ is importable regardless of where python is invoked from
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from denoiser import DEFAULT_DENOISER_MODEL, StreamDenoiser
from hinglish_tr import hinglish
from lcd_hinglish import SR, asr, load_asr, load_mt
from lcd_main import is_valid_chinese, translate_from
from lid import DEFAULT_LID_DIR, LanguageID
from separator import DEFAULT_SEP_MODEL, SpeechSeparator
from vad import DEFAULT_VAD_MODEL, SileroVAD


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def _read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    return audio, sr


def _query_gpu() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "Unknown NVIDIA GPU"
    except Exception:
        return "No NVIDIA GPU / nvidia-smi unavailable"


def main() -> int:
    failures = []
    warnings = []
    latencies = {}

    # 1. Environment & Hardware
    _section("1. Environment & Hardware")
    _, _, free_bytes = shutil.disk_usage(".")
    print(f"Python:      {sys.version.split()[0]} ({platform.machine()})")
    print(f"CPU threads: {os.cpu_count()}")
    print(f"Disk free:   {free_bytes / (1024 ** 3):.1f} GB")
    print(f"GPU:         {_query_gpu()}")

    for pkg in [
        "numpy",
        "sounddevice",
        "sherpa_onnx",
        "onnxruntime",
        "ctranslate2",
        "transformers",
        "serial",
    ]:
        try:
            m = importlib.import_module(pkg)
            ver = getattr(m, "__version__", "installed")
            extra = ""
            if pkg == "onnxruntime":
                extra = f" | providers={m.get_available_providers()}"
            print(f"  [OK] {pkg}: {ver}{extra}")
        except Exception as exc:
            msg = f"{pkg} missing ({exc})"
            print(f"  [FAIL] {msg}")
            failures.append(msg)

    # 2. Model Asset Audit
    _section("2. Model Asset Audit")
    required_assets = [
        ("SenseVoice ONNX", "models/sensevoice/model.int8.onnx"),
        ("SenseVoice Tokens", "models/sensevoice/tokens.txt"),
        ("NLLB-200 CT2", "models/nllb-ct2/model.bin"),
        ("DPDFNet4 Denoiser", DEFAULT_DENOISER_MODEL),
        ("Silero VAD", DEFAULT_VAD_MODEL),
        ("MossFormer2 Separator", DEFAULT_SEP_MODEL),
        ("Whisper-tiny LID Enc", f"{DEFAULT_LID_DIR}/tiny-encoder.int8.onnx"),
        ("Whisper-tiny LID Dec", f"{DEFAULT_LID_DIR}/tiny-decoder.int8.onnx"),
    ]
    for label, rel_path in required_assets:
        p = Path(rel_path)
        if p.is_file():
            print(f"  [OK]   {label:<22} {p.stat().st_size / 1e6:7.2f} MB  ({rel_path})")
        else:
            print(f"  [MISS] {label:<22} ({rel_path})")
            failures.append(f"Missing model: {rel_path}")

    if not Path("test_mic.wav").is_file():
        failures.append("Missing test_mic.wav for audio pipeline tests")
        print("\n[FAIL] Cannot continue audio stage tests without test_mic.wav.")
        return 1

    test_wav, wav_sr = _read_wav("test_mic.wav")
    wav_dur = len(test_wav) / float(wav_sr)
    rng = np.random.default_rng(42)

    # 3. Stage 1: DPDFNet Denoiser
    _section("3. Stage 1 - DPDFNet Streaming Denoiser")
    try:
        den = StreamDenoiser()
        t0 = time.perf_counter()
        den_parts = []
        for i in range(0, len(test_wav), 512):
            c = den.process(test_wav[i : i + 512], wav_sr)
            if len(c) > 0:
                den_parts.append(c)
        tail = den.flush()
        if len(tail) > 0:
            den_parts.append(tail)
        den_elapsed = time.perf_counter() - t0
        den_rtf = den_elapsed / wav_dur
        den_out = np.concatenate(den_parts)

        den.reset()
        white = rng.normal(0.0, 0.05, 32000).astype(np.float32)
        w_parts = [den.process(white[i : i + 512], 16000) for i in range(0, len(white), 512)]
        w_parts.append(den.flush())
        w_out = np.concatenate([p for p in w_parts if len(p) > 0])
        atten_db = 20.0 * math.log10(max(_rms(white), 1e-9) / max(_rms(w_out), 1e-9))

        print(f"  Model:            {den.name} (512-sample streaming)")
        print(f"  test_mic.wav RTF: {den_rtf:.3f} ({den_elapsed * 1000:.0f} ms for {wav_dur:.2f}s)")
        print(f"  White-noise att.: {atten_db:.2f} dB (out_rms={_rms(w_out):.5f})")
        if atten_db < 15.0 or not np.all(np.isfinite(den_out)):
            failures.append(f"DPDFNet quality check failed (atten={atten_db:.1f} dB)")
        elif den_rtf > 0.5:
            warnings.append(f"DPDFNet RTF high ({den_rtf:.3f})")
        else:
            print("  [PASS]")
    except Exception as exc:
        failures.append(f"Stage 1 DPDFNet error: {exc}")
        print(f"  [FAIL] {exc}")

    # 4. Stage 2: Silero VAD
    _section("4. Stage 2 - Silero Neural VAD")
    try:
        vad = SileroVAD(min_silence_duration=0.55, max_speech_duration=4.0)
        white = rng.normal(0.0, 0.05, 32000).astype(np.float32)
        noise_segs = []
        for i in range(0, len(white), 512):
            noise_segs.extend(vad.accept(white[i : i + 512]))
        noise_segs.extend(vad.flush())

        vad.reset()
        t0 = time.perf_counter()
        speech_segs = []
        for i in range(0, len(test_wav), 512):
            speech_segs.extend(vad.accept(test_wav[i : i + 512]))
        speech_segs.extend(vad.flush())
        vad_elapsed = time.perf_counter() - t0
        vad_rtf = vad_elapsed / wav_dur

        print(f"  White noise segments: {len(noise_segs)} (expected 0)")
        print(f"  Speech WAV segments:  {len(speech_segs)} (expected >= 1)")
        print(f"  Silero VAD RTF:       {vad_rtf:.4f} ({vad_elapsed * 1000:.1f} ms)")
        if len(noise_segs) != 0 or len(speech_segs) < 1:
            failures.append(
                f"Silero VAD unexpected segments (noise={len(noise_segs)}, speech={len(speech_segs)})"
            )
        else:
            print("  [PASS]")
    except Exception as exc:
        failures.append(f"Stage 2 Silero VAD error: {exc}")
        print(f"  [FAIL] {exc}")

    # 5. Stage 3: MossFormer2 2-Speaker Separator
    _section("5. Stage 3 - MossFormer2 2-Speaker Separation (GPU/DirectML)")
    try:
        t_load0 = time.perf_counter()
        sep = SpeechSeparator(device="auto")
        load_sec = time.perf_counter() - t_load0

        sig_2s = rng.normal(0.0, 0.03, 32000).astype(np.float32)
        t0 = time.perf_counter()
        _ = sep.separate(sig_2s, 16000)
        lat_2s = time.perf_counter() - t0

        sig_4s = rng.normal(0.0, 0.03, 64000).astype(np.float32)
        t0 = time.perf_counter()
        _ = sep.separate(sig_4s, 16000)
        lat_4s = time.perf_counter() - t0
        latencies["sep_4s_ms"] = lat_4s * 1000.0

        # 2-speaker mixture test: test_mic.wav + competing voice-band chirp/harmonic speaker
        t_axis = np.arange(len(test_wav), dtype=np.float32) / float(wav_sr)
        competing = (
            0.035 * np.sin(2.0 * np.pi * (190.0 + 40.0 * np.sin(2.0 * np.pi * 2.5 * t_axis)) * t_axis)
            + 0.018 * np.sin(2.0 * np.pi * 380.0 * t_axis)
        ).astype(np.float32)
        mix = test_wav + competing
        tracks = sep.separate(mix, wav_sr)
        kept = sep.active_tracks(mix, wav_sr)
        finite_ok = len(tracks) == 2 and all(np.all(np.isfinite(t)) for t in tracks)
        rtf_4s = lat_4s / 4.0

        print(f"  Provider:       {sep.provider} (tag={sep.device_tag})")
        print(f"  Load + Warmup:  {load_sec:.3f}s")
        print(f"  2.0s latency:   {lat_2s * 1000:.1f} ms (RTF: {lat_2s / 2.0:.3f})")
        print(f"  4.0s latency:   {lat_4s * 1000:.1f} ms (RTF: {rtf_4s:.3f})")
        print(f"  GPU after run:  {_query_gpu()}")
        print(
            f"  2-spk mix out:  track0_rms={_rms(tracks[0]):.5f}, "
            f"track1_rms={_rms(tracks[1]):.5f}, active_kept={len(kept)}, finite={finite_ok}"
        )
        if not finite_ok or len(kept) != 2:
            failures.append(
                f"MossFormer2 2-speaker mixture check failed (finite={finite_ok}, kept={len(kept)})"
            )
        elif sep.device_tag not in ("cuda", "dml"):
            warnings.append(f"MossFormer2 running on CPU ({sep.provider}) instead of GPU (CUDA/DirectML)")
            print("  [WARN] Running on CPU rather than GPU (CUDA/DirectML)")
        elif rtf_4s >= 1.0:
            warnings.append(f"MossFormer2 4.0s RTF >= 1.0 ({rtf_4s:.3f})")
            print("  [WARN] Separation slower than real-time")
        else:
            print("  [PASS]")
    except Exception as exc:
        failures.append(f"Stage 3 MossFormer2 error: {exc}")
        print(f"  [FAIL] {exc}")

    # 6. Stage 4: Whisper-tiny LID + SenseVoice ASR + Strict Chinese Filter
    _section("6. Stage 4 - Whisper-tiny LID, SenseVoice ASR & Strict Chinese Filter")
    try:
        t0 = time.perf_counter()
        lid = LanguageID()
        lid_load = time.perf_counter() - t0
        t0 = time.perf_counter()
        lid_lang = lid.detect(test_wav, wav_sr)
        lid_ms = (time.perf_counter() - t0) * 1000.0
        latencies["lid_ms"] = lid_ms

        t0 = time.perf_counter()
        rec = load_asr()
        asr_load = time.perf_counter() - t0

        norm_wav = test_wav / max(float(np.abs(test_wav).max()), 1e-8) * 0.8
        t0 = time.perf_counter()
        txt, lang = asr(rec, norm_wav)
        asr_ms = (time.perf_counter() - t0) * 1000.0
        latencies["asr_ms"] = asr_ms

        f_en = is_valid_chinese("hello hello", "<|zh|>")
        f_yue = is_valid_chinese("哈哈哈哈哈哈哈。", "<|yue|>")
        f_mix = is_valid_chinese("哈哈 hello 哈哈。", "<|zh|>")
        f_punct = is_valid_chinese("。", "<|zh|>")
        f_zh = is_valid_chinese("前面有两个人靠近哨所", "<|zh|>")

        print(f"  LID load / test:  {lid_load:.3f}s | test_mic.wav -> '{lid_lang}' ({lid_ms:.1f} ms)")
        print(f"  ASR load:         {asr_load:.3f}s")
        print(f"  test_mic.wav ASR: [{lang or '?'}] {txt} ({asr_ms:.1f} ms)")
        print(
            f"  Filter checks:    en_reject={not f_en}, yue_reject={not f_yue}, "
            f"mix_reject={not f_mix}, punct_reject={not f_punct}, zh_accept={f_zh}"
        )
        if not lid_lang or lid_lang == "zh":
            failures.append(
                f"Whisper-tiny LID failed to reject non-Chinese test_mic.wav (got {lid_lang!r})"
            )
        elif f_en or f_yue or f_mix or f_punct or not f_zh:
            failures.append("Strict Chinese filter validation failed")
        else:
            print("  [PASS]")
    except Exception as exc:
        failures.append(f"Stage 4 LID/ASR error: {exc}")
        print(f"  [FAIL] {exc}")

    # 7. Stage 5: NLLB-200 + Hinglish Pipeline
    _section("7. Stage 5 - NLLB-200 Translation + Hinglish")
    try:
        t0 = time.perf_counter()
        mt = load_mt()
        mt_load = time.perf_counter() - t0

        sample_zh = "前面有两个人靠近哨所"
        t0 = time.perf_counter()
        hi_out = translate_from(mt, sample_zh, "zho_Hans", "hin_Deva")
        rom_out = hinglish(hi_out)
        mt_ms = (time.perf_counter() - t0) * 1000.0
        latencies["mt_ms"] = mt_ms

        print(f"  NLLB load: {mt_load:.3f}s")
        print(f"  Sample ZH: {sample_zh}")
        print(f"  Hindi out: {hi_out}")
        print(f"  Hinglish:  {rom_out} ({mt_ms:.1f} ms)")
        if not hi_out.strip() or not rom_out.strip():
            failures.append("NLLB/Hinglish produced empty output")
        else:
            print("  [PASS]")
    except Exception as exc:
        failures.append(f"Stage 5 NLLB/Hinglish error: {exc}")
        print(f"  [FAIL] {exc}")

    # 8. Audio & Network I/O
    _section("8. Audio Input Devices & UDP Socket Check")
    try:
        import sounddevice as sd

        devs = sd.query_devices()
        in_devs = [d for d in devs if d.get("max_input_channels", 0) > 0]
        print(f"  Detected input mics: {len(in_devs)}")
        for d in in_devs[:5]:
            print(f"    - {d['name']} (ch={d['max_input_channels']}, sr={int(d['default_samplerate'])})")
        if not in_devs:
            warnings.append("No PC input microphones detected (ESP32 UDP mode still works)")
    except Exception as exc:
        warnings.append(f"Audio device query failed: {exc}")
        print(f"  [WARN] {exc}")

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        print(f"  [OK] UDP socket bind test succeeded (127.0.0.1:{port})")
    except Exception as exc:
        failures.append(f"UDP socket bind failed: {exc}")
        print(f"  [FAIL] UDP socket bind failed: {exc}")

    # 9. Summary & Latency Budget
    _section("9. Summary & Per-Utterance Latency Budget")
    sep_ms = latencies.get("sep_4s_ms", 0.0)
    asr_ms = latencies.get("asr_ms", 0.0)
    mt_ms = latencies.get("mt_ms", 0.0)
    total_ms = sep_ms + asr_ms + mt_ms
    print(f"  Separation (4s win): {sep_ms:6.1f} ms")
    print(f"  SenseVoice ASR:      {asr_ms:6.1f} ms")
    print(f"  NLLB-200 + Hinglish: {mt_ms:6.1f} ms")
    print(f"  Estimated total:     {total_ms:6.1f} ms per utterance")

    if failures:
        print(f"\nOVERALL VERDICT: [FAIL] ({len(failures)} failure(s), {len(warnings)} warning(s))")
        for f in failures:
            print(f"  - FAIL: {f}")
        for w in warnings:
            print(f"  - WARN: {w}")
        return 1
    if warnings:
        print(f"\nOVERALL VERDICT: [WARN] (0 failures, {len(warnings)} warning(s))")
        for w in warnings:
            print(f"  - WARN: {w}")
        return 0

    print("\nOVERALL VERDICT: [PASS] All stages healthy and ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
