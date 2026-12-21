import importlib
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from asr_engine import (
    DEFAULT_MULTIDIALECT_DIR,
    DEFAULT_QWEN3_06B_DIR,
    DEFAULT_SENSEVOICE_DIR,
    UnifiedASR,
    can_run_multidialect_asr,
    has_qwen3_06b_asr,
    stitch_chinese_transcripts,
)
from beamformer import VALID_MIC_MODES, DualMicBeamformer
from denoiser import DEFAULT_DENOISER_MODEL, StreamDenoiser
from esp32_mic import STEREO_SAMPLES, WifiMic
from gates import check_tibetan_gate, check_zh_gate, highpass_80hz, highpass_120hz, is_valid_chinese
from hinglish_tr import hinglish
from lcd_hinglish import SR
from lid import DEFAULT_LID_DIR, DEFAULT_VOXLINGUA_MODEL, LanguageID
from security_offline import EphemeralMemoryBuffer, SecureFrameAuth
from separator import DEFAULT_SEP_MODEL, SpeechSeparator
from tibetan_asr import DEFAULT_TIBETAN_CT2_DIR
from translator_engine import (
    DEFAULT_HYMT3_GGUF,
    DEFAULT_MARIAN_DIR,
    DEFAULT_NLLB_DIR,
    ClauseContextMerger,
    UnifiedTranslator,
    resolve_nllb_dir,
)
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
    failures: list[str] = []
    warnings: list[str] = []
    latencies: dict[str, float] = {}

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
        "safetensors",
        "serial",
    ]:
        try:
            m = importlib.import_module(pkg)
            ver = getattr(m, "__version__", "installed")
            extra = ""
            if pkg == "onnxruntime":
                extra = f" | providers={m.get_available_providers()}"
            elif pkg == "ctranslate2":
                extra = f" | cuda_devices={m.get_cuda_device_count()}"
            print(f"  [OK] {pkg}: {ver}{extra}")
        except Exception as exc:
            msg = f"{pkg} missing ({exc})"
            print(f"  [FAIL] {msg}")
            failures.append(msg)

    for opt_pkg in ["scipy", "torch", "qwen_asr", "llama_cpp", "pyewts"]:
        if importlib.util.find_spec(opt_pkg) is not None:
            m = importlib.import_module(opt_pkg)
            print(f"  [OPT] {opt_pkg}: {getattr(m, '__version__', 'installed')}")
        else:
            print(f"  [OPT] {opt_pkg}: not installed")

    # 2. Model Asset Audit
    _section("2. Model Asset Audit")
    nllb_dir = resolve_nllb_dir(DEFAULT_NLLB_DIR)
    required_assets = [
        ("SenseVoice ONNX", f"{DEFAULT_SENSEVOICE_DIR}/model.int8.onnx"),
        ("SenseVoice Tokens", f"{DEFAULT_SENSEVOICE_DIR}/tokens.txt"),
        ("Marian ZH->EN CT2", f"{DEFAULT_MARIAN_DIR}/model.bin"),
        ("NLLB-200 CT2", f"{nllb_dir}/model.bin"),
        ("DPDFNet4 Denoiser", DEFAULT_DENOISER_MODEL),
        ("Silero VAD", DEFAULT_VAD_MODEL),
        ("MossFormer2 Separator", DEFAULT_SEP_MODEL),
        ("Whisper-tiny LID Enc", f"{DEFAULT_LID_DIR}/tiny-encoder.int8.onnx"),
        ("Whisper-tiny LID Dec", f"{DEFAULT_LID_DIR}/tiny-decoder.int8.onnx"),
    ]
    for label, rel_path in required_assets:
        p = Path(rel_path)
        if p.is_file():
            print(f"  [OK]   {label:<24} {p.stat().st_size / 1e6:7.2f} MB  ({rel_path})")
        else:
            print(f"  [MISS] {label:<24} ({rel_path})")
            failures.append(f"Missing model: {rel_path}")

    ok_multi, multi_reason = can_run_multidialect_asr(DEFAULT_MULTIDIALECT_DIR)
    multi_p = Path(DEFAULT_MULTIDIALECT_DIR) / "model.safetensors"
    if multi_p.is_file():
        print(f"  [OPT]  {'CN-MultiDialect-ASR':<24} {multi_p.stat().st_size / 1e6:7.2f} MB  (ready={ok_multi}: {multi_reason})")
    else:
        print(f"  [OPT]  {'CN-MultiDialect-ASR':<24} not downloaded (run download_models.py --with-multidialect-asr on Jetson 8GB)")

    if has_qwen3_06b_asr(DEFAULT_QWEN3_06B_DIR):
        q06_mb = sum(p.stat().st_size for p in Path(DEFAULT_QWEN3_06B_DIR).rglob("*.onnx")) / 1e6
        print(f"  [OPT]  {'Qwen3-ASR-0.6B INT8':<24} {q06_mb:7.2f} MB  ({DEFAULT_QWEN3_06B_DIR})")
    else:
        print(f"  [OPT]  {'Qwen3-ASR-0.6B INT8':<24} not downloaded (run download_models.py --with-qwen3-asr)")

    hymt3_p = Path(DEFAULT_HYMT3_GGUF)
    if hymt3_p.is_file():
        print(f"  [OPT]  {'Hy-MT3-1.8B GGUF':<24} {hymt3_p.stat().st_size / 1e6:7.2f} MB  ({DEFAULT_HYMT3_GGUF})")
    else:
        print(f"  [OPT]  {'Hy-MT3-1.8B GGUF':<24} not downloaded (run download_models.py --with-hymt3)")

    vox_p = Path(DEFAULT_VOXLINGUA_MODEL)
    if vox_p.is_file():
        print(f"  [OPT]  {'VoxLingua107 ONNX':<24} {vox_p.stat().st_size / 1e6:7.2f} MB  ({DEFAULT_VOXLINGUA_MODEL})")
    else:
        print(f"  [OPT]  {'VoxLingua107 ONNX':<24} not downloaded (run download_models.py --with-voxlingua)")

    tib_p = Path(DEFAULT_TIBETAN_CT2_DIR) / "model.bin"
    if tib_p.is_file():
        print(f"  [OPT]  {'Tibetan Whisper CT2':<24} {tib_p.stat().st_size / 1e6:7.2f} MB  ({DEFAULT_TIBETAN_CT2_DIR})")
    else:
        print(f"  [OPT]  {'Tibetan Whisper CT2':<24} not downloaded (run download_models.py --with-tibetan)")

    if not Path("test_mic.wav").is_file():
        failures.append("Missing test_mic.wav for audio pipeline tests")
        print("\n[FAIL] Cannot continue audio stage tests without test_mic.wav.")
        return 1

    test_wav, wav_sr = _read_wav("test_mic.wav")
    wav_dur = len(test_wav) / float(wav_sr)
    rng = np.random.default_rng(42)

    # 3. Dual-Mic Beamformer & High-Pass Filter
    _section("3. Dual-Mic Beamformer & 80 Hz High-Pass")
    try:
        t = np.arange(16000, dtype=np.float64)
        wave_l = (0.25 * np.sin(2.0 * np.pi * 1000.0 * t / 16000.0)).astype(np.float32)
        for mode in VALID_MIC_MODES:
            bf = DualMicBeamformer(mode=mode, sr=16000, spacing_cm=4.0)
            y = bf.process(np.column_stack((wave_l, wave_l)))
            assert y.shape == (16000,) and np.all(np.isfinite(y))
        bf_inv = DualMicBeamformer(mode="sum", sr=16000)
        inv_stereo = np.column_stack((wave_l, -wave_l))
        y_inv = np.concatenate([bf_inv.process(inv_stereo[i : i + 256]) for i in range(0, len(wave_l), 256)])
        assert bf_inv.polarity_flipped and _rms(y_inv[3200:]) > 0.8 * _rms(wave_l[3200:])

        rumble = (0.2 * np.sin(2.0 * np.pi * 30.0 * t / 16000.0)).astype(np.float32)
        hp_out = highpass_80hz(rumble, 16000)
        hp120_out = highpass_120hz(rumble, 16000)
        assert _rms(hp_out[1600:]) < 0.05 * _rms(rumble[1600:])
        assert _rms(hp120_out[1600:]) < 0.05 * _rms(rumble[1600:])

        psk = SecureFrameAuth.generate_psk_hex()
        auth = SecureFrameAuth(psk_hex=psk)
        ok_hmac, payload = auth.verify(auth.sign(b"CHOWKI ALERT"))
        assert ok_hmac and payload == b"CHOWKI ALERT"
        buf = EphemeralMemoryBuffer(max_turns=2)
        buf.add("zh", "哨所", "चौकी", "CHOWKI")
        assert "चौकी" in buf.format_context()
        buf.clear()
        print("  [PASS] All 5 beamformer modes + polarity + 80/120 Hz HPF + HMAC/RAM OpSec verified")
    except Exception as exc:
        failures.append(f"Stage 3 Beamformer/HPF error: {exc}")
        print(f"  [FAIL] {exc}")

    # 4. Stage 1: DPDFNet Denoiser
    _section("4. DPDFNet Streaming Denoiser")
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
        failures.append(f"Stage 4 DPDFNet error: {exc}")
        print(f"  [FAIL] {exc}")

    # 5. Stage 2: Silero VAD
    _section("5. Silero Neural VAD")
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
        failures.append(f"Stage 5 Silero VAD error: {exc}")
        print(f"  [FAIL] {exc}")

    # 6. Stage 3: MossFormer2 2-Speaker Separator
    _section("6. MossFormer2 2-Speaker Separation")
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
        print(
            f"  2-spk mix out:  track0_rms={_rms(tracks[0]):.5f}, "
            f"track1_rms={_rms(tracks[1]):.5f}, active_kept={len(kept)}, finite={finite_ok}"
        )
        if not finite_ok or len(kept) != 2:
            failures.append(
                f"MossFormer2 2-speaker mixture check failed (finite={finite_ok}, kept={len(kept)})"
            )
        elif sep.device_tag == "cpu":
            warnings.append(f"MossFormer2 running on CPU ({sep.provider}); live auto-mode skips CPU separation.")
            print("  [WARN] Running on CPU (live auto-mode skips slow CPU separation)")
        elif rtf_4s >= 1.0:
            warnings.append(f"MossFormer2 4.0s RTF >= 1.0 ({rtf_4s:.3f})")
            print("  [WARN] Separation slower than real-time")
        else:
            print("  [PASS]")
    except Exception as exc:
        failures.append(f"Stage 6 MossFormer2 error: {exc}")
        print(f"  [FAIL] {exc}")

    # 7. Stage 4: Whisper-tiny LID + UnifiedASR + Strict Chinese Gate + Stitcher
    _section("7. Whisper-tiny LID, UnifiedASR & Strict Chinese Filter")
    try:
        t0 = time.perf_counter()
        lid = LanguageID()
        lid_load = time.perf_counter() - t0
        t0 = time.perf_counter()
        lid_lang = lid.detect(test_wav, wav_sr)
        lid_ms = (time.perf_counter() - t0) * 1000.0
        latencies["lid_ms"] = lid_ms

        t0 = time.perf_counter()
        rec = UnifiedASR(backend="auto", device="auto", src_mode="zh")
        asr_load = time.perf_counter() - t0

        t0 = time.perf_counter()
        txt, lang, _ev, _emo = rec.transcribe(test_wav, sr=SR)
        asr_ms = (time.perf_counter() - t0) * 1000.0
        latencies["asr_ms"] = asr_ms

        f_en = is_valid_chinese("hello hello", "<|zh|>")
        f_yue = is_valid_chinese("哈哈哈哈哈哈哈。", "<|yue|>")
        f_mix = is_valid_chinese("哈哈 hello 哈哈。", "<|zh|>")
        f_cs_yue, _, _ = check_zh_gate(
            "你知唔知道今日嘅 temperature会落到低至十度一定要着厚啲嘅 closer。",
            lang_tag="<|yue|>",
        )
        f_punct = is_valid_chinese("。", "<|zh|>")
        f_zh = is_valid_chinese("前面有两个人靠近哨所", "<|zh|>")
        f_sichuan = is_valid_chinese("你干啥子？快点顶上去。", "<|sichuan|>")
        f_bo = check_tibetan_gate("བོད་སྐད")[0] and not check_tibetan_gate("namaste")[0]
        stitched = stitch_chinese_transcripts(["我们在三号哨所", "三号哨所集合准备巡逻"])

        print(f"  LID load / test:  {lid_load:.3f}s | test_mic.wav -> '{lid_lang}' ({lid_ms:.1f} ms)")
        print(f"  ASR backend:      {rec.tag} (load={asr_load:.3f}s)")
        print(f"  test_mic.wav ASR: [{lang or '?'}] {txt} ({asr_ms:.1f} ms)")
        print(
            f"  Filter checks:    en_reject={not f_en}, yue_reject={not f_yue}, "
            f"mix_reject={not f_mix}, cs_yue_accept={f_cs_yue}, punct_reject={not f_punct}, zh_accept={f_zh}, "
            f"sichuan_tag={f_sichuan}, tibetan_gate={f_bo}"
        )
        print(f"  Stitcher check:   {stitched}")
        if not lid_lang or lid_lang == "zh":
            failures.append(
                f"Whisper-tiny LID failed to reject non-Chinese test_mic.wav (got {lid_lang!r})"
            )
        elif f_en or f_yue or f_mix or not f_cs_yue or f_punct or not f_zh or not f_sichuan or not f_bo:
            failures.append("Strict Chinese/Tibetan filter validation failed")
        elif stitched != "我们在三号哨所集合准备巡逻":
            failures.append(f"Transcript stitcher mismatch: {stitched!r}")
        else:
            print("  [PASS]")
    except Exception as exc:
        failures.append(f"Stage 7 LID/ASR error: {exc}")
        print(f"  [FAIL] {exc}")

    # 8. Stage 5: UnifiedTranslator (Marian + LoRA NLLB) + ClauseContextMerger + Real Dialect WAVs
    _section("8. UnifiedTranslator (Marian + NLLB LoRA) + Dialect Audio E2E")
    try:
        t0 = time.perf_counter()
        mt = UnifiedTranslator(device="auto")
        mt_load = time.perf_counter() - t0

        sample_zh = "前面有两个人靠近哨所"
        t0 = time.perf_counter()
        hi_out, norm_zh, _det, route, en_pivot = mt.translate_chinese(
            sample_zh, lang_tag="<|zh|>", out_mode="hinglish", pivot_zh=True
        )
        rom_out = hinglish(hi_out, source_chinese=sample_zh)
        mt_ms = (time.perf_counter() - t0) * 1000.0
        latencies["mt_ms"] = mt_ms

        merger = ClauseContextMerger()
        m1 = merger.merge("我们在三号哨所")
        m2 = merger.merge("把铁丝网扎好。")
        assert m1 == "我们在三号哨所" and m2 == "我们在三号哨所，把铁丝网扎好。", f"Bad merge: {m1!r}, {m2!r}"

        print(f"  Translator: {mt.tag} (load={mt_load:.3f}s)")
        print(f"  Sample ZH:  {sample_zh} [{route}]")
        print(f"  Pivot EN:   {en_pivot}")
        print(f"  Hindi out:  {hi_out}")
        print(f"  Hinglish:   {rom_out} ({mt_ms:.1f} ms)")

        dialect_samples = [
            ("Sichuan 2.5m", "test_samples/border_patrol_sichuan_01_farfield_2.5m.wav", "KANTEDAR TAAR"),
            ("Henan 2.5m", "test_samples/border_sentry_henan_02_farfield_2.5m.wav", "CHOWKI"),
            ("Drone LAC 2.5m", "test_samples/tactical_drone_alert_03_farfield_2.5m.wav", "LAC"),
            ("Muster 2.5m", "test_samples/outpost_muster_04_farfield_2.5m.wav", "GASHT"),
        ]
        dialect_ok = True
        for label, rel_wav, expected_kw in dialect_samples:
            if not Path(rel_wav).is_file():
                continue
            d_wav, d_sr = _read_wav(rel_wav)
            d_hp = highpass_80hz(d_wav, d_sr)
            t_d0 = time.perf_counter()
            d_txt, d_lang, d_ev, _ = rec.transcribe(d_hp, sr=d_sr)
            ok_d = is_valid_chinese(d_txt, d_lang, d_ev)
            d_raw, d_norm, _ddet, d_route, _den = mt.translate_chinese(
                d_txt, lang_tag=d_lang, out_mode="hinglish", pivot_zh=True
            )
            d_rom = hinglish(d_raw, source_chinese=d_txt)
            d_ms = (time.perf_counter() - t_d0) * 1000.0
            print(f"  [{label}] ({d_ms:.0f}ms) {d_txt} -> {d_rom}")
            if not ok_d or expected_kw not in d_rom:
                failures.append(f"Dialect E2E check failed for {label}: got {d_rom!r} (expected {expected_kw!r})")
                dialect_ok = False

        if not hi_out.strip() or not rom_out.strip():
            failures.append("UnifiedTranslator produced empty output")
        elif dialect_ok:
            print("  [PASS]")
    except Exception as exc:
        failures.append(f"Stage 8 Translator/E2E error: {exc}")
        print(f"  [FAIL] {exc}")

    # 9. Audio Devices & Dual-Mode UDP Loopback Check
    _section("9. Audio Input Devices & Mono/Stereo UDP Loopback")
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
        srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.settimeout(0.2)
        received_t: list[str] = []

        def _fake_esp32():
            client = None
            pkt_s2 = b"S2" + (0).to_bytes(2, "little") + np.zeros((STEREO_SAMPLES, 2), dtype="<i2").tobytes()
            t_end = time.time() + 1.5
            while time.time() < t_end:
                try:
                    data, addr = srv.recvfrom(1024)
                    if data[:1] == b"H":
                        client = addr
                        srv.sendto(pkt_s2, client)
                    elif data[:1] == b"T":
                        received_t.append(data[1:].decode("ascii", "replace"))
                        break
                except socket.timeout:
                    if client:
                        srv.sendto(pkt_s2, client)

        th = threading.Thread(target=_fake_esp32, daemon=True)
        th.start()
        wm = WifiMic("127.0.0.1", port=port, mic_mode="sum")
        assert wm.wait_ready(timeout=1.5), "UDP handshake failed"
        assert wm.channels == 2, f"Expected 2ch stereo S2, got {wm.channels}"
        wm.write("CHOWKI ALERT|LAC CLEAR\n")
        th.join(timeout=1.0)
        wm.sock.close()
        srv.close()
        assert received_t == ["CHOWKI ALERT|LAC CLEAR"], f"Bad LCD frame: {received_t}"
        print("  [PASS] Stereo S2 + 16x2 LCD 'T' UDP loopback verified")
    except Exception as exc:
        failures.append(f"UDP loopback error: {exc}")
        print(f"  [FAIL] {exc}")

    # 10. Summary & Latency Budget
    _section("10. Summary & Per-Utterance Latency Budget")
    sep_ms = latencies.get("sep_4s_ms", 0.0)
    asr_ms = latencies.get("asr_ms", 0.0)
    mt_ms = latencies.get("mt_ms", 0.0)
    total_ms = asr_ms + mt_ms
    print(f"  Separation (4s win): {sep_ms:6.1f} ms")
    print(f"  Unified ASR:         {asr_ms:6.1f} ms")
    print(f"  Marian+NLLB Hinglish:{mt_ms:6.1f} ms")
    print(f"  Estimated solo turn: {total_ms:6.1f} ms per utterance")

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

    print("\nOVERALL VERDICT: [PASS] All unified stages healthy and ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
