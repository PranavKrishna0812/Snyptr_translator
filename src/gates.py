"""Pure-NumPy acoustic and transcript gates to reject noise, fan hum, and non-Chinese hallucinations."""

import numpy as np

CHINESE_DIALECT_TAGS = {"", "zh", "yue", "minnan", "wuyu", "dialect"}
NOISE_EVENT_TAGS = {
    "bgm",
    "laughter",
    "applause",
    "cry",
    "sneeze",
    "breath",
    "cough",
    "speech_noise",
}
FILLER_CHARS = set("哈啊嗯哦呃噢唉喂嘛呀呢吧啦嘅系吗嘿哼诶喔的了")


def normalize_tag(tag: str) -> str:
    """Strip SenseVoice <|...|> markers and whitespace, returning lowercase tag."""
    return (tag or "").strip().strip("<|>").lower()


def is_han(ch: str) -> bool:
    """Return True if character is a CJK Unified Ideograph."""
    o = ord(ch)
    return (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF) or (0xF900 <= o <= 0xFAFF)


def speech_band_energy_ratio(samples: np.ndarray, sr: int = 16000) -> float:
    """Fraction of spectral energy inside the 200-3500 Hz human speech band."""
    if len(samples) < 256:
        return 0.0
    arr = np.asarray(samples, dtype=np.float32)
    win = np.hanning(len(arr)).astype(np.float32)
    spec = np.abs(np.fft.rfft(arr * win)) ** 2
    total = float(np.sum(spec))
    if total <= 1e-12:
        return 0.0
    freqs = np.fft.rfftfreq(len(arr), d=1.0 / sr)
    mask = (freqs >= 200.0) & (freqs <= 3500.0)
    return float(np.sum(spec[mask]) / total)


def passes_acoustic_gate(
    audio_16k: np.ndarray,
    noise_floor_rms: float = 0.0,
    min_band_ratio: float = 0.25,
) -> tuple[bool, str]:
    """Reject too-short clips, dead/low-SNR segments, and out-of-band hum or whistles."""
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if len(arr) < 3200:
        return False, "segment_too_short"
    rms_val = float(np.sqrt(np.mean(arr ** 2)))
    peak = float(np.max(np.abs(arr)))
    min_rms = max(0.004, noise_floor_rms * 1.35)
    if rms_val < min_rms or peak < 0.015:
        return False, f"low_snr (rms={rms_val:.4f}, peak={peak:.4f})"
    band_ratio = speech_band_energy_ratio(arr, sr=16000)
    if band_ratio < min_band_ratio:
        return False, f"non_speech_band (ratio={band_ratio:.2f})"
    return True, "ok"


def fast_denoise_16k(
    audio_16k: np.ndarray,
    sr: int = 16000,
    noise_floor_rms: float = 0.0,
) -> np.ndarray:
    """Fast (<2 ms) pure-NumPy FFT bandpass + gentle Wiener noise-floor suppression."""
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    n = len(arr)
    if n < 256:
        return np.ascontiguousarray(arr, dtype=np.float32)

    x = arr - float(np.mean(arr))
    spec = np.fft.rfft(x)
    mag = np.abs(spec)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))

    # Smooth bandpass mask: suppress sub-140 Hz hum/rumble and >6.5 kHz hiss
    mask = np.ones_like(freqs, dtype=np.float32)
    low_stop = freqs < 140.0
    low_ramp = (freqs >= 140.0) & (freqs < 200.0)
    high_ramp = (freqs > 5500.0) & (freqs <= 6500.0)
    high_stop = freqs > 6500.0
    mask[low_stop] = 0.05
    if np.any(low_ramp):
        mask[low_ramp] = 0.05 + 0.95 * ((freqs[low_ramp] - 140.0) / 60.0)
    if np.any(high_ramp):
        mask[high_ramp] = 1.0 - 0.75 * ((freqs[high_ramp] - 5500.0) / 1000.0)
    mask[high_stop] = 0.25

    # Gentle Wiener / spectral-floor attenuation proportional to estimated room floor
    if noise_floor_rms > 0.0:
        est_noise = float(noise_floor_rms) * np.sqrt(float(n)) * 0.55
        power = mag * mag
        noise_pow = est_noise * est_noise
        wiener = np.maximum(0.15, (power - noise_pow) / (power + 1e-12))
        mask = mask * wiener.astype(np.float32)

    out = np.fft.irfft(spec * mask, n=n)
    return np.ascontiguousarray(out, dtype=np.float32)


def check_zh_gate(
    text: str,
    lang_tag: str = "",
    event_tag: str = "",
    min_ratio: float = 0.65,
    min_chars: int = 2,
) -> tuple[bool, float, str]:
    """Validate that an ASR result is genuine Chinese/dialect speech rather than noise or hallucination."""
    ev = normalize_tag(event_tag)
    if ev in NOISE_EVENT_TAGS:
        return False, 0.0, f"noise_event ({ev})"

    if not text or not text.strip():
        return False, 0.0, "empty_transcript"

    lang = normalize_tag(lang_tag)
    zh_cnt = 0
    non_filler = 0
    latin_cnt = 0
    total = 0
    prev = ""
    run = 0
    max_run = 0

    for ch in text:
        if is_han(ch):
            zh_cnt += 1
            total += 1
            if ch not in FILLER_CHARS:
                non_filler += 1
            run = run + 1 if ch == prev else 1
            prev = ch
            if run > max_run:
                max_run = run
        elif ch.isalpha():
            total += 1
            prev = ""
            run = 0
            if "a" <= ch.lower() <= "z":
                latin_cnt += 1
        else:
            prev = ""
            run = 0

    # Allow pure-Chinese text (e.g. '什么名？') even if SenseVoice mis-tags short speech as <|en|>
    if lang not in CHINESE_DIALECT_TAGS and not (zh_cnt >= 2 and latin_cnt == 0):
        return False, 0.0, f"non_zh_lang ({lang})"

    if total == 0 or zh_cnt < min_chars or non_filler < 1:
        return False, 0.0, "too_short_or_filler_only"
    if latin_cnt >= 2:
        return False, zh_cnt / total, "non_chinese_latin_leakage"
    if max_run >= 3:
        return False, zh_cnt / total, "repeated_char_hallucination"

    ratio = zh_cnt / total
    if ratio < min_ratio:
        return False, ratio, f"low_zh_ratio ({ratio:.2f})"
    return True, ratio, "ok"


def is_valid_chinese(text: str, lang_tag: str = "", event_tag: str = "") -> bool:
    """Convenience boolean wrapper around check_zh_gate."""
    ok, _, _ = check_zh_gate(text, lang_tag=lang_tag, event_tag=event_tag)
    return ok
