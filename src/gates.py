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
    min_rms = max(0.0010, noise_floor_rms * 1.05)
    if rms_val < min_rms or peak < 0.004:
        return False, f"low_snr (rms={rms_val:.4f}, peak={peak:.4f})"
    band_ratio = speech_band_energy_ratio(arr, sr=16000)
    if band_ratio < min_band_ratio:
        return False, f"non_speech_band (ratio={band_ratio:.2f})"
    return True, "ok"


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

    lang = normalize_tag(lang_tag)
    if lang not in CHINESE_DIALECT_TAGS:
        return False, 0.0, f"non_zh_lang ({lang})"

    if not text or not text.strip():
        return False, 0.0, "empty_transcript"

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
