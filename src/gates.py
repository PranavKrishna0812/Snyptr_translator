"""Pure-NumPy (with optional SciPy Butterworth) acoustic and transcript gates."""

import re
import numpy as np

CHINESE_DIALECT_TAGS = {
    "",
    "zh",
    "yue",
    "minnan",
    "wuyu",
    "wuu",
    "nan",
    "hak",
    "hakka",
    "kejia",
    "dialect",
    "chinese",
    "mandarin",
    "putonghua",
    "cantonese",
    "sichuan",
    "sichuanese",
    "chongqing",
    "xinan",
    "dongbei",
    "northeastern",
    "henan",
    "zhongyuan",
    "shandong",
    "jilu",
    "jiaoliao",
    "shaanxi",
    "shanxi",
    "jin",
    "lanyin",
    "gansu",
    "hubei",
    "xiang",
    "hunan",
    "gan",
    "jiangxi",
    "wu",
    "min",
    "hokkien",
    "teochew",
    "jianghuai",
    "hui",
    "beijing",
    "tianjin",
    "hebei",
    "guizhou",
    "yunnan",
}
NOISE_EVENT_TAGS = {
    "bgm",
    "laughter",
    "applause",
    "cry",
    "sneeze",
    "breath",
    "cough",
    "speech_noise",
    "sing",
}
FILLER_CHARS = set("哈啊嗯哦呃噢唉喂嘛呀呢吧啦嘅系吗嘿哼诶喔的了")
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0900-\u097f\u0980-\u09ff\u1000-\u109f\u3040-\u30ff\uac00-\ud7af\u0600-\u06ff\u0400-\u04ff]"
)
_HP_SOS_CACHE: dict[tuple[int, float], np.ndarray] = {}


def normalize_tag(tag: str) -> str:
    """Strip SenseVoice <|...|> markers and whitespace, returning lowercase tag."""
    return (tag or "").strip().strip("<|>").lower()


def is_han(ch: str) -> bool:
    """Return True if character is a CJK Unified Ideograph."""
    o = ord(ch)
    return (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF) or (0xF900 <= o <= 0xFAFF)


def highpass_hz(samples: np.ndarray, sr: int = 16000, cutoff_hz: float = 80.0) -> np.ndarray:
    """Remove sub-cutoff wind/chassis rumble and DC offset from a 16 kHz audio segment."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(arr) < 4:
        return arr
    arr = arr - np.float32(np.mean(arr))
    try:
        import scipy.signal

        key = (int(sr), float(cutoff_hz))
        sos = _HP_SOS_CACHE.get(key)
        if sos is None:
            sos = scipy.signal.butter(4, cutoff_hz, btype="hp", fs=sr, output="sos")
            _HP_SOS_CACHE[key] = sos
        return np.ascontiguousarray(scipy.signal.sosfilt(sos, arr), dtype=np.float32)
    except ImportError:
        alpha = float(1.0 / (1.0 + (2.0 * np.pi * cutoff_hz / float(sr))))
        out = np.empty_like(arr, dtype=np.float32)
        out[0] = arr[0]
        for i in range(1, len(arr)):
            out[i] = alpha * (out[i - 1] + arr[i] - arr[i - 1])
        return out


def highpass_80hz(samples: np.ndarray, sr: int = 16000, cutoff_hz: float = 80.0) -> np.ndarray:
    """Remove sub-80 Hz wind/chassis rumble and DC offset from a 16 kHz audio segment."""
    return highpass_hz(samples, sr=sr, cutoff_hz=cutoff_hz)


def highpass_120hz(samples: np.ndarray, sr: int = 16000, cutoff_hz: float = 120.0) -> np.ndarray:
    """Remove sub-120 Hz high-altitude wind/handling thump from a 16 kHz audio segment."""
    return highpass_hz(samples, sr=sr, cutoff_hz=cutoff_hz)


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
    min_rms = max(0.0025, noise_floor_rms * 1.15)
    if rms_val < min_rms or peak < 0.01:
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

    if _FOREIGN_SCRIPT_RE.search(text):
        return False, 0.0, "foreign_script_detected"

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
    if max_run >= 3:
        return False, zh_cnt / total, "repeated_char_hallucination"

    ratio = zh_cnt / total
    # Allow occasional English loanwords inside long code-switched Cantonese/Chinese sentences
    if latin_cnt >= 2 and not (zh_cnt >= 10 and non_filler >= 8 and ratio >= 0.50):
        return False, ratio, "non_chinese_latin_leakage"

    eff_min_ratio = 0.50 if (latin_cnt >= 2 and zh_cnt >= 10) else min_ratio
    if ratio < eff_min_ratio:
        return False, ratio, f"low_zh_ratio ({ratio:.2f})"
    return True, ratio, "ok"


def is_valid_chinese(text: str, lang_tag: str = "", event_tag: str = "") -> bool:
    """Convenience boolean wrapper around check_zh_gate."""
    ok, _, _ = check_zh_gate(text, lang_tag=lang_tag, event_tag=event_tag)
    return ok


def check_tibetan_gate(
    text: str, min_ratio: float = 0.55, min_chars: int = 2
) -> tuple[bool, str]:
    """Verify decoded Tibetan Unicode text contains valid U+0F00..U+0FFF script."""
    clean = (text or "").strip()
    if not clean:
        return False, "empty_transcript"
    chars = [c for c in clean if not c.isspace() and not c.isdigit()]
    if not chars:
        return False, "no_letters"
    matched = sum(1 for c in chars if 0x0F00 <= ord(c) <= 0x0FFF)
    latin_cnt = sum(1 for c in chars if "a" <= c.lower() <= "z")
    if matched < min_chars:
        return False, f"too_few_tibetan:{matched}"
    if latin_cnt > matched:
        return False, "latin_hallucination"
    if matched / float(len(chars)) < min_ratio:
        return False, "low_tibetan_ratio"
    return True, "ok"
