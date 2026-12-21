import argparse
import json
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import sherpa_onnx

DEFAULT_LID_DIR = "models/lid"
DEFAULT_VOXLINGUA_MODEL = "models/lid/voxlingua107.onnx"
DEFAULT_VOXLINGUA_MAP = "models/lid/lang_map.json"
LID_DOWNLOAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-whisper-tiny.tar.bz2"
)

ALLOWED_CHINESE_ISOS = {"zh", "yue"}
ALLOWED_TIBETAN_ISOS = {"bo"}
BLOCKED_NON_TARGET_ISOS = {
    "hi", "en", "ne", "as", "my", "ur", "pa", "bn", "ta", "te", "kn", "ml", "mr", "gu",
    "ja", "ko", "ru", "ar", "fr", "de", "es", "it", "pt", "tr", "pl", "nl", "sv", "da",
    "no", "fi", "uk", "id", "ms", "tl", "vi", "th", "el", "cs", "ro", "hu", "fa", "dz",
}


def _missing_lid_message(model_dir: str) -> str:
    return (
        f"Whisper-tiny LID files not found in '{model_dir}'. Download them with:\n"
        f"  New-Item -ItemType Directory -Force -Path {model_dir} | Out-Null\n"
        f"  curl.exe -L -o whisper-tiny.tar.bz2 {LID_DOWNLOAD_URL}\n"
        f"  tar.exe -xjf whisper-tiny.tar.bz2\n"
        f"  Move-Item -Force sherpa-onnx-whisper-tiny\\tiny-encoder.int8.onnx {model_dir}\\\n"
        f"  Move-Item -Force sherpa-onnx-whisper-tiny\\tiny-decoder.int8.onnx {model_dir}\\\n"
        f"  Remove-Item -Recurse -Force sherpa-onnx-whisper-tiny, whisper-tiny.tar.bz2"
    )


class LanguageID:
    """Fast pre-ASR spoken language identification backed by Whisper-tiny int8."""

    def __init__(
        self,
        model_dir: str = DEFAULT_LID_DIR,
        num_threads: int = 4,
        provider: str = "cpu",
    ):
        base = Path(model_dir)
        enc_path = base / "tiny-encoder.int8.onnx"
        dec_path = base / "tiny-decoder.int8.onnx"
        if not enc_path.is_file() or not dec_path.is_file():
            raise FileNotFoundError(_missing_lid_message(model_dir))

        cfg = sherpa_onnx.SpokenLanguageIdentificationConfig(
            whisper=sherpa_onnx.SpokenLanguageIdentificationWhisperConfig(
                encoder=str(enc_path),
                decoder=str(dec_path),
                tail_paddings=-1,
            ),
            num_threads=num_threads,
            provider=provider,
        )
        self._lid = sherpa_onnx.SpokenLanguageIdentification(cfg)
        self.name = "whisper-tiny"

    def detect(self, audio: np.ndarray, sr: int = 16000, max_sec: float = 2.5) -> str:
        arr = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        if max_sec and len(arr) > int(max_sec * sr):
            arr = arr[: int(max_sec * sr)]
        if len(arr) == 0:
            return ""
        pk = float(np.abs(arr).max())
        if pk < 1e-4:
            return ""
        norm = np.ascontiguousarray(arr / pk * 0.8, dtype=np.float32)
        stream = self._lid.create_stream()
        stream.accept_waveform(sr, norm)
        return (self._lid.compute(stream) or "").strip().lower()


def load_lid(
    model_dir: str = DEFAULT_LID_DIR,
    enabled: bool = True,
    num_threads: int = 4,
    provider: str = "cpu",
):
    """Load LanguageID, or warn and return None if disabled or missing."""
    if not enabled:
        return None
    base = Path(model_dir)
    if not (base / "tiny-encoder.int8.onnx").is_file() or not (base / "tiny-decoder.int8.onnx").is_file():
        print(f"[!] {_missing_lid_message(model_dir)}")
        print("[!] Continuing without pre-ASR Whisper language gate.")
        return None
    return LanguageID(model_dir=model_dir, num_threads=num_threads, provider=provider)


class VoxLinguaBorderRouter:
    """Air-gapped VoxLingua107 ONNX router separating Chinese ('zh'/'yue'), Tibetan ('bo'), and non-target speech."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_VOXLINGUA_MODEL,
        lang_map_path: str | Path = DEFAULT_VOXLINGUA_MAP,
        enable_tibetan: bool = True,
        provider: str = "cpu",
        num_threads: int = 2,
        fallback_whisper_lid: Optional[LanguageID] = None,
    ):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.lang_map_path = Path(lang_map_path)
        self.enable_tibetan = enable_tibetan
        self.fallback_whisper_lid = fallback_whisper_lid
        if not self.model_path.is_file() or not self.lang_map_path.is_file():
            raise FileNotFoundError(
                f"Offline VoxLingua107 files not found: {self.model_path}, {self.lang_map_path}"
            )

        lmap = json.loads(self.lang_map_path.read_text(encoding="utf-8"))
        self.id_to_iso = [lmap[str(i)]["iso"] for i in range(len(lmap))]

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = int(num_threads)
        avail = set(ort.get_available_providers())
        req = (provider or "cpu").strip().lower()
        if req in ("auto", "cuda") and "CUDAExecutionProvider" in avail:
            eps = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            eps = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=eps)
        self.provider = self.session.get_providers()[0]
        self.name = "voxlingua107"

    def predict(self, audio_16k: np.ndarray, sr: int = 16000) -> tuple[str, float, dict[str, float]]:
        arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return "", 0.0, {}
        logits = self.session.run(["logits"], {"audio": arr[None, :]})[0][0]
        ex = np.exp(logits - np.max(logits))
        probs = ex / np.sum(ex)
        top_idx = int(np.argmax(probs))
        prob_map = {self.id_to_iso[i]: float(probs[i]) for i in range(len(self.id_to_iso))}
        return self.id_to_iso[top_idx], float(probs[top_idx]), prob_map

    def route(self, audio_16k: np.ndarray, sr: int = 16000) -> tuple[str, str, float, str]:
        """Return (route_target, iso, confidence, reason) where route_target in {'chinese','tibetan','reject'}."""
        iso, prob, prob_map = self.predict(audio_16k, sr=sr)
        if not iso:
            return "reject", "", 0.0, "empty_audio"

        if self.enable_tibetan and iso in ALLOWED_TIBETAN_ISOS and prob >= 0.52:
            return "tibetan", "bo", prob, "ok"

        zh_score = max(prob_map.get("zh", 0.0), prob_map.get("yue", 0.0))
        if iso in ALLOWED_CHINESE_ISOS:
            return "chinese", iso, prob, "ok"

        # VoxLingua107 lacks a Cantonese ('yue') label and frequently maps Cantonese to 'th'.
        # Rescue via Whisper-tiny LID when available before hard-dropping 'th'.
        if iso == "th" and self.fallback_whisper_lid is not None:
            w_lang = self.fallback_whisper_lid.detect(audio_16k, sr=sr)
            if w_lang in ("zh", "yue"):
                return "chinese", w_lang, max(prob, 0.6), "cantonese_whisper_rescue"

        if iso in BLOCKED_NON_TARGET_ISOS and prob >= 0.52 and zh_score < 0.25:
            return "reject", iso, prob, f"blocked_non_target_lang:{iso}"

        if zh_score >= 0.15 or prob < 0.52:
            return "chinese", iso, max(prob, zh_score), "uncertain_verify_chinese"

        return "reject", iso, prob, f"non_border_lang:{iso}"

    def detect(self, audio: np.ndarray, sr: int = 16000, max_sec: float = 4.0) -> str:
        """LanguageID-compatible wrapper returning 'bo', 'zh', or blocked ISO tag."""
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if max_sec and len(arr) > int(max_sec * sr):
            arr = arr[: int(max_sec * sr)]
        target, iso, _, _ = self.route(arr, sr=sr)
        if target == "tibetan":
            return "bo"
        if target == "chinese":
            return iso if iso in ("zh", "yue") else "zh"
        return iso or "reject"


def load_border_router(
    model_path: str | Path = DEFAULT_VOXLINGUA_MODEL,
    lang_map_path: str | Path = DEFAULT_VOXLINGUA_MAP,
    enable_tibetan: bool = True,
    provider: str = "cpu",
    num_threads: int = 2,
    fallback_whisper_lid: Optional[LanguageID] = None,
) -> Optional[VoxLinguaBorderRouter]:
    """Load VoxLinguaBorderRouter if ONNX assets exist locally, otherwise return None."""
    if not Path(model_path).is_file() or not Path(lang_map_path).is_file():
        return None
    return VoxLinguaBorderRouter(
        model_path=model_path,
        lang_map_path=lang_map_path,
        enable_tibetan=enable_tibetan,
        provider=provider,
        num_threads=num_threads,
        fallback_whisper_lid=fallback_whisper_lid,
    )


def _read_wav_16k_mono(path: str):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sample width {sw} bytes")
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    return audio, sr


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pre-ASR Spoken Language Identification test CLI")
    ap.add_argument("--in", dest="in_wav", required=True, help="Input 16 kHz mono WAV path")
    ap.add_argument("--lid-dir", default=DEFAULT_LID_DIR, help="Directory with tiny-encoder/decoder.int8.onnx")
    a = ap.parse_args()

    audio, sr = _read_wav_16k_mono(a.in_wav)
    lid = LanguageID(model_dir=a.lid_dir)
    t0 = time.perf_counter()
    lang = lid.detect(audio, sr)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"Model:    {lid.name}")
    print(f"Audio:    {len(audio) / float(sr):.3f}s @ {sr} Hz")
    print(f"Detected: {lang or '?'}")
    print(f"Latency:  {ms:.1f} ms")
