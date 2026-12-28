import argparse
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx
from cuda_utils import resolve_sherpa_provider

DEFAULT_LID_DIR = "models/lid"
LID_DOWNLOAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-whisper-tiny.tar.bz2"
)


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
        provider: str = "auto",
    ):
        base = Path(model_dir)
        enc_path = base / "tiny-encoder.int8.onnx"
        dec_path = base / "tiny-decoder.int8.onnx"
        if not enc_path.is_file() or not dec_path.is_file():
            raise FileNotFoundError(_missing_lid_message(model_dir))

        prov = resolve_sherpa_provider(provider)
        cfg = sherpa_onnx.SpokenLanguageIdentificationConfig(
            whisper=sherpa_onnx.SpokenLanguageIdentificationWhisperConfig(
                encoder=str(enc_path),
                decoder=str(dec_path),
                tail_paddings=-1,
            ),
            num_threads=num_threads,
            provider=prov,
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
    provider: str = "auto",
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
