import argparse
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx
from cuda_utils import resolve_sherpa_provider

DEFAULT_DENOISER_MODEL = "models/denoiser/dpdfnet4.onnx"
RELEASE_BASE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models"


def _missing_model_message(model_path: str) -> str:
    filename = Path(model_path).name or "dpdfnet4.onnx"
    return (
        f"Denoiser model not found at '{model_path}'. Download it with:\n"
        f"  New-Item -ItemType Directory -Force -Path models\\denoiser | Out-Null\n"
        f"  curl.exe -L -o {model_path} {RELEASE_BASE_URL}/{filename}"
    )


def _build_model_config(
    model_path: str,
    num_threads: int = 2,
    attenuation_limit_db: float = 0.0,
    provider: str = "auto",
):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(_missing_model_message(model_path))

    # DPDFNet4 / GTCRN run frame-by-frame recurrent ops; on Jetson CUDA EP they are ~5-6x slower
    # than CPU due to per-frame kernel launch overhead, so default "auto" to "cpu".
    req = (provider or "auto").strip().lower()
    prov = resolve_sherpa_provider("cpu" if req == "auto" else req)
    if "gtcrn" in path.name.lower():
        return sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(path)),
            num_threads=num_threads,
            provider=prov,
        )

    return sherpa_onnx.OfflineSpeechDenoiserModelConfig(
        dpdfnet=sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(
            model=str(path),
            attenuation_limit_db=float(attenuation_limit_db),
        ),
        num_threads=num_threads,
        provider=prov,
    )


class StreamDenoiser:
    """Real-time causal streaming speech denoiser backed by sherpa-onnx."""

    def __init__(
        self,
        model_path: str = DEFAULT_DENOISER_MODEL,
        num_threads: int = 2,
        provider: str = "auto",
    ):
        # OnlineSpeechDenoiser requires attenuation_limit_db=0.0
        model_cfg = _build_model_config(
            model_path,
            num_threads=num_threads,
            attenuation_limit_db=0.0,
            provider=provider,
        )
        cfg = sherpa_onnx.OnlineSpeechDenoiserConfig(model=model_cfg)
        self._denoiser = sherpa_onnx.OnlineSpeechDenoiser(cfg)
        self._name = Path(model_path).stem

    @property
    def sample_rate(self) -> int:
        return self._denoiser.sample_rate

    @property
    def frame_shift_in_samples(self) -> int:
        return self._denoiser.frame_shift_in_samples

    @property
    def name(self) -> str:
        return self._name

    def process(self, chunk: np.ndarray, sr: int = 16000) -> np.ndarray:
        arr = np.ascontiguousarray(chunk, dtype=np.float32)
        res = self._denoiser.run(arr, sr)
        return np.asarray(res.samples, dtype=np.float32)

    def flush(self) -> np.ndarray:
        res = self._denoiser.flush()
        return np.asarray(res.samples, dtype=np.float32)

    def reset(self) -> None:
        self._denoiser.reset()


class OfflineDenoiser:
    """Utterance-level offline speech denoiser backed by sherpa-onnx."""

    def __init__(
        self,
        model_path: str = DEFAULT_DENOISER_MODEL,
        num_threads: int = 2,
        attenuation_limit_db: float = 0.0,
        provider: str = "auto",
    ):
        model_cfg = _build_model_config(
            model_path,
            num_threads=num_threads,
            attenuation_limit_db=attenuation_limit_db,
            provider=provider,
        )
        cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(model=model_cfg)
        self._denoiser = sherpa_onnx.OfflineSpeechDenoiser(cfg)
        self._name = Path(model_path).stem

    @property
    def sample_rate(self) -> int:
        return self._denoiser.sample_rate

    @property
    def name(self) -> str:
        return self._name

    def process(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        arr = np.ascontiguousarray(audio, dtype=np.float32)
        res = self._denoiser.run(arr, sr)
        return np.asarray(res.samples, dtype=np.float32)


def _load_denoiser(cls, model_path: str, enabled: bool, **kwargs):
    if not enabled:
        return None
    if not Path(model_path).is_file():
        print(f"[!] {_missing_model_message(model_path)}")
        print("[!] Continuing with noise cancellation disabled.")
        return None
    return cls(model_path=model_path, **kwargs)


def load_stream_denoiser(
    model_path: str = DEFAULT_DENOISER_MODEL,
    enabled: bool = True,
    num_threads: int = 2,
    provider: str = "auto",
):
    """Load a streaming denoiser, or warn and return None if disabled or missing."""
    return _load_denoiser(
        StreamDenoiser,
        model_path,
        enabled=enabled,
        num_threads=num_threads,
        provider=provider,
    )


def load_offline_denoiser(
    model_path: str = DEFAULT_DENOISER_MODEL,
    enabled: bool = True,
    num_threads: int = 2,
    attenuation_limit_db: float = 0.0,
    provider: str = "auto",
):
    """Load an offline denoiser, or warn and return None if disabled or missing."""
    return _load_denoiser(
        OfflineDenoiser,
        model_path,
        enabled=enabled,
        num_threads=num_threads,
        attenuation_limit_db=attenuation_limit_db,
        provider=provider,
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


def _write_wav(path: str, audio: np.ndarray, sr: int) -> None:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Test and benchmark speech noise cancellation")
    ap.add_argument("--in", dest="in_wav", required=True, help="Input 16 kHz mono WAV path")
    ap.add_argument("--out", dest="out_wav", default=None, help="Optional denoised output WAV path")
    ap.add_argument("--model", default=DEFAULT_DENOISER_MODEL, help="Path to ONNX denoiser model")
    ap.add_argument("--mode", default="online", choices=["online", "offline"], help="Denoiser mode")
    ap.add_argument("--chunk", type=int, default=512, help="Chunk size in samples for online mode")
    ap.add_argument(
        "--attenuation-limit-db",
        type=float,
        default=0.0,
        help="Offline attenuation limit in dB (0 = full suppression)",
    )
    ap.add_argument("--asr", action="store_true", help="Compare SenseVoice ASR before vs after")
    a = ap.parse_args()

    audio, sr = _read_wav_16k_mono(a.in_wav)
    dur = len(audio) / float(sr)

    t0 = time.perf_counter()
    if a.mode == "online":
        den = StreamDenoiser(model_path=a.model)
        parts = []
        for i in range(0, len(audio), a.chunk):
            out = den.process(audio[i : i + a.chunk], sr)
            if len(out) > 0:
                parts.append(out)
        tail = den.flush()
        if len(tail) > 0:
            parts.append(tail)
        denoised = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    else:
        den = OfflineDenoiser(
            model_path=a.model, attenuation_limit_db=a.attenuation_limit_db
        )
        denoised = den.process(audio, sr)
    elapsed = time.perf_counter() - t0

    rtf = elapsed / dur if dur > 0 else 0.0
    print(f"Model:      {den.name} ({a.mode})")
    print(f"Audio:      {dur:.3f}s @ {sr} Hz ({len(audio)} -> {len(denoised)} samples)")
    print(f"Time:       {elapsed:.3f}s (RTF: {rtf:.3f})")
    print(f"RMS (in):   {_rms(audio):.5f}")
    print(f"RMS (out):  {_rms(denoised):.5f}")
    print(f"Finite out: {bool(np.all(np.isfinite(denoised)))}")

    if a.out_wav:
        _write_wav(a.out_wav, denoised, den.sample_rate or sr)
        print(f"Saved:      {a.out_wav}")

    if a.asr:
        from lcd_hinglish import asr, load_asr

        rec = load_asr()
        raw_norm = audio / max(float(np.abs(audio).max()), 1e-8) * 0.8
        den_norm = denoised / max(float(np.abs(denoised).max()), 1e-8) * 0.8
        raw_txt, raw_lang = asr(rec, raw_norm)
        den_txt, den_lang = asr(rec, den_norm)
        print(f"ASR (raw):      [{raw_lang or '?'}] {raw_txt}")
        print(f"ASR (denoised): [{den_lang or '?'}] {den_txt}")
