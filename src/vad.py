from pathlib import Path

import numpy as np
import sherpa_onnx

DEFAULT_VAD_MODEL = "models/vad/silero_vad.onnx"
VAD_DOWNLOAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)


def _missing_vad_message(model_path: str) -> str:
    return (
        f"Silero VAD model not found at '{model_path}'. Download it with:\n"
        f"  New-Item -ItemType Directory -Force -Path models\\vad | Out-Null\n"
        f"  curl.exe -L -o {model_path} {VAD_DOWNLOAD_URL}"
    )


class SileroVAD:
    """Neural Voice Activity Detector backed by sherpa-onnx Silero VAD."""

    def __init__(
        self,
        model_path: str = DEFAULT_VAD_MODEL,
        threshold: float = 0.32,
        min_silence_duration: float = 0.55,
        min_speech_duration: float = 0.18,
        max_speech_duration: float = 4.0,
    ):
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(_missing_vad_message(model_path))

        silero_cfg = sherpa_onnx.SileroVadModelConfig(
            model=str(path),
            threshold=float(threshold),
            min_silence_duration=float(min_silence_duration),
            min_speech_duration=float(min_speech_duration),
            window_size=512,
            max_speech_duration=float(max_speech_duration),
        )
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=silero_cfg,
            sample_rate=16000,
            num_threads=1,
            provider="cpu",
        )
        self._vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)

    def _drain_segments(self) -> list[np.ndarray]:
        segments = []
        while not self._vad.empty():
            seg = self._vad.front
            samples = np.asarray(seg.samples, dtype=np.float32)
            if len(samples) > 0:
                segments.append(samples)
            self._vad.pop()
        return segments

    def accept(self, chunk: np.ndarray) -> list[np.ndarray]:
        arr = np.ascontiguousarray(chunk, dtype=np.float32)
        if len(arr) > 0:
            self._vad.accept_waveform(arr)
        return self._drain_segments()

    def flush(self) -> list[np.ndarray]:
        self._vad.flush()
        return self._drain_segments()

    def reset(self) -> None:
        self._vad.reset()

    @property
    def is_speech(self) -> bool:
        return bool(self._vad.is_speech_detected())


def load_silero_vad(
    model_path: str = DEFAULT_VAD_MODEL,
    enabled: bool = True,
    threshold: float = 0.32,
    min_silence_duration: float = 0.55,
    min_speech_duration: float = 0.18,
    max_speech_duration: float = 4.0,
):
    """Load SileroVAD, or warn and return None if disabled or model file is missing."""
    if not enabled:
        return None
    if not Path(model_path).is_file():
        print(f"[!] {_missing_vad_message(model_path)}")
        print("[!] Falling back to adaptive RMS VAD.")
        return None
    return SileroVAD(
        model_path=model_path,
        threshold=threshold,
        min_silence_duration=min_silence_duration,
        min_speech_duration=min_speech_duration,
        max_speech_duration=max_speech_duration,
    )
