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

    def accept_waveform(self, chunk: np.ndarray) -> list[np.ndarray]:
        """Compatibility alias for accept() returning completed speech segments."""
        return self.accept(chunk)

    def flush(self) -> list[np.ndarray]:
        self._vad.flush()
        return self._drain_segments()

    def pop_segments(self) -> list[np.ndarray]:
        """Drain any buffered speech segments currently ready from VAD."""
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


class SileroFrameVAD:
    """Low-latency 512-sample frame-level Silero VAD (v4 & v5 ONNX) for zero-gap rollover."""

    CHUNK_SIZE = 512

    def __init__(self, model_path: str = DEFAULT_VAD_MODEL):
        import onnxruntime as ort

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(_missing_vad_message(model_path))

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = 1
        self._sess = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        in_names = {inp.name for inp in self._sess.get_inputs()}
        self._is_v4 = "x" in in_names
        self.reset()

    def reset(self) -> None:
        if self._is_v4:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)
        else:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            self._context = np.zeros(64, dtype=np.float32)

    def predict(self, frame512: np.ndarray) -> float:
        arr = np.ascontiguousarray(frame512, dtype=np.float32).reshape(-1)
        if len(arr) < self.CHUNK_SIZE:
            arr = np.pad(arr, (0, self.CHUNK_SIZE - len(arr)), mode="constant")
        elif len(arr) > self.CHUNK_SIZE:
            arr = arr[: self.CHUNK_SIZE]

        if self._is_v4:
            out, self._h, self._c = self._sess.run(
                None, {"x": arr[None, :], "h": self._h, "c": self._c}
            )
            return float(np.asarray(out).reshape(-1)[0])

        buf = np.concatenate([self._context, arr])[None, :]
        sr = np.array(16000, dtype=np.int64)
        out, state_n = self._sess.run(
            None, {"input": buf, "state": self._state, "sr": sr}
        )
        self._state = state_n
        self._context = arr[-64:].copy()
        return float(np.asarray(out).reshape(-1)[0])


def load_frame_vad(model_path: str = DEFAULT_VAD_MODEL, enabled: bool = True):
    """Load SileroFrameVAD, or warn and return None if disabled or missing."""
    if not enabled:
        return None
    if not Path(model_path).is_file():
        print(f"[!] {_missing_vad_message(model_path)}")
        print("[!] Falling back to adaptive RMS VAD.")
        return None
    return SileroFrameVAD(model_path=model_path)
