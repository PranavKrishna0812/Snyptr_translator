import argparse
import time
import wave
from pathlib import Path

import numpy as np

DEFAULT_SEP_MODEL = "models/separator/mossformer2_ss_16k.onnx"
SEP_DOWNLOAD_URL = (
    "https://huggingface.co/LaToucheCarre/"
    "LaToucheCarre-Reunions-Separation-MossFormer2-SS-16K-FP32-ONNX/"
    "resolve/main/latouchecarre-mossformer2-ss-16k-fp32.onnx"
)

# DirectML-friendly fixed bucket lengths matching T = 2048 * k + 8
BUCKET_SHORT = 2048 * 16 + 8   # 32,776 samples (~2.05s @ 16 kHz)
BUCKET_LONG = 2048 * 32 + 8    # 65,544 samples (~4.10s @ 16 kHz)


def _missing_sep_message(model_path: str) -> str:
    return (
        f"Speech separator model not found at '{model_path}'. Download it with:\n"
        f"  New-Item -ItemType Directory -Force -Path models\\separator | Out-Null\n"
        f"  curl.exe -L -o {model_path} {SEP_DOWNLOAD_URL}"
    )


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def _pick_bucket_length(n: int) -> int:
    if n <= BUCKET_SHORT:
        return BUCKET_SHORT
    if n <= BUCKET_LONG:
        return BUCKET_LONG
    k = max(1, (max(0, n - 8) + 2047) // 2048)
    return 2048 * k + 8


def _unpack_tracks(out: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    if out.ndim == 2 and out.shape[0] == 2:
        t0, t1 = out[0, :n], out[1, :n]
    elif out.ndim == 3 and out.shape[0] == 2 and out.shape[1] == 1:
        t0, t1 = out[0, 0, :n], out[1, 0, :n]
    elif out.ndim == 3 and out.shape[0] == 1 and out.shape[1] == 2:
        t0, t1 = out[0, 0, :n], out[0, 1, :n]
    else:
        raise ValueError(f"Unexpected MossFormer2 output shape: {out.shape}")
    return np.ascontiguousarray(t0, dtype=np.float32), np.ascontiguousarray(
        t1, dtype=np.float32
    )


class SpeechSeparator:
    """Two-speaker 16 kHz speech separator powered by MossFormer2 ONNX (DirectML/CPU)."""

    def __init__(
        self,
        model_path: str = DEFAULT_SEP_MODEL,
        device: str = "auto",
        num_threads: int = 4,
    ):
        import onnxruntime as ort

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(_missing_sep_message(model_path))

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = num_threads

        avail = ort.get_available_providers()
        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        elif device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif device == "dml":
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            if "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            elif "DmlExecutionProvider" in avail:
                providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

        self._sess = ort.InferenceSession(str(path), opts, providers=providers)
        self.provider = self._sess.get_providers()[0]
        if "CUDA" in self.provider:
            self.device_tag = "cuda"
        elif "Dml" in self.provider:
            self.device_tag = "dml"
        else:
            self.device_tag = "cpu"
        self.name = path.stem
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name

        # Warm up both fixed buckets so live utterances have no DirectML shader stall
        for bucket_len in (BUCKET_SHORT, BUCKET_LONG):
            self._sess.run(
                [self._out_name],
                {self._in_name: np.zeros((1, bucket_len), dtype=np.float32)},
            )

    def _run_window(self, audio_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(audio_1d)
        target_len = _pick_bucket_length(n)
        buf = np.zeros((1, target_len), dtype=np.float32)
        buf[0, :n] = audio_1d
        out = self._sess.run([self._out_name], {self._in_name: buf})[0]
        t0, t1 = _unpack_tracks(out, n)
        in_rms = _rms(audio_1d)
        max_out = max(_rms(t0), _rms(t1))
        if in_rms > 1e-6 and max_out > 1e-6:
            scale = in_rms / max_out
            t0 = t0 * scale
            t1 = t1 * scale
        return t0, t1

    def separate(self, audio: np.ndarray, sr: int = 16000) -> list[np.ndarray]:
        arr = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return []
        if len(arr) <= BUCKET_LONG:
            t0, t1 = self._run_window(arr)
            return [t0, t1]

        parts0, parts1 = [], []
        for i in range(0, len(arr), BUCKET_LONG):
            t0, t1 = self._run_window(arr[i : i + BUCKET_LONG])
            parts0.append(t0)
            parts1.append(t1)
        return [np.concatenate(parts0), np.concatenate(parts1)]

    def active_tracks(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        min_rms: float = 0.002,
        rel_rms_ratio: float = 0.08,
    ) -> list[np.ndarray]:
        tracks = self.separate(audio, sr)
        if not tracks:
            return []

        scored = [(_rms(t), t) for t in tracks]
        max_rms = max(r for r, _ in scored)
        kept = [
            (r, t)
            for r, t in scored
            if r >= min_rms and (max_rms <= 0 or r >= rel_rms_ratio * max_rms)
        ]
        if not kept:
            return [np.ascontiguousarray(audio, dtype=np.float32)]
        kept.sort(key=lambda item: item[0], reverse=True)
        return [t for _, t in kept]


def load_separator(
    model_path: str = DEFAULT_SEP_MODEL,
    enabled: bool = True,
    device: str = "auto",
    num_threads: int = 4,
):
    """Load SpeechSeparator, or warn and return None if disabled/unavailable."""
    if not enabled:
        return None
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        print("[!] onnxruntime-directml is not installed; install with: python -m pip install onnxruntime-directml")
        print("[!] Continuing with speech separation disabled.")
        return None

    if not Path(model_path).is_file():
        print(f"[!] {_missing_sep_message(model_path)}")
        print("[!] Continuing with speech separation disabled.")
        return None

    return SpeechSeparator(model_path=model_path, device=device, num_threads=num_threads)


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Test and benchmark 2-speaker speech separation")
    ap.add_argument("--in", dest="in_wav", required=True, help="Input 16 kHz mono WAV path")
    ap.add_argument("--out-dir", default=None, help="Optional directory to save track0.wav & track1.wav")
    ap.add_argument("--model", default=DEFAULT_SEP_MODEL, help="Path to MossFormer2 ONNX model")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "dml", "cpu"], help="Execution provider")
    ap.add_argument("--asr", action="store_true", help="Compare SenseVoice ASR on raw vs separated tracks")
    a = ap.parse_args()

    audio, sr = _read_wav_16k_mono(a.in_wav)
    dur = len(audio) / float(sr)

    t_load0 = time.perf_counter()
    sep = SpeechSeparator(model_path=a.model, device=a.device)
    load_sec = time.perf_counter() - t_load0

    t0 = time.perf_counter()
    tracks = sep.separate(audio, sr)
    elapsed = time.perf_counter() - t0
    rtf = elapsed / dur if dur > 0 else 0.0

    print(f"Model:    {sep.name} ({sep.provider})")
    print(f"Load+Wrm: {load_sec:.3f}s")
    print(f"Audio:    {dur:.3f}s @ {sr} Hz ({len(audio)} samples)")
    print(f"Time:     {elapsed:.3f}s (RTF: {rtf:.3f})")
    for idx, tr in enumerate(tracks):
        print(f"Track {idx}:  rms={_rms(tr):.5f}, finite={bool(np.all(np.isfinite(tr)))}")

    if a.out_dir:
        out_dir = Path(a.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, tr in enumerate(tracks):
            p = out_dir / f"track{idx}.wav"
            _write_wav(str(p), tr, sr)
            print(f"Saved:    {p}")

    if a.asr:
        from lcd_hinglish import asr, load_asr

        rec = load_asr()
        raw_pk = max(float(np.abs(audio).max()), 1e-8)
        raw_txt, raw_lang = asr(rec, audio / raw_pk * 0.8)
        print(f"ASR (raw):     [{raw_lang or '?'}] {raw_txt}")
        for idx, tr in enumerate(tracks):
            pk = max(float(np.abs(tr).max()), 1e-8)
            txt, lang = asr(rec, tr / pk * 0.8)
            print(f"ASR (track {idx}): [{lang or '?'}] {txt}")
