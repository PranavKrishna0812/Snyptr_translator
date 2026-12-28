"""Shared CUDA / GPU runtime detection and provider resolution helpers."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

_SHERPA_CUDA_CACHE: dict[str, bool] = {}
_CT2_CUDA_CACHE: bool | None = None

_JETSON_HINT = (
    "Run `bash deploy/jetson_enable_cuda.sh` on the Jetson (and "
    "`source deploy/jetson_cuda_env.sh` in your shell) to enable CUDA."
)


def is_jetson() -> bool:
    """Return True if running on an NVIDIA Jetson / Tegra Linux board."""
    if Path("/etc/nv_tegra_release").is_file():
        return True
    model_path = Path("/proc/device-tree/model")
    if model_path.is_file():
        try:
            text = model_path.read_text(encoding="utf-8", errors="ignore").lower()
            return "tegra" in text or "jetson" in text
        except OSError:
            return False
    return False


def ort_available_providers() -> list[str]:
    """Return ONNX Runtime execution providers, or [] if onnxruntime is missing."""
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:
        return []


def cuda_available_ort() -> bool:
    """Return True if ONNX Runtime exposes CUDAExecutionProvider."""
    return "CUDAExecutionProvider" in ort_available_providers()


def _has_cublas_library() -> bool:
    """Return True if the CUDA cuBLAS runtime library can be loaded by the OS loader."""
    import ctypes

    if sys.platform.startswith("win"):
        candidates = ("cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll")
    else:
        candidates = ("libcublas.so.13", "libcublas.so.12", "libcublas.so.11", "libcublas.so")

    for name in candidates:
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            continue
    return False


def cuda_available_ct2() -> bool:
    """Return True if CTranslate2 detects a CUDA device and cuBLAS runtime is loadable."""
    global _CT2_CUDA_CACHE
    if _CT2_CUDA_CACHE is not None:
        return _CT2_CUDA_CACHE
    try:
        import ctranslate2

        ok = int(ctranslate2.get_cuda_device_count()) > 0 and _has_cublas_library()
    except Exception:
        ok = False
    _CT2_CUDA_CACHE = ok
    return ok


def ct2_cuda_compute_types() -> set[str]:
    """Return supported CTranslate2 CUDA compute types, or empty set if unavailable."""
    try:
        import ctranslate2

        if int(ctranslate2.get_cuda_device_count()) <= 0:
            return set()
        return set(ctranslate2.get_supported_compute_types("cuda"))
    except Exception:
        return set()


def _find_default_sherpa_probe_model(probe_model: str | None = None) -> tuple[str, Path] | None:
    if probe_model:
        p = Path(probe_model)
        if p.is_file():
            kind = "sensevoice" if "sensevoice" in p.as_posix().lower() else "vad"
            return kind, p
        return None
    vad_p = Path("models/vad/silero_vad.onnx")
    if vad_p.is_file():
        return "vad", vad_p
    sv_p = Path("models/sensevoice/model.int8.onnx")
    if sv_p.is_file() and Path("models/sensevoice/tokens.txt").is_file():
        return "sensevoice", sv_p
    return None


def cuda_available_sherpa(probe_model: str | None = None) -> bool:
    """Return True if sherpa-onnx genuinely runs on CUDA without falling back to CPU.

    Uses a subprocess probe so C++ stderr warnings (e.g. "Fallback to cpu!" on
    CPU-only sherpa-onnx wheels) are reliably captured instead of silently passing.
    Results are cached per probe target.
    """
    cache_key = probe_model or "__default__"
    if cache_key in _SHERPA_CUDA_CACHE:
        return _SHERPA_CUDA_CACHE[cache_key]

    probe = _find_default_sherpa_probe_model(probe_model)
    if probe is None:
        _SHERPA_CUDA_CACHE[cache_key] = False
        return False

    kind, path = probe
    if kind == "vad":
        snippet = (
            "import sherpa_onnx, sys\n"
            "cfg = sherpa_onnx.VadModelConfig("
            "silero_vad=sherpa_onnx.SileroVadModelConfig("
            "model=sys.argv[1], threshold=0.5, min_silence_duration=0.5, "
            "min_speech_duration=0.25, window_size=512, max_speech_duration=5.0), "
            "sample_rate=16000, num_threads=1, provider='cuda')\n"
            "sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=5)\n"
        )
        args = [sys.executable, "-c", snippet, str(path)]
    else:
        tokens = path.parent / "tokens.txt"
        snippet = (
            "import sherpa_onnx, sys\n"
            "sherpa_onnx.OfflineRecognizer.from_sense_voice("
            "model=sys.argv[1], tokens=sys.argv[2], num_threads=1, "
            "use_itn=True, language='auto', provider='cuda')\n"
        )
        args = [sys.executable, "-c", snippet, str(path), str(tokens)]

    ok = False
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=20,
        )
        combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).lower()
        fell_back = (
            "fallback to cpu" in combined
            or "enable_gpu=on" in combined
            or "is not available" in combined
        )
        ok = (proc.returncode == 0) and (not fell_back)
    except Exception:
        ok = False

    _SHERPA_CUDA_CACHE[cache_key] = ok
    return ok


def resolve_device(requested: str = "auto", require_cuda_on_explicit: bool = True) -> str:
    """Resolve requested device ('auto'|'cuda'|'dml'|'cpu') to an active backend."""
    req = (requested or "auto").strip().lower()
    if req == "cpu":
        return "cpu"

    has_cuda = cuda_available_ort() or cuda_available_ct2()
    has_dml = "DmlExecutionProvider" in ort_available_providers()

    if req == "cuda":
        if has_cuda:
            return "cuda"
        if require_cuda_on_explicit:
            raise RuntimeError(f"CUDA was explicitly requested but is unavailable. {_JETSON_HINT}")
        return "cpu"

    if req == "dml":
        if has_dml:
            return "dml"
        raise RuntimeError("DirectML ('dml') was requested but DmlExecutionProvider is unavailable.")

    if has_cuda:
        return "cuda"
    if has_dml:
        return "dml"
    return "cpu"


def resolve_ort_providers(requested: str = "auto") -> list[str]:
    """Return ordered ONNX Runtime execution providers for the requested device."""
    req = (requested or "auto").strip().lower()
    avail = ort_available_providers()

    if req == "cpu":
        return ["CPUExecutionProvider"]
    if req == "cuda":
        if "CUDAExecutionProvider" not in avail:
            raise RuntimeError(
                f"CUDAExecutionProvider is not available (found {avail}). {_JETSON_HINT}"
            )
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if req == "dml":
        if "DmlExecutionProvider" not in avail:
            raise RuntimeError(
                f"DmlExecutionProvider is not available (found {avail})."
            )
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "DmlExecutionProvider" in avail:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def resolve_ct2_config(requested: str = "auto", compute_type: str = "auto") -> tuple[str, str]:
    """Return (device, compute_type) for CTranslate2."""
    req = (requested or "auto").strip().lower()
    ct_req = (compute_type or "auto").strip().lower()

    if req == "cpu":
        return "cpu", ("int8" if ct_req == "auto" else ct_req)

    has_cuda = cuda_available_ct2()
    if req == "cuda" and not has_cuda:
        raise RuntimeError(
            f"CTranslate2 CUDA was explicitly requested but get_cuda_device_count() == 0. {_JETSON_HINT}"
        )

    if has_cuda and req in ("auto", "cuda"):
        if ct_req != "auto":
            return "cuda", ct_req
        supported = ct2_cuda_compute_types()
        for candidate in ("int8_float16", "float16", "int8", "float32"):
            if candidate in supported:
                return "cuda", candidate
        return "cuda", "float16"

    return "cpu", ("int8" if ct_req == "auto" else ct_req)


def resolve_sherpa_provider(requested: str = "auto", probe_model: str | None = None) -> str:
    """Return 'cuda' or 'cpu' for sherpa-onnx based on requested mode and runtime probe."""
    req = (requested or "auto").strip().lower()
    if req == "cpu":
        return "cpu"

    has_cuda = cuda_available_sherpa(probe_model=probe_model)
    if req == "cuda":
        if has_cuda:
            return "cuda"
        raise RuntimeError(
            f"sherpa-onnx provider='cuda' was explicitly requested but is unavailable. {_JETSON_HINT}"
        )

    return "cuda" if has_cuda else "cpu"


if __name__ == "__main__":
    print("=== Snyptr-Translator CUDA Runtime Summary ===")
    print(f"is_jetson:             {is_jetson()}")
    print(f"ORT providers:         {ort_available_providers()}")
    print(f"cuda_available_ort:    {cuda_available_ort()}")
    print(f"cuda_available_ct2:    {cuda_available_ct2()}")
    print(f"ct2_cuda_compute:      {sorted(ct2_cuda_compute_types())}")
    print(f"cuda_available_sherpa: {cuda_available_sherpa()}")
    print(f"resolve_device('auto'): {resolve_device('auto')}")
    print(f"resolve_ort_providers:  {resolve_ort_providers('auto')}")
    print(f"resolve_ct2_config:     {resolve_ct2_config('auto')}")
    print(f"resolve_sherpa:         {resolve_sherpa_provider('auto')}")
