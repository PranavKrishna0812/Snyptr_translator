"""Verify CUDA readiness across ONNX Runtime, CTranslate2, and sherpa-onnx.

Usage:
  python scripts/verify_jetson_cuda.py                 # Report status (exit 0 on CPU dev PCs)
  python scripts/verify_jetson_cuda.py --require-cuda  # Strict check for Jetson GPU deployment
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cuda_utils import (
    ct2_cuda_compute_types,
    cuda_available_ct2,
    cuda_available_ort,
    cuda_available_sherpa,
    is_jetson,
    ort_available_providers,
    resolve_ct2_config,
)


def _run_cmd(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=5)
        return out.strip()
    except Exception:
        return "unavailable"


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify CUDA support for Snyptr-Translator")
    ap.add_argument(
        "--require-cuda",
        action="store_true",
        help="Exit non-zero if any runtime (ORT, CTranslate2, sherpa-onnx) lacks CUDA",
    )
    args = ap.parse_args()

    print("=== Platform & CUDA Environment ===")
    print(f"OS / Arch:       {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python:          {sys.version.split()[0]} ({sys.executable})")
    print(f"is_jetson:       {is_jetson()}")
    tegra = Path("/etc/nv_tegra_release")
    if tegra.is_file():
        print(f"Tegra release:   {tegra.read_text(encoding='utf-8', errors='ignore').strip()}")
    nvcc_out = _run_cmd(["nvcc", "--version"])
    if nvcc_out != "unavailable":
        nvcc_line = nvcc_out.splitlines()[-1]
    else:
        nvcc_line = "unavailable"
    print(f"nvcc:            {nvcc_line}")
    print(f"nvidia-smi:      {_run_cmd(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'])}")
    print(f"LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', '<unset>')}")

    statuses: dict[str, bool] = {}

    # 1. ONNX Runtime GPU
    print("\n=== 1. ONNX Runtime GPU ===")
    providers = ort_available_providers()
    ort_ok = cuda_available_ort()
    print(f"Available providers: {providers}")
    if ort_ok:
        vad_path = ROOT / "models/vad/silero_vad.onnx"
        if vad_path.is_file():
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                sess = ort.InferenceSession(
                    str(vad_path),
                    sess_options=opts,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                active = sess.get_providers()[0]
                ort_ok = active == "CUDAExecutionProvider"
                print(f"Session probe ({vad_path.name}): active provider = {active}")
            except Exception as exc:
                ort_ok = False
                print(f"Session probe failed: {exc}")
        else:
            print("models/vad/silero_vad.onnx not found; skipped live session probe.")
    print(f"Status: {'[PASS] CUDA ready' if ort_ok else '[CPU-ONLY] CUDAExecutionProvider unavailable'}")
    statuses["onnxruntime"] = ort_ok

    # 2. CTranslate2 CUDA
    print("\n=== 2. CTranslate2 CUDA ===")
    ct2_ok = cuda_available_ct2()
    types = sorted(ct2_cuda_compute_types())
    try:
        import ctranslate2

        print(f"Version:                {ctranslate2.__version__}")
        print(f"CUDA device count:      {ctranslate2.get_cuda_device_count()}")
    except Exception as exc:
        print(f"CTranslate2 import error: {exc}")
    print(f"CUDA compute types:     {types}")
    nllb_dir = ROOT / "models/nllb-ct2"
    if ct2_ok and (nllb_dir / "model.bin").is_file():
        try:
            import ctranslate2

            dev, ctype = resolve_ct2_config("cuda", "auto")
            tr = ctranslate2.Translator(str(nllb_dir), device=dev, compute_type=ctype)
            _ = tr.translate_batch([["你好", "</s>"]], target_prefix=[["eng_Latn"]], max_decoding_length=1)
            print(f"NLLB probe:             loaded on {dev} ({ctype}) OK")
        except Exception as exc:
            ct2_ok = False
            print(f"NLLB probe failed:      {exc}")
    elif ct2_ok:
        print("models/nllb-ct2/model.bin not found; skipped live Translator probe.")
    print(f"Status: {'[PASS] CUDA ready' if ct2_ok else '[CPU-ONLY] CUDA unavailable'}")
    statuses["ctranslate2"] = ct2_ok

    # 3. sherpa-onnx CUDA
    print("\n=== 3. sherpa-onnx CUDA ===")
    try:
        import sherpa_onnx

        print(f"Version: {getattr(sherpa_onnx, '__version__', 'installed')}")
    except Exception as exc:
        print(f"sherpa-onnx import error: {exc}")
    probe_target = None
    for rel in ("models/vad/silero_vad.onnx", "models/sensevoice/model.int8.onnx"):
        cand = ROOT / rel
        if cand.is_file():
            probe_target = str(cand)
            break
    sherpa_ok = cuda_available_sherpa(probe_model=probe_target)
    if probe_target is None:
        print("No local sherpa-onnx model found; cannot actively probe provider='cuda'.")
    else:
        print(f"Probe model: {Path(probe_target).relative_to(ROOT)}")
    print(f"Status: {'[PASS] CUDA ready' if sherpa_ok else '[CPU-ONLY] provider=cuda unavailable'}")
    statuses["sherpa_onnx"] = sherpa_ok

    # Summary
    print("\n=== Summary ===")
    all_cuda = all(statuses.values())
    for name, ok in statuses.items():
        print(f"  - {name:<14} {'CUDA' if ok else 'CPU-only'}")

    if args.require_cuda and not all_cuda:
        missing = [k for k, v in statuses.items() if not v]
        print(f"\n[FAIL] CUDA required but missing for: {', '.join(missing)}")
        return 1
    if all_cuda:
        print("\n[PASS] All three inference runtimes are CUDA-enabled.")
    else:
        print("\n[INFO] One or more runtimes are CPU-only (normal on non-CUDA dev PCs).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
