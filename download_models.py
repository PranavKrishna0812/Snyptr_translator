"""One-command downloader for Snyptr-Translator offline models.

Usage:
  python download_models.py                   # Core edge models (~980 MB)
  python download_models.py --with-separator  # Also download MossFormer2 (~223 MB)
"""

import argparse
import os
from pathlib import Path
import shutil
import tarfile
import urllib.request

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

ROOT = Path(__file__).resolve().parent

VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
DENOISER_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet4.onnx"
SENSEVOICE_TAR_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2"
)
LID_TAR_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-whisper-tiny.tar.bz2"
)
MOSSFORMER_URL = (
    "https://huggingface.co/LaToucheCarre/"
    "LaToucheCarre-Reunions-Separation-MossFormer2-SS-16K-FP32-ONNX/"
    "resolve/main/latouchecarre-mossformer2-ss-16k-fp32.onnx"
)
NLLB_CT2_REPO = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
NLLB_BASE_REPO = "facebook/nllb-200-distilled-600M"


def _download_file(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 1024:
        print(f"[SKIP] Already exists: {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[*] Downloading {url} -> {dest.relative_to(ROOT)}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"[+] Saved {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")


def _extract_tar_bz2(url: str, dest_dir: Path, wanted: dict[str, str], label: str) -> None:
    if all((dest_dir / dst_name).is_file() for dst_name in wanted.values()):
        print(f"[SKIP] Already exists: {dest_dir.relative_to(ROOT)}")
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / f"{label}.tar.bz2"
    _download_file(url, archive)
    print(f"[*] Extracting {label}...")
    with tarfile.open(archive, "r:bz2") as tf:
        for member in tf.getmembers():
            name = Path(member.name).name
            if name in wanted:
                src = tf.extractfile(member)
                if src is not None:
                    with open(dest_dir / wanted[name], "wb") as out:
                        shutil.copyfileobj(src, out)
    archive.unlink(missing_ok=True)
    print(f"[+] {label} ready.")


def _download_nllb(dest_dir: Path) -> None:
    if (dest_dir / "model.bin").is_file() and (dest_dir / "tokenizer.json").is_file():
        print(f"[SKIP] Already exists: {dest_dir.relative_to(ROOT)}")
        return
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    if not (dest_dir / "model.bin").is_file():
        print(f"[*] Downloading {NLLB_CT2_REPO} -> {dest_dir.relative_to(ROOT)}")
        snapshot_download(repo_id=NLLB_CT2_REPO, local_dir=str(dest_dir))
    if not (dest_dir / "tokenizer.json").is_file():
        from transformers import AutoTokenizer

        print(f"[*] Saving tokenizer from {NLLB_BASE_REPO} -> {dest_dir.relative_to(ROOT)}")
        AutoTokenizer.from_pretrained(NLLB_BASE_REPO).save_pretrained(str(dest_dir))
    print("[+] NLLB-200 CT2 INT8 ready.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Snyptr-Translator offline models")
    ap.add_argument(
        "--with-separator",
        action="store_true",
        help="Also download MossFormer2 2-speaker speech separator ONNX (~223 MB)",
    )
    args = ap.parse_args()

    _download_file(VAD_URL, ROOT / "models/vad/silero_vad.onnx")
    _download_file(DENOISER_URL, ROOT / "models/denoiser/dpdfnet4.onnx")
    _extract_tar_bz2(
        SENSEVOICE_TAR_URL,
        ROOT / "models/sensevoice",
        {"model.int8.onnx": "model.int8.onnx", "tokens.txt": "tokens.txt"},
        "sensevoice",
    )
    _extract_tar_bz2(
        LID_TAR_URL,
        ROOT / "models/lid",
        {
            "tiny-encoder.int8.onnx": "tiny-encoder.int8.onnx",
            "tiny-decoder.int8.onnx": "tiny-decoder.int8.onnx",
        },
        "whisper-tiny-lid",
    )
    _download_nllb(ROOT / "models/nllb-ct2")

    if args.with_separator:
        _download_file(MOSSFORMER_URL, ROOT / "models/separator/mossformer2_ss_16k.onnx")

    print("\n[+] Model setup complete.")


if __name__ == "__main__":
    main()
