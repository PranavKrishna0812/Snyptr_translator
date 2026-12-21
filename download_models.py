"""One-command downloader for Snyptr-Translator unified offline models.

Usage:
  python download_models.py                         # Core edge models (~1.1 GB, incl. Marian + LoRA-v2 NLLB)
  python download_models.py --with-qwen3-asr        # Also stage Qwen3-ASR-0.6B INT8 ONNX (~879 MB, Jetson/PC 22-dialect)
  python download_models.py --with-hymt3            # Also stage Tencent Hy-MT3-1.8B Q4_K_M GGUF (~1.35 GB)
  python download_models.py --with-tibetan          # Also convert OpenPecha Tibetan Whisper-Small CT2 INT8 (~250 MB)
  python download_models.py --with-voxlingua        # Also stage VoxLingua107 border LID ONNX (~87 MB)
  python download_models.py --jetson-qwen3-bundle   # Stage full Jetson Qwen3-ASR-0.6B + Hy-MT3 + Tibetan + VoxLingua + manifest.json
  python download_models.py --with-separator        # Also download MossFormer2 (~223 MB)
  python download_models.py --with-multidialect-asr # Also pull ASLP-lab/CN-MultiDialect-ASR (~4.7 GB, Jetson 8GB headless)
  python download_models.py --with-qwen             # Also pull optional Qwen2.5-0.5B context engine (~950 MB)
  python download_models.py --all                   # Pull everything
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import urllib.request

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT / "scripts"
SRC_DIR = ROOT / "src"
for _p in (SCRIPTS_DIR, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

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
NLLB_STOCK_CT2_REPO = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
NLLB_BASE_REPO = "facebook/nllb-200-distilled-600M"
MULTIDIALECT_ASR_REPO = "ASLP-lab/CN-MultiDialect-ASR"
QWEN_CONTEXT_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN3_06B_ASR_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2"
)
VOXLINGUA_REPO = "christopherthompson81/voxlingua107-lid-onnx"
HYMT3_GGUF_REPO = "tencent/Hy-MT3-1.8B-GGUF"
HYMT3_GGUF_FILE = "Hy-MT3-1.8B-Q4_K_M.gguf"
TIBETAN_WHISPER_REPO = "openpecha/op-whisper_small-ft-v2"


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


def _extract_tar_bz2_tree(url: str, dest_dir: Path, sentinel_glob: str, label: str) -> None:
    if any(dest_dir.rglob(sentinel_glob)):
        print(f"[SKIP] Already exists: {dest_dir.relative_to(ROOT)}")
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "models/_cache" / f"{label}.tar.bz2"
    _download_file(url, archive)
    print(f"[*] Extracting {label}...")
    with tarfile.open(archive, "r:bz2") as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)
    archive.unlink(missing_ok=True)
    print(f"[+] {label} ready.")


def _setup_voxlingua(dest_dir: Path) -> None:
    if (dest_dir / "voxlingua107.onnx").is_file() and (dest_dir / "lang_map.json").is_file():
        print(f"[SKIP] Already exists: {dest_dir.relative_to(ROOT)}")
        return
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("voxlingua107.onnx", "lang_map.json"):
        local = hf_hub_download(VOXLINGUA_REPO, fn)
        shutil.copy2(local, dest_dir / fn)
    print(f"[+] VoxLingua107 ready in {dest_dir.relative_to(ROOT)}.")


def _setup_hymt3(dest_path: Path) -> None:
    if dest_path.is_file() and dest_path.stat().st_size > 1_000_000:
        print(f"[SKIP] Already exists: {dest_path.relative_to(ROOT)}")
        return
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading {HYMT3_GGUF_REPO}/{HYMT3_GGUF_FILE}...")
    local = hf_hub_download(HYMT3_GGUF_REPO, HYMT3_GGUF_FILE)
    shutil.copy2(local, dest_path)
    print(f"[+] Saved {dest_path.relative_to(ROOT)} ({dest_path.stat().st_size / 1e6:.1f} MB)")


def _setup_tibetan(dest_dir: Path) -> None:
    if (dest_dir / "model.bin").is_file() and (dest_dir / "tokenizer_config.json").is_file():
        print(f"[SKIP] Already exists: {dest_dir.relative_to(ROOT)}")
        return
    if not all(importlib.util.find_spec(p) is not None for p in ("torch", "transformers", "ctranslate2")):
        print("[!] Skipping Tibetan Whisper CT2 conversion (requires torch, transformers, ctranslate2).")
        return
    import ctranslate2

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] Converting {TIBETAN_WHISPER_REPO} -> CTranslate2 INT8...")
    conv = ctranslate2.converters.TransformersConverter(
        TIBETAN_WHISPER_REPO,
        copy_files=[
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "normalizer.json",
            "preprocessor_config.json",
            "special_tokens_map.json",
        ],
    )
    conv.convert(str(dest_dir), quantization="int8", force=True)
    print(f"[+] Tibetan Whisper CT2 ready in {dest_dir.relative_to(ROOT)}.")


def _write_manifest(models_root: Path) -> None:
    from security_offline import sha256_file

    candidates = [
        models_root / "vad/silero_vad.onnx",
        models_root / "denoiser/dpdfnet4.onnx",
        models_root / "sensevoice/model.int8.onnx",
        models_root / "lid/tiny-encoder.int8.onnx",
        models_root / "lid/tiny-decoder.int8.onnx",
        models_root / "lid/voxlingua107.onnx",
        models_root / "lid/lang_map.json",
        models_root / "marian-zh-en-ct2/model.bin",
        models_root / "nllb-ct2/model.bin",
        models_root / "mt" / HYMT3_GGUF_FILE,
        models_root / "asr/tibetan-whisper-small-ct2-int8/model.bin",
    ]
    q06_dec = next((models_root / "asr/qwen3-asr-0.6B-int8").rglob("decoder.int8.onnx"), None)
    if q06_dec is not None:
        candidates.append(q06_dec)
    sha_map = {
        str(p.relative_to(models_root)).replace("\\", "/"): sha256_file(p)
        for p in candidates
        if p.is_file()
    }
    manifest = {"unified": True, "sha256": sha_map}
    (models_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[+] Wrote integrity manifest ({len(sha_map)} files) -> models/manifest.json")


def _snapshot_hf(repo_id: str, dest_dir: Path, sentinel: str) -> None:
    if (dest_dir / sentinel).is_file():
        print(f"[SKIP] Already exists: {(dest_dir / sentinel).relative_to(ROOT)}")
        return
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading Hugging Face repo {repo_id} -> {dest_dir.relative_to(ROOT)}")
    snapshot_download(repo_id=repo_id, local_dir=str(dest_dir))
    print(f"[+] Ready: {repo_id}")


def _setup_nllb(dest_dir: Path, nllb_version: str = "v2", force_stock: bool = False) -> None:
    can_build_lora = all(
        importlib.util.find_spec(p) is not None
        for p in ("torch", "safetensors", "transformers", "ctranslate2")
    )
    if (dest_dir / "model.bin").is_file() and (dest_dir / "tokenizer.json").is_file():
        print(f"[SKIP] Already exists: {dest_dir.relative_to(ROOT)}")
        return

    if not force_stock and can_build_lora:
        import merge_lora_nllb

        merge_lora_nllb.build_nllb_ct2(nllb_version=nllb_version, out_dir=dest_dir)
        return

    if not force_stock:
        print(
            "[!] torch/safetensors/ctranslate2 not all installed to build fine-tuned NLLB; "
            "falling back to prebuilt stock NLLB CT2 INT8."
        )
    _snapshot_hf(NLLB_STOCK_CT2_REPO, dest_dir, "model.bin")
    if not (dest_dir / "tokenizer.json").is_file():
        from transformers import AutoTokenizer

        print(f"[*] Saving tokenizer from {NLLB_BASE_REPO} -> {dest_dir.relative_to(ROOT)}")
        AutoTokenizer.from_pretrained(NLLB_BASE_REPO).save_pretrained(str(dest_dir))
    print("[+] NLLB-200 CT2 INT8 ready.")


def _setup_marian(dest_dir: Path) -> None:
    if (dest_dir / "model.bin").is_file() and (dest_dir / "source.spm").is_file():
        print(f"[SKIP] Already exists: {dest_dir.relative_to(ROOT)}")
        return
    can_build = all(
        importlib.util.find_spec(p) is not None for p in ("torch", "transformers", "ctranslate2")
    )
    if not can_build:
        print(
            "[!] Skipping fine-tuned Marian ZH->EN build (requires torch, transformers, ctranslate2). "
            "NLLB-200 will handle ZH->EN->HI pivot."
        )
        return
    import merge_lora_nllb

    merge_lora_nllb.build_marian_ct2(out_dir=dest_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Snyptr-Translator unified offline models")
    ap.add_argument(
        "--with-separator",
        action="store_true",
        help="Also download MossFormer2 2-speaker speech separator ONNX (~223 MB)",
    )
    ap.add_argument(
        "--with-qwen3-asr",
        action="store_true",
        help="Also download Qwen3-ASR-0.6B INT8 ONNX for Jetson/PC (~879 MB, 22 Chinese dialects)",
    )
    ap.add_argument(
        "--with-hymt3",
        action="store_true",
        help="Also download Tencent Hy-MT3-1.8B Q4_K_M GGUF (~1.35 GB, direct dialect/Tibetan -> Hindi)",
    )
    ap.add_argument(
        "--with-tibetan",
        action="store_true",
        help="Also convert OpenPecha Whisper-Small Tibetan -> CTranslate2 INT8 (~250 MB)",
    )
    ap.add_argument(
        "--with-voxlingua",
        action="store_true",
        help="Also download VoxLingua107 ONNX border language router (~87 MB)",
    )
    ap.add_argument(
        "--jetson-qwen3-bundle",
        action="store_true",
        help="Stage air-gapped Jetson Qwen3-ASR-0.6B + Hy-MT3 + Tibetan + VoxLingua + SHA-256 manifest",
    )
    ap.add_argument(
        "--with-multidialect-asr",
        action="store_true",
        help="Also download ASLP-lab/CN-MultiDialect-ASR (~4.7 GB, 18 Chinese dialects)",
    )
    ap.add_argument(
        "--with-qwen",
        action="store_true",
        help="Also download optional Qwen2.5-0.5B-Instruct context engine (~950 MB)",
    )
    ap.add_argument(
        "--with-nllb-v3",
        action="store_true",
        help="Use full nllb-bo-en-snyptr-v3 (~2.5 GB download) instead of nllb-dialect-lora-v2",
    )
    ap.add_argument(
        "--stock-nllb",
        action="store_true",
        help="Download stock NLLB-200 CT2 INT8 without merging Chinese2Hinglish LoRA",
    )
    ap.add_argument(
        "--skip-marian",
        action="store_true",
        help="Skip downloading & converting fine-tuned opus-mt-zh-en-snyptr",
    )
    ap.add_argument(
        "--write-manifest",
        action="store_true",
        help="Write SHA-256 checksum manifest to models/manifest.json for --verify-manifest",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="Download core + separator + Qwen3-0.6B + Hy-MT3 + Tibetan + VoxLingua + CN-MultiDialect-ASR + Qwen2.5",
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

    if not args.skip_marian:
        _setup_marian(ROOT / "models/marian-zh-en-ct2")

    nllb_ver = "v3" if args.with_nllb_v3 else "v2"
    _setup_nllb(ROOT / "models/nllb-ct2", nllb_version=nllb_ver, force_stock=args.stock_nllb)

    if args.with_qwen3_asr or args.jetson_qwen3_bundle or args.all:
        _extract_tar_bz2_tree(
            QWEN3_06B_ASR_URL,
            ROOT / "models/asr/qwen3-asr-0.6B-int8",
            "decoder.int8.onnx",
            "qwen3-asr-0.6B-int8",
        )

    if args.with_voxlingua or args.jetson_qwen3_bundle or args.all:
        _setup_voxlingua(ROOT / "models/lid")

    if args.with_hymt3 or args.jetson_qwen3_bundle or args.all:
        _setup_hymt3(ROOT / "models/mt" / HYMT3_GGUF_FILE)

    if args.with_tibetan or args.jetson_qwen3_bundle or args.all:
        _setup_tibetan(ROOT / "models/asr/tibetan-whisper-small-ct2-int8")

    if args.with_separator or args.all:
        _download_file(MOSSFORMER_URL, ROOT / "models/separator/mossformer2_ss_16k.onnx")

    if args.with_multidialect_asr or args.all:
        _snapshot_hf(MULTIDIALECT_ASR_REPO, ROOT / "models/cn-multidialect-asr", "model.safetensors")

    if args.with_qwen or args.all:
        _snapshot_hf(QWEN_CONTEXT_REPO, ROOT / "models/qwen2.5-0.5b", "model.safetensors")

    if args.write_manifest or args.jetson_qwen3_bundle or args.all:
        _write_manifest(ROOT / "models")

    print("\n[+] Unified model setup complete.")


if __name__ == "__main__":
    main()
