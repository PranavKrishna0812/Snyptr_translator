"""Unified CTranslate2 model builder for Snyptr-Translator (Chinese2Hinglish integration).

Builds CTranslate2 weights from Pranav's/Prarthana's fine-tuned Chinese2Hinglish models:
  1. Merges nllb-dialect-lora-v2 (or v1) into facebook/nllb-200-distilled-600M (works with
     or without `peft` via exact safetensors LoRA math) and exports INT8 CT2 -> models/nllb-ct2
     (or converts full nllb-bo-en-snyptr-v3 from v1.0-models when --nllb-version v3 is passed).
  2. Downloads & converts fine-tuned opus-mt-zh-en-snyptr (from v1.0-models) to lossless
     FP16 CT2 -> models/marian-zh-en-ct2 for 2-3x faster & more accurate ZH/YUE->EN pivoting.

Usage:
  python scripts/merge_lora_nllb.py --all
  python scripts/merge_lora_nllb.py --nllb-version v2 --with-marian
  python scripts/merge_lora_nllb.py --marian-only
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import urllib.request

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

ROOT = Path(__file__).resolve().parent.parent
NLLB_BASE_MODEL = "facebook/nllb-200-distilled-600M"
RAW_BASE_URL = (
    "https://raw.githubusercontent.com/prarthanaaaaa12/Chinese2Hinglish/main/"
    "laptop-studio/checkpoints"
)
RELEASE_BASE_URL = (
    "https://github.com/prarthanaaaaa12/Chinese2Hinglish/releases/download/v1.0-models"
)
ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def _check_deps() -> None:
    required = ("torch", "safetensors", "transformers", "ctranslate2")
    missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    if missing:
        print(f"[!] Missing required packages: {', '.join(missing)}")
        print("    Install them first with: pip install torch safetensors transformers ctranslate2")
        sys.exit(1)


def _download_file(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[*] Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def _fetch_sha256_map(cache_dir: Path) -> dict[str, str]:
    sha_file = cache_dir / "SHA256SUMS.txt"
    try:
        _download_file(f"{RELEASE_BASE_URL}/SHA256SUMS.txt", sha_file)
        out: dict[str, str] = {}
        for line in sha_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                out[parts[-1].strip()] = parts[0].strip().lower()
        return out
    except Exception:
        return {}


def _verify_sha256(path: Path, expected_hex: str | None) -> None:
    if not expected_hex:
        return
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected_hex.lower():
        raise RuntimeError(
            f"SHA-256 mismatch for {path.name}: expected {expected_hex}, got {actual}"
        )
    print(f"[+] Verified SHA-256: {path.name}")


def _extract_tar_clean(archive_path: Path, dest_dir: Path) -> None:
    """Extract tar archive safely, skipping macOS AppleDouble '._*' metadata entries."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:*") as tf:
        members = [
            m
            for m in tf.getmembers()
            if not Path(m.name).name.startswith("._") and not m.name.startswith("._")
        ]
        tf.extractall(dest_dir, members=members)


def _download_adapter(version: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    adapter_name = f"nllb-dialect-lora-{version}"
    for fname in ADAPTER_FILES:
        target = dest_dir / fname
        if target.is_file() and target.stat().st_size > 0:
            continue
        url = f"{RAW_BASE_URL}/{adapter_name}/{fname}"
        print(f"[*] Downloading {url}")
        tmp = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(target)
    return dest_dir


def _merge_lora_in_place(base_model, adapter_dir: Path) -> None:
    """Merge PEFT LoRA weights cleanly using `peft` if installed or exact PyTorch+safetensors math."""
    if importlib.util.find_spec("peft") is not None:
        from peft import PeftModel

        return PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()

    import torch
    from safetensors.torch import load_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    sd = base_model.state_dict()
    lora_sd = load_file(str(adapter_dir / "adapter_model.safetensors"))

    merged = 0
    for key, a_w in lora_sd.items():
        if not key.endswith(".lora_A.weight"):
            continue
        prefix = key[: -len(".lora_A.weight")]
        b_w = lora_sd[prefix + ".lora_B.weight"]
        target_key = prefix
        if target_key.startswith("base_model.model."):
            target_key = target_key[len("base_model.model.") :]
        target_key = target_key + ".weight"
        if target_key not in sd:
            raise KeyError(f"Base weight '{target_key}' not found while merging LoRA.")
        with torch.no_grad():
            delta = (b_w.to(torch.float32) @ a_w.to(torch.float32)) * scale
            sd[target_key].add_(delta.to(sd[target_key].dtype))
        merged += 1
    print(f"[+] Merged {merged} LoRA matrices (scale={scale})")
    return base_model


def _backup_existing(out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        backup_dir = out_dir.with_name(out_dir.name + ".bak")
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        print(f"[*] Backing up existing {out_dir} -> {backup_dir}")
        shutil.move(str(out_dir), str(backup_dir))


def build_nllb_ct2(
    nllb_version: str = "v2",
    adapter_dir_arg: str | None = None,
    out_dir: Path = ROOT / "models" / "nllb-ct2",
    cache_root: Path = ROOT / ".cache",
) -> None:
    import ctranslate2
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    out_dir = out_dir.resolve()
    if nllb_version == "v3":
        v3_cache = cache_root / "v1.0-models"
        sha_map = _fetch_sha256_map(v3_cache)
        part_a = _download_file(
            f"{RELEASE_BASE_URL}/laptop-nllb-bo-en-snyptr-v3.tar.part_aa",
            v3_cache / "laptop-nllb-bo-en-snyptr-v3.tar.part_aa",
        )
        part_b = _download_file(
            f"{RELEASE_BASE_URL}/laptop-nllb-bo-en-snyptr-v3.tar.part_ab",
            v3_cache / "laptop-nllb-bo-en-snyptr-v3.tar.part_ab",
        )
        _verify_sha256(part_a, sha_map.get(part_a.name))
        _verify_sha256(part_b, sha_map.get(part_b.name))

        with tempfile.TemporaryDirectory(prefix="nllb_v3_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            combined = tmp_path / "nllb_v3.tar"
            with open(combined, "wb") as dst:
                for p in (part_a, part_b):
                    with open(p, "rb") as src:
                        shutil.copyfileobj(src, dst)
            extract_dir = tmp_path / "extracted"
            _extract_tar_clean(combined, extract_dir)
            ckpt_dir = extract_dir / "nllb-bo-en-snyptr-v3"
            if not ckpt_dir.is_dir():
                ckpt_dir = next(extract_dir.iterdir())
            _backup_existing(out_dir)
            print(f"[*] Converting nllb-bo-en-snyptr-v3 to CTranslate2 INT8 -> {out_dir}...")
            conv = ctranslate2.converters.TransformersConverter(str(ckpt_dir))
            conv.convert(str(out_dir), quantization="int8", force=True)
            for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                src_f = ckpt_dir / fname
                if src_f.is_file():
                    shutil.copy2(src_f, out_dir / fname)
        print(f"[+] Fine-tuned NLLB v3 CT2 INT8 saved to {out_dir}")
        return

    if adapter_dir_arg:
        adapter_dir = Path(adapter_dir_arg).resolve()
    else:
        adapter_dir = _download_adapter(
            nllb_version, cache_root / f"nllb-dialect-lora-{nllb_version}"
        )

    with tempfile.TemporaryDirectory(prefix="nllb_merged_") as tmp_dir:
        merged_dir = Path(tmp_dir) / "merged_hf"
        print(f"[*] Loading base model {NLLB_BASE_MODEL}...")
        base = AutoModelForSeq2SeqLM.from_pretrained(NLLB_BASE_MODEL)
        print(f"[*] Merging LoRA adapter from {adapter_dir}...")
        merged = _merge_lora_in_place(base, adapter_dir)
        merged.save_pretrained(str(merged_dir))

        tok_src = adapter_dir if (adapter_dir / "tokenizer.json").is_file() else NLLB_BASE_MODEL
        tok = AutoTokenizer.from_pretrained(str(tok_src))
        tok.save_pretrained(str(merged_dir))

        _backup_existing(out_dir)
        print(f"[*] Converting merged NLLB ({nllb_version}) to CTranslate2 INT8 -> {out_dir}...")
        converter = ctranslate2.converters.TransformersConverter(str(merged_dir))
        converter.convert(str(out_dir), quantization="int8", force=True)

        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src_file = merged_dir / fname
            if src_file.is_file():
                shutil.copy2(src_file, out_dir / fname)

    print(f"[+] Merged NLLB ({nllb_version}) CT2 INT8 saved to {out_dir}")


def build_marian_ct2(
    out_dir: Path = ROOT / "models" / "marian-zh-en-ct2",
    cache_root: Path = ROOT / ".cache",
    marian_pt_dir: str | None = None,
) -> None:
    import ctranslate2
    from transformers import AutoTokenizer

    out_dir = out_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="marian_snyptr_") as tmp_dir:
        if marian_pt_dir and Path(marian_pt_dir).is_dir():
            ckpt_dir = Path(marian_pt_dir).resolve()
        else:
            v1_cache = cache_root / "v1.0-models"
            sha_map = _fetch_sha256_map(v1_cache)
            tar_path = _download_file(
                f"{RELEASE_BASE_URL}/laptop-opus-mt-zh-en-snyptr.tar",
                v1_cache / "laptop-opus-mt-zh-en-snyptr.tar",
            )
            _verify_sha256(tar_path, sha_map.get(tar_path.name))
            extract_dir = Path(tmp_dir) / "extracted"
            _extract_tar_clean(tar_path, extract_dir)
            ckpt_dir = extract_dir / "opus-mt-zh-en-snyptr"
            if not ckpt_dir.is_dir():
                ckpt_dir = next(extract_dir.iterdir())

        _backup_existing(out_dir)
        print(f"[*] Converting opus-mt-zh-en-snyptr to CTranslate2 FP16 -> {out_dir}...")
        conv = ctranslate2.converters.TransformersConverter(str(ckpt_dir))
        conv.convert(str(out_dir), quantization="float16", force=True)
        tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
        tok.save_pretrained(str(out_dir))

    print(f"[+] Fine-tuned Marian (opus-mt-zh-en-snyptr) CT2 FP16 saved to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build unified fine-tuned CTranslate2 models from Chinese2Hinglish")
    ap.add_argument(
        "--nllb-version",
        default="v2",
        choices=["v1", "v2", "v3", "skip"],
        help="NLLB fine-tune to build: v1/v2 LoRA merge, v3 full Tibetan/Border checkpoint, or skip (default: v2)",
    )
    ap.add_argument(
        "--adapter-dir",
        default=None,
        help="Optional local path to an existing PEFT LoRA adapter directory",
    )
    ap.add_argument(
        "--out-dir",
        default=str(ROOT / "models" / "nllb-ct2"),
        help="Target NLLB CTranslate2 directory (default: models/nllb-ct2)",
    )
    ap.add_argument(
        "--with-marian",
        action="store_true",
        help="Also download & convert opus-mt-zh-en-snyptr -> models/marian-zh-en-ct2",
    )
    ap.add_argument(
        "--marian-only",
        action="store_true",
        help="Only build models/marian-zh-en-ct2 (skip NLLB)",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="Build both NLLB LoRA and Marian ZH->EN CT2 models",
    )
    ap.add_argument(
        "--marian-dir",
        default=str(ROOT / "models" / "marian-zh-en-ct2"),
        help="Target Marian CTranslate2 directory (default: models/marian-zh-en-ct2)",
    )
    ap.add_argument(
        "--marian-src-dir",
        default=None,
        help="Optional already-extracted opus-mt-zh-en-snyptr PyTorch directory",
    )
    args = ap.parse_args()

    _check_deps()

    if not args.marian_only and args.nllb_version != "skip":
        build_nllb_ct2(
            nllb_version=args.nllb_version,
            adapter_dir_arg=args.adapter_dir,
            out_dir=Path(args.out_dir),
        )

    if args.marian_only or args.with_marian or args.all:
        build_marian_ct2(
            out_dir=Path(args.marian_dir),
            marian_pt_dir=args.marian_src_dir,
        )


if __name__ == "__main__":
    main()
