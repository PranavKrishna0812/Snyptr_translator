"""Optional offline LoRA merge & INT8 CTranslate2 exporter for NLLB-200-distilled-600M.

Merges Chinese2Hinglish's dialect LoRA adapter (v1 or v2) into facebook/nllb-200-distilled-600M
and exports a CTranslate2 INT8 directory compatible with Snyptr-Translator (`models/nllb-ct2`).

Usage:
  python scripts/merge_lora_nllb.py --adapter-version v2
"""

import argparse
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "facebook/nllb-200-distilled-600M"
RAW_BASE_URL = (
    "https://raw.githubusercontent.com/prarthanaaaaa12/Chinese2Hinglish/main/"
    "laptop-studio/checkpoints"
)
ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def _check_deps() -> None:
    required = ("torch", "peft", "transformers", "ctranslate2")
    missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    if missing:
        print(f"[!] Missing required packages: {', '.join(missing)}")
        print("    Install them first with:")
        print("    pip install torch peft transformers ctranslate2")
        sys.exit(1)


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


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge Chinese2Hinglish LoRA into NLLB CT2 INT8")
    ap.add_argument(
        "--adapter-version",
        default="v2",
        choices=["v1", "v2"],
        help="Chinese2Hinglish LoRA adapter version to download (default: v2)",
    )
    ap.add_argument(
        "--adapter-dir",
        default=None,
        help="Optional local path to an existing PEFT LoRA adapter directory",
    )
    ap.add_argument(
        "--out-dir",
        default=str(ROOT / "models" / "nllb-ct2"),
        help="Target CTranslate2 output directory (default: models/nllb-ct2)",
    )
    args = ap.parse_args()

    _check_deps()

    import ctranslate2
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if args.adapter_dir:
        adapter_dir = Path(args.adapter_dir).resolve()
    else:
        cache_dir = ROOT / ".cache" / f"nllb-dialect-lora-{args.adapter_version}"
        adapter_dir = _download_adapter(args.adapter_version, cache_dir)

    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        backup_dir = out_dir.with_name(out_dir.name + ".bak")
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        print(f"[*] Backing up existing {out_dir} -> {backup_dir}")
        shutil.move(str(out_dir), str(backup_dir))

    with tempfile.TemporaryDirectory(prefix="nllb_merged_") as tmp_dir:
        merged_dir = Path(tmp_dir) / "merged_hf"
        print(f"[*] Loading base model {BASE_MODEL}...")
        base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
        print(f"[*] Merging LoRA adapter from {adapter_dir}...")
        merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
        merged.save_pretrained(str(merged_dir))

        tok_src = adapter_dir if (adapter_dir / "tokenizer.json").is_file() else BASE_MODEL
        tok = AutoTokenizer.from_pretrained(str(tok_src))
        tok.save_pretrained(str(merged_dir))

        print(f"[*] Converting merged model to CTranslate2 INT8 -> {out_dir}...")
        converter = ctranslate2.converters.TransformersConverter(str(merged_dir))
        converter.convert(str(out_dir), quantization="int8", force=True)

        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src_file = merged_dir / fname
            if src_file.is_file():
                shutil.copy2(src_file, out_dir / fname)

    print(f"[+] Merged NLLB CT2 INT8 model saved to {out_dir}")


if __name__ == "__main__":
    main()
