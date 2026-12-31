#!/usr/bin/env python3
"""Export Snyptr's unified audio-trained models into an Android-ready ONNX bundle.

Outputs to android_models/:
  vad/silero_vad.onnx
  sensevoice/model.int8.onnx
  sensevoice/tokens.txt
  nllb/encoder_model_quantized.onnx
  nllb/decoder_model_quantized.onnx
  nllb/decoder_with_past_model_quantized.onnx   (when Optimum export succeeds)
  nllb/nllb_vocab.txt
  nllb/nllb_merges.txt

Usage:
  python scripts/export_android_models.py
  python scripts/export_android_models.py --adb-push
  python scripts/export_android_models.py --skip-nllb-onnx   # export tokenizer + VAD + ASR only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "android_models"
BASE_NLLB = "facebook/nllb-200-distilled-600M"
DEFAULT_ADAPTER = REPO_ROOT / "adapters" / "unified_audio_nllb_lora"
DEFAULT_CT2_DIR = REPO_ROOT / "models" / "nllb-ct2"
ANDROID_MODEL_DEST = "/sdcard/Android/data/com.snyptr.translator/files/models"


def escape_token(tok: str) -> str:
    return (
        tok.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def export_compact_nllb_tokenizer(tokenizer_json: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    vocab: dict[str, int] = dict(data["model"]["vocab"])
    for item in data.get("added_tokens", []):
        content = item.get("content")
        tid = item.get("id")
        if content is not None and tid is not None:
            vocab[content] = int(tid)

    vocab_path = out_dir / "nllb_vocab.txt"
    with vocab_path.open("w", encoding="utf-8", newline="\n") as f:
        for tok, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
            f.write(f"{escape_token(tok)}\t{tid}\n")

    merges = data["model"].get("merges", [])
    merges_path = out_dir / "nllb_merges.txt"
    with merges_path.open("w", encoding="utf-8", newline="\n") as f:
        for m in merges:
            if isinstance(m, (list, tuple)) and len(m) == 2:
                f.write(f"{escape_token(m[0])}\t{escape_token(m[1])}\n")
            elif isinstance(m, str) and " " in m:
                a, b = m.split(" ", 1)
                f.write(f"{escape_token(a)}\t{escape_token(b)}\n")

    print(
        f"[OK] Tokenizer exported: {len(vocab)} tokens, {len(merges)} merges -> {out_dir}"
    )


def copy_vad_and_asr(out_dir: Path) -> None:
    pairs = [
        (REPO_ROOT / "models" / "vad" / "silero_vad.onnx", out_dir / "vad" / "silero_vad.onnx"),
        (
            REPO_ROOT / "models" / "sensevoice" / "model.int8.onnx",
            out_dir / "sensevoice" / "model.int8.onnx",
        ),
        (
            REPO_ROOT / "models" / "sensevoice" / "tokens.txt",
            out_dir / "sensevoice" / "tokens.txt",
        ),
    ]
    for src, dst in pairs:
        if not src.exists():
            raise FileNotFoundError(f"Required source model missing: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"[OK] Copied {src.relative_to(REPO_ROOT)} -> {dst}")


def export_merged_nllb_onnx(adapter_dir: Path, out_nllb: Path, quantize: bool = True) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    out_nllb.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="snyptr_nllb_merge_") as tmp_dir:
        merged_dir = Path(tmp_dir) / "merged"
        onnx_fp32_dir = Path(tmp_dir) / "onnx_fp32"
        merged_dir.mkdir(parents=True, exist_ok=True)
        onnx_fp32_dir.mkdir(parents=True, exist_ok=True)

        print(f"[1/3] Loading {BASE_NLLB} + LoRA {adapter_dir} on CPU float32...")
        base = AutoModelForSeq2SeqLM.from_pretrained(BASE_NLLB, torch_dtype=torch.float32)
        if adapter_dir.exists():
            model = PeftModel.from_pretrained(base, str(adapter_dir))
            model = model.merge_and_unload()
        else:
            print(f"[WARN] Adapter not found at {adapter_dir}; exporting base {BASE_NLLB}")
            model = base
        model.eval()
        model.save_pretrained(merged_dir)
        tok = AutoTokenizer.from_pretrained(BASE_NLLB)
        tok.save_pretrained(merged_dir)

        print("[2/3] Exporting merged NLLB to ONNX (encoder + decoder + decoder_with_past)...")
        try:
            subprocess.run(
                [
                    "optimum-cli",
                    "export",
                    "onnx",
                    "--model",
                    str(merged_dir),
                    "--task",
                    "text2text-generation-with-past",
                    str(onnx_fp32_dir),
                ],
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                "Optimum ONNX export failed. Install with:\n"
                "  pip install optimum[onnxruntime] onnx onnxruntime\n"
                f"Original error: {exc}"
            ) from exc

        print("[3/3] Quantizing ONNX models to dynamic INT8 for Android...")
        if quantize:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            for name in (
                "encoder_model.onnx",
                "decoder_model.onnx",
                "decoder_with_past_model.onnx",
            ):
                src = onnx_fp32_dir / name
                if not src.exists():
                    continue
                dst = out_nllb / name.replace(".onnx", "_quantized.onnx")
                quantize_dynamic(
                    model_input=str(src),
                    model_output=str(dst),
                    weight_type=QuantType.QInt8,
                )
                print(f"[OK] Quantized {name} -> {dst.name} ({dst.stat().st_size // (1024*1024)} MB)")
        else:
            for src in onnx_fp32_dir.glob("*.onnx*"):
                shutil.copy2(src, out_nllb / src.name)
                print(f"[OK] Copied {src.name}")


def adb_push_bundle(bundle_dir: Path) -> None:
    print(f"[ADB] Pushing {bundle_dir} -> {ANDROID_MODEL_DEST}")
    subprocess.run(["adb", "shell", "mkdir", "-p", ANDROID_MODEL_DEST], check=True)
    for sub in ("vad", "sensevoice", "nllb"):
        src = bundle_dir / sub
        if src.exists():
            subprocess.run(["adb", "push", str(src), f"{ANDROID_MODEL_DEST}/"], check=True)
    print("[ADB] Push complete!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory (default: android_models/)")
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER, help="Path to unified LoRA adapter")
    ap.add_argument("--skip-nllb-onnx", action="store_true", help="Copy VAD/ASR and compact NLLB tokenizer only")
    ap.add_argument("--no-quantize", action="store_true", help="Keep FP32 ONNX instead of dynamic INT8")
    ap.add_argument("--adb-push", action="store_true", help="Push exported bundle to connected Android phone via adb")
    args = ap.parse_args()

    copy_vad_and_asr(args.out)

    tok_json = DEFAULT_CT2_DIR / "tokenizer.json"
    if not tok_json.exists():
        raise FileNotFoundError(f"Missing tokenizer.json at {tok_json}")
    export_compact_nllb_tokenizer(tok_json, args.out / "nllb")

    if not args.skip_nllb_onnx:
        export_merged_nllb_onnx(args.adapter, args.out / "nllb", quantize=not args.no_quantize)

    if args.adb_push:
        adb_push_bundle(args.out)

    print(f"\n[DONE] Android model bundle ready at: {args.out}")


if __name__ == "__main__":
    main()
