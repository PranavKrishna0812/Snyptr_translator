"""Build the audio-ASR-robust unified NLLB LoRA training, validation, and held-out
evaluation datasets by pairing real SenseVoice ASR outputs (from WenetSpeech-Chuan,
WenetSpeech-Yue, and ManDi Corpus) with beam=4 teacher translations of the clean
human transcripts, then merging with the existing clean unified dataset.

Run with VENV_PY (has torch CUDA, ctranslate2, transformers, zhconv):
  <VENV_PY> scripts/build_audio_unified_dataset.py \
      --audio-dir <SCRATCH>/audio_data \
      --out-dir <SCRATCH>/audio_unified_data
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import re
import sys
import time

import ctranslate2
from transformers import AutoTokenizer
import zhconv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_unified_dataset import load_forbidden_strings  # noqa: E402
from dialect_normalizer import DialectNormalizer  # noqa: E402

DEFAULT_PREV_SCRATCH = Path(
    r"C:\Users\prana\.gemini\antigravity\brain\163073ee-4d06-4a75-b637-71739188c906\scratch"
)
DEFAULT_TEACHER = ROOT / "models" / "nllb-ct2"


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def load_ct2_translator(model_dir: Path, device: str = "auto") -> tuple[ctranslate2.Translator, object, str]:
    dev = device
    if dev in ("auto", "cuda"):
        try:
            import torch

            tlib = Path(torch.__file__).parent / "lib"
            if tlib.is_dir():
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(tlib))
                os.environ["PATH"] = str(tlib) + os.pathsep + os.environ.get("PATH", "")
            dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            dev = "cpu"
    ctype = "int8_float16" if dev == "cuda" else "int8"
    try:
        tr = ctranslate2.Translator(str(model_dir), device=dev, compute_type=ctype, intra_threads=4)
    except Exception:
        dev, ctype = "cpu", "int8"
        tr = ctranslate2.Translator(str(model_dir), device="cpu", compute_type="int8", intra_threads=4)
    tok = AutoTokenizer.from_pretrained(str(model_dir), src_lang="zho_Hans")
    return tr, tok, f"{dev}/{ctype}"


def ct2_translate_batch(
    tr: ctranslate2.Translator,
    tok,
    texts: list[str],
    src_lang: str,
    tgt_lang: str,
    beam_size: int = 4,
    batch_size: int = 32,
    max_decoding_length: int = 72,
) -> list[str]:
    if not texts:
        return []
    tok.src_lang = src_lang
    out: list[str] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        tokenized = [tok.convert_ids_to_tokens(tok.encode(t, truncation=True, max_length=96)) for t in chunk]
        results = tr.translate_batch(
            tokenized,
            target_prefix=[[tgt_lang]] * len(tokenized),
            beam_size=beam_size,
            max_decoding_length=max_decoding_length,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
        )
        for res in results:
            hyp = res.hypotheses[0]
            if hyp and hyp[0] == tgt_lang:
                hyp = hyp[1:]
            out.append(tok.decode(tok.convert_tokens_to_ids(hyp), skip_special_tokens=True).strip())
    return out


def _valid_teacher(src: str, tgt: str) -> bool:
    s = (src or "").strip()
    t = (tgt or "").strip()
    if len(s) < 3 or len(t) < 3:
        return False
    ratio = len(t) / max(1, len(s))
    # Chinese/Cantonese chars -> English/Hindi chars typically ~1.0 to 4.5x; allow generous safe band
    if ratio > 5.0 or ratio < 0.2:
        return False
    return True


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def annotate_with_teacher(
    rows: list[dict],
    tr: ctranslate2.Translator,
    tok,
    norm: DialectNormalizer,
    forbidden: set[str],
    beam_size: int = 4,
    batch_size: int = 32,
    label: str = "split",
) -> list[dict]:
    clean_rows: list[dict] = []
    for r in rows:
        asr = re.sub(r"\s+", " ", (r.get("asr_text") or "").strip())
        cln = re.sub(r"\s+", " ", (r.get("clean_text") or "").strip())
        if len(asr) < 4 or len(cln) < 4 or len(asr) > 120 or len(cln) > 120:
            continue
        if _norm_key(asr) in forbidden or _norm_key(cln) in forbidden:
            continue
        rc = dict(r)
        rc["asr_text"] = asr
        rc["clean_text"] = cln
        if r["lang_code"] == "zho_Hans":
            rc["asr_norm"] = norm.analyze_and_normalize(asr)[0]
            clean_norm = norm.analyze_and_normalize(cln)[0]
            rc["teacher_src"] = zhconv.convert(clean_norm, "zh-cn")
        else:
            rc["asr_norm"] = asr
            rc["teacher_src"] = zhconv.convert(cln, "zh-hk")
        clean_rows.append(rc)

    zh_idxs = [i for i, r in enumerate(clean_rows) if r["lang_code"] == "zho_Hans"]
    yue_idxs = [i for i, r in enumerate(clean_rows) if r["lang_code"] == "yue_Hant"]
    t0 = time.perf_counter()

    if zh_idxs:
        print(f"    [{label}] translating {len(zh_idxs)} zho_Hans teacher rows (beam={beam_size})...", flush=True)
        zh_srcs = [clean_rows[i]["teacher_src"] for i in zh_idxs]
        zh_en = ct2_translate_batch(tr, tok, zh_srcs, "zho_Hans", "eng_Latn", beam_size=beam_size, batch_size=batch_size)
        zh_hi = ct2_translate_batch(tr, tok, zh_en, "eng_Latn", "hin_Deva", beam_size=beam_size, batch_size=batch_size)
        for idx, en, hi in zip(zh_idxs, zh_en, zh_hi):
            clean_rows[idx]["teacher_en"] = en
            clean_rows[idx]["teacher_hi"] = hi

    if yue_idxs:
        print(f"    [{label}] translating {len(yue_idxs)} yue_Hant teacher rows (beam={beam_size})...", flush=True)
        yue_srcs = [clean_rows[i]["teacher_src"] for i in yue_idxs]
        yue_en = ct2_translate_batch(tr, tok, yue_srcs, "yue_Hant", "eng_Latn", beam_size=beam_size, batch_size=batch_size)
        yue_hi = ct2_translate_batch(tr, tok, yue_en, "eng_Latn", "hin_Deva", beam_size=beam_size, batch_size=batch_size)
        for idx, en, hi in zip(yue_idxs, yue_en, yue_hi):
            clean_rows[idx]["teacher_en"] = en
            clean_rows[idx]["teacher_hi"] = hi

    kept: list[dict] = []
    for r in clean_rows:
        if _valid_teacher(r["teacher_src"], r.get("teacher_en", "")) and _valid_teacher(r["teacher_src"], r.get("teacher_hi", "")):
            kept.append(r)
    print(f"    [{label}] kept {len(kept)}/{len(clean_rows)} valid teacher-annotated rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prev-scratch", type=Path, default=DEFAULT_PREV_SCRATCH)
    ap.add_argument("--teacher-dir", type=Path, default=DEFAULT_TEACHER)
    ap.add_argument("--beam-size", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    c2h_dir = args.prev_scratch / "Chinese2Hinglish" / "laptop-studio"
    norm = DialectNormalizer()
    forbidden = load_forbidden_strings(c2h_dir)
    print(f"[*] Loaded {len(forbidden):,} forbidden eval/devtest strings.", flush=True)

    raw_train = _load_jsonl(args.audio_dir / "audio_asr_train.jsonl")
    raw_eval = _load_jsonl(args.audio_dir / "audio_asr_eval.jsonl")
    print(f"[*] Loaded audio ASR pairs: train={len(raw_train)}, eval={len(raw_eval)}", flush=True)

    print(f"[*] Loading teacher NLLB CT2 from {args.teacher_dir}...", flush=True)
    tr, tok, dev_info = load_ct2_translator(args.teacher_dir)
    print(f"[+] Teacher ready on {dev_info}", flush=True)

    ann_train = annotate_with_teacher(
        raw_train, tr, tok, norm, forbidden, beam_size=args.beam_size, batch_size=args.batch_size, label="train"
    )
    ann_eval = annotate_with_teacher(
        raw_eval, tr, tok, norm, forbidden, beam_size=args.beam_size, batch_size=args.batch_size, label="eval"
    )

    # Split ann_eval into disjoint val (up to 120 balanced rows) and heldout_eval (remainder)
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in ann_eval:
        by_lang[r["lang_code"]].append(r)
    for k in by_lang:
        rng.shuffle(by_lang[k])

    target_val = 120 if len(ann_eval) >= 320 else min(100, len(ann_eval) // 3)
    val_audio_rows: list[dict] = []
    heldout_audio_rows: list[dict] = []
    langs = sorted(by_lang.keys())
    per_lang_val = max(1, target_val // max(1, len(langs)))
    for lc in langs:
        take = min(per_lang_val, max(0, len(by_lang[lc]) // 2))
        val_audio_rows.extend(by_lang[lc][:take])
        heldout_audio_rows.extend(by_lang[lc][take:])

    # Collect heldout and val normalized keys to prevent any leakage into train
    eval_keys: set[str] = set()
    for r in val_audio_rows + heldout_audio_rows:
        eval_keys.add(_norm_key(r["asr_text"]))
        eval_keys.add(_norm_key(r["asr_norm"]))
        eval_keys.add(_norm_key(r["clean_text"]))

    # Emit audio_asr training parallel rows
    audio_train_parallel: list[dict] = []
    for r in ann_train:
        if (
            _norm_key(r["asr_text"]) in eval_keys
            or _norm_key(r["asr_norm"]) in eval_keys
            or _norm_key(r["clean_text"]) in eval_keys
        ):
            continue
        ds = r["dataset"]
        if r["lang_code"] == "zho_Hans":
            asr_norm = r["asr_norm"]
            audio_train_parallel.append(
                {
                    "src": asr_norm,
                    "tgt": r["teacher_en"],
                    "src_lang": "zho_Hans",
                    "tgt_lang": "eng_Latn",
                    "source": ds,
                    "tier": "audio_asr",
                }
            )
            audio_train_parallel.append(
                {
                    "src": asr_norm,
                    "tgt": r["teacher_hi"],
                    "src_lang": "zho_Hans",
                    "tgt_lang": "hin_Deva",
                    "source": ds,
                    "tier": "audio_asr",
                }
            )
            if r["asr_text"] != asr_norm and rng.random() < 0.35:
                audio_train_parallel.append(
                    {
                        "src": r["asr_text"],
                        "tgt": r["teacher_en"],
                        "src_lang": "zho_Hans",
                        "tgt_lang": "eng_Latn",
                        "source": f"{ds}_raw",
                        "tier": "audio_asr",
                    }
                )
        else:  # yue_Hant
            raw_asr = r["asr_text"]
            audio_train_parallel.append(
                {
                    "src": raw_asr,
                    "tgt": r["teacher_en"],
                    "src_lang": "yue_Hant",
                    "tgt_lang": "eng_Latn",
                    "source": ds,
                    "tier": "audio_asr",
                }
            )
            audio_train_parallel.append(
                {
                    "src": raw_asr,
                    "tgt": r["teacher_hi"],
                    "src_lang": "yue_Hant",
                    "tgt_lang": "hin_Deva",
                    "source": ds,
                    "tier": "audio_asr",
                }
            )
            clean_zh = zhconv.convert(r["clean_text"], "zh-cn")
            audio_train_parallel.append(
                {
                    "src": raw_asr,
                    "tgt": clean_zh,
                    "src_lang": "yue_Hant",
                    "tgt_lang": "zho_Hans",
                    "source": ds,
                    "tier": "audio_asr",
                }
            )
            if rng.random() < 0.35:
                hk_asr = zhconv.convert(raw_asr, "zh-hk")
                if hk_asr != raw_asr:
                    audio_train_parallel.append(
                        {
                            "src": hk_asr,
                            "tgt": r["teacher_en"],
                            "src_lang": "yue_Hant",
                            "tgt_lang": "eng_Latn",
                            "source": f"{ds}_hk",
                            "tier": "audio_asr",
                        }
                    )

    # Merge existing clean unified train + audio_asr train, deduplicated & scrubbed
    base_train = _load_jsonl(args.prev_scratch / "unified_data" / "unified_train.jsonl")
    base_val = _load_jsonl(args.prev_scratch / "unified_data" / "unified_val.jsonl")

    merged_train: list[dict] = []
    seen: set[tuple[str, str, str, str]] = set()
    skipped_dup = 0
    skipped_leak = 0
    for r in base_train + audio_train_parallel:
        s = re.sub(r"\s+", " ", (r.get("src") or "").strip())
        t = re.sub(r"\s+", " ", (r.get("tgt") or "").strip())
        if len(s) < 2 or len(t) < 2:
            continue
        sk = _norm_key(s)
        tk = _norm_key(t)
        if sk in forbidden or tk in forbidden or sk in eval_keys:
            skipped_leak += 1
            continue
        key = (r["src_lang"], r["tgt_lang"], s, t)
        if key in seen:
            skipped_dup += 1
            continue
        seen.add(key)
        merged_train.append(
            {
                "src": s,
                "tgt": t,
                "src_lang": r["src_lang"],
                "tgt_lang": r["tgt_lang"],
                "source": r.get("source", "unknown"),
                "tier": r.get("tier", "general"),
            }
        )
    rng.shuffle(merged_train)

    # Build combined val: keep base_val (400) + audio val rows (120) so trainer monitors both
    audio_val_parallel: list[dict] = []
    for r in val_audio_rows:
        if r["lang_code"] == "zho_Hans":
            audio_val_parallel.append(
                {"src": r["asr_norm"], "tgt": r["teacher_en"], "src_lang": "zho_Hans", "tgt_lang": "eng_Latn"}
            )
        else:
            audio_val_parallel.append(
                {"src": r["asr_text"], "tgt": r["teacher_en"], "src_lang": "yue_Hant", "tgt_lang": "eng_Latn"}
            )
    merged_val = list(base_val) + audio_val_parallel

    train_out = args.out_dir / "audio_unified_train.jsonl"
    val_out = args.out_dir / "audio_unified_val.jsonl"
    heldout_out = args.out_dir / "audio_heldout_eval.jsonl"
    summary_out = args.out_dir / "audio_dataset_summary.json"

    with open(train_out, "w", encoding="utf-8") as f:
        for r in merged_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_out, "w", encoding="utf-8") as f:
        for r in merged_val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(heldout_out, "w", encoding="utf-8") as f:
        for r in heldout_audio_rows:
            f.write(
                json.dumps(
                    {
                        "dataset": r["dataset"],
                        "dialect": r["dialect"],
                        "lang_code": r["lang_code"],
                        "utt_id": r["utt_id"],
                        "asr_text": r["asr_text"],
                        "asr_norm": r["asr_norm"],
                        "clean_text": r["clean_text"],
                        "teacher_en": r["teacher_en"],
                        "teacher_hi": r["teacher_hi"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    dir_counts = Counter(f"{r['src_lang']}->{r['tgt_lang']}" for r in merged_train)
    tier_counts = Counter(r["tier"] for r in merged_train)
    audio_src_counts = Counter(r["source"] for r in merged_train if r["tier"] == "audio_asr")
    heldout_dialect_counts = Counter(r["dialect"] for r in heldout_audio_rows)

    summary = {
        "total_train_rows": len(merged_train),
        "base_train_rows": len(base_train),
        "audio_asr_added_rows": sum(1 for r in merged_train if r["tier"] == "audio_asr"),
        "total_val_rows": len(merged_val),
        "base_val_rows": len(base_val),
        "audio_val_rows": len(audio_val_parallel),
        "heldout_eval_rows": len(heldout_audio_rows),
        "heldout_by_dialect": dict(sorted(heldout_dialect_counts.items())),
        "skipped_leakage": skipped_leak,
        "skipped_duplicates": skipped_dup,
        "direction_counts": dict(sorted(dir_counts.items())),
        "tier_counts": dict(sorted(tier_counts.items())),
        "audio_source_counts": dict(sorted(audio_src_counts.items())),
        "sample_audio_rows": audio_train_parallel[:6],
    }
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
