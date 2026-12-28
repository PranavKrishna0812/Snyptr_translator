"""Side-by-side end-to-end audio evaluation comparing baseline vs candidate
CTranslate2 INT8 NLLB models on:
  1. Held-out real audio ASR transcripts (Sichuanese, Cantonese, ManDi dialects)
     for direct EN and EN->HI pivot translations.
  2. All local test_samples/*.wav (via pre-transcribed test_samples_asr.json)
     through the production DialectNormalizer -> ZH->EN->HI -> hinglish() pipeline.

Run with VENV_PY:
  <VENV_PY> scripts/eval_audio_e2e.py \
      --baseline-dir models/nllb-ct2 \
      --candidate-dir <SCRATCH>/unified_audio_nllb_ct2 \
      --heldout-jsonl <SCRATCH>/audio_unified_data/audio_heldout_eval.jsonl \
      --test-samples-asr <SCRATCH>/audio_data/test_samples_asr.json \
      --out <SCRATCH>/eval_audio_e2e.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import ctranslate2
import sacrebleu
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dialect_normalizer import DialectNormalizer  # noqa: E402
from hinglish_tr import hinglish  # noqa: E402


def load_ct2(model_dir: str) -> tuple[ctranslate2.Translator, object, str]:
    dev = "cpu"
    try:
        import torch

        tlib = Path(torch.__file__).parent / "lib"
        if tlib.is_dir():
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(tlib))
            os.environ["PATH"] = str(tlib) + os.pathsep + os.environ.get("PATH", "")
        if ctranslate2.get_cuda_device_count() > 0:
            dev = "cuda"
    except Exception:
        dev = "cpu"
    ctype = "int8_float16" if dev == "cuda" else "int8"
    try:
        tr = ctranslate2.Translator(model_dir, device=dev, compute_type=ctype, intra_threads=4)
    except Exception:
        dev, ctype = "cpu", "int8"
        tr = ctranslate2.Translator(model_dir, device="cpu", compute_type="int8", intra_threads=4)
    tok = AutoTokenizer.from_pretrained(model_dir, src_lang="zho_Hans")
    return tr, tok, f"{dev}/{ctype}"


def translate_batch(
    tr: ctranslate2.Translator,
    tok,
    texts: list[str],
    src_lang: str,
    tgt_lang: str,
    beam_size: int = 2,
    batch_size: int = 16,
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
            max_decoding_length=72,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
        )
        for res in results:
            hyp = res.hypotheses[0]
            if hyp and hyp[0] == tgt_lang:
                hyp = hyp[1:]
            out.append(tok.decode(tok.convert_tokens_to_ids(hyp), skip_special_tokens=True).strip())
    return out


def eval_model_on_heldout(
    model_dir: str,
    heldout: list[dict],
    test_asr: list[dict],
    norm: DialectNormalizer,
    beam_size: int = 2,
) -> dict:
    tr, tok, dev_info = load_ct2(model_dir)
    by_dialect: dict[str, list[dict]] = defaultdict(list)
    for r in heldout:
        by_dialect[r["dialect"]].append(r)

    all_en_hyps, all_en_refs = [], []
    all_hi_hyps, all_hi_refs = [], []
    dialect_scores: dict[str, dict] = {}
    samples: dict[str, list[dict]] = {}

    for dialect in sorted(by_dialect.keys()):
        rows = by_dialect[dialect]
        lang = rows[0]["lang_code"]
        srcs = [r["asr_norm"] if lang == "zho_Hans" else r["asr_text"] for r in rows]
        en_refs = [r["teacher_en"] for r in rows]
        hi_refs = [r["teacher_hi"] for r in rows]

        en_hyps = translate_batch(tr, tok, srcs, lang, "eng_Latn", beam_size=beam_size)
        hi_hyps = translate_batch(tr, tok, en_hyps, "eng_Latn", "hin_Deva", beam_size=beam_size)

        en_bleu = round(sacrebleu.corpus_bleu(en_hyps, [en_refs]).score, 2)
        en_chrf = round(sacrebleu.corpus_chrf(en_hyps, [en_refs]).score, 2)
        hi_bleu = round(sacrebleu.corpus_bleu(hi_hyps, [hi_refs]).score, 2)
        hi_chrf = round(sacrebleu.corpus_chrf(hi_hyps, [hi_refs]).score, 2)

        dialect_scores[dialect] = {
            "n": len(rows),
            "lang_code": lang,
            "en_bleu": en_bleu,
            "en_chrf": en_chrf,
            "hi_pivot_bleu": hi_bleu,
            "hi_pivot_chrf": hi_chrf,
        }
        all_en_hyps.extend(en_hyps)
        all_en_refs.extend(en_refs)
        all_hi_hyps.extend(hi_hyps)
        all_hi_refs.extend(hi_refs)
        samples[dialect] = [
            {
                "asr": srcs[i],
                "clean": rows[i]["clean_text"],
                "en_ref": en_refs[i],
                "en_hyp": en_hyps[i],
                "hi_hyp": hi_hyps[i],
            }
            for i in range(min(3, len(rows)))
        ]

    overall = {
        "n": len(heldout),
        "en_bleu": round(sacrebleu.corpus_bleu(all_en_hyps, [all_en_refs]).score, 2) if all_en_hyps else 0.0,
        "en_chrf": round(sacrebleu.corpus_chrf(all_en_hyps, [all_en_refs]).score, 2) if all_en_hyps else 0.0,
        "hi_pivot_bleu": round(sacrebleu.corpus_bleu(all_hi_hyps, [all_hi_refs]).score, 2) if all_hi_hyps else 0.0,
        "hi_pivot_chrf": round(sacrebleu.corpus_chrf(all_hi_hyps, [all_hi_refs]).score, 2) if all_hi_hyps else 0.0,
    }

    ts_out = []
    for item in test_asr:
        asr_txt = item["asr_text"]
        zh_norm, _ = norm.analyze_and_normalize(asr_txt)
        en_hyp = translate_batch(tr, tok, [zh_norm], "zho_Hans", "eng_Latn", beam_size=beam_size)[0]
        hi_hyp = translate_batch(tr, tok, [en_hyp], "eng_Latn", "hin_Deva", beam_size=beam_size)[0]
        hing = hinglish(hi_hyp, source_chinese=asr_txt)
        ts_out.append(
            {
                "file": item["file"],
                "asr_text": asr_txt,
                "zh_norm": zh_norm,
                "en_hyp": en_hyp,
                "hi_hyp": hi_hyp,
                "hinglish": hing,
            }
        )

    return {
        "model_dir": model_dir,
        "device": dev_info,
        "overall": overall,
        "by_dialect": dialect_scores,
        "samples": samples,
        "test_samples": ts_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-dir", required=True)
    ap.add_argument("--candidate-dir", required=True)
    ap.add_argument("--heldout-jsonl", type=Path, required=True)
    ap.add_argument("--test-samples-asr", type=Path, required=True)
    ap.add_argument("--beam-size", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    heldout = [json.loads(l) for l in args.heldout_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_asr = json.loads(args.test_samples_asr.read_text(encoding="utf-8")) if args.test_samples_asr.is_file() else []
    norm = DialectNormalizer()

    print(f"[*] Evaluating baseline ({args.baseline_dir}) on {len(heldout)} held-out audio rows...", flush=True)
    base_res = eval_model_on_heldout(args.baseline_dir, heldout, test_asr, norm, beam_size=args.beam_size)
    print(f"[*] Evaluating candidate ({args.candidate_dir}) on {len(heldout)} held-out audio rows...", flush=True)
    cand_res = eval_model_on_heldout(args.candidate_dir, heldout, test_asr, norm, beam_size=args.beam_size)

    print("\n=== HELD-OUT REAL AUDIO RESULTS (BLEU / chrF) ===")
    print(
        f"OVERALL (n={base_res['overall']['n']}):\n"
        f"  EN:   baseline {base_res['overall']['en_bleu']}/{base_res['overall']['en_chrf']} -> "
        f"candidate {cand_res['overall']['en_bleu']}/{cand_res['overall']['en_chrf']}\n"
        f"  HI:   baseline {base_res['overall']['hi_pivot_bleu']}/{base_res['overall']['hi_pivot_chrf']} -> "
        f"candidate {cand_res['overall']['hi_pivot_bleu']}/{cand_res['overall']['hi_pivot_chrf']}"
    )
    for d in sorted(base_res["by_dialect"].keys()):
        b, c = base_res["by_dialect"][d], cand_res["by_dialect"][d]
        print(
            f"  {d:20s} (n={b['n']:3d}): EN {b['en_bleu']:5.2f}/{b['en_chrf']:5.2f} -> {c['en_bleu']:5.2f}/{c['en_chrf']:5.2f} | "
            f"HI {b['hi_pivot_bleu']:5.2f}/{b['hi_pivot_chrf']:5.2f} -> {c['hi_pivot_bleu']:5.2f}/{c['hi_pivot_chrf']:5.2f}"
        )

    print("\n=== LOCAL test_samples/*.wav SIDE-BY-SIDE ===")
    for b_ts, c_ts in zip(base_res["test_samples"], cand_res["test_samples"]):
        print(f"  [{b_ts['file']}] ASR: {b_ts['asr_text']}")
        print(f"    BASE EN: {b_ts['en_hyp']} | HING: {b_ts['hinglish']}")
        print(f"    CAND EN: {c_ts['en_hyp']} | HING: {c_ts['hinglish']}")

    report = {"baseline": base_res, "candidate": cand_res}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[+] Saved report -> {args.out}")


if __name__ == "__main__":
    main()
