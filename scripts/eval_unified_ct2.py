"""Evaluate any CTranslate2 NLLB directory on held-out Chinese2Hinglish v4 suites,
FLORES-200 devtest direct + pivot routes (ZH->EN->HI, YUE->EN->HI), and tactical border sentences.

Usage:
  python scripts/eval_unified_ct2.py --model-dir models/nllb-ct2 --tag baseline
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import ctranslate2
import sacrebleu
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dialect_normalizer import DialectNormalizer  # noqa: E402
from hinglish_tr import hinglish  # noqa: E402

DEFAULT_C2H = Path(
    r"C:\Users\prana\.gemini\antigravity\brain\163073ee-4d06-4a75-b637-71739188c906\scratch\Chinese2Hinglish\laptop-studio"
)
DEFAULT_TACTICAL = Path(
    r"C:\Users\prana\.gemini\antigravity\brain\163073ee-4d06-4a75-b637-71739188c906\scratch\unified_data\tactical_heldout.json"
)

SUITES = [
    "flores_zho_en",
    "flores_zho_tw_en",
    "flores_yue_en",
    "ntrex_zh_cn_en",
    "ntrex_zh_tw_en",
    "tico19_zh_en",
    "wmt22_zh_en",
    "opus100_zh_en",
    "tatoeba_yue_en",
    "ntrex_hi_en",
    "tico19_hi_en",
    "flores_bo_en",
    "apeters_modern_bo_en",
]


def ct2_translate_batch(
    tr: ctranslate2.Translator,
    tok,
    texts: list[str],
    src_lang: str,
    tgt_lang: str,
    beam_size: int = 2,
    max_decoding_length: int = 72,
) -> list[str]:
    tok.src_lang = src_lang
    tokenized = [tok.convert_ids_to_tokens(tok.encode(t)) for t in texts]
    results = tr.translate_batch(
        tokenized,
        target_prefix=[[tgt_lang]] * len(tokenized),
        beam_size=beam_size,
        max_decoding_length=max_decoding_length,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
    )
    out: list[str] = []
    for res in results:
        hyp = res.hypotheses[0]
        if hyp and hyp[0] == tgt_lang:
            hyp = hyp[1:]
        out.append(tok.decode(tok.convert_tokens_to_ids(hyp), skip_special_tokens=True).strip())
    return out


def eval_direction(
    tr: ctranslate2.Translator,
    tok,
    srcs: list[str],
    refs: list[str],
    src_lang: str,
    tgt_lang: str,
    beam_size: int = 2,
) -> dict:
    t0 = time.perf_counter()
    hyps: list[str] = []
    bs = 16
    for i in range(0, len(srcs), bs):
        hyps.extend(ct2_translate_batch(tr, tok, srcs[i : i + bs], src_lang, tgt_lang, beam_size=beam_size))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    bleu = round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2)
    chrf = round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2)
    return {
        "n": len(srcs),
        "bleu": bleu,
        "chrf": chrf,
        "ms_per_sent": round(elapsed_ms / max(1, len(srcs)), 1),
        "sample": {"src": srcs[0], "ref": refs[0], "hyp": hyps[0]},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate CTranslate2 INT8 NLLB model on held-out suites")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--c2h-dir", type=Path, default=DEFAULT_C2H)
    ap.add_argument("--tactical-json", type=Path, default=DEFAULT_TACTICAL)
    ap.add_argument("--max-n", type=int, default=120)
    ap.add_argument("--beam-size", type=int, default=2)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = args.device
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
        tr = ctranslate2.Translator(args.model_dir, device=dev, compute_type=ctype, intra_threads=4)
    except Exception:
        dev, ctype = "cpu", "int8"
        tr = ctranslate2.Translator(args.model_dir, device="cpu", compute_type="int8", intra_threads=4)
    print(f"[*] CTranslate2 device={dev} compute_type={ctype}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_dir, src_lang="zho_Hans")

    eval_dir = args.c2h_dir / "data" / "v4" / "eval"
    suite_res: dict[str, dict] = {}
    print(f"=== Evaluating [{args.tag}] ({args.model_dir}) ===", flush=True)

    for sname in SUITES:
        items = json.loads((eval_dir / f"{sname}.json").read_text(encoding="utf-8"))[: args.max_n]
        sl, tl = items[0][2], items[0][3]
        if sl == "hin_Deva" and tl == "eng_Latn":
            # Evaluate the production direction (eng_Latn -> hin_Deva) using the same pairs
            srcs = [x[1] for x in items]
            refs = [x[0] for x in items]
            sl, tl = "eng_Latn", "hin_Deva"
            key = f"{sname}_en_hi"
        else:
            srcs = [x[0] for x in items]
            refs = [x[1] for x in items]
            key = sname
        res = eval_direction(tr, tok, srcs, refs, sl, tl, beam_size=args.beam_size)
        suite_res[key] = res
        print(f"  {key:26s} n={res['n']:3d} BLEU={res['bleu']:5.2f} chrF={res['chrf']:5.2f} ({res['ms_per_sent']} ms/sent)", flush=True)

    # Held-out FLORES-200 devtest multi-way direct + pivot routes
    dt_dir = args.c2h_dir / "data" / "raw" / "flores200_dataset" / "devtest"
    n_fl = min(args.max_n, 150)
    fl_zh = (dt_dir / "zho_Hans.devtest").read_text(encoding="utf-8").splitlines()[:n_fl]
    fl_yue = (dt_dir / "yue_Hant.devtest").read_text(encoding="utf-8").splitlines()[:n_fl]
    fl_en = (dt_dir / "eng_Latn.devtest").read_text(encoding="utf-8").splitlines()[:n_fl]
    fl_hi = (dt_dir / "hin_Deva.devtest").read_text(encoding="utf-8").splitlines()[:n_fl]

    suite_res["flores_en_hi"] = eval_direction(tr, tok, fl_en, fl_hi, "eng_Latn", "hin_Deva", beam_size=args.beam_size)
    suite_res["flores_zh_hi_direct"] = eval_direction(tr, tok, fl_zh, fl_hi, "zho_Hans", "hin_Deva", beam_size=args.beam_size)
    suite_res["flores_yue_hi_direct"] = eval_direction(tr, tok, fl_yue, fl_hi, "yue_Hant", "hin_Deva", beam_size=args.beam_size)

    # End-to-end production pivots: ZH->EN->HI and YUE->EN->HI
    zh_en_mid = []
    for i in range(0, len(fl_zh), 16):
        zh_en_mid.extend(ct2_translate_batch(tr, tok, fl_zh[i : i + 16], "zho_Hans", "eng_Latn", beam_size=args.beam_size))
    zh_hi_pivot = []
    for i in range(0, len(zh_en_mid), 16):
        zh_hi_pivot.extend(ct2_translate_batch(tr, tok, zh_en_mid[i : i + 16], "eng_Latn", "hin_Deva", beam_size=args.beam_size))
    suite_res["flores_pivot_zh_en_hi"] = {
        "n": n_fl,
        "bleu": round(sacrebleu.corpus_bleu(zh_hi_pivot, [fl_hi]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(zh_hi_pivot, [fl_hi]).score, 2),
    }

    yue_en_mid = []
    for i in range(0, len(fl_yue), 16):
        yue_en_mid.extend(ct2_translate_batch(tr, tok, fl_yue[i : i + 16], "yue_Hant", "eng_Latn", beam_size=args.beam_size))
    yue_hi_pivot = []
    for i in range(0, len(yue_en_mid), 16):
        yue_hi_pivot.extend(ct2_translate_batch(tr, tok, yue_en_mid[i : i + 16], "eng_Latn", "hin_Deva", beam_size=args.beam_size))
    suite_res["flores_pivot_yue_en_hi"] = {
        "n": n_fl,
        "bleu": round(sacrebleu.corpus_bleu(yue_hi_pivot, [fl_hi]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(yue_hi_pivot, [fl_hi]).score, 2),
    }

    for k in ("flores_en_hi", "flores_zh_hi_direct", "flores_yue_hi_direct", "flores_pivot_zh_en_hi", "flores_pivot_yue_en_hi"):
        r = suite_res[k]
        print(f"  {k:26s} n={r['n']:3d} BLEU={r['bleu']:5.2f} chrF={r['chrf']:5.2f}", flush=True)

    # Held-out Tactical & Dialect suite (production DialectNormalizer + ZH->EN->HI + Hinglish)
    tact_rows = []
    if args.tactical_json.is_file():
        norm = DialectNormalizer()
        tact_items = json.loads(args.tactical_json.read_text(encoding="utf-8"))
        tact_en_hyps, tact_en_refs = [], []
        tact_hi_hyps, tact_hi_refs = [], []
        for item in tact_items:
            norm_zh, _ = norm.analyze_and_normalize(item["zh_raw"])
            en_hyp = ct2_translate_batch(tr, tok, [norm_zh], "zho_Hans", "eng_Latn", beam_size=args.beam_size)[0]
            hi_hyp = ct2_translate_batch(tr, tok, [en_hyp], "eng_Latn", "hin_Deva", beam_size=args.beam_size)[0]
            hing = hinglish(hi_hyp, source_chinese=item["zh_raw"])
            tact_en_hyps.append(en_hyp)
            tact_en_refs.append(item["en"])
            tact_hi_hyps.append(hi_hyp)
            tact_hi_refs.append(item["hi"])
            tact_rows.append(
                {
                    "tag": item["tag"],
                    "zh_raw": item["zh_raw"],
                    "zh_norm": norm_zh,
                    "en_hyp": en_hyp,
                    "en_ref": item["en"],
                    "hi_hyp": hi_hyp,
                    "hi_ref": item["hi"],
                    "hinglish": hing,
                }
            )
        suite_res["tactical_en"] = {
            "n": len(tact_items),
            "bleu": round(sacrebleu.corpus_bleu(tact_en_hyps, [tact_en_refs]).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(tact_en_hyps, [tact_en_refs]).score, 2),
        }
        suite_res["tactical_pivot_hi"] = {
            "n": len(tact_items),
            "bleu": round(sacrebleu.corpus_bleu(tact_hi_hyps, [tact_hi_refs]).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(tact_hi_hyps, [tact_hi_refs]).score, 2),
        }
        print(
            f"  {'tactical_en':26s} n={len(tact_items):3d} "
            f"BLEU={suite_res['tactical_en']['bleu']:5.2f} chrF={suite_res['tactical_en']['chrf']:5.2f}"
        )
        print(
            f"  {'tactical_pivot_hi':26s} n={len(tact_items):3d} "
            f"BLEU={suite_res['tactical_pivot_hi']['bleu']:5.2f} chrF={suite_res['tactical_pivot_hi']['chrf']:5.2f}"
        )

    core_zh_en_keys = [
        "flores_zho_en",
        "flores_zho_tw_en",
        "flores_yue_en",
        "ntrex_zh_cn_en",
        "ntrex_zh_tw_en",
        "tico19_zh_en",
        "wmt22_zh_en",
        "opus100_zh_en",
        "tatoeba_yue_en",
    ]
    core_hi_keys = ["ntrex_hi_en_en_hi", "tico19_hi_en_en_hi", "flores_en_hi", "flores_pivot_zh_en_hi", "flores_pivot_yue_en_hi"]

    summary = {
        "tag": args.tag,
        "model_dir": args.model_dir,
        "macro_zh_en_bleu": round(sum(suite_res[k]["bleu"] for k in core_zh_en_keys) / len(core_zh_en_keys), 2),
        "macro_zh_en_chrf": round(sum(suite_res[k]["chrf"] for k in core_zh_en_keys) / len(core_zh_en_keys), 2),
        "macro_hi_bleu": round(sum(suite_res[k]["bleu"] for k in core_hi_keys) / len(core_hi_keys), 2),
        "macro_hi_chrf": round(sum(suite_res[k]["chrf"] for k in core_hi_keys) / len(core_hi_keys), 2),
        "macro_all_bleu": round(sum(v["bleu"] for v in suite_res.values()) / len(suite_res), 2),
        "macro_all_chrf": round(sum(v["chrf"] for v in suite_res.values()) / len(suite_res), 2),
        "suites": suite_res,
        "tactical_samples": tact_rows,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"SUMMARY [{args.tag}]: ZH->EN={summary['macro_zh_en_bleu']}/{summary['macro_zh_en_chrf']} | "
        f"HI={summary['macro_hi_bleu']}/{summary['macro_hi_chrf']} | "
        f"ALL={summary['macro_all_bleu']}/{summary['macro_all_chrf']}"
    )


if __name__ == "__main__":
    main()
