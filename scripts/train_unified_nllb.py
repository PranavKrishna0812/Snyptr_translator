"""Train a unified NLLB-200-distilled-600M LoRA model on the combined leakage-free dataset
(Chinese2Hinglish v4/v2 + FLORES/TICO multi-way + mandarin-qwen3 border tactical/dialect),
select the best checkpoint by held-out validation loss, merge on CPU float32, and export to
CTranslate2 INT8.

Usage:
  python scripts/train_unified_nllb.py --train-file <jsonl> --val-file <jsonl> --out-ct2 <dir>
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import shutil
import tempfile
import time

import sacrebleu
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup

BASE_MODEL = "facebook/nllb-200-distilled-600M"

DEFAULT_TRAIN = Path(
    r"C:\Users\prana\.gemini\antigravity\brain\163073ee-4d06-4a75-b637-71739188c906\scratch\unified_data\unified_train.jsonl"
)
DEFAULT_VAL = Path(
    r"C:\Users\prana\.gemini\antigravity\brain\163073ee-4d06-4a75-b637-71739188c906\scratch\unified_data\unified_val.jsonl"
)
DEFAULT_OUT_CT2 = Path(
    r"C:\Users\prana\.gemini\antigravity\brain\163073ee-4d06-4a75-b637-71739188c906\scratch\unified_nllb_ct2"
)
DEFAULT_OUT_ADAPTER = Path(
    r"C:\Users\prana\.gemini\antigravity\brain\163073ee-4d06-4a75-b637-71739188c906\scratch\unified_nllb_lora"
)

DIRECTION_WEIGHTS = {
    "zho_Hans->eng_Latn": 0.25,
    "eng_Latn->hin_Deva": 0.25,
    "yue_Hant->eng_Latn": 0.15,
    "zho_Hans->hin_Deva": 0.12,
    "yue_Hant->hin_Deva": 0.07,
    "zho_Hant->eng_Latn": 0.06,
    "yue_Hant->zho_Hans": 0.05,
    "bod_Tibt->eng_Latn": 0.05,
}


def build_balanced_batches(
    train_path: Path,
    max_micro_steps: int,
    batch_size: int,
    seed: int = 42,
    audio_ratio: float = 0.0,
) -> list[list[dict]]:
    rng = random.Random(seed)
    pools: dict[str, dict[str, list[dict]]] = defaultdict(
        lambda: {"tactical": [], "audio_asr": [], "other": []}
    )
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            dkey = f"{r['src_lang']}->{r['tgt_lang']}"
            if dkey not in DIRECTION_WEIGHTS:
                continue
            tier = r.get("tier")
            if tier == "tactical":
                bucket = "tactical"
            elif tier == "audio_asr":
                bucket = "audio_asr"
            else:
                bucket = "other"
            pools[dkey][bucket].append(r)

    active_dirs = [
        k for k in DIRECTION_WEIGHTS if pools[k]["other"] or pools[k]["tactical"] or pools[k]["audio_asr"]
    ]
    weights = [DIRECTION_WEIGHTS[k] for k in active_dirs]
    cursors: dict[tuple[str, str], int] = {}
    for dkey in active_dirs:
        for bucket in ("tactical", "audio_asr", "other"):
            rng.shuffle(pools[dkey][bucket])
            cursors[(dkey, bucket)] = 0

    def draw_one(dkey: str, bucket: str) -> dict:
        lst = pools[dkey][bucket]
        if not lst:
            for fb in ("other", "audio_asr", "tactical"):
                if pools[dkey][fb]:
                    bucket = fb
                    lst = pools[dkey][fb]
                    break
        cur = cursors[(dkey, bucket)]
        if cur >= len(lst):
            rng.shuffle(lst)
            cur = 0
        item = lst[cur]
        cursors[(dkey, bucket)] = cur + 1
        return item

    batches: list[list[dict]] = []
    for _ in range(max_micro_steps):
        dkey = rng.choices(active_dirs, weights=weights, k=1)[0]
        batch = []
        for _ in range(batch_size):
            r_u = rng.random()
            if pools[dkey]["tactical"] and r_u < 0.12:
                bkt = "tactical"
            elif audio_ratio > 0.0 and pools[dkey]["audio_asr"] and r_u < (0.12 + audio_ratio):
                bkt = "audio_asr"
            else:
                bkt = "other"
            batch.append(draw_one(dkey, bkt))
        batches.append(batch)
    return batches


def load_val_groups(val_path: Path, max_rows: int = 360) -> dict[tuple[str, str], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with open(val_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_rows:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            grouped[(r["src_lang"], r["tgt_lang"])].append(r)
    return grouped


@torch.no_grad()
def evaluate_val(
    model,
    tok,
    val_groups: dict[tuple[str, str], list[dict]],
    device: torch.device,
    use_bf16: bool,
) -> tuple[float, float]:
    model.eval()
    tot_loss = 0.0
    n_batches = 0
    hyps, refs = [], []

    for (sl, tl), rows in val_groups.items():
        tok.src_lang = sl
        forced_bos = tok.convert_tokens_to_ids(tl)
        for i in range(0, len(rows), 8):
            chunk = rows[i : i + 8]
            srcs = [x["src"] for x in chunk]
            tgts = [x["tgt"] for x in chunk]
            enc = tok(srcs, return_tensors="pt", padding=True, truncation=True, max_length=72)
            labels = tok(text_target=tgts, return_tensors="pt", padding=True, truncation=True, max_length=72)[
                "input_ids"
            ]
            labels[labels == tok.pad_token_id] = -100
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(**enc, labels=labels).loss
            tot_loss += float(loss.item())
            n_batches += 1

            if i < 24:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    gen = model.generate(
                        input_ids=enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        forced_bos_token_id=forced_bos,
                        max_new_tokens=64,
                        num_beams=1,
                    )
                hyps.extend([d.strip() for d in tok.batch_decode(gen, skip_special_tokens=True)])
                refs.extend(tgts)

    model.train()
    val_loss = round(tot_loss / max(1, n_batches), 4)
    val_chrf = round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2) if hyps else 0.0
    return val_loss, val_chrf


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Unified NLLB LoRA and export CT2 INT8")
    ap.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--val-file", type=Path, default=DEFAULT_VAL)
    ap.add_argument("--out-adapter", type=Path, default=DEFAULT_OUT_ADAPTER)
    ap.add_argument("--out-ct2", type=Path, default=DEFAULT_OUT_CT2)
    ap.add_argument("--steps", type=int, default=1600, help="Micro-batch steps")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--audio-ratio", type=float, default=0.0, help="Fraction of non-tactical draws from audio_asr tier")
    ap.add_argument("--val-max-rows", type=int, default=360, help="Max validation rows to load")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    print(
        f"[*] Training Unified NLLB LoRA | device={device} | bf16={use_bf16} | "
        f"steps={args.steps} bs={args.batch_size} accum={args.grad_accum}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    load_dtype = torch.bfloat16 if use_bf16 else torch.float32
    base_model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, dtype=load_dtype)
    base_model.config.use_cache = False
    base_model.enable_input_require_grads()
    base_model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.print_trainable_parameters()

    val_groups = load_val_groups(args.val_file, max_rows=args.val_max_rows)
    init_loss, init_chrf = evaluate_val(model, tok, val_groups, device, use_bf16)
    print(f"[*] Baseline val_loss={init_loss} val_chrF={init_chrf}", flush=True)

    batches = build_balanced_batches(
        args.train_file, args.steps, args.batch_size, seed=args.seed, audio_ratio=args.audio_ratio
    )
    total_optim = max(1, args.steps // args.grad_accum)
    opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(4, total_optim // 10), num_training_steps=total_optim
    )

    best_loss = init_loss
    best_chrf = init_chrf
    best_step = 0
    best_lora = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    history = [{"step": 0, "val_loss": init_loss, "val_chrF": init_chrf}]

    model.train()
    opt.zero_grad()
    t0 = time.perf_counter()
    running_loss = 0.0

    for step, batch in enumerate(batches, start=1):
        sl = batch[0]["src_lang"]
        tl = batch[0]["tgt_lang"]
        srcs = [b["src"] for b in batch]
        tgts = [b["tgt"] for b in batch]

        tok.src_lang = sl
        enc = tok(srcs, return_tensors="pt", padding=True, truncation=True, max_length=72)
        labels = tok(text_target=tgts, return_tensors="pt", padding=True, truncation=True, max_length=72)[
            "input_ids"
        ]
        labels[labels == tok.pad_token_id] = -100
        enc = {k: v.to(device) for k, v in enc.items()}
        labels = labels.to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(**enc, labels=labels)
            loss = out.loss / args.grad_accum
        loss.backward()
        running_loss += float(out.loss.item())

        if step % args.grad_accum == 0 or step == len(batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()

        if step % 100 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"  step {step}/{args.steps} | train_loss={running_loss / 100:.4f} | {elapsed:.1f}s",
                flush=True,
            )
            running_loss = 0.0

        if step % args.eval_every == 0 or step == len(batches):
            vl, vc = evaluate_val(model, tok, val_groups, device, use_bf16)
            history.append({"step": step, "val_loss": vl, "val_chrF": vc})
            print(
                f"  -> EVAL step={step}: val_loss={vl} val_chrF={vc} (best_loss={best_loss}@{best_step})",
                flush=True,
            )
            if vl < best_loss:
                best_loss = vl
                best_chrf = vc
                best_step = step
                best_lora = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    # Save best LoRA adapter cleanly
    args.out_adapter.mkdir(parents=True, exist_ok=True)
    cur_sd = model.state_dict()
    cur_sd.update({k: v.to(device) for k, v in best_lora.items()})
    model.load_state_dict(cur_sd, strict=True)
    model.save_pretrained(str(args.out_adapter))
    tok.save_pretrained(str(args.out_adapter))
    meta = {
        "base_model": BASE_MODEL,
        "best_step": best_step,
        "best_val_loss": best_loss,
        "best_val_chrf": best_chrf,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "history": history,
    }
    (args.out_adapter / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[+] Saved best LoRA adapter (step={best_step}) -> {args.out_adapter}", flush=True)

    # Free GPU memory and merge in float32 on CPU for lossless CTranslate2 INT8 conversion
    del model, base_model, opt, sched
    if use_cuda:
        torch.cuda.empty_cache()

    print("[*] Merging best LoRA into float32 base model and exporting CTranslate2 INT8...", flush=True)
    import ctranslate2
    from peft import PeftModel

    with tempfile.TemporaryDirectory(prefix="unified_nllb_hf_") as tmp_dir:
        merged_dir = Path(tmp_dir) / "merged"
        cpu_base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
        merged = PeftModel.from_pretrained(cpu_base, str(args.out_adapter)).merge_and_unload()
        merged.config.use_cache = True
        merged.save_pretrained(str(merged_dir))
        tok.save_pretrained(str(merged_dir))

        if args.out_ct2.exists():
            shutil.rmtree(args.out_ct2)
        converter = ctranslate2.converters.TransformersConverter(str(merged_dir))
        converter.convert(str(args.out_ct2), quantization="int8", force=True)
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src_f = merged_dir / fname
            if src_f.is_file():
                shutil.copy2(src_f, args.out_ct2 / fname)

    print(f"[+] Exported Unified NLLB CT2 INT8 -> {args.out_ct2}", flush=True)


if __name__ == "__main__":
    main()
