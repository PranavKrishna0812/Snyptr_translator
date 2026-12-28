"""Download real audio subsets from WenetSpeech-Chuan (Sichuanese),
WenetSpeech-Yue (Cantonese), and ManDi Corpus (regional Mandarin dialects),
transcribe them with the exact local SenseVoice int8 ONNX model, and save
train/eval ASR-error pairs for audio-robust NLLB LoRA training.

Run with system python (has sherpa_onnx, soundfile, scipy):
  python scripts/prepare_audio_asr_pairs.py \
      --out-dir <SCRATCH>/audio_data \
      --cache-dir <SCRATCH>/audio_datasets
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import io
import json
import math
from pathlib import Path
import random
import re
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from scipy.signal import resample_poly
import sherpa_onnx
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
SENSEVOICE_MODEL = str(ROOT / "models" / "sensevoice" / "model.int8.onnx")
SENSEVOICE_TOKENS = str(ROOT / "models" / "sensevoice" / "tokens.txt")

USER_AGENT = "Mozilla/5.0 (compatible; SnyptrTranslator/1.0)"
PUNCT_RE = re.compile(r"[\s\u3000-\u303f\uff00-\uffef.,!?;:'\"()\[\]{}<>《》「」『』“”‘’、，。！？；：·—…\-]+")
MANDI_DIALECT_MAP = {
    "CHE": "chengdu_sichuan",
    "XIA": "xian_shaanxi",
    "WUH": "wuhan_hubei",
    "JIN": "jinan_shandong",
    "TAI": "taiyuan_shanxi",
    "BEI": "beijing_mandarin",
}


def norm_for_cer(text: str) -> str:
    return PUNCT_RE.sub("", (text or "").strip()).lower()


def compute_cer(hyp: str, ref: str) -> float:
    h = norm_for_cer(hyp)
    r = norm_for_cer(ref)
    if not r:
        return 1.0 if h else 0.0
    n, m = len(r), len(h)
    # Standard Levenshtein distance (fast DP on short sentences)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        rc = r[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == h[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return round(prev[m] / n, 4)


def http_get_bytes(url: str, headers: dict[str, str] | None = None, timeout: int = 30, retries: int = 3) -> bytes:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"GET failed after {retries} attempts for {url}: {last_err}")


def http_download_file(url: str, dest: Path, timeout: int = 60, retries: int = 3, min_bytes: int = 1) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
                downloaded = 0
                t_log = time.perf_counter()
                total = int(resp.headers.get("Content-Length", 0))
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 50_000_000 and time.perf_counter() - t_log > 15:
                        print(f"    downloading {dest.name}: {downloaded/1e6:.1f}/{total/1e6:.1f} MB", flush=True)
                        t_log = time.perf_counter()
            if downloaded < min_bytes:
                raise RuntimeError(f"Short download ({downloaded} < {min_bytes})")
            tmp.replace(dest)
            return dest
        except Exception as e:
            last_err = e
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Download failed after {retries} attempts for {url}: {last_err}")


def load_wav_16k(path: Path | str, min_sec: float = 0.8, max_sec: float = 15.0) -> np.ndarray | None:
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        return None
    if audio.size == 0:
        return None
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.float32)
    if sr != 16000:
        g = math.gcd(16000, int(sr))
        audio = resample_poly(audio, 16000 // g, int(sr) // g).astype(np.float32)
    dur = len(audio) / 16000.0
    if dur < min_sec or dur > max_sec:
        return None
    pk = float(np.max(np.abs(audio)))
    if pk < 1e-4:
        return None
    if pk > 0.99 or pk < 0.2:
        audio = (audio / pk * 0.8).astype(np.float32)
    return audio


def load_sensevoice(num_threads: int = 4) -> sherpa_onnx.OfflineRecognizer:
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=SENSEVOICE_MODEL,
        tokens=SENSEVOICE_TOKENS,
        num_threads=num_threads,
        use_itn=True,
        language="auto",
        provider="cpu",
    )


def transcribe_audio(rec: sherpa_onnx.OfflineRecognizer, audio: np.ndarray) -> tuple[str, str]:
    s = rec.create_stream()
    s.accept_waveform(16000, audio)
    rec.decode_stream(s)
    r = s.result
    return (r.text or "").strip(), (getattr(r, "lang", "") or "").strip()


def prepare_wenetspeech_chuan(
    rec: sherpa_onnx.OfflineRecognizer,
    cache_dir: Path,
    max_utts: int = 1200,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    print("[A] Preparing WenetSpeech-Chuan (ASLP-lab/WSC-Eval Sichuanese)...", flush=True)
    text_url = "https://huggingface.co/datasets/ASLP-lab/WSC-Eval/raw/main/WSC-Eval-ASR/Short/text"
    raw_text = http_get_bytes(text_url, timeout=30).decode("utf-8", errors="ignore")

    by_group: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        utt_id, clean_text = parts[0].strip(), parts[1].strip()
        if 6 <= len(clean_text) <= 80:
            grp = utt_id.split("_")[0]
            by_group[grp].append((utt_id, clean_text))

    rng = random.Random(seed)
    groups = sorted(by_group.keys())
    rng.shuffle(groups)

    selected: list[tuple[str, str, str]] = []
    # Split speaker/video groups ~85% train / ~15% eval
    cut_group = max(1, int(len(groups) * 0.85))
    train_groups = set(groups[:cut_group])
    for grp in groups:
        items = list(by_group[grp])
        rng.shuffle(items)
        split = "train" if grp in train_groups else "eval"
        for utt_id, clean_text in items:
            selected.append((utt_id, clean_text, split))

    # Balance sampling across train/eval proportionally while capping total
    train_pool = [x for x in selected if x[2] == "train"]
    eval_pool = [x for x in selected if x[2] == "eval"]
    rng.shuffle(train_pool)
    rng.shuffle(eval_pool)
    n_eval = min(len(eval_pool), max(120, int(max_utts * 0.15)))
    n_train = min(len(train_pool), max_utts - n_eval)
    chosen = train_pool[:n_train] + eval_pool[:n_eval]
    print(f"    selected {len(chosen)} Sichuanese utts (train={n_train}, eval={n_eval}, groups={len(groups)})", flush=True)

    wav_dir = cache_dir / "wsc_short" / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://huggingface.co/datasets/ASLP-lab/WSC-Eval/resolve/main/WSC-Eval-ASR/Short/wav"

    def _dl(item: tuple[str, str, str]) -> tuple[str, str, str, Path | None]:
        utt_id, clean_text, split = item
        dest = wav_dir / f"{utt_id}.wav"
        try:
            http_download_file(f"{base_url}/{urllib.parse.quote(utt_id)}.wav", dest, timeout=30, retries=3, min_bytes=4096)
            return utt_id, clean_text, split, dest
        except Exception:
            return utt_id, clean_text, split, None

    downloaded: list[tuple[str, str, str, Path]] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_dl, item) for item in chosen]
        for idx, fut in enumerate(as_completed(futs), 1):
            utt_id, clean_text, split, path = fut.result()
            if path is not None:
                downloaded.append((utt_id, clean_text, split, path))
            if idx % 200 == 0 or idx == len(chosen):
                print(f"    downloaded {len(downloaded)}/{idx} (of {len(chosen)}) in {time.perf_counter()-t0:.1f}s", flush=True)

    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    t1 = time.perf_counter()
    for idx, (utt_id, clean_text, split, wav_path) in enumerate(downloaded, 1):
        audio = load_wav_16k(wav_path)
        if audio is None:
            continue
        asr_text, asr_lang = transcribe_audio(rec, audio)
        if not asr_text:
            continue
        row = {
            "dataset": "wenetspeech_chuan",
            "dialect": "sichuanese",
            "lang_code": "zho_Hans",
            "split": split,
            "utt_id": utt_id,
            "asr_text": asr_text,
            "asr_lang": asr_lang,
            "clean_text": clean_text,
            "cer": compute_cer(asr_text, clean_text),
        }
        if split == "train":
            train_rows.append(row)
        else:
            eval_rows.append(row)
        if idx % 200 == 0 or idx == len(downloaded):
            print(f"    transcribed {idx}/{len(downloaded)} in {time.perf_counter()-t1:.1f}s", flush=True)

    print(f"    [A] Done: train={len(train_rows)}, eval={len(eval_rows)}", flush=True)
    return train_rows, eval_rows


def prepare_wenetspeech_yue_meta(max_rows: int = 2500, seed: int = 42) -> list[dict]:
    print("[B1] Streaming WenetSpeech-Yue metadata (first 40 MB via Range)...", flush=True)
    url = "https://huggingface.co/datasets/ASLP-lab/WenetSpeech-Yue/resolve/main/wenetspeech_yue_meta.jsonl"
    raw = http_get_bytes(url, headers={"Range": "bytes=0-41943039"}, timeout=60, retries=3)
    text = raw.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    if lines:
        lines = lines[:-1]  # drop likely truncated trailing line

    err_pool: list[dict] = []
    exact_pool: list[dict] = []
    parsed = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        parsed += 1
        conf = float(obj.get("confidence") or 0.0)
        dur = float(obj.get("duration") or 0.0)
        if conf < 0.85 or not (1.5 <= dur <= 12.0):
            continue
        sv = (obj.get("sensevoice_text") or "").strip()
        rover = (obj.get("rover_result") or "").strip()
        clean = (obj.get("punc_text") or rover).strip()
        if not sv or not clean or not rover:
            continue
        if not (8 <= len(clean) <= 80):
            continue
        cer = compute_cer(sv, rover)
        if cer > 0.35:
            continue
        row = {
            "dataset": "wenetspeech_yue_meta",
            "dialect": "cantonese",
            "lang_code": "yue_Hant",
            "split": "train",
            "utt_id": str(obj.get("key") or f"yue_meta_{parsed}"),
            "asr_text": sv,
            "asr_lang": "<|yue|>",
            "clean_text": clean,
            "cer": cer,
        }
        if 0.01 < cer <= 0.35:
            err_pool.append(row)
        elif cer <= 0.01:
            exact_pool.append(row)

    rng = random.Random(seed)
    rng.shuffle(err_pool)
    rng.shuffle(exact_pool)
    n_err = min(len(err_pool), int(max_rows * 0.75))
    n_exact = min(len(exact_pool), max_rows - n_err)
    chosen = err_pool[:n_err] + exact_pool[:n_exact]
    # Top up from whichever pool still has items
    if len(chosen) < max_rows:
        rem = max_rows - len(chosen)
        if n_err < len(err_pool):
            chosen.extend(err_pool[n_err : n_err + rem])
        elif n_exact < len(exact_pool):
            chosen.extend(exact_pool[n_exact : n_exact + rem])
    rng.shuffle(chosen)
    print(
        f"    [B1] Parsed {parsed} JSON lines | err_pool={len(err_pool)} exact_pool={len(exact_pool)} | selected={len(chosen)}",
        flush=True,
    )
    return chosen


def prepare_wenetspeech_yue_wavs(
    rec: sherpa_onnx.OfflineRecognizer,
    cache_dir: Path,
    max_utts: int = 1200,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    print("[B2] Preparing WSYue-ASR-eval Short Cantonese WAVs...", flush=True)
    ws_dir = cache_dir / "wsyue_short"
    ws_dir.mkdir(parents=True, exist_ok=True)
    content_path = ws_dir / "content.txt"
    tar_path = ws_dir / "wav.tar.gz"
    extracted_dir = ws_dir / "wav"

    http_download_file(
        "https://huggingface.co/datasets/ASLP-lab/WSYue-ASR-eval/raw/main/Short/content.txt",
        content_path,
        timeout=30,
        retries=3,
        min_bytes=1000,
    )

    entries: dict[str, str] = {}
    for line in content_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 5:
            continue
        fname, clean_text = parts[0].strip(), parts[-1].strip()
        if 8 <= len(clean_text) <= 80:
            entries[Path(fname).name] = clean_text

    rng = random.Random(seed)
    all_names = sorted(entries.keys())
    rng.shuffle(all_names)
    target_names = set(all_names[:max_utts])
    print(f"    content.txt usable={len(entries)}, targeting {len(target_names)} WAVs", flush=True)

    # Only download and extract tar if we don't already have extracted WAVs
    existing = list(extracted_dir.glob("*.wav")) if extracted_dir.is_dir() else []
    if len(existing) < min(100, len(target_names)):
        http_download_file(
            "https://huggingface.co/datasets/ASLP-lab/WSYue-ASR-eval/resolve/main/Short/wav.tar.gz",
            tar_path,
            timeout=120,
            retries=3,
            min_bytes=100_000_000,
        )
        extracted_dir.mkdir(parents=True, exist_ok=True)
        print(f"    extracting up to {len(target_names)} matching WAVs from {tar_path.name}...", flush=True)
        extracted_cnt = 0
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                bname = Path(member.name).name
                if bname not in target_names:
                    continue
                src_f = tf.extractfile(member)
                if src_f is None:
                    continue
                out_f = extracted_dir / bname
                out_f.write_bytes(src_f.read())
                extracted_cnt += 1
                if extracted_cnt >= len(target_names):
                    break
        print(f"    extracted {extracted_cnt} WAVs; deleting {tar_path.name} to reclaim 928 MB...", flush=True)
        try:
            tar_path.unlink()
        except OSError as e:
            print(f"    warning: could not delete tar: {e}", flush=True)

    wav_files = sorted(extracted_dir.glob("*.wav"))
    wav_names = [p.name for p in wav_files if p.name in entries]
    rng.shuffle(wav_names)
    cut = max(1, int(len(wav_names) * 0.85))
    train_set = set(wav_names[:cut])

    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    t0 = time.perf_counter()
    for idx, fname in enumerate(wav_names, 1):
        wav_path = extracted_dir / fname
        audio = load_wav_16k(wav_path)
        if audio is None:
            continue
        asr_text, asr_lang = transcribe_audio(rec, audio)
        if not asr_text:
            continue
        clean_text = entries[fname]
        split = "train" if fname in train_set else "eval"
        row = {
            "dataset": "wenetspeech_yue_evalwav",
            "dialect": "cantonese",
            "lang_code": "yue_Hant",
            "split": split,
            "utt_id": Path(fname).stem,
            "asr_text": asr_text,
            "asr_lang": asr_lang,
            "clean_text": clean_text,
            "cer": compute_cer(asr_text, clean_text),
        }
        if split == "train":
            train_rows.append(row)
        else:
            eval_rows.append(row)
        if idx % 200 == 0 or idx == len(wav_names):
            print(f"    transcribed {idx}/{len(wav_names)} Cantonese WAVs in {time.perf_counter()-t0:.1f}s", flush=True)

    print(f"    [B2] Done: train={len(train_rows)}, eval={len(eval_rows)}", flush=True)
    return train_rows, eval_rows


def _osf_list_all(url: str) -> list[dict]:
    items: list[dict] = []
    cur: str | None = url
    while cur:
        data = json.loads(http_get_bytes(cur, timeout=20, retries=3).decode("utf-8", errors="ignore"))
        items.extend(data.get("data", []))
        cur = (data.get("links") or {}).get("next")
    return items


def _parse_textgrid_chunks(tg_text: str, min_dur: float = 2.0, max_dur: float = 8.0) -> list[tuple[float, float, str]]:
    # Find the first IntervalTier that looks like words/sentences (prefer word tier over phones)
    tiers = re.split(r"item\s*\[\d+\]\s*:", tg_text)
    best_intervals: list[tuple[float, float, str]] = []
    for tier in tiers[1:]:
        if "IntervalTier" not in tier:
            continue
        name_m = re.search(r'name\s*=\s*"([^"]+)"', tier)
        tier_name = (name_m.group(1) if name_m else "").lower()
        if "phone" in tier_name or "syll" in tier_name:
            continue
        intervals: list[tuple[float, float, str]] = []
        for m in re.finditer(
            r'xmin\s*=\s*([0-9.]+)\s+xmax\s*=\s*([0-9.]+)\s+text\s*=\s*"([^"]*)"',
            tier,
        ):
            xmin, xmax, txt = float(m.group(1)), float(m.group(2)), m.group(3).strip()
            intervals.append((xmin, xmax, txt))
        non_empty = [x for x in intervals if x[2] and x[2] not in ("sil", "sp", "spn", "SIL", "<unk>")]
        if len(non_empty) > len(best_intervals):
            best_intervals = intervals

    if not best_intervals:
        return []

    chunks: list[tuple[float, float, str]] = []
    cur_start: float | None = None
    cur_end: float = 0.0
    cur_parts: list[str] = []

    def _flush() -> None:
        nonlocal cur_start, cur_end, cur_parts
        if cur_start is not None and cur_parts:
            dur = cur_end - cur_start
            txt = "".join(cur_parts).strip()
            if min_dur <= dur <= max_dur and 6 <= len(txt) <= 60:
                chunks.append((cur_start, cur_end, txt))
        cur_start = None
        cur_end = 0.0
        cur_parts = []

    for xmin, xmax, txt in best_intervals:
        is_sil = (not txt) or (txt in ("sil", "sp", "spn", "SIL", "<unk>"))
        gap = (xmin - cur_end) if cur_start is not None else 0.0
        if is_sil:
            if cur_start is not None and (xmax - xmin >= 0.45 or (cur_end - cur_start) >= 5.5):
                _flush()
            continue
        if cur_start is None:
            cur_start = xmin
            cur_end = xmax
            cur_parts = [txt]
        elif gap > 0.6 or (xmax - cur_start) > max_dur:
            _flush()
            cur_start = xmin
            cur_end = xmax
            cur_parts = [txt]
        else:
            cur_end = xmax
            cur_parts.append(txt)
    _flush()
    return chunks


def prepare_mandi_corpus(
    rec: sherpa_onnx.OfflineRecognizer,
    cache_dir: Path,
    max_pairs: int = 36,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    print("[C] Preparing ManDi Corpus (osf.io/fgv4w regional Mandarin dialects)...", flush=True)
    try:
        root_items = _osf_list_all("https://api.osf.io/v2/nodes/fgv4w/files/osfstorage/")
        folders = {it["attributes"]["name"]: it["relationships"]["files"]["links"]["related"]["href"] for it in root_items if it["attributes"]["kind"] == "folder"}
        wav_items = _osf_list_all(folders["mfa_wav"])
        tg_items = _osf_list_all(folders["mfa_TextGrids_input"])
    except Exception as e:
        print(f"    [C] Skipping ManDi due to OSF listing error: {e}", flush=True)
        return [], []

    tg_map: dict[str, str] = {}
    for it in tg_items:
        nm = it["attributes"]["name"]
        dl = it["links"].get("download")
        if nm.endswith(".TextGrid") and dl:
            tg_map[Path(nm).stem] = dl

    candidates: list[tuple[str, str, str, str, str]] = []
    for it in wav_items:
        nm = it["attributes"]["name"]
        if not nm.endswith(".wav"):
            continue
        stem = Path(nm).stem
        if stem not in tg_map:
            continue
        parts = stem.split("_")
        # Example: BEI_004_F_BEI_SST
        if len(parts) < 5:
            continue
        city, spk_id, task = parts[0], f"{parts[0]}_{parts[1]}", parts[-1]
        if task not in ("SST", "NWS"):
            continue
        dl_wav = it["links"].get("download")
        if dl_wav:
            candidates.append((stem, city, spk_id, dl_wav, tg_map[stem]))

    rng = random.Random(seed)
    # Balance across cities, prioritizing SST (short sentences) and NWS (passages)
    by_city: dict[str, list[tuple[str, str, str, str, str]]] = defaultdict(list)
    for c in candidates:
        by_city[c[1]].append(c)
    for city in by_city:
        rng.shuffle(by_city[city])

    chosen: list[tuple[str, str, str, str, str]] = []
    per_city = max(1, max_pairs // max(1, len(by_city)))
    for city in sorted(by_city.keys()):
        chosen.extend(by_city[city][:per_city])
    if len(chosen) < max_pairs:
        leftovers = [c for city in sorted(by_city) for c in by_city[city][per_city:]]
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: max_pairs - len(chosen)])

    speakers = sorted({c[2] for c in chosen})
    rng.shuffle(speakers)
    spk_cut = max(1, int(len(speakers) * 0.8))
    train_spks = set(speakers[:spk_cut])

    md_dir = cache_dir / "mandi"
    md_dir.mkdir(parents=True, exist_ok=True)
    print(f"    found {len(candidates)} SST/NWS pairs across {len(by_city)} cities; downloading {len(chosen)} pairs...", flush=True)

    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    for idx, (stem, city, spk_id, wav_url, tg_url) in enumerate(chosen, 1):
        try:
            tg_path = md_dir / f"{stem}.TextGrid"
            wav_path = md_dir / f"{stem}.wav"
            http_download_file(tg_url, tg_path, timeout=30, retries=3, min_bytes=100)
            tg_raw = tg_path.read_bytes()
            tg_text = None
            for enc in ("utf-8", "utf-16", "utf-8-sig", "gb18030"):
                try:
                    tg_text = tg_raw.decode(enc)
                    if "IntervalTier" in tg_text:
                        break
                except UnicodeDecodeError:
                    continue
            if not tg_text:
                continue
            chunks = _parse_textgrid_chunks(tg_text)
            if not chunks:
                continue
            http_download_file(wav_url, wav_path, timeout=60, retries=3, min_bytes=4096)
            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1).astype(np.float32)
            if sr != 16000:
                g = math.gcd(16000, int(sr))
                audio = resample_poly(audio, 16000 // g, int(sr) // g).astype(np.float32)
            split = "train" if spk_id in train_spks else "eval"
            dialect = MANDI_DIALECT_MAP.get(city, f"mandi_{city.lower()}")
            for cidx, (t0, t1, clean_text) in enumerate(chunks):
                s0 = max(0, int(t0 * 16000))
                s1 = min(len(audio), int(t1 * 16000))
                seg = audio[s0:s1]
                if len(seg) < int(0.8 * 16000) or len(seg) > int(15.0 * 16000):
                    continue
                pk = float(np.max(np.abs(seg)))
                if pk < 1e-4:
                    continue
                seg = (seg / pk * 0.8).astype(np.float32)
                asr_text, asr_lang = transcribe_audio(rec, seg)
                if not asr_text:
                    continue
                row = {
                    "dataset": "mandi_corpus",
                    "dialect": dialect,
                    "lang_code": "zho_Hans",
                    "split": split,
                    "utt_id": f"{stem}_{cidx:03d}",
                    "asr_text": asr_text,
                    "asr_lang": asr_lang,
                    "clean_text": clean_text,
                    "cer": compute_cer(asr_text, clean_text),
                }
                if split == "train":
                    train_rows.append(row)
                else:
                    eval_rows.append(row)
        except Exception as e:
            print(f"    warning: skipped ManDi {stem}: {e}", flush=True)
        if idx % 10 == 0 or idx == len(chosen):
            print(f"    processed {idx}/{len(chosen)} ManDi files (train={len(train_rows)}, eval={len(eval_rows)})", flush=True)

    print(f"    [C] Done: train={len(train_rows)}, eval={len(eval_rows)}", flush=True)
    return train_rows, eval_rows


def transcribe_local_test_samples(rec: sherpa_onnx.OfflineRecognizer, out_path: Path) -> None:
    wavs = sorted(glob.glob(str(ROOT / "test_samples" / "*.wav")))
    items = []
    for wp in wavs:
        audio = load_wav_16k(wp, min_sec=0.3, max_sec=30.0)
        if audio is None:
            continue
        asr_text, asr_lang = transcribe_audio(rec, audio)
        items.append({"file": Path(wp).name, "asr_text": asr_text, "asr_lang": asr_lang})
    out_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[+] Saved {len(items)} local test_samples SenseVoice transcriptions -> {out_path}", flush=True)


def _stats(rows: list[dict]) -> dict:
    by_ds: dict[str, list[float]] = defaultdict(list)
    by_dialect: dict[str, int] = defaultdict(int)
    for r in rows:
        by_ds[r["dataset"]].append(float(r["cer"]))
        by_dialect[r["dialect"]] += 1
    return {
        "count": len(rows),
        "by_dataset": {
            ds: {
                "n": len(cers),
                "mean_cer": round(sum(cers) / len(cers), 4),
                "pct_with_error": round(100.0 * sum(1 for c in cers if c > 0.01) / len(cers), 1),
            }
            for ds, cers in sorted(by_ds.items())
        },
        "by_dialect": dict(sorted(by_dialect.items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--wsc-max", type=int, default=1200)
    ap.add_argument("--yue-meta-max", type=int, default=2500)
    ap.add_argument("--yue-wav-max", type=int, default=1200)
    ap.add_argument("--mandi-pairs", type=int, default=36)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Loading local SenseVoice ONNX ({SENSEVOICE_MODEL})...", flush=True)
    t0 = time.perf_counter()
    rec = load_sensevoice(num_threads=args.threads)
    print(f"[+] SenseVoice loaded in {time.perf_counter()-t0:.2f}s", flush=True)

    transcribe_local_test_samples(rec, args.out_dir / "test_samples_asr.json")

    train_all: list[dict] = []
    eval_all: list[dict] = []

    wsc_tr, wsc_ev = prepare_wenetspeech_chuan(rec, args.cache_dir, max_utts=args.wsc_max, seed=args.seed)
    train_all.extend(wsc_tr)
    eval_all.extend(wsc_ev)

    yue_meta_tr = prepare_wenetspeech_yue_meta(max_rows=args.yue_meta_max, seed=args.seed)
    train_all.extend(yue_meta_tr)

    yue_tr, yue_ev = prepare_wenetspeech_yue_wavs(rec, args.cache_dir, max_utts=args.yue_wav_max, seed=args.seed)
    train_all.extend(yue_tr)
    eval_all.extend(yue_ev)

    md_tr, md_ev = prepare_mandi_corpus(rec, args.cache_dir, max_pairs=args.mandi_pairs, seed=args.seed)
    train_all.extend(md_tr)
    eval_all.extend(md_ev)

    train_out = args.out_dir / "audio_asr_train.jsonl"
    eval_out = args.out_dir / "audio_asr_eval.jsonl"
    summary_out = args.out_dir / "audio_prep_summary.json"

    with open(train_out, "w", encoding="utf-8") as f:
        for r in train_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(eval_out, "w", encoding="utf-8") as f:
        for r in eval_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train": _stats(train_all),
        "eval": _stats(eval_all),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
