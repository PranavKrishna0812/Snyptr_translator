import argparse
import os
import queue
import re
import textwrap
from collections import deque

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
import numpy as np
import sounddevice as sd

from asr_engine import DEFAULT_SENSEVOICE_DIR, SenseVoiceEngine
from denoiser import DEFAULT_DENOISER_MODEL, load_stream_denoiser
from hinglish_tr import hinglish
from translator_engine import DEFAULT_MARIAN_DIR, DEFAULT_NLLB_DIR, UnifiedTranslator

SENSEVOICE_MODEL = "models/sensevoice/model.int8.onnx"
SENSEVOICE_TOKENS = "models/sensevoice/tokens.txt"
NLLB_DIR = DEFAULT_NLLB_DIR
NLLB_TOKENIZER = DEFAULT_NLLB_DIR
MARIAN_DIR = DEFAULT_MARIAN_DIR

SR, BLOCK = 16000, 1600
COLS, ROWS = 16, 2
IGNORED = object()


def load_asr(num_threads=4, device="auto", model_dir=DEFAULT_SENSEVOICE_DIR):
    return SenseVoiceEngine(model_dir=model_dir, num_threads=num_threads, device=device)


def asr(rec, audio):
    text, lang, _ev, _emo = rec.transcribe(audio, sr=SR)
    return text, lang


def asr_detailed(rec, audio):
    return rec.transcribe(audio, sr=SR)


def load_mt(device="auto", compute_type="int8", intra_threads=4):
    del compute_type
    return UnifiedTranslator(
        nllb_dir=NLLB_DIR,
        marian_dir=MARIAN_DIR,
        device=device,
        intra_threads=intra_threads,
    )


def translate(mt, text, tgt, beam_size=2, max_decoding_length=72):
    if isinstance(mt, UnifiedTranslator):
        if tgt == "eng_Latn" and mt.marian_tr is not None:
            return mt.translate_marian_zh_en(
                text, beam_size=beam_size, max_decoding_length=max_decoding_length
            )
        return mt.translate_nllb(
            text, "zho_Hans", tgt, beam_size=beam_size, max_decoding_length=max_decoding_length
        )
    tr, tok = mt
    src = tok.convert_ids_to_tokens(tok.encode(text))
    out = tr.translate_batch(
        [src],
        target_prefix=[[tgt]],
        beam_size=beam_size,
        max_decoding_length=max_decoding_length,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
    )
    return tok.decode(tok.convert_tokens_to_ids(out[0].hypotheses[0][1:]))


def is_chinese(text, lang):
    l = lang.strip("<|>").lower()
    return bool(re.search(r"[\u4e00-\u9fff]", text)) and l in (
        "",
        "zh",
        "yue",
        "minnan",
        "wuyu",
        "wuu",
        "nan",
        "hak",
        "dialect",
        "chinese",
        "mandarin",
        "cantonese",
    )


def render(history, partial, status, info):
    rows = []
    for s in history[-6:]:
        rows += textwrap.wrap(s, COLS)
    if partial:
        rows += textwrap.wrap("~" + partial, COLS)
    rows = ([""] * ROWS + rows)[-ROWS:]
    print("\033[H\033[J", end="")
    print("+" + "-" * COLS + "+")
    for r in rows:
        print("|" + r.ljust(COLS) + "|")
    print("+" + "-" * COLS + "+")
    print(status, " (Ctrl+C to quit)")
    if info:
        print(info)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hinglish", choices=["hinglish", "en"])
    ap.add_argument("--silence", type=float, default=0.7)
    ap.add_argument("--thresh", type=float, default=0.0)
    ap.add_argument("--no-denoise", action="store_true", help="Disable real-time speech noise cancellation")
    ap.add_argument("--denoise-model", default=DEFAULT_DENOISER_MODEL, help="Path to sherpa-onnx speech denoiser ONNX model")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device (default: auto)")
    a = ap.parse_args()

    print("Loading models...")
    rec = load_asr(device=a.device)
    mt = load_mt(device=a.device)
    denoiser = load_stream_denoiser(a.denoise_model, enabled=not a.no_denoise)
    nr_tag = f"NR:{denoiser.name}" if denoiser else "NR:OFF"
    tgt = "hin_Deva" if a.out == "hinglish" else "eng_Latn"

    last = {"zh": "", "hi": ""}

    def run(blocks):
        audio = np.concatenate(blocks)
        text, lang = asr(rec, audio)
        if not text:
            return None
        if not is_chinese(text, lang):
            return IGNORED
        if a.out == "hinglish":
            out, _, _, _, _ = mt.translate_chinese(text, lang_tag=lang, out_mode="hinglish")
            last["zh"], last["hi"] = text, out
            return hinglish(out, source_chinese=text)
        out, _, _, _, _ = mt.translate_chinese(text, lang_tag=lang, out_mode="en")
        last["zh"], last["hi"] = text, out
        return out.upper()

    q = queue.Queue()

    def cb(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    history, partial, ignored = [], "", 0
    preroll = deque(maxlen=3)
    utt, in_utt, silence, since = [], False, 0, 0
    sil_blocks = int(a.silence * 10)

    def clean_block(raw_blk):
        return denoiser.process(raw_blk, SR) if denoiser is not None else raw_blk

    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=BLOCK, callback=cb):
        print("Calibrating room noise - stay quiet for 1 second...")
        noise = []
        while len(noise) < 10:
            c = clean_block(q.get())
            if len(c) > 0:
                noise.append(rms(c))
        min_thresh = 0.004 if denoiser else 0.008
        thresh = a.thresh or max(min_thresh, float(np.median(noise)) * 3)
        info = ""
        render(history, partial, f"LISTENING | {nr_tag} | {mt.tag}", info)
        try:
            while True:
                blk = clean_block(q.get())
                if len(blk) == 0:
                    continue
                loud = rms(blk) > thresh
                if not in_utt:
                    if loud:
                        in_utt, utt, silence, since = True, list(preroll) + [blk], 0, 0
                    else:
                        preroll.append(blk)
                    continue
                utt.append(blk)
                silence = 0 if loud else silence + 1
                since += 1
                if silence >= sil_blocks or len(utt) >= 150:
                    res = run(utt)
                    if res is IGNORED:
                        ignored += 1
                    elif res:
                        history.append(res)
                    partial, in_utt, utt = "", False, []
                    preroll.clear()
                    info = f"ZH: {last['zh']}\nHI: {last['hi']}"
                    render(history, partial, f"LISTENING | {nr_tag} | non-Chinese ignored: {ignored}", info)
                elif since >= 6:
                    since = 0
                    res = run(utt)
                    partial = "" if res is IGNORED or not res else res
                    render(history, partial, f"SPEAKING... | {nr_tag}", info)
        except KeyboardInterrupt:
            print("\nStopped.")
