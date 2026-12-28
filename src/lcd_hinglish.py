import argparse, os, re, textwrap, queue, unicodedata
from collections import deque

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
import numpy as np
import sounddevice as sd
from denoiser import DEFAULT_DENOISER_MODEL, load_stream_denoiser
from cuda_utils import resolve_ct2_config, resolve_sherpa_provider

SENSEVOICE_MODEL  = "models/sensevoice/model.int8.onnx"
SENSEVOICE_TOKENS = "models/sensevoice/tokens.txt"
NLLB_DIR          = "models/nllb-ct2"
NLLB_TOKENIZER    = "models/nllb-ct2"

SR, BLOCK = 16000, 1600
COLS, ROWS = 16, 2
IGNORED = object()

# ---------- Army lexicon (Hindi phrase -> fixed Roman term). Longest match first. ----------
LEXICON = {
    "वास्तविक नियंत्रण रेखा": "LAC",
    "नियंत्रण रेखा": "LAC",
    "चौकी": "CHOWKI",
    "कंटीले तार": "KANTEDAR TAAR",
    "कंटीला तार": "KANTEDAR TAAR",
    "कांटेदार तार": "KANTEDAR TAAR",
    "कँटीले तार": "KANTEDAR TAAR",
}

# ---------- Devanagari -> Roman (Hinglish) ----------
CONS = {"क":"k","ख":"kh","ग":"g","घ":"gh","ङ":"n","च":"ch","छ":"chh","ज":"j","झ":"jh","ञ":"n",
        "ट":"t","ठ":"th","ड":"d","ढ":"dh","ण":"n","त":"t","थ":"th","द":"d","ध":"dh","न":"n",
        "प":"p","फ":"ph","ब":"b","भ":"bh","म":"m","य":"y","र":"r","ल":"l","व":"v",
        "श":"sh","ष":"sh","स":"s","ह":"h"}
NUKTA = {"क":"q","ख":"kh","ग":"g","ज":"z","ड":"r","ढ":"rh","फ":"f"}
IVOW = {"अ":"a","आ":"aa","इ":"i","ई":"ee","उ":"u","ऊ":"oo","ऋ":"ri","ए":"e","ऐ":"ai",
        "ओ":"o","औ":"au","ऑ":"o"}
MATRA = {"ा":"a","ि":"i","ी":"i","ु":"u","ू":"oo","ृ":"ri","े":"e","ै":"ai",
         "ो":"o","ौ":"au","ॉ":"o","ॅ":"e"}
DIGITS = {c: str(i) for i, c in enumerate("०१२३४५६७८९")}

def roman_word(w):
    sy = []   # each: [consonant, vowel, inherent?]
    for ch in w:
        if ch in CONS:
            sy.append([CONS[ch], "a", True])
        elif ch == "़" and sy:
            sy[-1][0] = NUKTA.get(w[w.index(ch)-1], sy[-1][0]) if False else sy[-1][0]
        elif ch in MATRA and sy:
            sy[-1][1], sy[-1][2] = MATRA[ch], False
        elif ch == "्" and sy:
            sy[-1][1], sy[-1][2] = "", False
        elif ch in ("ं", "ँ") and sy:
            sy[-1][1] += "n"; sy[-1][2] = False if sy[-1][1] != "an" else True
        elif ch == "ः" and sy:
            sy[-1][1] += "h"
        elif ch in IVOW:
            sy.append(["", IVOW[ch], False])
        elif ch in DIGITS:
            sy.append([DIGITS[ch], "", False])
        elif ch == "।":
            sy.append([".", "", False])
        else:
            sy.append([ch, "", False])
    # schwa deletion, right to left
    n = len(sy)
    for i in range(n - 1, 0, -1):
        if not sy[i][2]:
            continue
        if i == n - 1:
            sy[i][1] = ""
        elif sy[i-1][1] != "" and sy[i+1][1] != "":
            sy[i][1] = ""
    return "".join(c + v for c, v, _ in sy)

def fix_nukta(text):
    # merge base+nukta into one mapped letter before processing
    out, i = [], 0
    while i < len(text):
        if i + 1 < len(text) and text[i+1] == "़" and text[i] in NUKTA:
            out.append("\uE000" + text[i]); i += 2     # marker for nukta consonant
        else:
            out.append(text[i]); i += 1
    return "".join(out)

def hinglish(hindi):
    hindi = unicodedata.normalize("NFC", hindi)
    for k in sorted(LEXICON, key=len, reverse=True):
        hindi = hindi.replace(k, " \uE001" + LEXICON[k].replace(" ", "\uE002") + " ")
    hindi = hindi.replace("ज्ञ", "ग्य")
    words = []
    for w in hindi.split():
        if w.startswith("\uE001"):
            words.append(w[1:].replace("\uE002", " "))
            continue
        w = fix_nukta(w)
        # handle nukta marker: replace marker+char by a temp roman consonant
        w2 = []
        for ch in w:
            w2.append(ch)
        w = "".join(w2)
        # simple nukta substitution
        for base, rom in NUKTA.items():
            w = w.replace("\uE000" + base, base if False else base)
        words.append(roman_word(w.replace("\uE000", "")))
    return " ".join(words).upper()

# ---------- Models ----------
def load_asr(num_threads=4, provider="auto"):
    import sherpa_onnx
    prov = resolve_sherpa_provider(provider, probe_model=SENSEVOICE_MODEL)
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=SENSEVOICE_MODEL, tokens=SENSEVOICE_TOKENS,
        num_threads=num_threads, use_itn=True, language="auto", provider=prov)

def asr(rec, audio):
    s = rec.create_stream()
    s.accept_waveform(SR, audio)
    rec.decode_stream(s)
    r = s.result
    return r.text.strip(), (getattr(r, "lang", "") or "")

def asr_detailed(rec, audio):
    s = rec.create_stream()
    s.accept_waveform(SR, audio)
    rec.decode_stream(s)
    r = s.result
    return (
        r.text.strip(),
        (getattr(r, "lang", "") or ""),
        (getattr(r, "event", "") or ""),
        (getattr(r, "emotion", "") or ""),
    )

def load_mt(device="auto", compute_type="auto", intra_threads=4):
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    import ctranslate2
    from transformers import AutoTokenizer
    dev, ctype = resolve_ct2_config(device, compute_type)
    try:
        tr = ctranslate2.Translator(
            NLLB_DIR,
            device=dev,
            compute_type=ctype,
            intra_threads=intra_threads,
        )
    except (ValueError, RuntimeError):
        tr = ctranslate2.Translator(NLLB_DIR, device=dev, intra_threads=intra_threads)
    # Keep default SentencePiece behavior; fix_mistral_regex=True corrupts NllbTokenizer tokens.
    tok = AutoTokenizer.from_pretrained(NLLB_TOKENIZER, src_lang="zho_Hans")
    return tr, tok

def translate(mt, text, tgt, beam_size=2, max_decoding_length=72):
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
    return bool(re.search(r"[\u4e00-\u9fff]", text)) and l in ("", "zh", "yue", "minnan", "wuyu", "dialect")

# ---------- Display ----------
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
    ap.add_argument("--no-denoise", action="store_true",
                    help="Disable real-time speech noise cancellation")
    ap.add_argument("--denoise-model", default=DEFAULT_DENOISER_MODEL,
                    help="Path to sherpa-onnx speech denoiser ONNX model")
    a = ap.parse_args()

    print("Loading models...")
    rec, mt = load_asr(), load_mt()
    denoiser = load_stream_denoiser(a.denoise_model, enabled=not a.no_denoise)
    nr_tag = f"NR:{denoiser.name}" if denoiser else "NR:OFF"
    tgt = "hin_Deva" if a.out == "hinglish" else "eng_Latn"

    last = {"zh": "", "hi": ""}
    def run(blocks):
        audio = np.concatenate(blocks)
        pk = np.abs(audio).max()
        if pk > 0:
            audio = audio / pk * 0.8
        text, lang = asr(rec, audio)
        if not text:
            return None
        if not is_chinese(text, lang):
            return IGNORED
        out = translate(mt, text, tgt)
        last["zh"], last["hi"] = text, out
        return hinglish(out) if a.out == "hinglish" else out.upper()

    q = queue.Queue()
    def cb(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    history, partial, ignored = [], "", 0
    preroll = deque(maxlen=3)
    utt, in_utt, silence, since = [], False, 0, 0
    sil_blocks = int(a.silence * 10)

    def clean_block(raw_blk):
        return denoiser.process(raw_blk, SR) if denoiser is not None else raw_blk

    with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                        blocksize=BLOCK, callback=cb):
        print("Calibrating room noise - stay quiet for 1 second...")
        noise = []
        while len(noise) < 10:
            c = clean_block(q.get())
            if len(c) > 0:
                noise.append(rms(c))
        min_thresh = 0.004 if denoiser else 0.008
        thresh = a.thresh or max(min_thresh, float(np.median(noise)) * 3)
        info = ""
        render(history, partial, f"LISTENING | {nr_tag}", info)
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
