import argparse, os, textwrap, queue, time
from collections import deque

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
import numpy as np
import sounddevice as sd
from denoiser import DEFAULT_DENOISER_MODEL, load_stream_denoiser

SENSEVOICE_MODEL  = "models/sensevoice/model.int8.onnx"
SENSEVOICE_TOKENS = "models/sensevoice/tokens.txt"
NLLB_DIR          = "models/nllb-ct2"
NLLB_TOKENIZER    = "models/nllb-ct2"

SR = 16000
BLOCK = 1600            # 100 ms per block
COLS, ROWS = 16, 2

def load_asr():
    import sherpa_onnx
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=SENSEVOICE_MODEL, tokens=SENSEVOICE_TOKENS,
        num_threads=4, use_itn=True, language="auto")

def asr(rec, audio):
    s = rec.create_stream()
    s.accept_waveform(SR, audio)
    rec.decode_stream(s)
    return s.result.text.strip()

def load_mt():
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    import ctranslate2
    from transformers import AutoTokenizer
    tr = ctranslate2.Translator(NLLB_DIR, device="cpu")
    tok = AutoTokenizer.from_pretrained(NLLB_TOKENIZER, src_lang="zho_Hans")
    return tr, tok

def translate(mt, text):
    tr, tok = mt
    src = tok.convert_ids_to_tokens(tok.encode(text))
    out = tr.translate_batch([src], target_prefix=[["eng_Latn"]])
    tgt = out[0].hypotheses[0][1:]
    return tok.decode(tok.convert_tokens_to_ids(tgt))

def render(history, partial, status):
    rows = []
    for s in history[-6:]:
        rows += textwrap.wrap(s.upper(), COLS)
    if partial:
        rows += textwrap.wrap(("~" + partial).upper(), COLS)
    rows = rows[-ROWS:]
    rows = [""] * (ROWS - len(rows)) + rows
    print("\033[H\033[J", end="")          # clear screen, redraw in place
    print("+" + "-" * COLS + "+")
    for r in rows:
        print("|" + r.ljust(COLS) + "|")
    print("+" + "-" * COLS + "+")
    print(status, "  (Ctrl+C to quit)")

def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="zh", choices=["zh", "en"])
    ap.add_argument("--silence", type=float, default=0.7, help="pause (s) that ends a sentence")
    ap.add_argument("--thresh", type=float, default=0.0, help="manual loudness threshold")
    ap.add_argument("--no-denoise", action="store_true",
                    help="Disable real-time speech noise cancellation")
    ap.add_argument("--denoise-model", default=DEFAULT_DENOISER_MODEL,
                    help="Path to sherpa-onnx speech denoiser ONNX model")
    a = ap.parse_args()

    print("Loading models...")
    rec = load_asr()
    denoiser = load_stream_denoiser(a.denoise_model, enabled=not a.no_denoise)
    nr_tag = f"NR:{denoiser.name}" if denoiser else "NR:OFF"
    mt = load_mt() if a.src == "zh" else None

    def run(blocks):
        audio = np.concatenate(blocks)
        peak = np.abs(audio).max()
        if peak > 0:
            audio = audio / peak * 0.8
        text = asr(rec, audio)
        if text and mt:
            text = translate(mt, text)
        return text

    q = queue.Queue()
    def cb(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    history, partial = [], ""
    preroll = deque(maxlen=3)
    utt, in_utt, silence, since = [], False, 0, 0
    silence_blocks = int(a.silence * 10)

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
        render(history, partial, f"LISTENING | {nr_tag} (threshold {thresh:.4f})")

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

                if silence >= silence_blocks or len(utt) >= 150:   # sentence finished
                    text = run(utt)
                    if text:
                        history.append(text)
                    partial, in_utt, utt = "", False, []
                    preroll.clear()
                    render(history, partial, f"LISTENING | {nr_tag}")
                elif since >= 6:                                    # live update
                    since = 0
                    partial = run(utt)
                    render(history, partial, f"SPEAKING... | {nr_tag}")
        except KeyboardInterrupt:
            print("\nStopped.")
