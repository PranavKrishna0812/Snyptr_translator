import argparse, textwrap, time
import numpy as np
import sounddevice as sd

SENSEVOICE_MODEL  = "models/sensevoice/model.int8.onnx"
SENSEVOICE_TOKENS = "models/sensevoice/tokens.txt"
NLLB_DIR          = "models/nllb-ct2"
NLLB_TOKENIZER    = "models/nllb-ct2"

SR = 16000
COLS, ROWS = 20, 4

class VirtualLCD:
    def __init__(self, port=None):
        self.lines = [""] * ROWS
        self.ser = None
        if port:
            import serial
            self.ser = serial.Serial(port, 115200)
            time.sleep(2)

    def push(self, text):
        text = text.upper().strip()
        for row in textwrap.wrap(text, COLS) or [""]:
            self.lines = self.lines[1:] + [row]
        self.draw()
        if self.ser:
            for row in self.lines:
                self.ser.write((row + "\n").encode())

    def draw(self):
        print("\n+" + "-" * COLS + "+")
        for l in self.lines:
            print("|" + l.ljust(COLS) + "|")
        print("+" + "-" * COLS + "+")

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

def record():
    input("\nPress ENTER to start speaking...")
    frames = []
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                        callback=lambda d, f, t, s: frames.append(d.copy())):
        input("Recording... press ENTER to stop.")
    audio = np.concatenate(frames).flatten()
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * 0.8
    return audio

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="zh", choices=["zh", "en"])
    ap.add_argument("--port", default=None)
    a = ap.parse_args()

    print("Loading models...")
    rec = load_asr()
    mt = load_mt() if a.src == "zh" else None
    lcd = VirtualLCD(a.port)
    lcd.push("SYSTEM READY")

    while True:
        audio = record()
        t0 = time.time()
        text = asr(rec, audio)
        print(f"[ASR] {text}")
        if not text:
            lcd.push("NO SPEECH")
            continue
        out = translate(mt, text) if mt else text
        print(f"[EN ] {out}   ({time.time()-t0:.2f}s)")
        lcd.push(">>> " + out)
