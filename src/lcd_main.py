import argparse, queue, textwrap, threading
from collections import deque
import numpy as np

from esp32_mic import open_mic, SR, SAMPLES
from lcd_hinglish import (load_asr, asr, load_mt, translate,
                          is_chinese, rms, IGNORED, COLS, ROWS)
from hinglish_tr import hinglish

BPS = SR / SAMPLES          # blocks per second (31.25)


def render(history, partial, status, info, ser):
    rows = []
    for s in history[-6:]:
        rows += textwrap.wrap(s, COLS)
    if partial:
        rows += textwrap.wrap("~" + partial, COLS)
    rows = ([""] * ROWS + rows)[-ROWS:]

    if ser:                                   # send the 4 rows to the real LCD
        frame = "|".join(r[:COLS] for r in rows) + "\n"
        ser.write(frame.encode("ascii", "replace"))

    print("\033[H\033[J", end="")              # terminal copy of the LCD
    print("+" + "-" * COLS + "+")
    for r in rows:
        print("|" + r.ljust(COLS) + "|")
    print("+" + "-" * COLS + "+")
    print(status, " (Ctrl+C to quit)")
    if info:
        print(info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="ESP32 serial port; omit to use the Mac mic")
    ap.add_argument("--out", default="hinglish", choices=["hinglish", "en"])
    ap.add_argument("--silence", type=float, default=0.7)
    ap.add_argument("--thresh", type=float, default=0.0)
    a = ap.parse_args()

    print("Loading models...")
    rec, mt = load_asr(), load_mt()
    tgt = "hin_Deva" if a.out == "hinglish" else "eng_Latn"

    mic = open_mic(a.port)                     # open AFTER loading, so no stale audio
    ser = mic.ser if a.port else None
    if ser:
        ser.reset_input_buffer()

    q = queue.Queue()
    def reader():
        while True:
            b = mic.read_block()
            if b is not None:
                q.put(b)
    threading.Thread(target=reader, daemon=True).start()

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

    history, partial, ignored, info = [], "", 0, ""
    preroll = deque(maxlen=int(0.3 * BPS))
    sil_blocks = int(a.silence * BPS)
    max_blocks = int(15 * BPS)
    upd_blocks = int(0.6 * BPS)
    utt, in_utt, silence, since = [], False, 0, 0

    print("Calibrating room noise - stay quiet for 1 second...")
    noise = [rms(q.get()) for _ in range(int(BPS))]
    thresh = a.thresh or max(0.004, float(np.median(noise)) * 3)
    render(history, partial, f"LISTENING (threshold {thresh:.4f})", info, ser)

    try:
        while True:
            blk = q.get()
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

            if silence >= sil_blocks or len(utt) >= max_blocks:
                res = run(utt)
                if res is IGNORED:
                    ignored += 1
                elif res:
                    history.append(res)
                partial, in_utt, utt = "", False, []
                preroll.clear()
                info = f"ZH: {last['zh']}\nHI: {last['hi']}"
                render(history, partial, f"LISTENING | non-Chinese ignored: {ignored}", info, ser)
            elif since >= upd_blocks:
                since = 0
                res = run(utt)
                partial = "" if res is IGNORED or not res else res
                render(history, partial, "SPEAKING...", info, ser)
    except KeyboardInterrupt:
        print("\nStopped.")