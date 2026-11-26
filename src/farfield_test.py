import time
import re
import numpy as np
from esp32_mic import open_mic
from lcd_hinglish import load_asr, asr, rms

DISTANCES = [0.5, 1, 2, 3]   # metres
SECONDS = 10

print("Loading ASR...")
rec = load_asr()
mic = open_mic()             # Mac microphone
results = []

for d in DISTANCES:
    input(f"\nPhone at {d} m, Chinese clip playing. Press ENTER to record {SECONDS}s...")
    blocks, t0 = [], time.time()
    while time.time() - t0 < SECONDS:
        b = mic.read_block()
        if b is not None:
            blocks.append(b)
    audio = np.concatenate(blocks)
    level = rms(audio)
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * 0.8
    text, lang = asr(rec, audio)
    chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    print(f"  level {level:.4f} | lang {lang or '?'} | {chars} Chinese chars\n  {text}")
    results.append((d, level, chars))

print("\nDistance | mic level | Chinese chars recognised")
for d, lv, ch in results:
    print(f"{d:>6} m | {lv:.4f}    | {ch}")