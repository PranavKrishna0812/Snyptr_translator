import argparse
import time
import re
import numpy as np
from esp32_mic import open_mic, SR
from lcd_hinglish import load_asr, asr, rms
from denoiser import DEFAULT_DENOISER_MODEL, load_offline_denoiser

DISTANCES = [0.5, 1, 2, 3]   # metres
SECONDS = 10

ap = argparse.ArgumentParser(description="Far-field microphone distance benchmark")
ap.add_argument("--no-denoise", action="store_true",
                help="Disable offline speech noise cancellation")
ap.add_argument("--denoise-model", default=DEFAULT_DENOISER_MODEL,
                help="Path to sherpa-onnx speech denoiser ONNX model")
a = ap.parse_args()

print("Loading ASR...")
rec = load_asr()
denoiser = load_offline_denoiser(a.denoise_model, enabled=not a.no_denoise)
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
    raw_level = rms(audio)
    if denoiser is not None:
        audio = denoiser.process(audio, SR)
    den_level = rms(audio)
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * 0.8
    text, lang = asr(rec, audio)
    chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    level_info = (
        f"raw {raw_level:.4f} -> denoised {den_level:.4f}"
        if denoiser is not None
        else f"level {raw_level:.4f}"
    )
    print(f"  {level_info} | lang {lang or '?'} | {chars} Chinese chars\n  {text}")
    results.append((d, raw_level, den_level, chars))

print("\nDistance | raw level | denoised level | Chinese chars recognised")
for d, raw_lv, den_lv, ch in results:
    print(f"{d:>6} m | {raw_lv:.4f}    | {den_lv:.4f}         | {ch}")