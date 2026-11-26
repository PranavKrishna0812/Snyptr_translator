# Real-time Speech Translator

Python scripts for capturing speech from a Mac microphone or an ESP32 and
transcribing it with SenseVoice. The translation scripts use NLLB and can
display results in a terminal or send them to an LCD over the ESP32 connection.
Hindi output can optionally be transliterated to Hinglish.

## Requirements

Install the packages used by the scripts:

```bash
python -m pip install numpy sounddevice pyserial sherpa-onnx ctranslate2 transformers
```

For microphone access, make sure your operating system allows Python to use the
microphone. `pyserial` is only needed for an ESP32 USB serial connection.

## Model files

Model files are not included in this repository. The downloaded models and
Hugging Face cache are large, so `/models/` is excluded from Git. Place
compatible model files at these paths before running the transcription and
translation scripts:

- `models/sensevoice/model.int8.onnx`
- `models/sensevoice/tokens.txt`
- `models/nllb-ct2/` — a CTranslate2 NLLB model and its tokenizer files

The NLLB model used by the original local setup is
[`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M).
Check the model cards and licenses for any model files you download.

## Running

Run commands from the repository root so the scripts can find `models/`.

Test audio input and save a recording:

```bash
python src/esp32_mic.py --seconds 5
```

Use an ESP32 over USB serial or Wi-Fi by supplying `--port` or `--wifi`:

```bash
python src/esp32_mic.py --port /dev/tty.usbserial-XXXX
python src/esp32_mic.py --wifi 192.168.4.1
```

The live transcription and translation scripts are `src/lcd_live.py` and
`src/lcd_hinglish.py`. Run either with `--help` to see its options. These
scripts require the model files listed above.

## Included files

- `src/esp32_mic.py` — audio input from Mac, ESP32 USB serial, or ESP32 UDP
- `src/lcd_live.py` and `src/lcd_hinglish.py` — live transcription and
  translation
- `src/hinglish_tr.py` — Hindi-to-Hinglish transliteration
- `src/farfield_test.py` — microphone distance test
- `src/lcd_main.py` and `src/lcd_test.py` — standalone translation/LCD scripts
- `test_mic.wav` — sample recording
