import argparse, queue, re, textwrap, threading, time
from collections import deque
import numpy as np

from esp32_mic import open_mic, SR, SAMPLES, WIFI_PORT
from lcd_hinglish import load_asr, asr, load_mt, rms, COLS, ROWS
from hinglish_tr import hinglish

BPS = SR / SAMPLES          # 31.25 blocks per second (32 ms per block)


class LineByLineLCD:
    """Drives a 16x2 (2-row) LCD so each completed sentence prints on the next line
    and scrolls up smoothly line-by-line, without ever blocking microphone listening."""

    def __init__(self, mic=None):
        self.mic = mic
        self.rows = ["", ""]
        self.filled = 0
        self.lock = threading.Lock()
        self.line_q = queue.Queue()
        self.status = ""
        self.info = ""
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            line, status, info = self.line_q.get()
            with self.lock:
                if self.filled == 0:
                    r0, r1 = line, ""
                    self.filled = 1
                elif self.filled == 1:
                    r0, r1 = self.rows[0], line
                    self.filled = 2
                else:
                    r0, r1 = self.rows[1], line
            self._emit(r0, r1, status=status, info=info)
            if not self.line_q.empty():
                # Step smoothly through multi-line sentences; speed up slightly if next sentence queued
                time.sleep(0.6 if self.line_q.qsize() > 2 else 1.2)

    def _emit(self, r0, r1, status=None, info=None):
        with self.lock:
            if status is not None:
                self.status = status
            if info is not None:
                self.info = info
            self.rows = [r0[:COLS], r1[:COLS]]
            if self.mic is not None:
                frame = f"{self.rows[0]}|{self.rows[1]}\n"
                self.mic.write(frame.encode("ascii", "replace"))

            print("\033[H\033[J", end="")
            print("+" + "-" * COLS + "+")
            for r in self.rows:
                print("|" + r.ljust(COLS) + "|")
            print("+" + "-" * COLS + "+")
            print(self.status, " (Ctrl+C to quit)")
            if self.info:
                print(self.info)

    def set_status_only(self, status, info=None):
        """Update terminal status line without clearing the sentences on the physical LCD."""
        with self.lock:
            self.status = status
            if info is not None:
                self.info = info
            print("\033[H\033[J", end="")
            print("+" + "-" * COLS + "+")
            for r in self.rows:
                print("|" + r.ljust(COLS) + "|")
            print("+" + "-" * COLS + "+")
            print(self.status, " (Ctrl+C to quit)")
            if self.info:
                print(self.info)

    def show_banner(self, line0, line1, status):
        with self.lock:
            self.filled = 0
        self._emit(line0, line1, status=status)

    def push_sentence(self, text, status, info=""):
        wrapped = textwrap.wrap(text.strip(), COLS)
        for line in wrapped:
            self.line_q.put((line, status, info))


def translate_from(mt, text, src_lang, tgt_lang):
    tr, tok = mt
    tok.src_lang = src_lang
    src = tok.convert_ids_to_tokens(tok.encode(text))
    out = tr.translate_batch([src], target_prefix=[[tgt_lang]])
    return tok.decode(tok.convert_tokens_to_ids(out[0].hypotheses[0][1:]))


def detect_speech_kind(text, lang_tag):
    l = (lang_tag or "").strip("<|>").lower()
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", text))
    if has_cjk or l in ("zh", "yue"):
        return "zh"
    if re.search(r"[A-Za-z]", text) or l == "en":
        return "en"
    return l or "other"


def run_continuous(wifi=None, udp_port=WIFI_PORT, port=None, src_mode="zh", out_mode="hinglish",
                   silence_sec=0.65, manual_thresh=0.0):
    print("Loading models...")
    rec = load_asr()
    need_mt = not (src_mode == "en" and out_mode == "en")
    mt = load_mt() if need_mt else None
    tgt = "hin_Deva" if out_mode == "hinglish" else "eng_Latn"

    mic = open_mic(port=port, wifi=wifi, udp_port=udp_port)
    mic.reset_input_buffer()
    link_label = f"UDP {wifi}:{udp_port}" if wifi else (f"Serial {port}" if port else "Laptop Mic")

    q = queue.Queue()

    def reader():
        while True:
            b = mic.read_block()
            if b is not None:
                q.put(b - np.mean(b))

    threading.Thread(target=reader, daemon=True).start()

    if wifi or port:
        print(f"Waiting for first audio packet from {link_label}...")
        warned = False
        while True:
            try:
                first_blk = q.get(timeout=3.5)
                break
            except queue.Empty:
                if not warned and wifi:
                    print(
                        f"\n[!] No UDP packets yet from {wifi}:{udp_port}.\n"
                        "    Make sure Windows Wi-Fi is connected to 'Translator-Pod' (password: 12345678)\n"
                        "    and did not auto-switch back to your internet Wi-Fi! Still waiting..."
                    )
                    warned = True
    else:
        first_blk = None

    print("Calibrating room noise - stay quiet for 1 second...")
    cal = ([rms(first_blk)] if first_blk is not None else []) + [rms(q.get()) for _ in range(int(BPS))]
    noise_ema = float(np.percentile(cal, 50))
    # Clamp threshold so an accidental cough/tap at boot never locks out later sentences
    thresh = manual_thresh or min(max(0.008, noise_ema * 3.0), 0.06)

    lcd = LineByLineLCD(mic)
    lcd.show_banner("READY - SPEAK", "", f"LISTENING [{link_label}] (thresh {thresh:.4f})")

    preroll = deque(maxlen=int(0.35 * BPS))
    sil_blocks = max(8, int(silence_sec * BPS))
    min_speech_blocks = max(5, int(0.22 * BPS))
    max_blocks = int(12 * BPS)

    utt = []
    in_utt = False
    silence = 0
    utt_peak = 0.0
    ignored = 0
    count = 0
    info = ""

    def process_utterance(blocks):
        nonlocal ignored, count, info
        if len(blocks) < min_speech_blocks:
            return
        audio = np.concatenate(blocks)
        pk = np.abs(audio).max()
        if pk > 0:
            audio = audio / pk * 0.8

        text, lang = asr(rec, audio)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return

        kind = detect_speech_kind(text, lang)
        if src_mode == "zh" and kind != "zh":
            ignored += 1
            lcd.set_status_only(
                f"LISTENING [{link_label}] | non-ZH skipped: {ignored} (use --src auto for EN+ZH) | lost: {mic.bad}",
                info,
            )
            return
        if src_mode == "en" and kind not in ("en", "zh"):
            ignored += 1
            return

        if kind == "zh":
            raw_out = translate_from(mt, text, "zho_Hans", tgt)
            final = hinglish(raw_out) if out_mode == "hinglish" else raw_out.upper()
            info = f"#{count+1} [ZH] {text}\n    [OUT] {raw_out} -> {final}"
        elif kind == "en":
            if out_mode == "en":
                final = text.upper()
                info = f"#{count+1} [EN] {final}"
            else:
                raw_out = translate_from(mt, text, "eng_Latn", "hin_Deva")
                final = hinglish(raw_out)
                info = f"#{count+1} [EN] {text}\n    [HI] {raw_out} -> {final}"
        else:
            ignored += 1
            return

        count += 1
        status = f"LISTENING [{link_label}] | sentences: {count} | thresh: {thresh:.4f} | lost: {mic.bad}"
        lcd.push_sentence(final, status, info)

    try:
        while True:
            blk = q.get()
            level = rms(blk)

            if not in_utt:
                # Prevent idle queue buildup if CPU was momentarily busy
                while q.qsize() > int(3 * BPS):
                    blk = q.get_nowait()
                    level = rms(blk)

                if level > thresh:
                    in_utt = True
                    utt = list(preroll) + [blk]
                    silence = 0
                    utt_peak = level
                    lcd.set_status_only(f"SPEAKING... [{link_label}] (level {level:.3f})")
                else:
                    preroll.append(blk)
                    # Gently adapt noise floor during silence so VAD never drifts or hangs
                    if not manual_thresh:
                        noise_ema = 0.985 * noise_ema + 0.015 * level
                        thresh = min(max(0.008, noise_ema * 3.2), 0.07)
                continue

            # Inside an active sentence
            utt.append(blk)
            if level > utt_peak:
                utt_peak = min(level, 0.5)

            # Count as active speech only if above noise threshold AND not >82% below speech peak
            still_speaking = (level > thresh) and (level > utt_peak * 0.18)
            silence = 0 if still_speaking else (silence + 1)

            if silence >= sil_blocks or len(utt) >= max_blocks:
                # Trim trailing silence blocks beyond a short tail for cleaner ASR
                trim = max(min_speech_blocks, len(utt) - max(0, silence - 4))
                finished_blocks = utt[:trim]
                in_utt = False
                utt = []
                silence = 0
                utt_peak = 0.0
                preroll.clear()

                lcd.set_status_only(f"TRANSLATING... [{link_label}]", info)
                process_utterance(finished_blocks)
                lcd.set_status_only(
                    f"LISTENING [{link_label}] | sentences: {count} | thresh: {thresh:.4f} | lost: {mic.bad}",
                    info,
                )
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wifi", default=None, help="ESP32 WiFi IP for UDP mic + 16x2 LCD, e.g. 192.168.4.1")
    ap.add_argument("--udp-port", type=int, default=WIFI_PORT, help="ESP32 UDP port (default: 5005)")
    ap.add_argument("--port", default=None, help="ESP32 USB serial port; omit both --wifi and --port to use laptop mic")
    ap.add_argument("--src", default="zh", choices=["zh", "en", "auto"],
                    help="Input speech language: 'zh' (Chinese only), 'en' (English), or 'auto' (both)")
    ap.add_argument("--out", default="hinglish", choices=["hinglish", "en"],
                    help="LCD output format: 'hinglish' or 'en'")
    ap.add_argument("--silence", type=float, default=0.65,
                    help="Pause duration in seconds that marks end of a sentence (default: 0.65)")
    ap.add_argument("--thresh", type=float, default=0.0,
                    help="Manual loudness threshold (0 = automatic adaptive threshold)")
    a = ap.parse_args()

    run_continuous(
        wifi=a.wifi,
        udp_port=a.udp_port,
        port=a.port,
        src_mode=a.src,
        out_mode=a.out,
        silence_sec=a.silence,
        manual_thresh=a.thresh,
    )
