import argparse, queue, re, textwrap, threading, time
from collections import deque
import numpy as np

from esp32_mic import open_mic, SR, SAMPLES, WIFI_PORT
from lcd_hinglish import load_asr, asr_detailed, load_mt, rms, COLS, ROWS
from hinglish_tr import hinglish
from dialect_normalizer import DialectNormalizer
from gates import passes_acoustic_gate, check_zh_gate, is_valid_chinese, normalize_tag
from denoiser import DEFAULT_DENOISER_MODEL, load_stream_denoiser
from vad import DEFAULT_VAD_MODEL, load_silero_vad
from separator import DEFAULT_SEP_MODEL, load_separator
from lid import DEFAULT_LID_DIR, load_lid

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


def translate_from(mt, text, src_lang, tgt_lang, beam_size=1, max_decoding_length=96):
    tr, tok = mt
    tok.src_lang = src_lang
    src = tok.convert_ids_to_tokens(tok.encode(text))
    out = tr.translate_batch(
        [src],
        target_prefix=[[tgt_lang]],
        beam_size=beam_size,
        max_decoding_length=max_decoding_length,
    )
    return tok.decode(tok.convert_tokens_to_ids(out[0].hypotheses[0][1:]))


def translate_chinese(mt, normalizer, text, lang_tag, out_mode, beam_size=1, pivot_yue=True):
    """Normalize Chinese dialect text and translate via optimal route (English pivot for Cantonese)."""
    norm_text, detected = normalizer.analyze_and_normalize(text)
    tag = normalize_tag(lang_tag)
    if tag == "yue":
        if out_mode == "en":
            out = translate_from(mt, norm_text, "yue_Hant", "eng_Latn", beam_size=beam_size)
            route = "YUE->EN"
        elif pivot_yue:
            en = translate_from(mt, norm_text, "yue_Hant", "eng_Latn", beam_size=beam_size)
            out = translate_from(mt, en, "eng_Latn", "hin_Deva", beam_size=beam_size)
            route = "YUE->EN->HI"
        else:
            out = translate_from(mt, norm_text, "yue_Hant", "hin_Deva", beam_size=beam_size)
            route = "YUE->HI"
    else:
        tgt = "hin_Deva" if out_mode == "hinglish" else "eng_Latn"
        out = translate_from(mt, norm_text, "zho_Hans", tgt, beam_size=beam_size)
        route = "ZH->HI" if out_mode == "hinglish" else "ZH->EN"
    return out, norm_text, detected, route


def detect_speech_kind(text, lang_tag, event_tag=""):
    if is_valid_chinese(text, lang_tag, event_tag):
        return "zh"
    if re.search(r"[A-Za-z]", text):
        return "en"
    return "other"


class StreamingAGC:
    """Fast-attack, slow-release automatic gain control for quiet/far-field speech."""

    def __init__(self, target_rms=0.08, min_active_rms=0.0008, max_gain=8.0,
                 attack=0.25, release=0.015):
        self.target_rms = float(target_rms)
        self.min_active_rms = float(min_active_rms)
        self.max_gain = float(max_gain)
        self.attack = float(attack)
        self.release = float(release)
        self.gain = 1.0

    def reset(self):
        self.gain = 1.0

    def process(self, blk: np.ndarray) -> np.ndarray:
        if len(blk) == 0:
            return blk
        r = rms(blk)
        if r > self.min_active_rms:
            desired = min(self.max_gain, self.target_rms / r)
        else:
            desired = min(self.max_gain, 4.0)
        alpha = self.attack if desired < self.gain else self.release
        self.gain = (1.0 - alpha) * self.gain + alpha * desired
        out = blk * np.float32(self.gain)
        over = np.abs(out) > 0.85
        if np.any(over):
            out = np.where(
                over,
                np.sign(out) * (0.85 + 0.10 * np.tanh((np.abs(out) - 0.85) / 0.10)),
                out,
            )
        return np.ascontiguousarray(out, dtype=np.float32)


def run_continuous(wifi=None, udp_port=WIFI_PORT, port=None, src_mode="zh", out_mode="hinglish",
                   silence_sec=0.65, manual_thresh=0.0,
                   denoise=True, denoise_model=DEFAULT_DENOISER_MODEL,
                   vad_mode="silero", vad_thresh=0.32, max_utt_sec=4.0, vad_model=DEFAULT_VAD_MODEL,
                   sep_mode="auto", sep_model=DEFAULT_SEP_MODEL, sep_device="auto",
                   agc=True, use_lid=True, lid_dir=DEFAULT_LID_DIR,
                   beam_size=1, pivot_yue=True, acoustic_gate=True, max_latency_sec=5.0):
    print("Loading models...")
    rec = load_asr()
    normalizer = DialectNormalizer()
    denoiser = load_stream_denoiser(denoise_model, enabled=denoise)
    vad = load_silero_vad(
        vad_model,
        enabled=(vad_mode == "silero"),
        threshold=vad_thresh,
        min_silence_duration=silence_sec,
        max_speech_duration=max_utt_sec,
    )
    separator = load_separator(sep_model, enabled=(sep_mode != "off"), device=sep_device)
    lid = load_lid(lid_dir, enabled=(use_lid and src_mode == "zh"))
    agc_ctrl = StreamingAGC() if agc else None
    agc_tag = "AGC:ON" if agc_ctrl is not None else "AGC:OFF"
    nr_tag = f"NR:{denoiser.name}" if denoiser else "NR:OFF"
    vad_tag = "VAD:silero" if vad else "VAD:rms"
    if separator is None:
        sep_tag = "SEP:OFF"
    elif sep_mode == "auto":
        sep_tag = f"SEP:{separator.device_tag}(auto)"
    else:
        sep_tag = f"SEP:{separator.device_tag}"
    lid_tag = " | LID:whisper" if lid is not None else ""
    pipe_tag = f"{agc_tag} | {nr_tag} | {vad_tag} | {sep_tag}{lid_tag}"
    need_mt = not (src_mode == "en" and out_mode == "en")
    mt = load_mt() if need_mt else None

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

    def clean_block(raw_blk):
        if denoiser is None:
            return raw_blk
        return denoiser.process(raw_blk, SR)

    def gain_block(raw_blk):
        if agc_ctrl is None:
            return raw_blk
        return agc_ctrl.process(raw_blk)

    lcd = LineByLineLCD(mic)
    thresh = manual_thresh
    noise_ema = 0.0
    min_thresh = 0.004 if denoiser else 0.008

    if vad is not None:
        if first_blk is not None:
            clean_block(gain_block(first_blk))
        for _ in range(5):
            clean_block(gain_block(q.get()))
        lcd.show_banner("READY - SPEAK", "", f"LISTENING [{link_label}] ({pipe_tag})")
    else:
        print("Calibrating room noise - stay quiet for 1 second...")
        cal = []
        if first_blk is not None:
            c = clean_block(gain_block(first_blk))
            if len(c) > 0:
                cal.append(rms(c))
        while len(cal) < int(BPS):
            c = clean_block(gain_block(q.get()))
            if len(c) > 0:
                cal.append(rms(c))
        noise_ema = float(np.percentile(cal, 50))
        # Clamp threshold so an accidental cough/tap at boot never locks out later sentences
        thresh = manual_thresh or min(max(min_thresh, noise_ema * 3.0), 0.06)
        lcd.show_banner("READY - SPEAK", "", f"LISTENING [{link_label}] ({pipe_tag} | thresh {thresh:.4f})")

    preroll = deque(maxlen=int(0.35 * BPS))
    raw_preroll = deque(maxlen=int(0.35 * BPS))
    raw_ring = deque(maxlen=int(12 * BPS))
    sil_blocks = max(8, int(silence_sec * BPS))
    min_speech_blocks = max(5, int(0.22 * BPS))
    max_blocks = int(max_utt_sec * BPS)

    utt = []
    raw_utt = []
    in_utt = False
    silence = 0
    utt_peak = 0.0
    ignored = 0
    count = 0
    info = ""

    def listening_status():
        t_part = "" if vad is not None else f" | thresh: {thresh:.4f}"
        return f"LISTENING [{link_label}] | {pipe_tag} | sentences: {count}{t_part} | lost: {mic.bad}"

    def emit_recognition(text, lang, seen_texts, trk="", event_tag="", t_start=None):
        nonlocal ignored, count, info
        text = re.sub(r"\s+", " ", text).strip()
        if not text or text in seen_texts:
            return False
        seen_texts.add(text)

        kind = detect_speech_kind(text, lang, event_tag=event_tag)
        if src_mode == "zh" and kind != "zh":
            ignored += 1
            return False
        if src_mode == "en" and kind not in ("en", "zh"):
            ignored += 1
            return False

        if kind == "zh":
            raw_out, norm_text, detected, route = translate_chinese(
                mt,
                normalizer,
                text,
                lang,
                out_mode,
                beam_size=beam_size,
                pivot_yue=pivot_yue,
            )
            final = hinglish(raw_out, source_chinese=text) if out_mode == "hinglish" else raw_out.upper()
            lat_tag = f" [{int((time.perf_counter() - t_start) * 1000)}ms]" if t_start is not None else ""
            dialect_note = f" | {normalizer.get_dialect_summary(detected)}" if detected else ""
            norm_note = f" -> {norm_text}" if norm_text != text else ""
            info = f"#{count+1} {trk}[{route}]{lat_tag}{dialect_note} {text}{norm_note}\n    [OUT] {raw_out} -> {final}"
        elif kind == "en":
            if out_mode == "en":
                final = text.upper()
                lat_tag = f" [{int((time.perf_counter() - t_start) * 1000)}ms]" if t_start is not None else ""
                info = f"#{count+1} {trk}[EN]{lat_tag} {final}"
            else:
                raw_out = translate_from(mt, text, "eng_Latn", "hin_Deva", beam_size=beam_size)
                final = hinglish(raw_out)
                lat_tag = f" [{int((time.perf_counter() - t_start) * 1000)}ms]" if t_start is not None else ""
                info = f"#{count+1} {trk}[EN->HI]{lat_tag} {text}\n    [HI] {raw_out} -> {final}"
        else:
            ignored += 1
            return False

        count += 1
        lcd.push_sentence(final, listening_status(), info)
        return True

    def _is_clean_solo(text, lang_tag, event_tag=""):
        cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
        latin = len(re.findall(r"[A-Za-z]", text))
        if src_mode == "zh":
            return is_valid_chinese(text, lang_tag, event_tag) and cjk >= 2 and latin == 0
        if src_mode == "en":
            return cjk == 0 and latin >= 3
        return (is_valid_chinese(text, lang_tag, event_tag) and cjk >= 2 and latin == 0) or (
            cjk == 0 and latin >= 3
        )

    def _within_sep_budget(t_start):
        return t_start is None or (time.perf_counter() - t_start) <= (max_latency_sec * 0.65)

    def _run_asr_pass(sig, seen_texts, allow_sep=True, t_start=None):
        nonlocal ignored
        pk = float(np.abs(sig).max())
        if pk < 1e-4:
            return False, None, False

        if acoustic_gate:
            ok, _ = passes_acoustic_gate(sig)
            if not ok:
                return False, None, False

        # Pre-ASR Spoken Language ID gate for strict Chinese-only mode (--src zh)
        if src_mode == "zh" and lid is not None:
            lid_lang = lid.detect(sig, SR)
            if not lid_lang:
                return False, None, False

            if lid_lang in ("zh", "yue"):
                diag = None
                if sep_mode != "always" or not allow_sep or separator is None:
                    raw_text, raw_lang, raw_ev, _ = asr_detailed(rec, sig / pk * 0.8)
                    raw_clean = re.sub(r"\s+", " ", raw_text).strip()
                    diag = (raw_clean, raw_lang)
                    if emit_recognition(raw_clean, raw_lang, seen_texts, event_tag=raw_ev, t_start=t_start):
                        return True, diag, False

                if allow_sep and separator is not None and sep_mode != "off" and _within_sep_budget(t_start):
                    tracks = separator.active_tracks(sig, SR)
                    for t_idx, tr_audio in enumerate(tracks):
                        t_pk = float(np.abs(tr_audio).max())
                        if t_pk < 1e-4 or lid.detect(tr_audio, SR) not in ("zh", "yue"):
                            continue
                        text, lang, ev, _ = asr_detailed(rec, tr_audio / t_pk * 0.8)
                        trk = f"[T{t_idx+1}] " if len(tracks) > 1 else ""
                        if emit_recognition(text, lang, seen_texts, trk=trk, event_tag=ev, t_start=t_start):
                            return True, (text, lang), False

                if sep_mode == "always" and diag is None:
                    raw_text, raw_lang, raw_ev, _ = asr_detailed(rec, sig / pk * 0.8)
                    raw_clean = re.sub(r"\s+", " ", raw_text).strip()
                    diag = (raw_clean, raw_lang)
                    if emit_recognition(raw_clean, raw_lang, seen_texts, event_tag=raw_ev, t_start=t_start):
                        return True, diag, False

                raw_lang = diag[1] if diag else ""
                non_zh = normalize_tag(raw_lang) in ("en", "ja", "ko")
                return False, diag, non_zh

            # Non-Chinese audio: never run SenseVoice directly on sig; only separate genuine 2-speaker overlap
            if allow_sep and separator is not None and sep_mode != "off" and _within_sep_budget(t_start):
                tracks = separator.active_tracks(sig, SR)
                if len(tracks) >= 2:
                    for t_idx, tr_audio in enumerate(tracks):
                        t_pk = float(np.abs(tr_audio).max())
                        if t_pk < 1e-4 or lid.detect(tr_audio, SR) not in ("zh", "yue"):
                            continue
                        text, lang, ev, _ = asr_detailed(rec, tr_audio / t_pk * 0.8)
                        trk = f"[T{t_idx+1}] "
                        if emit_recognition(text, lang, seen_texts, trk=trk, event_tag=ev, t_start=t_start):
                            return True, (text, lang), False

            ignored += 1
            return False, ("", f"<|{lid_lang}|>"), True

        # Standard path (--src auto / --src en / --no-lid)
        raw_text, raw_lang, raw_ev, _ = asr_detailed(rec, sig / pk * 0.8)
        raw_clean = re.sub(r"\s+", " ", raw_text).strip()
        diag = (raw_clean, raw_lang)
        confirmed_non_zh = src_mode == "zh" and normalize_tag(raw_lang) in ("en", "ja", "ko")

        if not allow_sep or separator is None or sep_mode == "off" or not _within_sep_budget(t_start):
            emitted = emit_recognition(raw_clean, raw_lang, seen_texts, event_tag=raw_ev, t_start=t_start)
            return emitted, diag, (confirmed_non_zh and not emitted)

        if sep_mode == "auto" and _is_clean_solo(raw_clean, raw_lang, event_tag=raw_ev):
            if emit_recognition(raw_clean, raw_lang, seen_texts, event_tag=raw_ev, t_start=t_start):
                return True, diag, False

        emitted = False
        tracks = separator.active_tracks(sig, SR)
        for t_idx, tr_audio in enumerate(tracks):
            t_pk = float(np.abs(tr_audio).max())
            if t_pk < 1e-4:
                continue
            text, lang, ev, _ = asr_detailed(rec, tr_audio / t_pk * 0.8)
            trk = f"[T{t_idx+1}] " if len(tracks) > 1 else ""
            if emit_recognition(text, lang, seen_texts, trk=trk, event_tag=ev, t_start=t_start):
                emitted = True
        if not emitted and raw_clean:
            emitted = emit_recognition(raw_clean, raw_lang, seen_texts, event_tag=raw_ev, t_start=t_start)
        return emitted, diag, (confirmed_non_zh and not emitted)

    def process_audio(audio, raw_audio=None):
        nonlocal info
        if len(audio) < int(0.22 * SR):
            return False
        t_start = time.perf_counter()
        seen_texts = set()

        translated_any, last_diag, confirmed_non_zh = _run_asr_pass(
            audio, seen_texts, allow_sep=True, t_start=t_start
        )

        # Fallback to pre-denoised AGC audio if denoiser over-suppressed quiet/phone speech
        if (
            not translated_any
            and not confirmed_non_zh
            and denoiser is not None
            and raw_audio is not None
            and len(raw_audio) >= int(0.22 * SR)
            and (time.perf_counter() - t_start) <= (max_latency_sec * 0.65)
        ):
            translated_any, raw_diag, _ = _run_asr_pass(
                raw_audio, seen_texts, allow_sep=False, t_start=t_start
            )
            if raw_diag is not None and (last_diag is None or not last_diag[0]):
                last_diag = raw_diag

        if not translated_any:
            if src_mode == "zh":
                lcd.set_status_only(
                    f"LISTENING [{link_label}] | {pipe_tag} | sentences: {count} | non-ZH ignored: {ignored} | lost: {mic.bad}",
                    info,
                )
            else:
                diag_txt, diag_lang = last_diag if last_diag else ("", "?")
                info = f"[SKIP] ASR=[{diag_lang or '?'}] {diag_txt!r} | rms={rms(audio):.4f}"
                lcd.set_status_only(listening_status(), info)
        return translated_any

    try:
        if vad is not None:
            was_speaking = False
            while True:
                blk = q.get()
                if not vad.is_speech:
                    dropped = False
                    while q.qsize() > int(3 * BPS):
                        blk = q.get_nowait()
                        dropped = True
                    if dropped:
                        if agc_ctrl is not None:
                            agc_ctrl.reset()
                        if denoiser is not None:
                            denoiser.reset()
                        vad.reset()
                        raw_ring.clear()

                blk = gain_block(blk)
                raw_ring.append(blk)
                blk = clean_block(blk)
                if len(blk) == 0:
                    continue

                segments = vad.accept(blk)
                speaking = vad.is_speech
                if speaking and not was_speaking:
                    lcd.set_status_only(f"SPEAKING... [{link_label}] ({pipe_tag})")
                    was_speaking = True

                if segments:
                    raw_cat = np.concatenate(list(raw_ring)) if raw_ring else None
                    tail = 0 if vad.is_speech else int(silence_sec * SR)
                    for seg_audio in segments:
                        raw_seg = None
                        if raw_cat is not None and len(raw_cat) >= len(seg_audio):
                            end = max(len(seg_audio), len(raw_cat) - tail)
                            start = max(0, end - len(seg_audio))
                            raw_seg = raw_cat[start:end]
                        lcd.set_status_only(f"TRANSLATING... [{link_label}] ({pipe_tag})", info)
                        process_audio(seg_audio, raw_audio=raw_seg)
                    was_speaking = vad.is_speech
                    if not was_speaking:
                        lcd.set_status_only(listening_status(), info)
                elif not speaking and was_speaking:
                    was_speaking = False
                    lcd.set_status_only(listening_status(), info)
        else:
            while True:
                blk = q.get()

                if not in_utt:
                    # Prevent idle queue buildup if CPU was momentarily busy
                    dropped = False
                    while q.qsize() > int(3 * BPS):
                        blk = q.get_nowait()
                        dropped = True
                    if dropped:
                        if agc_ctrl is not None:
                            agc_ctrl.reset()
                        if denoiser is not None:
                            denoiser.reset()

                    raw_blk = gain_block(blk)
                    blk = clean_block(raw_blk)
                    if len(blk) == 0:
                        continue
                    level = rms(blk)

                    if level > thresh:
                        in_utt = True
                        utt = list(preroll) + [blk]
                        raw_utt = list(raw_preroll) + [raw_blk]
                        silence = 0
                        utt_peak = level
                        lcd.set_status_only(f"SPEAKING... [{link_label}] ({pipe_tag} | level {level:.3f})")
                    else:
                        preroll.append(blk)
                        raw_preroll.append(raw_blk)
                        # Gently adapt noise floor during silence so VAD never drifts or hangs
                        if not manual_thresh:
                            noise_ema = 0.985 * noise_ema + 0.015 * level
                            thresh = min(max(min_thresh, noise_ema * 3.2), 0.07)
                    continue

                raw_blk = gain_block(blk)
                blk = clean_block(raw_blk)
                if len(blk) == 0:
                    continue
                level = rms(blk)

                # Inside an active sentence
                utt.append(blk)
                raw_utt.append(raw_blk)
                if level > utt_peak:
                    utt_peak = min(level, 0.5)

                # Count as active speech only if above noise threshold AND not >82% below speech peak
                still_speaking = (level > thresh) and (level > utt_peak * 0.18)
                silence = 0 if still_speaking else (silence + 1)

                if silence >= sil_blocks or len(utt) >= max_blocks:
                    # Trim trailing silence blocks beyond a short tail for cleaner ASR
                    trim = max(min_speech_blocks, len(utt) - max(0, silence - 4))
                    finished_blocks = utt[:trim]
                    finished_raw = raw_utt[:trim]
                    in_utt = False
                    utt = []
                    raw_utt = []
                    silence = 0
                    utt_peak = 0.0
                    preroll.clear()
                    raw_preroll.clear()

                    lcd.set_status_only(f"TRANSLATING... [{link_label}] ({pipe_tag})", info)
                    process_audio(np.concatenate(finished_blocks), raw_audio=np.concatenate(finished_raw))
                    lcd.set_status_only(listening_status(), info)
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
    ap.add_argument("--no-denoise", action="store_true",
                    help="Disable real-time speech noise cancellation")
    ap.add_argument("--denoise-model", default=DEFAULT_DENOISER_MODEL,
                    help="Path to sherpa-onnx speech denoiser ONNX model (DPDFNet or GTCRN)")
    ap.add_argument("--vad", default="silero", choices=["silero", "rms"],
                    help="Voice activity detector: 'silero' (neural, default) or 'rms'")
    ap.add_argument("--vad-thresh", type=float, default=0.32,
                    help="Silero VAD speech probability threshold (default: 0.32)")
    ap.add_argument("--no-agc", action="store_true",
                    help="Disable automatic gain control boost before VAD/denoiser")
    ap.add_argument("--max-utt", type=float, default=4.0,
                    help="Max utterance length in seconds before chunking (default: 4.0)")
    ap.add_argument("--no-separate", action="store_true",
                    help="Disable 2-speaker speech separation (alias for --sep-mode off)")
    ap.add_argument("--sep-mode", default="auto", choices=["auto", "always", "off"],
                    help="2-speaker separation mode: 'auto' (skip when audio is already clean solo speech), 'always', or 'off'")
    ap.add_argument("--sep-model", default=DEFAULT_SEP_MODEL,
                    help="Path to MossFormer2 2-speaker separation ONNX model")
    ap.add_argument("--sep-device", default="auto", choices=["auto", "cuda", "dml", "cpu"],
                    help="Execution provider for speech separation (default: auto)")
    ap.add_argument("--no-lid", action="store_true",
                    help="Disable Whisper-tiny pre-ASR Chinese language gate in --src zh mode")
    ap.add_argument("--lid-dir", default=DEFAULT_LID_DIR,
                    help="Directory containing Whisper-tiny int8 LID ONNX files")
    ap.add_argument("--beam-size", type=int, default=1,
                    help="CTranslate2 NMT beam size (default: 1 for fast greedy decoding)")
    ap.add_argument("--no-pivot-yue", action="store_true",
                    help="Disable English pivot (yue->en->hi) for Cantonese speech")
    ap.add_argument("--no-acoustic-gate", action="store_true",
                    help="Disable 200-3500 Hz spectral speech band / RMS acoustic gate")
    ap.add_argument("--max-latency", type=float, default=5.0,
                    help="Target max post-VAD processing budget in seconds (default: 5.0)")
    a = ap.parse_args()

    run_continuous(
        wifi=a.wifi,
        udp_port=a.udp_port,
        port=a.port,
        src_mode=a.src,
        out_mode=a.out,
        silence_sec=a.silence,
        manual_thresh=a.thresh,
        denoise=not a.no_denoise,
        denoise_model=a.denoise_model,
        vad_mode=a.vad,
        vad_thresh=a.vad_thresh,
        max_utt_sec=a.max_utt,
        sep_mode="off" if a.no_separate else a.sep_mode,
        sep_model=a.sep_model,
        sep_device=a.sep_device,
        agc=not a.no_agc,
        use_lid=not a.no_lid,
        lid_dir=a.lid_dir,
        beam_size=a.beam_size,
        pivot_yue=not a.no_pivot_yue,
        acoustic_gate=not a.no_acoustic_gate,
        max_latency_sec=a.max_latency,
    )
