import argparse, os, queue, re, socket, sys, textwrap, threading, time
from collections import deque
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

if "--airgap" in sys.argv:
    from security_offline import enforce_offline_env

    enforce_offline_env()

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
import numpy as np

from esp32_mic import open_mic, SR, SAMPLES, WIFI_PORT
from beamformer import VALID_MIC_MODES
from asr_engine import UnifiedASR, stitch_chinese_transcripts
from translator_engine import ClauseContextMerger, UnifiedTranslator
from context_engine import load_context_engine
from lcd_hinglish import load_asr, asr_detailed, load_mt, rms, COLS, ROWS
from hinglish_tr import hinglish
from dialect_normalizer import DialectNormalizer
from denoiser import DEFAULT_DENOISER_MODEL, load_offline_denoiser
from gates import (
    check_tibetan_gate,
    check_zh_gate,
    highpass_hz,
    is_valid_chinese,
    normalize_tag,
    passes_acoustic_gate,
    speech_band_energy_ratio,
)
from vad import DEFAULT_VAD_MODEL, load_frame_vad
from separator import DEFAULT_SEP_MODEL, load_separator
from lid import DEFAULT_LID_DIR, LanguageID, load_border_router, load_lid
from security_offline import SecureFrameAuth, enforce_offline_env, verify_airgapped_bundle
from tibetan_asr import DEFAULT_TIBETAN_CT2_DIR, TibetanWhisperCT2

BPS = SR / SAMPLES          # 31.25 blocks per second (32 ms per block)


def put_bounded_drop_oldest(q_obj: queue.Queue, item) -> bool:
    """Enqueue item into a bounded queue, dropping the oldest item if full."""
    dropped = False
    while True:
        try:
            q_obj.put_nowait(item)
            return dropped
        except queue.Full:
            try:
                q_obj.get_nowait()
                dropped = True
            except queue.Empty:
                pass


def strip_rollover_overlap(prev_zh: str, new_zh: str, max_overlap: int = 3) -> str:
    """Remove 1-3 duplicated Chinese chars across a rollover overlap boundary."""
    if not prev_zh or not new_zh:
        return new_zh
    limit = min(max_overlap, len(prev_zh), len(new_zh) - 1)
    for k in range(limit, 0, -1):
        if prev_zh.endswith(new_zh[:k]):
            return new_zh[k:]
    return new_zh


class LineByLineLCD:
    """Drives a 16x2 (2-row) LCD so translated text appears immediately on both rows
    and scrolls smoothly line-by-line, without ever blocking microphone listening."""

    def __init__(self, mic=None):
        self.mic = mic
        self.rows = ["", ""]
        self.filled = 0
        self.lock = threading.Lock()
        self.line_q = queue.Queue(maxsize=8)
        self.history = deque(maxlen=6)
        self.status = ""
        self.info = ""
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            l0, l1, status, info = self.line_q.get()
            with self.lock:
                if l1 is not None:
                    r0, r1 = l0, l1
                    self.filled = 2
                elif self.filled == 0:
                    r0, r1 = l0, ""
                    self.filled = 1
                elif self.filled == 1:
                    r0, r1 = self.rows[0], l0
                    self.filled = 2
                else:
                    r0, r1 = self.rows[1], l0
            self._emit(r0, r1, status=status, info=info)
            if not self.line_q.empty():
                qs = self.line_q.qsize()
                time.sleep(0.30 if qs > 3 else (0.55 if qs > 1 else 0.75))

    def _print_screen(self):
        print("\033[H\033[J", end="")
        print("+" + "-" * COLS + "+")
        for r in self.rows:
            print("|" + r.ljust(COLS) + "|")
        print("+" + "-" * COLS + "+")
        print(self.status, " (Ctrl+C to quit)")
        if self.info:
            print(self.info)
        if self.history:
            print("--- Recent ---")
            for h in self.history:
                print("  " + h)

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
            self._print_screen()

    def set_status_only(self, status, info=None):
        """Update terminal status line without clearing the sentences on the physical LCD."""
        with self.lock:
            self.status = status
            if info is not None:
                self.info = info
            self._print_screen()

    def show_banner(self, line0, line1, status):
        with self.lock:
            self.filled = 0
        self._emit(line0, line1, status=status)

    def push_sentence(self, text, status, info=""):
        clean = text.strip()
        if not clean:
            return
        wrapped = textwrap.wrap(clean, COLS)
        if not wrapped:
            return
        with self.lock:
            self.history.append(clean)
        if len(wrapped) == 1:
            put_bounded_drop_oldest(self.line_q, (wrapped[0], None, status, info))
        else:
            put_bounded_drop_oldest(self.line_q, (wrapped[0], wrapped[1], status, info))
            for line in wrapped[2:]:
                put_bounded_drop_oldest(self.line_q, (line, None, status, info))


def translate_from(mt, text, src_lang, tgt_lang, beam_size=2, max_decoding_length=72):
    if isinstance(mt, UnifiedTranslator):
        return mt.translate_nllb(
            text, src_lang, tgt_lang, beam_size=beam_size, max_decoding_length=max_decoding_length
        )
    tr, tok = mt
    tok.src_lang = src_lang
    src = tok.convert_ids_to_tokens(tok.encode(text))
    out = tr.translate_batch(
        [src],
        target_prefix=[[tgt_lang]],
        beam_size=beam_size,
        max_decoding_length=max_decoding_length,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
    )
    return tok.decode(tok.convert_tokens_to_ids(out[0].hypotheses[0][1:]))


def translate_chinese(mt, normalizer, text, lang_tag, out_mode, beam_size=2, pivot_yue=True, pivot_zh=True):
    """Normalize Chinese dialect text and translate via optimal route (Marian + NLLB pivot)."""
    if isinstance(mt, UnifiedTranslator):
        return mt.translate_chinese(
            text,
            lang_tag=lang_tag,
            out_mode=out_mode,
            beam_size=beam_size,
            pivot_yue=pivot_yue,
            pivot_zh=pivot_zh,
        )
    norm_text, detected = normalizer.analyze_and_normalize(text)
    tag = normalize_tag(lang_tag)
    pivot_en = ""
    if out_mode == "en":
        src_code = "yue_Hant" if tag == "yue" else "zho_Hans"
        out = translate_from(mt, norm_text, src_code, "eng_Latn", beam_size=beam_size)
        route = "YUE->EN" if tag == "yue" else "ZH->EN"
    elif tag == "yue":
        if pivot_yue:
            pivot_en = translate_from(mt, norm_text, "yue_Hant", "eng_Latn", beam_size=beam_size)
            out = translate_from(mt, pivot_en, "eng_Latn", "hin_Deva", beam_size=beam_size)
            route = "YUE->EN->HI"
        else:
            out = translate_from(mt, norm_text, "yue_Hant", "hin_Deva", beam_size=beam_size)
            route = "YUE->HI"
    elif pivot_zh:
        pivot_en = translate_from(mt, norm_text, "zho_Hans", "eng_Latn", beam_size=beam_size)
        out = translate_from(mt, pivot_en, "eng_Latn", "hin_Deva", beam_size=beam_size)
        route = "ZH->EN->HI"
    else:
        out = translate_from(mt, norm_text, "zho_Hans", "hin_Deva", beam_size=beam_size)
        route = "ZH->HI"
    return out, norm_text, detected, route, pivot_en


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
                   silence_sec=0.42, manual_thresh=0.0,
                   denoise=True, denoise_model=DEFAULT_DENOISER_MODEL,
                   vad_mode="silero", vad_thresh=0.32, max_utt_sec=3.0, vad_model=DEFAULT_VAD_MODEL,
                   sep_mode="auto", sep_model=DEFAULT_SEP_MODEL, sep_device="auto",
                   agc=False, use_lid=False, lid_dir=DEFAULT_LID_DIR, lid_backend="whisper",
                   beam_size=2, pivot_yue=True, acoustic_gate=True, max_latency_sec=5.0,
                   overlap_sec=0.16, asr_threads=0, mt_threads=0, always_denoise=False,
                   pivot_zh=True, asr_backend="auto", device="auto", mt_backend="auto",
                   mic_mode="sum", mic_spacing=4.0, clause_merge=True,
                   use_context_engine=False, highpass=True, highpass_cutoff=80.0,
                   enable_tibetan=False, tibetan_dir=str(DEFAULT_TIBETAN_CT2_DIR),
                   airgap=False, verify_manifest=False, psk_hex=None,
                   udp_out_host=None, udp_out_port=5006):
    if airgap:
        enforce_offline_env()
    if verify_manifest:
        ok_man, man_issues = verify_airgapped_bundle(
            [], manifest_path="models/manifest.json", verify_hashes=True
        )
        if not ok_man:
            raise RuntimeError(f"Offline bundle verification failed: {man_issues}")
        print("[+] Offline bundle SHA-256 manifest verified.")

    print("Loading models...")
    cores = os.cpu_count() or 4
    eff_asr_threads = asr_threads if asr_threads > 0 else (2 if cores <= 6 else 4)
    eff_mt_threads = mt_threads if mt_threads > 0 else (3 if cores <= 6 else 4)

    need_mt = not (src_mode == "en" and out_mode == "en")
    mt = (
        UnifiedTranslator(
            device=device,
            intra_threads=eff_mt_threads,
            mt_backend=mt_backend,
        )
        if need_mt
        else None
    )
    using_hymt3 = mt is not None and getattr(mt, "hymt3", None) is not None

    rec = UnifiedASR(
        backend=asr_backend,
        device=device,
        num_threads=eff_asr_threads,
        src_mode="zh" if src_mode == "bo" else src_mode,
        prefer_lightweight=using_hymt3,
    )
    normalizer = DialectNormalizer()
    clause_merger = ClauseContextMerger() if (clause_merge and src_mode in ("zh", "bo", "auto")) else None
    context_engine = load_context_engine(enabled=use_context_engine, device=device)
    denoiser = load_offline_denoiser(denoise_model, enabled=denoise, num_threads=1)
    frame_vad = load_frame_vad(vad_model, enabled=(vad_mode == "silero"))
    separator = load_separator(sep_model, enabled=(sep_mode != "off"), device=sep_device)
    if separator is not None and sep_mode == "auto" and separator.device_tag == "cpu":
        print("[!] MossFormer2 fell back to CPU; skipping in auto-mode to preserve real-time latency (use --sep-mode always to force).")
        separator = None

    eff_enable_bo = bool(enable_tibetan or src_mode == "bo")
    whisper_lid = None
    lid = None
    req_lid = (lid_backend or "whisper").strip().lower()
    if use_lid or req_lid in ("voxlingua", "auto") or eff_enable_bo:
        whisper_lid = load_lid(lid_dir, enabled=True, num_threads=eff_asr_threads)
        if req_lid in ("voxlingua", "auto") and src_mode != "en":
            lid = load_border_router(
                enable_tibetan=eff_enable_bo,
                provider=device,
                num_threads=2,
                fallback_whisper_lid=whisper_lid,
            )
        if lid is None and (use_lid or req_lid == "whisper") and src_mode in ("zh", "auto"):
            lid = whisper_lid

    tibetan_asr = None
    if eff_enable_bo:
        tib_path = Path(tibetan_dir)
        if (tib_path / "model.bin").is_file():
            tibetan_asr = TibetanWhisperCT2(
                model_dir=tib_path,
                device=device,
                intra_threads=eff_asr_threads,
            )
        elif src_mode == "bo":
            raise FileNotFoundError(
                f"Tibetan ASR model missing at {tib_path}; run: python download_models.py --with-tibetan"
            )
        else:
            print("[!] --tibetan enabled but Tibetan CT2 model not staged; run download_models.py --with-tibetan")

    frame_auth = SecureFrameAuth(psk_hex=psk_hex)
    udp_out_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if udp_out_host else None

    agc_ctrl = StreamingAGC() if agc else None
    agc_tag = "AGC:ON" if agc_ctrl is not None else "AGC:OFF"
    nr_tag = f"NR:{denoiser.name}({'all' if always_denoise else 'auto'})" if denoiser else "NR:OFF"
    vad_tag = "VAD:silero" if frame_vad else "VAD:rms"
    if separator is None:
        sep_tag = "SEP:OFF"
    elif sep_mode == "auto":
        sep_tag = f"SEP:{separator.device_tag}(auto)"
    else:
        sep_tag = f"SEP:{separator.device_tag}"
    lid_tag = f" | LID:{lid.name}" if lid is not None else ""
    bo_tag = " | BO:CT2" if tibetan_asr is not None else ""
    ctx_tag = " | CTX:Qwen" if context_engine is not None else ""
    mt_tag = f" | {mt.tag}" if mt is not None else ""
    pipe_tag = f"{rec.tag}{mt_tag} | {agc_tag} | {nr_tag} | {vad_tag} | {sep_tag}{lid_tag}{bo_tag}{ctx_tag}"
    if mt is not None:
        if out_mode == "hinglish" and pivot_zh:
            _, _, _, _, pivot_en_warm = translate_chinese(
                mt, normalizer, "你好。", "<|zh|>", "hinglish", beam_size=beam_size, pivot_zh=True
            )
            if not pivot_en_warm:
                translate_from(mt, "Hello.", "eng_Latn", "hin_Deva", beam_size=beam_size)
        else:
            tgt_warm = "hin_Deva" if out_mode == "hinglish" else "eng_Latn"
            translate_from(mt, "你好。", "zho_Hans", tgt_warm, beam_size=beam_size)

    mic = open_mic(
        port=port,
        wifi=wifi,
        udp_port=udp_port,
        mic_mode=mic_mode,
        mic_spacing_cm=mic_spacing,
    )
    mic.reset_input_buffer()
    link_label = f"UDP {wifi}:{udp_port}" if wifi else (f"Serial {port}" if port else "Laptop Mic")

    pcm_q = queue.Queue(maxsize=128)
    seg_q = queue.Queue(maxsize=8)
    asr_q = queue.Queue(maxsize=6)

    def reader():
        while True:
            if hasattr(mic, "read_block_with_stereo"):
                b, st = mic.read_block_with_stereo()
            else:
                b, st = mic.read_block(), None
            if b is not None:
                st_clean = st if st is not None else None
                put_bounded_drop_oldest(pcm_q, (b - np.mean(b), st_clean))

    threading.Thread(target=reader, daemon=True).start()

    if wifi or port:
        print(f"Waiting for first audio packet from {link_label}...")
        warned = False
        while True:
            try:
                first_blk, _ = pcm_q.get(timeout=3.5)
                break
            except queue.Empty:
                if not warned and wifi:
                    print(
                        f"\n[!] No UDP packets yet from {wifi}:{udp_port}.\n"
                        "    Make sure Wi-Fi is connected to 'Translator-Pod' (password: 12345678)\n"
                        "    and did not auto-switch back to internet Wi-Fi! Still waiting..."
                    )
                    warned = True
    else:
        first_blk = None

    def gain_audio(raw_seg):
        if agc_ctrl is None:
            return raw_seg
        agc_ctrl.reset()
        return agc_ctrl.process(raw_seg)

    lcd = LineByLineLCD(mic)
    thresh = manual_thresh
    noise_ema = 0.0
    min_thresh = 0.004 if denoiser else 0.008

    if frame_vad is not None:
        for _ in range(3):
            if pcm_q.qsize() > 0:
                pcm_q.get_nowait()
        lcd.show_banner("READY - SPEAK", "", f"LISTENING [{link_label}] ({pipe_tag})")
    else:
        print("Calibrating room noise - stay quiet for 1 second...")
        cal = []
        if first_blk is not None and len(first_blk) > 0:
            cal.append(rms(first_blk))
        while len(cal) < int(BPS):
            c, _ = pcm_q.get()
            if len(c) > 0:
                cal.append(rms(c))
        noise_ema = float(np.percentile(cal, 50))
        # Clamp threshold so an accidental cough/tap at boot never locks out later sentences
        thresh = manual_thresh or min(max(min_thresh, noise_ema * 3.0), 0.06)
        lcd.show_banner("READY - SPEAK", "", f"LISTENING [{link_label}] ({pipe_tag} | thresh {thresh:.4f})")

    pre_roll_frames = 6                                      # ~192 ms
    overlap_frames = max(1, int(round(overlap_sec * BPS)))   # ~160 ms rollover overlap
    sil_frames = max(4, int(round(silence_sec * BPS)))       # ~416 ms default pause
    max_frames = max(16, int(round(max_utt_sec * BPS)))      # ~3.0 s continuous rollover
    min_frames = 6                                           # ~192 ms minimum speech segment
    soft_frames = max(min_frames + 4, int(round(max_utt_sec * 0.65 * BPS)))
    onset_thresh = max(vad_thresh, 0.40)
    sustain_thresh = max(vad_thresh - 0.08, 0.28)
    onset_debounce = 2
    min_density = 0.20

    stats_lock = threading.Lock()
    ignored = 0
    count = 0
    dropped_segs = 0
    info = ""

    def listening_status():
        with stats_lock:
            c, d = count, dropped_segs
        t_part = "" if frame_vad is not None else f" | thresh: {thresh:.4f}"
        q_part = f" | Q:{seg_q.qsize()}/{asr_q.qsize()}"
        d_part = f" | drop:{d}" if d > 0 else ""
        return f"LISTENING [{link_label}] | {pipe_tag} | sentences: {c}{t_part}{q_part}{d_part} | lost: {mic.bad}"

    def _inc_ignored():
        nonlocal ignored
        with stats_lock:
            ignored += 1

    def queue_asr_candidate(text, lang, seen_texts, trk="", event_tag="", is_rollover=False, t_emit=None):
        text = re.sub(r"\s+", " ", text).strip()
        if not text or text in seen_texts:
            return False, "empty_or_dup"
        seen_texts.add(text)

        if src_mode == "bo":
            ok_bo, bo_reason = check_tibetan_gate(text, min_ratio=0.55, min_chars=2)
            if not ok_bo:
                _inc_ignored()
                return False, f"tibetan_{bo_reason}"
            kind = "bo"
        elif src_mode == "zh":
            ok_zh, _, reason = check_zh_gate(text, lang_tag=lang, event_tag=event_tag)
            if not ok_zh:
                _inc_ignored()
                return False, reason
            kind = "zh"
        else:
            kind = detect_speech_kind(text, lang, event_tag=event_tag)
            if src_mode == "en" and kind not in ("en", "zh"):
                _inc_ignored()
                return False, f"non_en ({lang})"
            if kind not in ("zh", "en"):
                _inc_ignored()
                return False, f"other ({lang})"

        put_bounded_drop_oldest(asr_q, (kind, text, lang, trk, is_rollover, t_emit))
        return True, "ok"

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

    def _run_asr_pass(sig, seen_texts, allow_sep=True, t_start=None, is_rollover=False, stereo_sig=None):
        pk = float(np.abs(sig).max())
        if pk < 1e-4:
            return False, None, False, "quiet"

        def _decode_primary(mono_audio, st_audio=None):
            if st_audio is not None and len(st_audio) == len(mono_audio) and st_audio.ndim == 2:
                batch_res = rec.transcribe_batch(
                    [mono_audio, st_audio[:, 0], st_audio[:, 1]], sr=SR
                )
                primary = batch_res[0]
                if src_mode == "zh":
                    valid_cands = [
                        (t, l, ev)
                        for t, l, ev, _ in batch_res
                        if is_valid_chinese(t, l, ev)
                    ]
                    if len(valid_cands) >= 2:
                        stitched = stitch_chinese_transcripts([c[0] for c in valid_cands])
                        if stitched:
                            return stitched, valid_cands[0][1], valid_cands[0][2], ""
                return primary
            return rec.transcribe(mono_audio, sr=SR)

        # Direct Tibetan ('bo') mode or VoxLingua/Whisper pre-ASR border routing
        if src_mode == "bo" and tibetan_asr is not None:
            bo_text, bo_lang, bo_ev, _ = tibetan_asr.transcribe_4tuple(sig, sr=SR)
            ok_bo, reason_bo = check_tibetan_gate(bo_text)
            if ok_bo:
                put_bounded_drop_oldest(asr_q, ("bo", bo_text, bo_lang, "", is_rollover, t_start))
                return True, (bo_text, bo_lang), False, "ok"
            _inc_ignored()
            return False, (bo_text, bo_lang), False, f"tibetan_{reason_bo}"

        if src_mode in ("zh", "auto") and lid is not None:
            if hasattr(lid, "route"):
                r_target, r_iso, _, r_reason = lid.route(sig, SR)
                if r_target == "reject":
                    _inc_ignored()
                    return False, ("", f"<|{r_iso}|>"), True, r_reason
                if r_target == "tibetan":
                    if tibetan_asr is not None:
                        bo_text, bo_lang, bo_ev, _ = tibetan_asr.transcribe_4tuple(sig, sr=SR)
                        ok_bo, reason_bo = check_tibetan_gate(bo_text)
                        if ok_bo:
                            put_bounded_drop_oldest(asr_q, ("bo", bo_text, bo_lang, "", is_rollover, t_start))
                            return True, (bo_text, bo_lang), False, "ok"
                        _inc_ignored()
                        return False, (bo_text, bo_lang), False, f"tibetan_{reason_bo}"
                    _inc_ignored()
                    return False, ("", "<|bo|>"), True, "tibetan_disabled"
                lid_lang = r_iso if r_iso in ("zh", "yue") else "zh"
            else:
                lid_lang = lid.detect(sig, SR)
            if not lid_lang:
                return False, None, False, "lid_empty"

            if lid_lang in ("zh", "yue"):
                diag = None
                last_reason = "no_match"
                if sep_mode != "always" or not allow_sep or separator is None:
                    raw_text, raw_lang, raw_ev, _ = _decode_primary(sig, stereo_sig)
                    raw_clean = re.sub(r"\s+", " ", raw_text).strip()
                    diag = (raw_clean, raw_lang)
                    ok_emit, last_reason = queue_asr_candidate(
                        raw_clean, raw_lang, seen_texts,
                        event_tag=raw_ev, is_rollover=is_rollover, t_emit=t_start,
                    )
                    if ok_emit:
                        return True, diag, False, "ok"

                if allow_sep and separator is not None and sep_mode != "off" and _within_sep_budget(t_start):
                    tracks = separator.active_tracks(sig, SR)
                    for t_idx, tr_audio in enumerate(tracks):
                        t_pk = float(np.abs(tr_audio).max())
                        if t_pk < 1e-4 or lid.detect(tr_audio, SR) not in ("zh", "yue"):
                            continue
                        text, lang, ev, _ = rec.transcribe(tr_audio, sr=SR)
                        trk = f"[T{t_idx+1}] " if len(tracks) > 1 else ""
                        ok_emit, last_reason = queue_asr_candidate(
                            text, lang, seen_texts, trk=trk,
                            event_tag=ev, is_rollover=is_rollover, t_emit=t_start,
                        )
                        if ok_emit:
                            return True, (text, lang), False, "ok"

                if sep_mode == "always" and diag is None:
                    raw_text, raw_lang, raw_ev, _ = _decode_primary(sig, stereo_sig)
                    raw_clean = re.sub(r"\s+", " ", raw_text).strip()
                    diag = (raw_clean, raw_lang)
                    ok_emit, last_reason = queue_asr_candidate(
                        raw_clean, raw_lang, seen_texts,
                        event_tag=raw_ev, is_rollover=is_rollover, t_emit=t_start,
                    )
                    if ok_emit:
                        return True, diag, False, "ok"

                raw_lang = diag[1] if diag else ""
                non_zh = normalize_tag(raw_lang) in ("en", "ja", "ko")
                return False, diag, non_zh, last_reason

            if allow_sep and separator is not None and sep_mode != "off" and _within_sep_budget(t_start):
                tracks = separator.active_tracks(sig, SR)
                if len(tracks) >= 2:
                    for t_idx, tr_audio in enumerate(tracks):
                        t_pk = float(np.abs(tr_audio).max())
                        if t_pk < 1e-4 or lid.detect(tr_audio, SR) not in ("zh", "yue"):
                            continue
                        text, lang, ev, _ = rec.transcribe(tr_audio, sr=SR)
                        trk = f"[T{t_idx+1}] "
                        ok_emit, _ = queue_asr_candidate(
                            text, lang, seen_texts, trk=trk,
                            event_tag=ev, is_rollover=is_rollover, t_emit=t_start,
                        )
                        if ok_emit:
                            return True, (text, lang), False, "ok"

            _inc_ignored()
            return False, ("", f"<|{lid_lang}|>"), True, f"lid:{lid_lang}"

        # Fast single-pass path (UnifiedASR: SenseVoice / CN-MultiDialect / Hybrid)
        raw_text, raw_lang, raw_ev, _ = _decode_primary(sig, stereo_sig)
        raw_clean = re.sub(r"\s+", " ", raw_text).strip()
        diag = (raw_clean, raw_lang)
        confirmed_non_zh = src_mode == "zh" and normalize_tag(raw_lang) in ("en", "ja", "ko")

        if not allow_sep or separator is None or sep_mode == "off" or not _within_sep_budget(t_start):
            emitted, reason = queue_asr_candidate(
                raw_clean, raw_lang, seen_texts,
                event_tag=raw_ev, is_rollover=is_rollover, t_emit=t_start,
            )
            return emitted, diag, (confirmed_non_zh and not emitted), reason

        if sep_mode == "auto" and _is_clean_solo(raw_clean, raw_lang, event_tag=raw_ev):
            emitted, reason = queue_asr_candidate(
                raw_clean, raw_lang, seen_texts,
                event_tag=raw_ev, is_rollover=is_rollover, t_emit=t_start,
            )
            if emitted:
                return True, diag, False, "ok"

        emitted = False
        last_reason = "no_match"
        tracks = separator.active_tracks(sig, SR)
        for t_idx, tr_audio in enumerate(tracks):
            t_pk = float(np.abs(tr_audio).max())
            if t_pk < 1e-4:
                continue
            text, lang, ev, _ = rec.transcribe(tr_audio, sr=SR)
            trk = f"[T{t_idx+1}] " if len(tracks) > 1 else ""
            ok_emit, last_reason = queue_asr_candidate(
                text, lang, seen_texts, trk=trk,
                event_tag=ev, is_rollover=is_rollover, t_emit=t_start,
            )
            if ok_emit:
                emitted = True
        if not emitted and raw_clean:
            emitted, last_reason = queue_asr_candidate(
                raw_clean, raw_lang, seen_texts,
                event_tag=raw_ev, is_rollover=is_rollover, t_emit=t_start,
            )
        return emitted, diag, (confirmed_non_zh and not emitted), ("ok" if emitted else last_reason)

    def asr_worker():
        nonlocal info
        while True:
            try:
                raw_audio, stereo_audio, is_rollover, t_emit, floor_rms = seg_q.get()
                if len(raw_audio) < int(0.19 * SR):
                    continue

                if highpass:
                    raw_audio = highpass_hz(raw_audio, SR, cutoff_hz=highpass_cutoff)

                if acoustic_gate:
                    ok_ac, ac_reason = passes_acoustic_gate(raw_audio, noise_floor_rms=floor_rms)
                    if not ok_ac:
                        with stats_lock:
                            info = f"[GATE] {ac_reason}"
                        continue

                proc_raw = gain_audio(raw_audio)
                sig = proc_raw
                if denoiser is not None and (
                    always_denoise or speech_band_energy_ratio(proc_raw, SR) < 0.65
                ):
                    sig = denoiser.process(proc_raw, SR)
                    if len(sig) == 0:
                        sig = proc_raw

                seen_texts = set()
                translated_any, last_diag, confirmed_non_zh, reason = _run_asr_pass(
                    sig,
                    seen_texts,
                    allow_sep=True,
                    t_start=t_emit,
                    is_rollover=is_rollover,
                    stereo_sig=stereo_audio,
                )

                # Fallback to raw segment if denoiser over-suppressed quiet speech
                if (
                    not translated_any
                    and not confirmed_non_zh
                    and sig is not proc_raw
                    and (time.perf_counter() - t_emit) <= (max_latency_sec * 0.65)
                ):
                    translated_any, raw_diag, _, raw_reason = _run_asr_pass(
                        proc_raw,
                        seen_texts,
                        allow_sep=False,
                        t_start=t_emit,
                        is_rollover=is_rollover,
                        stereo_sig=stereo_audio,
                    )
                    if raw_diag is not None and (last_diag is None or not last_diag[0]):
                        last_diag = raw_diag
                    if not translated_any:
                        reason = raw_reason

                if not translated_any:
                    diag_txt, diag_lang = last_diag if last_diag else ("", "?")
                    with stats_lock:
                        info = f"[DROP] {reason} [{diag_lang or '?'}]: {diag_txt!r}"
                        cur_info = info
                    lcd.set_status_only(listening_status(), cur_info)
            except Exception as exc:
                with stats_lock:
                    info = f"[ASR ERR] {exc}"

    def mt_worker():
        nonlocal count, info
        prev_zh = ""
        while True:
            try:
                kind, text, lang, trk, is_rollover, t_emit = asr_q.get()
                q_back = asr_q.qsize()
                eff_beam = 1 if q_back >= 2 else beam_size
                if kind == "zh":
                    if is_rollover and prev_zh:
                        text = strip_rollover_overlap(prev_zh, text)
                        if not text:
                            continue
                    prev_zh = text

                    if clause_merger is not None:
                        text = clause_merger.merge(text)
                    if context_engine is not None and text not in ("。", "."):
                        text = context_engine.disambiguate(text)

                    eff_pivot_zh = pivot_zh and (q_back < 4)

                    raw_out, norm_text, detected, route, pivot_en = translate_chinese(
                        mt,
                        normalizer,
                        text,
                        lang,
                        out_mode,
                        beam_size=eff_beam,
                        pivot_yue=pivot_yue,
                        pivot_zh=eff_pivot_zh,
                    )
                    if not any(ch.isalnum() or ord(ch) >= 0x0900 for ch in (raw_out or "")):
                        continue
                    final = hinglish(raw_out, source_chinese=text) if out_mode == "hinglish" else raw_out.upper()
                    if not final:
                        continue
                    if context_engine is not None:
                        context_engine.add_turn(trk or "Speaker", text, final)
                    lat_tag = f" [{int((time.perf_counter() - t_emit) * 1000)}ms]" if t_emit is not None else ""
                    dialect_note = f" | {normalizer.get_dialect_summary(detected)}" if detected else ""
                    norm_note = f" -> {norm_text}" if norm_text != text else ""
                    en_line = f"\n    [EN] {pivot_en}" if pivot_en else ""
                    with stats_lock:
                        count += 1
                        num = count
                        info = f"#{num} {trk}[{route}]{lat_tag}{dialect_note} {text}{norm_note}{en_line}\n    [OUT] {raw_out} -> {final}"
                        cur_info = info
                elif kind == "bo":
                    prev_zh = ""
                    if clause_merger is not None:
                        clause_merger.reset()
                    raw_out, route, pivot_en = mt.translate_tibetan(
                        text, out_mode=out_mode, beam_size=eff_beam
                    )
                    if not any(ch.isalnum() or ord(ch) >= 0x0900 for ch in (raw_out or "")):
                        continue
                    final = hinglish(raw_out) if out_mode == "hinglish" else raw_out.upper()
                    if not final:
                        continue
                    lat_tag = f" [{int((time.perf_counter() - t_emit) * 1000)}ms]" if t_emit is not None else ""
                    en_line = f"\n    [EN] {pivot_en}" if pivot_en else ""
                    with stats_lock:
                        count += 1
                        num = count
                        info = f"#{num} {trk}[{route}]{lat_tag} {text}{en_line}\n    [OUT] {raw_out} -> {final}"
                        cur_info = info
                else:
                    prev_zh = ""
                    if clause_merger is not None:
                        clause_merger.reset()
                    if out_mode == "en":
                        final = text.upper()
                        lat_tag = f" [{int((time.perf_counter() - t_emit) * 1000)}ms]" if t_emit is not None else ""
                        with stats_lock:
                            count += 1
                            num = count
                            info = f"#{num} {trk}[EN]{lat_tag} {final}"
                            cur_info = info
                    else:
                        raw_out = translate_from(mt, text, "eng_Latn", "hin_Deva", beam_size=beam_size)
                        if not any(ch.isalnum() or ord(ch) >= 0x0900 for ch in (raw_out or "")):
                            continue
                        final = hinglish(raw_out)
                        if not final:
                            continue
                        lat_tag = f" [{int((time.perf_counter() - t_emit) * 1000)}ms]" if t_emit is not None else ""
                        with stats_lock:
                            count += 1
                            num = count
                            info = f"#{num} {trk}[EN->HI]{lat_tag} {text}\n    [HI] {raw_out} -> {final}"
                            cur_info = info

                lcd.push_sentence(final, listening_status(), cur_info)
                if udp_out_sock is not None and udp_out_host:
                    udp_out_sock.sendto(
                        frame_auth.sign(final.encode("utf-8")),
                        (udp_out_host, int(udp_out_port)),
                    )
            except Exception as exc:
                with stats_lock:
                    info = f"[MT ERR] {exc}"

    threading.Thread(target=asr_worker, daemon=True).start()
    threading.Thread(target=mt_worker, daemon=True).start()

    def _enqueue_segment(seg_audio, is_rollover, floor_rms, stereo_seg=None):
        nonlocal dropped_segs
        if put_bounded_drop_oldest(
            seg_q, (seg_audio, stereo_seg, is_rollover, time.perf_counter(), floor_rms)
        ):
            with stats_lock:
                dropped_segs += 1

    try:
        if frame_vad is not None:
            pre_roll = deque(maxlen=pre_roll_frames)
            st_pre_roll = deque(maxlen=pre_roll_frames)
            active = []
            st_active = []
            pcm_buf = np.zeros(0, dtype=np.float32)
            st_buf = np.zeros((0, 2), dtype=np.float32)
            in_speech = False
            in_rollover = False
            silence_frames = 0
            onset_streak = 0
            speech_frames = 0
            noise_floor_rms = 0.003

            while True:
                blk, st_blk = pcm_q.get()
                pcm_buf = blk if len(pcm_buf) == 0 else np.concatenate([pcm_buf, blk])
                if st_blk is not None:
                    st_buf = st_blk if len(st_buf) == 0 else np.concatenate([st_buf, st_blk], axis=0)
                else:
                    st_buf = np.zeros((0, 2), dtype=np.float32)

                while len(pcm_buf) >= 512:
                    frame = np.ascontiguousarray(pcm_buf[:512], dtype=np.float32)
                    pcm_buf = pcm_buf[512:]
                    st_frame = None
                    if len(st_buf) >= 512:
                        st_frame = np.ascontiguousarray(st_buf[:512], dtype=np.float32)
                        st_buf = st_buf[512:]

                    level = rms(frame)
                    prob = frame_vad.predict(frame)

                    if not in_speech:
                        if prob < 0.35:
                            noise_floor_rms = 0.96 * noise_floor_rms + 0.04 * level
                        pre_roll.append(frame)
                        st_pre_roll.append(st_frame)

                        onset_min_rms = max(0.002, noise_floor_rms * 1.25)
                        if prob >= onset_thresh and level >= onset_min_rms:
                            onset_streak += 1
                            if onset_streak >= onset_debounce:
                                in_speech = True
                                in_rollover = False
                                onset_streak = 0
                                silence_frames = 0
                                speech_frames = onset_debounce
                                active = list(pre_roll)
                                st_active = [s for s in st_pre_roll if s is not None] if st_frame is not None else []
                                pre_roll.clear()
                                st_pre_roll.clear()
                                lcd.set_status_only(f"SPEAKING... [{link_label}] ({pipe_tag})")
                        else:
                            onset_streak = 0
                    else:
                        active.append(frame)
                        if st_frame is not None:
                            st_active.append(st_frame)
                        if prob >= sustain_thresh:
                            silence_frames = 0
                            speech_frames += 1
                        else:
                            silence_frames += 1

                        reached_end = silence_frames >= sil_frames
                        reached_max = len(active) >= max_frames
                        soft_hit = (len(active) >= soft_frames) and (silence_frames >= 2)
                        if reached_end or reached_max or soft_hit:
                            density = speech_frames / max(len(active), 1)
                            if len(active) >= min_frames and density >= min_density:
                                st_seg = (
                                    np.concatenate(st_active, axis=0)
                                    if len(st_active) == len(active)
                                    else None
                                )
                                _enqueue_segment(
                                    np.concatenate(active),
                                    is_rollover=in_rollover,
                                    floor_rms=noise_floor_rms,
                                    stereo_seg=st_seg,
                                )

                            if reached_end:
                                active.clear()
                                st_active.clear()
                                in_speech = False
                                in_rollover = False
                                silence_frames = 0
                                speech_frames = 0
                                lcd.set_status_only(listening_status(), info)
                            else:
                                active = active[-overlap_frames:]
                                st_active = st_active[-overlap_frames:] if len(st_active) >= overlap_frames else []
                                speech_frames = len(active)
                                silence_frames = 0
                                in_rollover = True
                                frame_vad.reset()
        else:
            preroll = deque(maxlen=pre_roll_frames)
            st_preroll = deque(maxlen=pre_roll_frames)
            utt = []
            st_utt = []
            in_utt = False
            in_rollover = False
            silence = 0
            utt_peak = 0.0
            min_speech_blocks = max(5, int(0.22 * BPS))

            while True:
                blk, st_blk = pcm_q.get()
                if len(blk) == 0:
                    continue
                level = rms(blk)

                if not in_utt:
                    if level > thresh:
                        in_utt = True
                        in_rollover = False
                        utt = list(preroll) + [blk]
                        st_utt = (
                            [s for s in st_preroll if s is not None] + [st_blk]
                            if st_blk is not None
                            else []
                        )
                        silence = 0
                        utt_peak = level
                        lcd.set_status_only(f"SPEAKING... [{link_label}] ({pipe_tag} | level {level:.3f})")
                    else:
                        preroll.append(blk)
                        st_preroll.append(st_blk)
                        if not manual_thresh:
                            noise_ema = 0.985 * noise_ema + 0.015 * level
                            thresh = min(max(min_thresh, noise_ema * 3.2), 0.07)
                    continue

                utt.append(blk)
                if st_blk is not None:
                    st_utt.append(st_blk)
                if level > utt_peak:
                    utt_peak = min(level, 0.5)

                still_speaking = (level > thresh) and (level > utt_peak * 0.18)
                silence = 0 if still_speaking else (silence + 1)

                reached_end = silence >= sil_frames
                reached_max = len(utt) >= max_frames
                if reached_end or reached_max:
                    trim = max(min_speech_blocks, len(utt) - max(0, silence - 4)) if reached_end else len(utt)
                    st_seg = (
                        np.concatenate(st_utt[:trim], axis=0)
                        if len(st_utt) >= trim
                        else None
                    )
                    _enqueue_segment(
                        np.concatenate(utt[:trim]),
                        is_rollover=in_rollover,
                        floor_rms=noise_ema,
                        stereo_seg=st_seg,
                    )
                    if reached_end:
                        in_utt = False
                        in_rollover = False
                        utt = []
                        st_utt = []
                        silence = 0
                        utt_peak = 0.0
                        preroll.clear()
                        st_preroll.clear()
                        lcd.set_status_only(listening_status(), info)
                    else:
                        utt = utt[-overlap_frames:]
                        st_utt = st_utt[-overlap_frames:] if len(st_utt) >= overlap_frames else []
                        silence = 0
                        in_rollover = True
    except KeyboardInterrupt:
        if mt is not None and hasattr(mt, "memory"):
            mt.memory.clear()
        if udp_out_sock is not None:
            udp_out_sock.close()
        print("\nStopped.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wifi", default=None, help="ESP32 WiFi IP for UDP mic + 16x2 LCD, e.g. 192.168.4.1")
    ap.add_argument("--udp-port", type=int, default=WIFI_PORT, help="ESP32 UDP port (default: 5005)")
    ap.add_argument("--port", default=None, help="ESP32 USB serial port; omit both --wifi and --port to use laptop mic")
    ap.add_argument("--src", default="zh", choices=["zh", "en", "bo", "auto"],
                    help="Input speech language: 'zh' (Chinese/dialects), 'en' (English), 'bo' (Tibetan), or 'auto'")
    ap.add_argument("--out", default="hinglish", choices=["hinglish", "en"],
                    help="LCD output format: 'hinglish' or 'en'")
    ap.add_argument("--silence", type=float, default=0.42,
                    help="Pause duration in seconds that marks end of a sentence (default: 0.42)")
    ap.add_argument("--thresh", type=float, default=0.0,
                    help="Manual loudness threshold (0 = automatic adaptive threshold)")
    ap.add_argument("--no-denoise", action="store_true",
                    help="Disable speech noise cancellation")
    ap.add_argument("--always-denoise", action="store_true",
                    help="Run DPDFNet4 on every segment instead of only noisy segments")
    ap.add_argument("--denoise-model", default=DEFAULT_DENOISER_MODEL,
                    help="Path to sherpa-onnx speech denoiser ONNX model (DPDFNet or GTCRN)")
    ap.add_argument("--vad", default="silero", choices=["silero", "rms"],
                    help="Voice activity detector: 'silero' (neural, default) or 'rms'")
    ap.add_argument("--vad-thresh", type=float, default=0.32,
                    help="Silero VAD speech probability threshold (default: 0.32)")
    ap.add_argument("--agc", action="store_true",
                    help="Enable automatic gain control boost inside ASR worker")
    ap.add_argument("--no-agc", action="store_true",
                    help="Disable automatic gain control boost (default)")
    ap.add_argument("--max-utt", type=float, default=3.0,
                    help="Max utterance length in seconds before zero-gap rollover (default: 3.0)")
    ap.add_argument("--overlap", type=float, default=0.16,
                    help="Overlap duration in seconds kept across continuous rollover cuts (default: 0.16)")
    ap.add_argument("--asr-threads", type=int, default=0,
                    help="ASR CPU threads (0 = auto: 2 on <=6-core boards, 4 otherwise)")
    ap.add_argument("--mt-threads", type=int, default=0,
                    help="MT CPU threads (0 = auto: 3 on <=6-core boards, 4 otherwise)")
    ap.add_argument("--no-separate", action="store_true",
                    help="Disable 2-speaker speech separation (alias for --sep-mode off)")
    ap.add_argument("--sep-mode", default="auto", choices=["auto", "always", "off"],
                    help="2-speaker separation mode: 'auto' (skip when audio is already clean solo speech), 'always', or 'off'")
    ap.add_argument("--sep-model", default=DEFAULT_SEP_MODEL,
                    help="Path to MossFormer2 2-speaker separation ONNX model")
    ap.add_argument("--sep-device", default="auto", choices=["auto", "cuda", "dml", "cpu"],
                    help="Execution provider for speech separation (default: auto)")
    ap.add_argument("--use-lid", action="store_true",
                    help="Enable pre-ASR spoken language gate")
    ap.add_argument("--no-lid", action="store_true",
                    help="Disable Whisper pre-ASR language gate (default)")
    ap.add_argument("--lid-backend", default="whisper", choices=["whisper", "voxlingua", "auto"],
                    help="Pre-ASR LID backend: whisper, voxlingua (blocks non-border langs + routes Tibetan), or auto")
    ap.add_argument("--lid-dir", default=DEFAULT_LID_DIR,
                    help="Directory containing LID ONNX files")
    ap.add_argument("--tibetan", action="store_true",
                    help="Enable Tibetan ('bo') CT2 Whisper routing alongside Chinese dialects")
    ap.add_argument("--beam-size", type=int, default=2,
                    help="CTranslate2 NMT beam size (default: 2)")
    ap.add_argument("--no-pivot-yue", action="store_true",
                    help="Disable English pivot (yue->en->hi) for Cantonese speech")
    ap.add_argument("--no-pivot-zh", action="store_true",
                    help="Disable English pivot (zh->en->hi) for Mandarin speech")
    ap.add_argument("--no-acoustic-gate", action="store_true",
                    help="Disable 200-3500 Hz spectral speech band / RMS acoustic gate")
    ap.add_argument("--max-latency", type=float, default=5.0,
                    help="Target max post-VAD processing budget in seconds (default: 5.0)")
    ap.add_argument("--asr", default="auto", choices=["auto", "sensevoice", "qwen3-0.6b", "multidialect", "hybrid"],
                    help="ASR backend: auto, sensevoice, qwen3-0.6b (22-dialect INT8 ONNX), multidialect (1.7B CUDA), or hybrid")
    ap.add_argument("--mt", default="auto", choices=["auto", "ct2", "hymt3"],
                    help="MT backend: auto, ct2 (Marian FP16 + NLLB LoRA-v2 INT8), or hymt3 (Hy-MT3-1.8B GGUF)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="Inference device for ASR and MT (default: auto)")
    ap.add_argument("--mic-mode", default="sum", choices=VALID_MIC_MODES,
                    help="Dual-mic combining mode for stereo ESP32-S3 pods (default: sum)")
    ap.add_argument("--mic-spacing", type=float, default=4.0,
                    help="Mic spacing in cm for cardioid beamforming (default: 4.0)")
    ap.add_argument("--no-clause-merge", action="store_true",
                    help="Disable <1ms dangling-clause context merging across brief speech pauses")
    ap.add_argument("--context-engine", action="store_true",
                    help="Enable optional Qwen2.5-0.5B context disambiguator (off by default for 8 GB Jetson)")
    ap.add_argument("--no-highpass", action="store_true",
                    help="Disable wind/rumble high-pass pre-filter")
    ap.add_argument("--highpass-cutoff", type=float, default=80.0,
                    help="High-pass cutoff frequency in Hz (default: 80.0; set 120.0 for windy mountain ridges)")
    ap.add_argument("--airgap", action="store_true",
                    help="Enforce strict offline HF/Transformers env flags at startup")
    ap.add_argument("--verify-manifest", action="store_true",
                    help="Verify SHA-256 checksums in models/manifest.json before loading models")
    ap.add_argument("--psk", default=None,
                    help="Optional 64-hex HMAC-SHA256 key (or SNYPTR_PSK_HEX) for wristband UDP frames")
    ap.add_argument("--udp-out-host", default=None,
                    help="Optional companion wristband UDP host receiving translated Hinglish frames")
    ap.add_argument("--udp-out-port", type=int, default=5006,
                    help="Optional companion wristband UDP port (default: 5006)")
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
        agc=(a.agc and not a.no_agc),
        use_lid=(a.use_lid and not a.no_lid),
        lid_backend=a.lid_backend,
        lid_dir=a.lid_dir,
        tibetan_dir=str(DEFAULT_TIBETAN_CT2_DIR),
        enable_tibetan=a.tibetan,
        beam_size=a.beam_size,
        pivot_yue=not a.no_pivot_yue,
        acoustic_gate=not a.no_acoustic_gate,
        max_latency_sec=a.max_latency,
        overlap_sec=a.overlap,
        asr_threads=a.asr_threads,
        mt_threads=a.mt_threads,
        always_denoise=a.always_denoise,
        pivot_zh=not a.no_pivot_zh,
        asr_backend=a.asr,
        mt_backend=a.mt,
        device=a.device,
        mic_mode=a.mic_mode,
        mic_spacing=a.mic_spacing,
        clause_merge=not a.no_clause_merge,
        use_context_engine=a.context_engine,
        highpass=not a.no_highpass,
        highpass_cutoff=a.highpass_cutoff,
        airgap=a.airgap,
        verify_manifest=a.verify_manifest,
        psk_hex=a.psk,
        udp_out_host=a.udp_out_host,
        udp_out_port=a.udp_out_port,
    )
