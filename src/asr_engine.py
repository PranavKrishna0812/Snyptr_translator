"""Unified ASR engine combining SenseVoiceSmall (fast edge INT8/CUDA) and ASLP-lab/CN-MultiDialect-ASR (Qwen3-ASR-1.7B)."""

import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from gates import NOISE_EVENT_TAGS, is_valid_chinese, normalize_tag
except ImportError:
    from src.gates import NOISE_EVENT_TAGS, is_valid_chinese, normalize_tag

SR = 16000
DEFAULT_SENSEVOICE_DIR = "models/sensevoice"
DEFAULT_QWEN3_06B_DIR = "models/asr/qwen3-asr-0.6B-int8"
DEFAULT_MULTIDIALECT_DIR = "models/cn-multidialect-asr"
BORDER_HOTWORDS = "哨所,实控线,实际控制线,铁丝网,巡逻,前推,后撤,无人机,地堡,掩体,印军"


def cuda_memory_info_gb() -> tuple[float, float]:
    """Return (free_gb, total_gb) for CUDA device 0, or (0.0, 0.0) if unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0, 0.0
        free_b, total_b = torch.cuda.mem_get_info(0)
        gb = 1024.0 ** 3
        return free_b / gb, total_b / gb
    except Exception:
        return 0.0, 0.0


def resolve_sherpa_provider(device: str = "auto") -> str:
    """Resolve sherpa-onnx execution provider ('cuda' or 'cpu') safely without noisy probe errors."""
    req = (device or "auto").strip().lower()
    if req == "cpu":
        return "cpu"
    try:
        import onnxruntime as ort

        has_cuda_ep = "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        has_cuda_ep = False

    if req == "cuda":
        return "cuda" if has_cuda_ep else "cpu"
    return "cuda" if has_cuda_ep else "cpu"


def lang_to_sensevoice_tag(lang: str) -> str:
    """Map Qwen3-ASR / model language labels to SenseVoice-style <|...|> tags."""
    raw = (lang or "").strip()
    if not raw:
        return ""
    if raw.startswith("<|") and raw.endswith("|>"):
        return raw.lower()
    norm = raw.lower()
    mapping = {
        "chinese": "<|zh|>",
        "mandarin": "<|zh|>",
        "putonghua": "<|zh|>",
        "zh": "<|zh|>",
        "cantonese": "<|yue|>",
        "yue": "<|yue|>",
        "english": "<|en|>",
        "en": "<|en|>",
        "japanese": "<|ja|>",
        "ja": "<|ja|>",
        "korean": "<|ko|>",
        "ko": "<|ko|>",
        "hindi": "<|hi|>",
        "hi": "<|hi|>",
        "wuu": "<|wuyu|>",
        "wu": "<|wuyu|>",
        "nan": "<|minnan|>",
        "minnan": "<|minnan|>",
        "min": "<|minnan|>",
        "hokkien": "<|minnan|>",
    }
    if norm in mapping:
        return mapping[norm]
    return f"<|{norm}|>"


def _cjk_only(text: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf0-9]", text or ""))


def stitch_chinese_transcripts(candidates: list[str]) -> str:
    """Merge multi-mic or multi-track Chinese transcripts across boundary overlaps (>= 2 Hanzi)."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        s = re.sub(r"\s+", " ", (c or "")).strip()
        if s and s not in seen:
            seen.add(s)
            cleaned.append(s)

    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]

    merged = max(cleaned, key=lambda s: (len(_cjk_only(s)), s == cleaned[0]))
    for other in cleaned:
        if other == merged:
            continue
        m_cjk = _cjk_only(merged)
        o_cjk = _cjk_only(other)
        if not o_cjk or o_cjk in m_cjk:
            continue
        if m_cjk in o_cjk:
            merged = other
            continue

        max_k = min(len(m_cjk), len(o_cjk))
        best_suffix = 0
        for k in range(max_k, 1, -1):
            if m_cjk[-k:] == o_cjk[:k]:
                best_suffix = k
                break
        if best_suffix >= 2:
            merged = merged.rstrip("。！？!?，, ") + o_cjk[best_suffix:]
            continue

        best_prefix = 0
        for k in range(max_k, 1, -1):
            if o_cjk[-k:] == m_cjk[:k]:
                best_prefix = k
                break
        if best_prefix >= 2:
            merged = o_cjk[:-best_prefix] + merged.lstrip("。！？!?，, ")

    return merged


def _normalize_audio(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    arr = np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)
    if arr.size == 0:
        return arr
    pk = float(np.abs(arr).max())
    if pk > 1.5:
        arr = arr / np.float32(32768.0)
        pk = float(np.abs(arr).max())
    if pk > 1e-5:
        arr = np.ascontiguousarray(arr / np.float32(pk) * np.float32(0.8), dtype=np.float32)
    return arr


class SenseVoiceEngine:
    """Fast SenseVoiceSmall ONNX ASR supporting single and multi-stream batch decoding."""

    def __init__(
        self,
        model_dir: str = DEFAULT_SENSEVOICE_DIR,
        num_threads: int = 4,
        device: str = "auto",
        language: str = "auto",
        use_itn: bool = True,
    ):
        import sherpa_onnx

        base = Path(model_dir)
        int8_path = base / "model.int8.onnx"
        fp32_path = base / "model.onnx"
        model_path = int8_path if int8_path.is_file() else fp32_path
        tokens_path = base / "tokens.txt"
        if not model_path.is_file() or not tokens_path.is_file():
            raise FileNotFoundError(
                f"SenseVoice assets missing in '{model_dir}' (expected model.int8.onnx and tokens.txt)."
            )

        provider = resolve_sherpa_provider(device)
        try:
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_path),
                tokens=str(tokens_path),
                num_threads=int(num_threads),
                use_itn=use_itn,
                language=language,
                provider=provider,
            )
            self.provider = provider
        except Exception:
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_path),
                tokens=str(tokens_path),
                num_threads=int(num_threads),
                use_itn=use_itn,
                language=language,
                provider="cpu",
            )
            self.provider = "cpu"
        self.name = "SenseVoice"

    def transcribe(
        self, audio: np.ndarray, sr: int = SR
    ) -> tuple[str, str, str, str]:
        arr = _normalize_audio(audio)
        if arr.size == 0:
            return "", "", "", ""
        stream = self.recognizer.create_stream()
        stream.accept_waveform(sr, arr)
        self.recognizer.decode_stream(stream)
        r = stream.result
        return (
            r.text.strip(),
            (getattr(r, "lang", "") or ""),
            (getattr(r, "event", "") or ""),
            (getattr(r, "emotion", "") or ""),
        )

    def transcribe_batch(
        self, audio_list: list[np.ndarray], sr: int = SR
    ) -> list[tuple[str, str, str, str]]:
        if not audio_list:
            return []
        streams = []
        valid_indices = []
        results: list[tuple[str, str, str, str]] = [("", "", "", "")] * len(audio_list)
        for idx, audio in enumerate(audio_list):
            arr = _normalize_audio(audio)
            if arr.size == 0:
                continue
            s = self.recognizer.create_stream()
            s.accept_waveform(sr, arr)
            streams.append(s)
            valid_indices.append(idx)
        if streams:
            self.recognizer.decode_streams(streams)
            for idx, s in zip(valid_indices, streams):
                r = s.result
                results[idx] = (
                    r.text.strip(),
                    (getattr(r, "lang", "") or ""),
                    (getattr(r, "event", "") or ""),
                    (getattr(r, "emotion", "") or ""),
                )
        return results


class CNMultiDialectEngine:
    """18-dialect Chinese ASR powered by ASLP-lab/CN-MultiDialect-ASR (Qwen3-ASR-1.7B)."""

    def __init__(
        self,
        model_path: str = DEFAULT_MULTIDIALECT_DIR,
        device: str = "auto",
        dtype: str = "auto",
        max_inference_batch_size: int = 4,
        max_new_tokens: int = 256,
        force_language: Optional[str] = None,
    ):
        import torch
        from qwen_asr import Qwen3ASRModel

        resolved_path = os.path.abspath(model_path) if os.path.isdir(model_path) else model_path
        req_dev = (device or "auto").strip().lower()
        if req_dev == "cpu":
            target_dev = "cpu"
        elif torch.cuda.is_available():
            target_dev = "cuda:0"
        elif req_dev == "cuda":
            raise RuntimeError("CUDA requested for CN-MultiDialect-ASR, but torch.cuda.is_available() is False.")
        else:
            target_dev = "cpu"

        if target_dev.startswith("cuda"):
            free_gb, total_gb = cuda_memory_info_gb()
            if free_gb > 0.0 and free_gb < 4.5:
                print(
                    f"[!] Warning: CUDA free memory is {free_gb:.1f} GB / {total_gb:.1f} GB. "
                    "CN-MultiDialect-ASR (1.7B) needs ~4.0-4.8 GB; consider --asr sensevoice if OOM occurs."
                )
            if dtype == "auto":
                bf16_ok = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
                torch_dtype = torch.bfloat16 if bf16_ok else torch.float16
            elif dtype in ("bf16", "bfloat16"):
                torch_dtype = torch.bfloat16
            elif dtype in ("fp16", "float16", "half"):
                torch_dtype = torch.float16
            else:
                torch_dtype = torch.float32
        else:
            torch_dtype = torch.float32

        self.device = target_dev
        self.dtype = torch_dtype
        self.force_language = force_language
        self.provider = "cuda" if target_dev.startswith("cuda") else "cpu"
        self.name = "CN-MultiDialect-ASR"

        self._torch = torch
        self.model = Qwen3ASRModel.from_pretrained(
            resolved_path,
            dtype=torch_dtype,
            device_map=target_dev,
            max_inference_batch_size=max_inference_batch_size,
            max_new_tokens=max_new_tokens,
        )

    def transcribe(
        self, audio: np.ndarray, sr: int = SR, context: str = ""
    ) -> tuple[str, str, str, str]:
        arr = _normalize_audio(audio)
        if arr.size == 0:
            return "", "", "", ""
        with self._torch.inference_mode():
            results = self.model.transcribe(
                audio=(arr, int(sr)),
                context=context,
                language=self.force_language,
            )
        item = results[0] if results else None
        text = (getattr(item, "text", "") or "").strip()
        lang = (getattr(item, "language", "") or "").strip()
        return text, lang_to_sensevoice_tag(lang), "", ""

    def transcribe_batch(
        self, audio_list: list[np.ndarray], sr: int = SR, context: str = ""
    ) -> list[tuple[str, str, str, str]]:
        if not audio_list:
            return []
        prepared = []
        valid_idx = []
        out: list[tuple[str, str, str, str]] = [("", "", "", "")] * len(audio_list)
        for idx, audio in enumerate(audio_list):
            arr = _normalize_audio(audio)
            if arr.size == 0:
                continue
            prepared.append((arr, int(sr)))
            valid_idx.append(idx)
        if prepared:
            with self._torch.inference_mode():
                results = self.model.transcribe(
                    audio=prepared,
                    context=context,
                    language=self.force_language,
                )
            for idx, item in zip(valid_idx, results):
                text = (getattr(item, "text", "") or "").strip()
                lang = (getattr(item, "language", "") or "").strip()
                out[idx] = (text, lang_to_sensevoice_tag(lang), "", "")
        return out


def _resolve_qwen3_onnx_files(root: Path) -> tuple[Path, Path, Path, Path]:
    def _first(candidates: tuple[str, ...]) -> Path:
        for pat in candidates:
            hits = sorted(root.rglob(pat))
            if hits:
                return hits[0]
        raise FileNotFoundError(f"Missing Qwen3-ASR ONNX file ({candidates}) under {root}")

    conv = _first(("conv_frontend.onnx",))
    enc = _first(("encoder.int8.onnx", "encoder.onnx"))
    dec = _first(("decoder.int8.onnx", "decoder.onnx"))
    tok_dir: Optional[Path] = None
    for tok_name in ("tokenizer.json", "tokenizer_config.json", "vocab.json"):
        hits = sorted(root.rglob(tok_name))
        if hits:
            tok_dir = hits[0].parent
            break
    if tok_dir is None:
        raise FileNotFoundError(f"Missing Qwen3-ASR tokenizer files under {root}")
    return conv, enc, dec, tok_dir


def has_qwen3_06b_asr(model_dir: str = DEFAULT_QWEN3_06B_DIR) -> bool:
    """Return True if quantized Qwen3-ASR-0.6B INT8 ONNX assets are present locally."""
    root = Path(model_dir)
    if not root.is_dir():
        return False
    try:
        _resolve_qwen3_onnx_files(root)
        return True
    except FileNotFoundError:
        return False


class Qwen3ASROnnxEngine:
    """Compact 22-dialect Chinese + multilingual ASR via Qwen3-ASR-0.6B INT8 ONNX (sherpa-onnx)."""

    def __init__(
        self,
        model_dir: str = DEFAULT_QWEN3_06B_DIR,
        device: str = "auto",
        num_threads: int = 4,
        hotwords: str = BORDER_HOTWORDS,
        max_new_tokens: int = 128,
        forced_language: Optional[str] = None,
    ):
        import sherpa_onnx

        root = Path(model_dir)
        conv, enc, dec, tok_dir = _resolve_qwen3_onnx_files(root)
        provider = resolve_sherpa_provider(device)
        kwargs = dict(
            conv_frontend=str(conv),
            encoder=str(enc),
            decoder=str(dec),
            tokenizer=str(tok_dir),
            hotwords=hotwords or "",
            num_threads=int(num_threads),
            sample_rate=SR,
            feature_dim=128,
            max_total_len=512,
            max_new_tokens=int(max_new_tokens),
            temperature=1e-6,
            top_p=0.8,
        )
        try:
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                provider=provider, **kwargs
            )
            self.provider = provider
        except Exception:
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                provider="cpu", **kwargs
            )
            self.provider = "cpu"
        self.forced_language = forced_language
        self.name = "Qwen3-ASR-0.6B-INT8"

    def _decode_chunk(self, arr: np.ndarray, sr: int = SR) -> tuple[str, str]:
        stream = self.recognizer.create_stream()
        if self.forced_language:
            stream.set_option("language", self.forced_language)
        stream.accept_waveform(sr, arr)
        self.recognizer.decode_stream(stream)
        r = stream.result
        text = (getattr(r, "text", "") or "").strip()
        lang = lang_to_sensevoice_tag(getattr(r, "lang", "") or "")
        return text, lang

    def transcribe(
        self, audio: np.ndarray, sr: int = SR
    ) -> tuple[str, str, str, str]:
        arr = _normalize_audio(audio)
        if arr.size == 0:
            return "", "", "", ""
        max_samples = int(12.0 * sr)
        if arr.size <= max_samples:
            text, lang = self._decode_chunk(arr, sr=sr)
            return text, lang, "", ""

        chunks = [arr[i : i + max_samples] for i in range(0, arr.size, max_samples) if arr.size - i >= int(0.3 * sr)]
        if not chunks:
            chunks = [arr[:max_samples]]
        texts, langs = [], []
        for ch in chunks:
            t, l = self._decode_chunk(ch, sr=sr)
            if t:
                texts.append(t)
                if l:
                    langs.append(l)
        return " ".join(texts).strip(), (langs[0] if langs else ""), "", ""

    def transcribe_batch(
        self, audio_list: list[np.ndarray], sr: int = SR
    ) -> list[tuple[str, str, str, str]]:
        return [self.transcribe(a, sr=sr) for a in audio_list]


def can_run_multidialect_asr(
    model_dir: str = DEFAULT_MULTIDIALECT_DIR,
    min_free_gb: float = 5.0,
) -> tuple[bool, str]:
    """Check whether CN-MultiDialect-ASR is installed locally and fits in available CUDA memory."""
    base = Path(model_dir)
    if not (base / "model.safetensors").is_file() and not (base / "config.json").is_file():
        return False, "model_missing"
    if "qwen_asr" not in sys.modules and importlib.util.find_spec("qwen_asr") is None:
        return False, "qwen_asr_not_installed"
    free_gb, _ = cuda_memory_info_gb()
    if free_gb < min_free_gb:
        return False, f"insufficient_cuda_mem ({free_gb:.1f} GB < {min_free_gb:.1f} GB)"
    return True, "ok"


class UnifiedASR:
    """Unified ASR facade supporting SenseVoice, Qwen3-ASR-0.6B INT8, CN-MultiDialect-ASR, and hybrid mode."""

    def __init__(
        self,
        backend: str = "auto",
        sensevoice_dir: str = DEFAULT_SENSEVOICE_DIR,
        multidialect_dir: str = DEFAULT_MULTIDIALECT_DIR,
        qwen3_06b_dir: str = DEFAULT_QWEN3_06B_DIR,
        device: str = "auto",
        num_threads: int = 4,
        src_mode: str = "zh",
        prefer_lightweight: bool = False,
        hotwords: str = BORDER_HOTWORDS,
    ):
        req = (backend or "auto").strip().lower()
        self.src_mode = src_mode
        self.sensevoice: Optional[SenseVoiceEngine] = None
        self.qwen3_06b: Optional[Qwen3ASROnnxEngine] = None
        self.multidialect: Optional[CNMultiDialectEngine] = None

        has_sv = Path(sensevoice_dir, "model.int8.onnx").is_file() or Path(sensevoice_dir, "model.onnx").is_file()
        has_q06 = has_qwen3_06b_asr(qwen3_06b_dir)

        if req == "auto":
            ok_multi, _ = can_run_multidialect_asr(multidialect_dir)
            if ok_multi and not prefer_lightweight:
                req = "multidialect"
            elif has_q06 and (resolve_sherpa_provider(device) == "cuda" or not has_sv):
                req = "qwen3-0.6b"
            else:
                req = "sensevoice"

        if req in ("sensevoice", "hybrid") and has_sv:
            self.sensevoice = SenseVoiceEngine(
                model_dir=sensevoice_dir,
                num_threads=num_threads,
                device="cpu" if req == "hybrid" else device,
            )

        if req in ("multidialect", "hybrid"):
            try:
                self.multidialect = CNMultiDialectEngine(
                    model_path=multidialect_dir,
                    device=device,
                )
            except Exception as exc:
                if req == "multidialect" and has_q06:
                    print(f"[!] CN-MultiDialect-ASR unavailable ({exc}); falling back to Qwen3-ASR-0.6B-INT8.")
                    req = "qwen3-0.6b"
                elif req == "multidialect" and has_sv:
                    print(f"[!] CN-MultiDialect-ASR unavailable ({exc}); falling back to SenseVoice.")
                    self.sensevoice = SenseVoiceEngine(
                        model_dir=sensevoice_dir,
                        num_threads=num_threads,
                        device=device,
                    )
                    req = "sensevoice"
                elif req == "hybrid":
                    if not has_q06:
                        print(f"[!] CN-MultiDialect-ASR unavailable ({exc}); hybrid mode using SenseVoice only.")
                        if self.sensevoice is None and has_sv:
                            self.sensevoice = SenseVoiceEngine(model_dir=sensevoice_dir, num_threads=num_threads, device=device)
                        req = "sensevoice"
                else:
                    raise

        if req in ("qwen3-0.6b", "hybrid") and self.multidialect is None and (req == "qwen3-0.6b" or has_q06):
            try:
                self.qwen3_06b = Qwen3ASROnnxEngine(
                    model_dir=qwen3_06b_dir,
                    device=device,
                    num_threads=num_threads,
                    hotwords=hotwords,
                )
            except Exception as exc:
                if req == "qwen3-0.6b" and has_sv:
                    print(f"[!] Qwen3-ASR-0.6B unavailable ({exc}); falling back to SenseVoice.")
                    if self.sensevoice is None:
                        self.sensevoice = SenseVoiceEngine(
                            model_dir=sensevoice_dir,
                            num_threads=num_threads,
                            device=device,
                        )
                    req = "sensevoice"
                elif req == "hybrid":
                    print(f"[!] Qwen3-ASR-0.6B unavailable ({exc}); hybrid mode using SenseVoice only.")
                    req = "sensevoice"
                else:
                    raise

        self.backend = req
        if self.backend == "hybrid":
            heavy = "18Dialect" if self.multidialect is not None else "Qwen3-0.6B"
            self.tag = f"ASR:Hybrid(SV+{heavy})"
        elif self.backend == "multidialect" and self.multidialect is not None:
            self.tag = f"ASR:18Dialect({self.multidialect.provider})"
        elif self.backend == "qwen3-0.6b" and self.qwen3_06b is not None:
            self.tag = f"ASR:Qwen3-0.6B({self.qwen3_06b.provider})"
        elif self.sensevoice is not None:
            self.tag = f"ASR:SenseVoice({self.sensevoice.provider})"
        else:
            raise RuntimeError("No ASR backend could be initialized.")

    def transcribe(
        self, audio: np.ndarray, sr: int = SR
    ) -> tuple[str, str, str, str]:
        if self.backend == "sensevoice" and self.sensevoice is not None:
            return self.sensevoice.transcribe(audio, sr=sr)

        if self.backend == "qwen3-0.6b" and self.qwen3_06b is not None:
            return self.qwen3_06b.transcribe(audio, sr=sr)

        if self.backend == "multidialect" and self.multidialect is not None:
            return self.multidialect.transcribe(audio, sr=sr)

        # Hybrid: SenseVoice fast-rejects explicit non-speech events & non-Chinese in --src zh mode,
        # then upgrades valid Chinese/dialect segments to CN-MultiDialect-ASR (1.7B) or Qwen3-ASR-0.6B.
        if self.sensevoice is not None:
            sv_txt, sv_lang, sv_ev, sv_emo = self.sensevoice.transcribe(audio, sr=sr)
            ev_norm = normalize_tag(sv_ev)
            lang_norm = normalize_tag(sv_lang)
            if ev_norm in NOISE_EVENT_TAGS:
                return sv_txt, sv_lang, sv_ev, sv_emo
            if self.src_mode == "zh" and lang_norm in ("en", "ja", "ko"):
                return sv_txt, sv_lang, sv_ev, sv_emo
            heavy = self.multidialect or self.qwen3_06b
            if heavy is not None:
                md_txt, md_lang, md_ev, md_emo = heavy.transcribe(audio, sr=sr)
                if md_txt and (self.src_mode != "zh" or is_valid_chinese(md_txt, md_lang or sv_lang)):
                    return md_txt, (md_lang or sv_lang), md_ev, md_emo
            return sv_txt, sv_lang, sv_ev, sv_emo

        raise RuntimeError("UnifiedASR has no active engine.")

    def transcribe_batch(
        self, audio_list: list[np.ndarray], sr: int = SR
    ) -> list[tuple[str, str, str, str]]:
        if not audio_list:
            return []
        if self.backend == "sensevoice" and self.sensevoice is not None:
            return self.sensevoice.transcribe_batch(audio_list, sr=sr)
        if self.backend == "qwen3-0.6b" and self.qwen3_06b is not None:
            return self.qwen3_06b.transcribe_batch(audio_list, sr=sr)
        if self.backend == "multidialect" and self.multidialect is not None:
            return self.multidialect.transcribe_batch(audio_list, sr=sr)
        return [self.transcribe(a, sr=sr) for a in audio_list]
