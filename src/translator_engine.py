"""Unified translation engine combining fine-tuned Marian (opus-mt-zh-en-snyptr) + NLLB-200 LoRA + ClauseContextMerger."""

import ctypes
import importlib.util
import logging
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import ctranslate2

try:
    from dialect_normalizer import DialectNormalizer
    from gates import normalize_tag
    from security_offline import EphemeralMemoryBuffer
except ImportError:
    from src.dialect_normalizer import DialectNormalizer
    from src.gates import normalize_tag
    from src.security_offline import EphemeralMemoryBuffer

DEFAULT_NLLB_DIR = "models/nllb-ct2"
ALT_NLLB_DIR = "models/nllb-ct2-int8"
DEFAULT_MARIAN_DIR = "models/marian-zh-en-ct2"
DEFAULT_HYMT3_GGUF = "models/mt/Hy-MT3-1.8B-Q4_K_M.gguf"

TACTICAL_GLOSSARY: dict[str, str] = {
    "哨所": "चौकी",
    "实控线": "एलएसी",
    "实际控制线": "एलएसी",
    "铁丝网": "कंटीले तार",
    "巡逻": "गश्त",
    "前推": "आगे बढ़ना",
    "后撤": "पीछे हटना",
    "掩体": "मोर्चा",
    "地堡": "बंकर",
    "无人机": "ड्रोन",
    "印军": "भारतीय सेना",
}
_HYMT3_THINK_RE = re.compile(r"<think>.*?</think>|<｜hy_[^｜]+｜>", re.DOTALL)

DANGLING_CLAUSE_ENDINGS = (
    "外面", "里面", "前面", "后面", "上面", "下面", "旁边",
    "看到", "听到", "发现", "觉得", "以为", "准备",
    "把", "被", "给", "让", "对", "看", "在", "有", "和", "跟", "向", "往", "从",
    "的", "了", "着", "而且", "但是", "然后", "如果", "因为", "所以", "就是",
)

_EN_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ZH_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*")


def _silence_hf_noise() -> None:
    warnings.filterwarnings("ignore", message=".*sacremoses.*")
    warnings.filterwarnings("ignore", message=".*incorrect regex pattern.*")
    try:
        from transformers.utils import logging as tf_logging

        tf_logging.set_verbosity_error()
    except Exception:
        pass
    logging.getLogger("transformers").setLevel(logging.ERROR)


def _cjk_count(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", text or ""))


class ClauseContextMerger:
    """<1 ms dangling-clause merger so mid-sentence pauses don't fragment translations."""

    def __init__(self, window_sec: float = 2.8, max_chars: int = 18):
        self.window_sec = float(window_sec)
        self.max_chars = int(max_chars)
        self._pending = ""
        self._pending_ts = 0.0

    def reset(self) -> None:
        self._pending = ""
        self._pending_ts = 0.0

    def merge(self, curr_zh: str) -> str:
        now = time.perf_counter()
        text = (curr_zh or "").strip()
        if not text:
            return ""
        if self._pending and (now - self._pending_ts) <= self.window_sec:
            prev = self._pending.rstrip("，, ")
            if not text.startswith(prev) and not prev.endswith(("。", "！", "？", "!", "?")):
                text = f"{prev}，{text}"
            self._pending = ""

        stripped = text.rstrip("。！？!?，, ")
        ends_terminal = text.endswith(("。", "！", "？", "!", "?"))
        is_dangling = (not ends_terminal) or stripped.endswith(DANGLING_CLAUSE_ENDINGS)
        if is_dangling and _cjk_count(text) <= self.max_chars:
            self._pending = stripped
            self._pending_ts = now
        else:
            self._pending = ""
        return text


def resolve_nllb_dir(model_dir: str = DEFAULT_NLLB_DIR) -> str:
    if Path(model_dir, "model.bin").is_file():
        return model_dir
    if model_dir == DEFAULT_NLLB_DIR and Path(ALT_NLLB_DIR, "model.bin").is_file():
        return ALT_NLLB_DIR
    return model_dir


_CT2_CUDA_VERIFIED: Optional[bool] = None


def _cublas_loadable() -> bool:
    """Fast check (<1 ms) whether cuBLAS shared libraries are loadable before touching CT2 CUDA."""
    if os.name == "nt":
        names = ("cublas64_12.dll", "cublas64_11.dll")
        loader = ctypes.WinDLL
    else:
        names = ("libcublas.so.12", "libcublas.so.11", "libcublas.so")
        loader = ctypes.CDLL
    for name in names:
        try:
            loader(name)
            return True
        except OSError:
            continue
    return False


def _can_use_ct2_cuda() -> bool:
    global _CT2_CUDA_VERIFIED
    if _CT2_CUDA_VERIFIED is not None:
        return _CT2_CUDA_VERIFIED
    if ctranslate2.get_cuda_device_count() <= 0 or not _cublas_loadable():
        _CT2_CUDA_VERIFIED = False
        return False
    _CT2_CUDA_VERIFIED = True
    return True


def _load_ct2_with_probe(
    model_dir: str,
    tok,
    device: str = "auto",
    cuda_compute: str = "int8_float16",
    cpu_compute: str = "int8",
    intra_threads: int = 4,
    probe_text: str = "Hello.",
    target_prefix: Optional[list[str]] = None,
) -> tuple[ctranslate2.Translator, str]:
    """Load CTranslate2 Translator safely without triggering CT2 multi-init CUDA deadlocks."""
    global _CT2_CUDA_VERIFIED
    req = (device or "auto").strip().lower()
    candidates: list[tuple[str, str]] = []
    if req in ("auto", "cuda") and _can_use_ct2_cuda():
        # Pick the best single CUDA compute type supported on this device (never retry CUDA twice on failure)
        try:
            supported = ctranslate2.get_supported_compute_types("cuda")
        except Exception:
            supported = set()
        if cuda_compute in supported or not supported:
            candidates.append(("cuda", cuda_compute))
        elif "float16" in supported:
            candidates.append(("cuda", "float16"))
        else:
            candidates.append(("cuda", "default"))
    if req != "cuda" or req == "auto":
        candidates.append(("cpu", cpu_compute))
        if cpu_compute != "auto":
            candidates.append(("cpu", "auto"))

    probe_toks = tok.convert_ids_to_tokens(tok.encode(probe_text))
    last_exc: Optional[Exception] = None
    for dev, ctype in candidates:
        try:
            tr = ctranslate2.Translator(
                model_dir,
                device=dev,
                compute_type=ctype,
                intra_threads=int(intra_threads) if dev == "cpu" else 0,
            )
            kwargs = {"beam_size": 1, "max_decoding_length": 4}
            if target_prefix is not None:
                kwargs["target_prefix"] = [target_prefix]
            _ = tr.translate_batch([probe_toks], **kwargs)
            return tr, dev
        except (ValueError, RuntimeError) as exc:
            last_exc = exc
            if dev == "cuda":
                _CT2_CUDA_VERIFIED = False
            continue

    raise RuntimeError(f"Failed to load CTranslate2 model from '{model_dir}': {last_exc}")


def _split_sentences(text: str, zh: bool = False) -> list[str]:
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    pat = _ZH_SENT_SPLIT_RE if zh else _EN_SENT_SPLIT_RE
    parts = [p.strip() for p in pat.split(cleaned) if p and p.strip()]
    return parts or [cleaned]


class HyMT3Translator:
    """Offline GGUF translator backed by Tencent Hy-MT3-1.8B-Q4_K_M via llama-cpp-python."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_HYMT3_GGUF,
        n_ctx: int = 1024,
        n_gpu_layers: Optional[int] = None,
        n_threads: int = 4,
        device: str = "auto",
    ):
        import llama_cpp

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Offline Hy-MT3 GGUF not found: {self.model_path} "
                "(run: python download_models.py --with-hymt3)"
            )

        req_dev = (device or "auto").strip().lower()
        gpu_supported = bool(getattr(llama_cpp, "llama_supports_gpu_offload", lambda: False)())
        if n_gpu_layers is not None:
            eff_ngl = int(n_gpu_layers)
        elif req_dev == "cpu":
            eff_ngl = 0
        elif req_dev == "cuda":
            eff_ngl = -1 if gpu_supported else 0
        else:
            eff_ngl = -1 if gpu_supported else 0

        self.device = "cuda" if eff_ngl != 0 else "cpu"
        try:
            self.llm = llama_cpp.Llama(
                model_path=str(self.model_path),
                n_ctx=int(n_ctx),
                n_gpu_layers=eff_ngl,
                n_threads=int(n_threads),
                verbose=False,
            )
        except Exception:
            if eff_ngl != 0:
                self.device = "cpu"
                self.llm = llama_cpp.Llama(
                    model_path=str(self.model_path),
                    n_ctx=int(n_ctx),
                    n_gpu_layers=0,
                    n_threads=int(n_threads),
                    verbose=False,
                )
            else:
                raise
        self.tag = f"Hy-MT3({self.device})"

    @staticmethod
    def build_prompt(
        source_text: str,
        src_lang_name: str = "Chinese",
        tgt_lang_name: str = "Hindi",
        context: str = "",
        glossary: Optional[dict[str, str]] = None,
    ) -> str:
        """Build Hy-MT3 translation prompt with tactical glossary and RAM-only context."""
        parts = []
        active_terms = [
            f"{k} translates to {v}"
            for k, v in (glossary if glossary is not None else TACTICAL_GLOSSARY).items()
            if k in source_text
        ]
        if active_terms and tgt_lang_name == "Hindi":
            parts.append("Reference the following translations:\n" + "\n".join(active_terms))
        if context.strip():
            parts.append(f"[Previous Border Radio Context]\n{context.strip()}")
        parts.append(
            f"Translate the following {src_lang_name} segment into {tgt_lang_name}. "
            "Note that you must ONLY output the translated result without any additional explanation:\n\n"
            f"{source_text.strip()}"
        )
        return "\n\n".join(parts)

    def translate(
        self,
        source_text: str,
        src_lang_name: str = "Chinese",
        tgt_lang_name: str = "Hindi",
        context: str = "",
        max_tokens: int = 96,
    ) -> str:
        clean = (source_text or "").strip()
        if not clean:
            return ""
        prompt = self.build_prompt(
            clean, src_lang_name=src_lang_name, tgt_lang_name=tgt_lang_name, context=context
        )
        resp = self.llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            top_p=1.0,
            repeat_penalty=1.05,
            max_tokens=int(max_tokens),
        )
        raw = (resp["choices"][0]["message"]["content"] or "").strip()
        return _HYMT3_THINK_RE.sub("", raw).strip()


class UnifiedTranslator:
    """Unified translator supporting fine-tuned Marian+NLLB CT2 and offline Hy-MT3-1.8B GGUF."""

    def __init__(
        self,
        nllb_dir: str = DEFAULT_NLLB_DIR,
        marian_dir: str = DEFAULT_MARIAN_DIR,
        device: str = "auto",
        intra_threads: int = 4,
        mt_backend: str = "auto",
        hymt3_path: str = DEFAULT_HYMT3_GGUF,
        hymt3_n_ctx: int = 1024,
        context_turns: int = 4,
    ):
        _silence_hf_noise()
        self.normalizer = DialectNormalizer()
        self.memory = EphemeralMemoryBuffer(max_turns=context_turns)
        self.nllb_tr: Optional[ctranslate2.Translator] = None
        self.nllb_tok = None
        self.nllb_device = "off"
        self.marian_tr: Optional[ctranslate2.Translator] = None
        self.marian_tok = None
        self.marian_device = "off"
        self.hymt3: Optional[HyMT3Translator] = None

        resolved_nllb = resolve_nllb_dir(nllb_dir)
        has_ct2 = Path(resolved_nllb, "model.bin").is_file()
        has_hymt3 = (
            bool(hymt3_path)
            and Path(hymt3_path).is_file()
            and ("llama_cpp" in sys.modules or importlib.util.find_spec("llama_cpp") is not None)
        )

        req_mt = (mt_backend or "auto").strip().lower()
        want_hymt3 = (req_mt == "hymt3") or (req_mt == "auto" and has_hymt3 and not has_ct2)

        if want_hymt3:
            try:
                self.hymt3 = HyMT3Translator(
                    model_path=hymt3_path,
                    n_ctx=hymt3_n_ctx,
                    n_threads=intra_threads,
                    device=device,
                )
                self.tag = f"MT:{self.hymt3.tag}"
                return
            except Exception as exc:
                if req_mt == "hymt3" and not has_ct2:
                    raise
                print(f"[!] Hy-MT3 unavailable ({exc}); falling back to CT2 Marian+NLLB.")

        if not has_ct2:
            raise FileNotFoundError(
                f"NLLB CTranslate2 model not found in '{resolved_nllb}' and Hy-MT3 GGUF unavailable. "
                "Run: python download_models.py"
            )

        from transformers import AutoTokenizer

        # Keep default SentencePiece behavior; fix_mistral_regex=True corrupts NllbTokenizer tokens.
        self.nllb_tok = AutoTokenizer.from_pretrained(
            resolved_nllb, src_lang="zho_Hans", local_files_only=True
        )
        self.nllb_tr, self.nllb_device = _load_ct2_with_probe(
            resolved_nllb,
            self.nllb_tok,
            device=device,
            cuda_compute="int8_float16",
            cpu_compute="int8",
            intra_threads=intra_threads,
            probe_text="Hello.",
            target_prefix=["hin_Deva"],
        )

        if marian_dir and Path(marian_dir, "model.bin").is_file():
            self.marian_tok = AutoTokenizer.from_pretrained(marian_dir, local_files_only=True)
            self.marian_tr, self.marian_device = _load_ct2_with_probe(
                marian_dir,
                self.marian_tok,
                device=device,
                cuda_compute="float16",
                cpu_compute="auto",
                intra_threads=intra_threads,
                probe_text="你好",
                target_prefix=None,
            )

        if self.marian_tr is not None:
            self.tag = f"MT:Marian({self.marian_device})+NLLB({self.nllb_device})"
        else:
            self.tag = f"MT:NLLB({self.nllb_device})"

    def translate_nllb(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        beam_size: int = 2,
        max_decoding_length: int = 72,
    ) -> str:
        """Translate text via NLLB CT2 (or Hy-MT3 when active), splitting multi-sentence inputs into one batch."""
        if self.hymt3 is not None and self.nllb_tr is None:
            lang_names = {
                "zho_Hans": "Chinese",
                "yue_Hant": "Cantonese",
                "bod_Tibt": "Tibetan",
                "eng_Latn": "English",
                "hin_Deva": "Hindi",
            }
            src_name = lang_names.get(src_lang, "Chinese")
            tgt_name = lang_names.get(tgt_lang, "Hindi")
            out = self.hymt3.translate(
                text, src_lang_name=src_name, tgt_lang_name=tgt_name, context=self.memory.format_context()
            )
            if tgt_lang == "hin_Deva" and out:
                self.memory.add(src_lang[:3], text, out, "")
            return out

        is_zh = src_lang.startswith(("zho_", "yue_"))
        sents = _split_sentences(text, zh=is_zh)
        if not sents:
            return ""
        self.nllb_tok.src_lang = src_lang
        srcs = [self.nllb_tok.convert_ids_to_tokens(self.nllb_tok.encode(s)) for s in sents]
        outs = self.nllb_tr.translate_batch(
            srcs,
            target_prefix=[[tgt_lang]] * len(srcs),
            beam_size=beam_size,
            max_decoding_length=max_decoding_length,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
        )
        decoded = [
            self.nllb_tok.decode(self.nllb_tok.convert_tokens_to_ids(o.hypotheses[0][1:])).strip()
            for o in outs
        ]
        return " ".join(d for d in decoded if d)

    def translate_marian_zh_en(
        self,
        text: str,
        beam_size: int = 2,
        max_decoding_length: int = 72,
    ) -> str:
        """Translate Mandarin or Cantonese Chinese to English via fine-tuned opus-mt-zh-en-snyptr CT2."""
        if self.marian_tr is None or self.marian_tok is None:
            return self.translate_nllb(
                text, "zho_Hans", "eng_Latn", beam_size=beam_size, max_decoding_length=max_decoding_length
            )
        sents = _split_sentences(text, zh=True)
        if not sents:
            return ""
        srcs = [self.marian_tok.convert_ids_to_tokens(self.marian_tok.encode(s)) for s in sents]
        outs = self.marian_tr.translate_batch(
            srcs,
            beam_size=beam_size,
            max_decoding_length=max_decoding_length,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
        )
        decoded = [
            self.marian_tok.decode(self.marian_tok.convert_tokens_to_ids(o.hypotheses[0])).strip()
            for o in outs
        ]
        return " ".join(d for d in decoded if d)

    def translate_chinese(
        self,
        text: str,
        lang_tag: str = "",
        out_mode: str = "hinglish",
        beam_size: int = 2,
        pivot_yue: bool = True,
        pivot_zh: bool = True,
    ) -> tuple[str, str, list[dict], str, str]:
        """Normalize dialectal Chinese and translate via Hy-MT3, Marian-pivot, or NLLB."""
        norm_text, detected = self.normalizer.analyze_and_normalize(text)
        tag = normalize_tag(lang_tag)
        pivot_en = ""

        if self.hymt3 is not None:
            src_name = "Cantonese" if tag == "yue" else "Chinese"
            tgt_name = "English" if out_mode == "en" else "Hindi"
            out = self.hymt3.translate(
                norm_text,
                src_lang_name=src_name,
                tgt_lang_name=tgt_name,
                context=self.memory.format_context(),
            )
            route = f"{'YUE' if tag == 'yue' else 'ZH'}->HyMT3->{'EN' if out_mode == 'en' else 'HI'}"
            if out and out_mode != "en":
                self.memory.add(tag or "zh", norm_text, out, "")
            return out, norm_text, detected, route, pivot_en

        use_marian = self.marian_tr is not None

        if out_mode == "en":
            if use_marian:
                out = self.translate_marian_zh_en(norm_text, beam_size=beam_size)
                route = "YUE->EN(M)" if tag == "yue" else "ZH->EN(M)"
            else:
                src_code = "yue_Hant" if tag == "yue" else "zho_Hans"
                out = self.translate_nllb(norm_text, src_code, "eng_Latn", beam_size=beam_size)
                route = "YUE->EN" if tag == "yue" else "ZH->EN"
            return out, norm_text, detected, route, pivot_en

        if tag == "yue":
            if pivot_yue:
                if use_marian:
                    pivot_en = self.translate_marian_zh_en(norm_text, beam_size=beam_size)
                    route = "YUE->EN(M)->HI"
                else:
                    pivot_en = self.translate_nllb(norm_text, "yue_Hant", "eng_Latn", beam_size=beam_size)
                    route = "YUE->EN->HI"
                out = self.translate_nllb(pivot_en, "eng_Latn", "hin_Deva", beam_size=beam_size)
            else:
                out = self.translate_nllb(norm_text, "yue_Hant", "hin_Deva", beam_size=beam_size)
                route = "YUE->HI"
            return out, norm_text, detected, route, pivot_en

        if pivot_zh:
            if use_marian:
                pivot_en = self.translate_marian_zh_en(norm_text, beam_size=beam_size)
                route = "ZH->EN(M)->HI"
            else:
                pivot_en = self.translate_nllb(norm_text, "zho_Hans", "eng_Latn", beam_size=beam_size)
                route = "ZH->EN->HI"
            out = self.translate_nllb(pivot_en, "eng_Latn", "hin_Deva", beam_size=beam_size)
        else:
            out = self.translate_nllb(norm_text, "zho_Hans", "hin_Deva", beam_size=beam_size)
            route = "ZH->HI"
        return out, norm_text, detected, route, pivot_en

    def translate_tibetan(
        self,
        text: str,
        out_mode: str = "hinglish",
        beam_size: int = 2,
        pivot_en: bool = True,
    ) -> tuple[str, str, str]:
        """Translate Tibetan script ('bo') via Hy-MT3 or NLLB CT2 (returns out, route, pivot_en)."""
        clean = (text or "").strip()
        if not clean:
            return "", "", ""
        if self.hymt3 is not None:
            tgt_name = "English" if out_mode == "en" else "Hindi"
            out = self.hymt3.translate(
                clean,
                src_lang_name="Tibetan",
                tgt_lang_name=tgt_name,
                context=self.memory.format_context(),
            )
            route = f"BO->HyMT3->{'EN' if out_mode == 'en' else 'HI'}"
            if out and out_mode != "en":
                self.memory.add("bo", clean, out, "")
            return out, route, ""
        if out_mode == "en":
            out = self.translate_nllb(clean, "bod_Tibt", "eng_Latn", beam_size=beam_size)
            return out, "BO->EN", ""
        if pivot_en:
            piv = self.translate_nllb(clean, "bod_Tibt", "eng_Latn", beam_size=beam_size)
            out = self.translate_nllb(piv, "eng_Latn", "hin_Deva", beam_size=beam_size)
            return out, "BO->EN->HI", piv
        out = self.translate_nllb(clean, "bod_Tibt", "hin_Deva", beam_size=beam_size)
        return out, "BO->HI", ""
