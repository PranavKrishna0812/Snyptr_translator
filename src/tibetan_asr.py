"""Air-gapped Tibetan ASR via CTranslate2 INT8 Whisper (openpecha/op-whisper_small-ft-v2) + pyewts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from gates import check_tibetan_gate
    from translator_engine import _can_use_ct2_cuda
except ImportError:
    from src.gates import check_tibetan_gate
    from src.translator_engine import _can_use_ct2_cuda

DEFAULT_TIBETAN_CT2_DIR = Path("models/asr/tibetan-whisper-small-ct2-int8")
_TIBETAN_CHAR_RE = re.compile(r"[\u0F00-\u0FFF]")


@dataclass
class TibetanOutcome:
    accepted: bool
    text: str
    raw_wylie: str
    reason: str = ""


class TibetanWhisperCT2:
    """Offline CTranslate2 Whisper runner for spoken Tibetan (bo) using ctranslate2.models.Whisper."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_TIBETAN_CT2_DIR,
        device: str = "auto",
        compute_type: str = "int8",
        beam_size: int = 1,
        intra_threads: int = 2,
    ):
        import ctranslate2
        import pyewts
        import transformers

        self.model_dir = Path(model_dir)
        if not (self.model_dir / "model.bin").is_file():
            raise FileNotFoundError(
                f"Offline Tibetan CT2 model not found: {self.model_dir} "
                "(run: python download_models.py --with-tibetan)"
            )

        req_dev = (device or "auto").strip().lower()
        if req_dev == "cpu":
            resolved_device = "cpu"
        elif req_dev == "cuda":
            resolved_device = "cuda" if _can_use_ct2_cuda() else "cpu"
        else:
            # Prefer CUDA when healthy cuBLAS is verified; keep CPU fallback safe on 4 GB/missing DLL setups.
            resolved_device = "cuda" if _can_use_ct2_cuda() else "cpu"

        self.device = resolved_device
        self.beam_size = int(beam_size)
        self.wylie = pyewts.pyewts()
        self.processor = transformers.WhisperProcessor.from_pretrained(
            str(self.model_dir), local_files_only=True
        )
        ctype = "int8_float16" if (resolved_device == "cuda" and compute_type == "int8") else compute_type
        try:
            self.model = ctranslate2.models.Whisper(
                str(self.model_dir),
                device=resolved_device,
                compute_type=ctype,
                intra_threads=int(intra_threads) if resolved_device == "cpu" else 0,
            )
        except Exception:
            if resolved_device == "cuda":
                self.device = "cpu"
                self.model = ctranslate2.models.Whisper(
                    str(self.model_dir),
                    device="cpu",
                    compute_type="int8",
                    intra_threads=int(intra_threads),
                )
            else:
                raise
        self._prompt_ids = [self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")]

    def transcribe(self, audio_16k: np.ndarray, sr: int = 16000) -> TibetanOutcome:
        import ctranslate2

        arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return TibetanOutcome(False, "", "", "empty_audio")
        if sr != 16000:
            from math import gcd
            try:
                from scipy.signal import resample_poly

                g = gcd(int(sr), 16000)
                arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
            except ImportError:
                pass

        feats = self.processor.feature_extractor(
            arr, sampling_rate=16000, return_tensors="np"
        ).input_features
        storage = ctranslate2.StorageView.from_array(feats)
        results = self.model.generate(
            storage,
            prompts=[self._prompt_ids],
            beam_size=self.beam_size,
            max_length=128,
        )
        token_ids = results[0].sequences_ids[0]
        raw_out = self.processor.tokenizer.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        clean = raw_out.replace("_", " ").strip()
        if not clean:
            return TibetanOutcome(False, "", "", "empty_transcript")
        if _TIBETAN_CHAR_RE.search(clean):
            text, raw_wylie = clean, ""
        else:
            raw_wylie = clean
            text = self.wylie.toUnicode(raw_wylie).strip()

        ok, reason = check_tibetan_gate(text, min_ratio=0.55, min_chars=2)
        if not ok:
            return TibetanOutcome(False, text, raw_wylie, f"tibetan_{reason}")
        return TibetanOutcome(True, text, raw_wylie, "ok")

    def transcribe_4tuple(self, audio_16k: np.ndarray, sr: int = 16000) -> tuple[str, str, str, str]:
        """Unified 4-tuple adapter: returns (text, '<|bo|>', '', '')."""
        res = self.transcribe(audio_16k, sr=sr)
        if res.accepted:
            return res.text, "<|bo|>", "", ""
        return res.text, "<|bo|>", res.reason, ""
