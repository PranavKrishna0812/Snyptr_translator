"""Optional Qwen2.5-0.5B-Instruct conversational context disambiguation engine."""

import os
import re
from typing import Any, Dict, List


class ContextAwareDialectEngine:
    """Rolling multi-turn context normalizer (opt-in; disabled by default on 8 GB Jetson)."""

    def __init__(
        self,
        model_dir: str = "models/qwen2.5-0.5b",
        max_history_turns: int = 6,
        device: str = "auto",
    ):
        import torch
        import transformers

        self.model_dir = os.path.abspath(model_dir)
        self.max_history_turns = int(max_history_turns)
        self.conversation_history: List[Dict[str, str]] = []
        self._torch = torch

        req_dev = (device or "auto").strip().lower()
        if req_dev == "cpu":
            self.device = "cpu"
        elif torch.cuda.is_available():
            self.device = "cuda:0"
        else:
            self.device = "cpu"

        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            torch_dtype=dtype,
            local_files_only=True,
        ).to(self.device).eval()

    def reset_history(self) -> None:
        self.conversation_history = []

    def add_turn(self, speaker: str, chinese_text: str, meaning_or_hinglish: str) -> None:
        clean = (chinese_text or "").strip()
        if not clean or clean in ("。", "."):
            return
        self.conversation_history.append(
            {
                "speaker": speaker,
                "text": clean,
                "meaning": (meaning_or_hinglish or "").strip(),
            }
        )
        if len(self.conversation_history) > self.max_history_turns:
            self.conversation_history.pop(0)

    def disambiguate(self, raw_chinese: str) -> str:
        """Resolve dialect homophones conservatively using recent turns without rewriting meaning."""
        text = (raw_chinese or "").strip()
        if not text or not self.conversation_history:
            return text
        if text == self.conversation_history[-1]["text"]:
            return text

        recent = self.conversation_history[-3:]
        ctx = " | ".join(f"{t['text']} ({t['meaning']})" for t in recent)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个精确的中文方言整理器。任务：结合上下文，保持原句字面意思不变，"
                    "仅把明显方言谐音字纠正为正确汉字。严禁改写句子，严禁回复对话，只输出纠错后的句子。"
                ),
            },
            {
                "role": "user",
                "content": f"上下文：{ctx}\n当前句子：\"{text}\"\n规范汉字：",
            },
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=40,
                do_sample=False,
            )
        normalized = self.tokenizer.decode(
            outputs[0][len(inputs.input_ids[0]) :], skip_special_tokens=True
        ).strip()
        normalized = re.sub(r"\s+", " ", normalized)
        if not normalized or len(normalized) > max(len(text) * 2, 16):
            return text
        return normalized


def load_context_engine(
    model_dir: str = "models/qwen2.5-0.5b",
    enabled: bool = False,
    device: str = "auto",
) -> Any:
    """Load ContextAwareDialectEngine if enabled and downloaded, else return None."""
    if not enabled:
        return None
    if not os.path.isdir(model_dir):
        print(
            f"[!] Context engine model not found at '{model_dir}'. "
            "Download with: python download_models.py --with-qwen"
        )
        return None
    try:
        return ContextAwareDialectEngine(model_dir=model_dir, device=device)
    except Exception as exc:
        print(f"[!] Could not load Qwen2.5 context engine ({exc}); continuing without it.")
        return None
