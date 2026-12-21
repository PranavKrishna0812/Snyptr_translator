"""Air-gap enforcement, local bundle verification, HMAC framing, and RAM-only OpSec helpers."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

OFFLINE_ENV_DEFAULTS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
}


def enforce_offline_env() -> None:
    """Lock Hugging Face, Transformers, and telemetry flags to strictly offline mode."""
    for key, value in OFFLINE_ENV_DEFAULTS.items():
        os.environ[key] = value


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a local file without loading it all into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_airgapped_bundle(
    required_paths: Iterable[str | Path],
    manifest_path: Optional[str | Path] = None,
    verify_hashes: bool = False,
) -> tuple[bool, list[str]]:
    """Verify required local model files exist and optionally match manifest SHA-256 hashes."""
    missing: list[str] = []
    for item in required_paths:
        p = Path(item)
        if not p.exists():
            missing.append(f"missing:{p}")

    if verify_hashes and manifest_path is not None:
        mpath = Path(manifest_path)
        if not mpath.exists():
            missing.append(f"missing_manifest:{mpath}")
        else:
            data = json.loads(mpath.read_text(encoding="utf-8"))
            for rel_path, expected_sha in (data.get("sha256") or {}).items():
                fp = mpath.parent / rel_path
                if not fp.exists():
                    missing.append(f"missing:{fp}")
                elif expected_sha and sha256_file(fp) != expected_sha:
                    missing.append(f"checksum_mismatch:{fp}")

    return len(missing) == 0, missing


class SecureFrameAuth:
    """Lightweight HMAC-SHA256 authenticator for UDP frames when SNYPTR_PSK_HEX / psk is configured."""

    TAG_BYTES = 16

    def __init__(self, psk_hex: Optional[str] = None):
        raw_hex = (psk_hex or os.environ.get("SNYPTR_PSK_HEX", "")).strip()
        if raw_hex:
            self.key = bytes.fromhex(raw_hex)
            self.enabled = True
        else:
            self.key = b""
            self.enabled = False

    @classmethod
    def generate_psk_hex(cls) -> str:
        """Generate a random 256-bit pre-shared key hex string."""
        return secrets.token_hex(32)

    def sign(self, payload: bytes) -> bytes:
        """Append 16-byte truncated HMAC-SHA256 tag when PSK auth is enabled."""
        if not self.enabled:
            return payload
        tag = hmac.new(self.key, payload, hashlib.sha256).digest()[: self.TAG_BYTES]
        return payload + tag

    def verify(self, frame: bytes) -> tuple[bool, bytes]:
        """Verify HMAC-SHA256 frame tag in constant time; returns (ok, payload)."""
        if not self.enabled:
            return True, frame
        if len(frame) <= self.TAG_BYTES:
            return False, b""
        payload, tag = frame[: -self.TAG_BYTES], frame[-self.TAG_BYTES :]
        expected = hmac.new(self.key, payload, hashlib.sha256).digest()[: self.TAG_BYTES]
        if not hmac.compare_digest(tag, expected):
            return False, b""
        return True, payload


@dataclass
class EphemeralTurn:
    """Single in-memory translation turn (never persisted to disk)."""

    lang_tag: str
    source_text: str
    target_text: str
    hinglish_text: str


class EphemeralMemoryBuffer:
    """RAM-only rolling dialogue buffer (zero disk writes) for context-aware translation."""

    def __init__(self, max_turns: int = 4):
        self._turns: deque[EphemeralTurn] = deque(maxlen=max(1, max_turns))

    def add(self, lang_tag: str, source_text: str, target_text: str, hinglish_text: str) -> None:
        self._turns.append(
            EphemeralTurn(
                lang_tag=lang_tag,
                source_text=source_text.strip(),
                target_text=target_text.strip(),
                hinglish_text=hinglish_text.strip(),
            )
        )

    def format_context(self) -> str:
        if not self._turns:
            return ""
        return "\n".join(
            f"[{t.lang_tag}] {t.source_text} -> {t.target_text}" for t in self._turns
        )

    def clear(self) -> None:
        self._turns.clear()
