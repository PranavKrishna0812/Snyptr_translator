"""Unified Jetson / Edge Efficiency Benchmark Harness across SenseVoice, Qwen3-0.6B, MultiDialect-1.7B, and CT2 / Hy-MT3."""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from security_offline import enforce_offline_env

enforce_offline_env()

from asr_engine import UnifiedASR  # noqa: E402
from denoiser import DEFAULT_DENOISER_MODEL, load_offline_denoiser  # noqa: E402
from gates import check_tibetan_gate, check_zh_gate, highpass_hz, passes_acoustic_gate  # noqa: E402
from hinglish_tr import hinglish  # noqa: E402
from lid import DEFAULT_LID_DIR, load_border_router, load_lid  # noqa: E402
from tibetan_asr import DEFAULT_TIBETAN_CT2_DIR, TibetanWhisperCT2  # noqa: E402
from translator_engine import UnifiedTranslator  # noqa: E402


def _load_wav_mono_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch)[:, 0]
    if sr != 16000 and pcm.size > 0:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(sr, 16000)
        pcm = resample_poly(pcm, 16000 // g, sr // g).astype(np.float32)
    return pcm


def _peak_rss_mb() -> float:
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except Exception:
        return 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark unified Snyptr pipeline across backends")
    ap.add_argument("wav_dir", nargs="?", default="test_samples", help="Directory or single .wav path")
    ap.add_argument("--asr", default="auto", choices=["auto", "sensevoice", "qwen3-0.6b", "multidialect", "hybrid"])
    ap.add_argument("--mt", default="auto", choices=["auto", "ct2", "hymt3"])
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--lid-backend", default="none", choices=["none", "whisper", "voxlingua"])
    ap.add_argument("--tibetan", action="store_true")
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--highpass-cutoff", type=float, default=80.0)
    ap.add_argument("--max-latency", type=float, default=5.0)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    target = Path(args.wav_dir)
    wavs = [target] if target.is_file() else sorted(target.rglob("*.wav"))
    if not wavs:
        print(f"No .wav files found at {target}", file=sys.stderr)
        return 1

    mt = UnifiedTranslator(device=args.device, mt_backend=args.mt)
    asr = UnifiedASR(
        backend=args.asr,
        device=args.device,
        src_mode="zh",
        prefer_lightweight=getattr(mt, "hymt3", None) is not None,
    )
    denoiser = load_offline_denoiser(DEFAULT_DENOISER_MODEL, enabled=not args.no_denoise, num_threads=2)

    lid = None
    if args.lid_backend != "none":
        wlid = load_lid(DEFAULT_LID_DIR, enabled=True, num_threads=2)
        if args.lid_backend == "voxlingua":
            lid = load_border_router(
                enable_tibetan=args.tibetan, provider=args.device, fallback_whisper_lid=wlid
            ) or wlid
        else:
            lid = wlid

    tib_asr = None
    if args.tibetan and (Path(DEFAULT_TIBETAN_CT2_DIR) / "model.bin").is_file():
        tib_asr = TibetanWhisperCT2(device=args.device)

    rows: list[dict[str, Any]] = []
    for wf in wavs:
        audio = _load_wav_mono_16k(wf)
        dur_s = len(audio) / 16000.0
        timings: dict[str, float] = {}
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        clean = highpass_hz(audio, 16000, cutoff_hz=args.highpass_cutoff)
        if denoiser is not None:
            clean = denoiser.process(clean, 16000)
        ok_ac, ac_reason = passes_acoustic_gate(clean)
        timings["dsp_ms"] = (time.perf_counter() - t0) * 1000.0
        if not ok_ac:
            tot = (time.perf_counter() - t_start) * 1000.0
            rows.append({"file": wf.name, "accepted": False, "reason": ac_reason, "total_ms": round(tot, 1)})
            continue

        route_target, lang_tag = "zh", "<|zh|>"
        if lid is not None:
            t0 = time.perf_counter()
            if hasattr(lid, "route"):
                rt, iso, _, reason = lid.route(clean, 16000)
                if rt == "reject":
                    timings["lid_ms"] = (time.perf_counter() - t0) * 1000.0
                    tot = (time.perf_counter() - t_start) * 1000.0
                    rows.append({"file": wf.name, "accepted": False, "reason": reason, "total_ms": round(tot, 1)})
                    continue
                if rt == "tibetan":
                    route_target = "bo"
            else:
                iso = lid.detect(clean, 16000)
                if iso and iso not in ("zh", "yue"):
                    timings["lid_ms"] = (time.perf_counter() - t0) * 1000.0
                    tot = (time.perf_counter() - t_start) * 1000.0
                    rows.append({"file": wf.name, "accepted": False, "reason": f"lid:{iso}", "total_ms": round(tot, 1)})
                    continue
            timings["lid_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        if route_target == "bo" and tib_asr is not None:
            raw_txt, lang_tag, ev, _ = tib_asr.transcribe_4tuple(clean, 16000)
            timings["asr_ms"] = (time.perf_counter() - t0) * 1000.0
            ok_txt, txt_reason = check_tibetan_gate(raw_txt)
        else:
            raw_txt, lang_tag, ev, _ = asr.transcribe(clean, 16000)
            timings["asr_ms"] = (time.perf_counter() - t0) * 1000.0
            ok_txt, _, txt_reason = check_zh_gate(raw_txt, lang_tag=lang_tag, event_tag=ev)

        if not ok_txt:
            tot = (time.perf_counter() - t_start) * 1000.0
            rows.append({"file": wf.name, "accepted": False, "raw": raw_txt, "reason": txt_reason, "total_ms": round(tot, 1)})
            continue

        t0 = time.perf_counter()
        if route_target == "bo":
            raw_hi, mt_route, _ = mt.translate_tibetan(raw_txt, out_mode="hinglish")
        else:
            raw_hi, _, _, mt_route, _ = mt.translate_chinese(raw_txt, lang_tag=lang_tag, out_mode="hinglish")
        timings["mt_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        rom = hinglish(raw_hi, source_chinese=raw_txt)
        timings["hinglish_ms"] = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        within = (total_ms / 1000.0) <= args.max_latency
        rtf = (total_ms / 1000.0) / max(dur_s, 1e-3)
        rows.append(
            {
                "file": wf.name,
                "audio_s": round(dur_s, 2),
                "accepted": True,
                "route": mt_route,
                "raw": raw_txt,
                "hinglish": rom,
                "timings_ms": {k: round(v, 1) for k, v in timings.items()},
                "total_ms": round(total_ms, 1),
                "rtf": round(rtf, 3),
                "within_budget": within,
            }
        )
        print(f"[{wf.name}] {mt_route} | {total_ms:.0f} ms (RTF {rtf:.2f}) | {raw_txt} -> {rom}")

    latencies = [r["total_ms"] for r in rows]
    within_cnt = sum(1 for r in rows if r.get("within_budget"))
    summary = {
        "asr": asr.tag,
        "mt": mt.tag,
        "clips": len(rows),
        "accepted": sum(1 for r in rows if r.get("accepted")),
        "within_budget_pct": round(100.0 * within_cnt / len(rows), 1),
        "avg_ms": round(float(np.mean(latencies)), 1),
        "p95_ms": round(float(np.percentile(latencies, 95)), 1),
        "peak_rss_mb": _peak_rss_mb(),
        "results": rows,
    }
    print(f"\nSummary: {asr.tag} + {mt.tag} | Avg={summary['avg_ms']} ms | P95={summary['p95_ms']} ms | <=5s={summary['within_budget_pct']}%")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
