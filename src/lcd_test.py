"""
Continuous speech-to-LCD test wrapper (also supports --src en, --src zh, or --src auto).
Listens continuously without pressing Enter: each time you pause speaking, it prints the
result on the next line of the 16x2 LCD and immediately continues listening for the next sentence.
"""
import argparse
from esp32_mic import WIFI_PORT
from beamformer import VALID_MIC_MODES
from lcd_main import run_continuous
from denoiser import DEFAULT_DENOISER_MODEL
from separator import DEFAULT_SEP_MODEL
from lid import DEFAULT_LID_DIR

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wifi", default=None, help="ESP32-S3 WiFi IP, e.g. 192.168.4.1")
    ap.add_argument("--udp-port", type=int, default=WIFI_PORT, help="ESP32 UDP port (default: 5005)")
    ap.add_argument("--port", default=None, help="ESP32 USB serial port, e.g. COM9")
    ap.add_argument("--src", default="auto", choices=["zh", "en", "auto"],
                    help="Spoken input language: 'auto' (default, EN+ZH), 'en', or 'zh'")
    ap.add_argument("--out", default="en", choices=["hinglish", "en"],
                    help="Output on LCD: 'en' (default for test) or 'hinglish'")
    ap.add_argument("--silence", type=float, default=0.42,
                    help="Pause (seconds) that ends a sentence and prints to next line")
    ap.add_argument("--thresh", type=float, default=0.0)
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
    ap.add_argument("--max-utt", type=float, default=3.0,
                    help="Max utterance length in seconds before zero-gap rollover (default: 3.0)")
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
    ap.add_argument("--asr", default="auto", choices=["auto", "sensevoice", "multidialect", "hybrid"],
                    help="ASR backend (default: auto)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="Execution device (default: auto)")
    ap.add_argument("--mic-mode", default="sum", choices=VALID_MIC_MODES,
                    help="Dual-mic combining mode for stereo ESP32-S3 pods (default: sum)")
    ap.add_argument("--mic-spacing", type=float, default=4.0,
                    help="Mic spacing in cm for cardioid beamforming (default: 4.0)")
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
        agc=False,
        use_lid=False,
        lid_dir=a.lid_dir,
        asr_backend=a.asr,
        device=a.device,
        mic_mode=a.mic_mode,
        mic_spacing=a.mic_spacing,
    )
