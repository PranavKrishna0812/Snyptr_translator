"""
Continuous speech-to-LCD test wrapper (also supports --src en, --src zh, or --src auto).
Listens continuously without pressing Enter: each time you pause speaking, it prints the
result on the next line of the 16x2 LCD and immediately continues listening for the next sentence.
"""
import argparse
from esp32_mic import WIFI_PORT
from lcd_main import run_continuous

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wifi", default=None, help="ESP32-S3 WiFi IP, e.g. 192.168.4.1")
    ap.add_argument("--udp-port", type=int, default=WIFI_PORT, help="ESP32 UDP port (default: 5005)")
    ap.add_argument("--port", default=None, help="ESP32 USB serial port, e.g. COM9")
    ap.add_argument("--src", default="auto", choices=["zh", "en", "auto"],
                    help="Spoken input language: 'auto' (default, EN+ZH), 'en', or 'zh'")
    ap.add_argument("--out", default="en", choices=["hinglish", "en"],
                    help="Output on LCD: 'en' (default for test) or 'hinglish'")
    ap.add_argument("--silence", type=float, default=0.65,
                    help="Pause (seconds) that ends a sentence and prints to next line")
    ap.add_argument("--thresh", type=float, default=0.0)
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
