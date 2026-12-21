import argparse
import queue
import socket
import time
import wave
from pathlib import Path

import numpy as np

from beamformer import DualMicBeamformer, VALID_MIC_MODES

SR = 16000
SAMPLES = 512                    # mono block size (32 ms @ 16 kHz)
PACKET = 2 + SAMPLES * 2         # legacy mono UDP / USB packet: 2B seq + 512 int16 samples
SYNC = b"\xa5\x5a"
WIFI_PORT = 5005

STEREO_SAMPLES = 256             # dual-mic stereo frames per UDP packet (16 ms @ 16 kHz)
STEREO_MAGIC = b"S2"
STEREO_PACKET = 4 + STEREO_SAMPLES * 4  # 'S2' (2B) + seq (2B) + 256 * [L, R] int16 (1024B) = 1028B


class SerialMic:
    """ESP32 over USB serial (debug link)."""

    def __init__(self, port, baud=921600):
        import serial

        self.ser = serial.Serial(port, baud, timeout=0.1)
        self.buf = bytearray()
        self.bad = 0
        self.channels = 1

    def write(self, data):                    # text frame to the LCD
        self.ser.write(data)

    def reset_input_buffer(self):
        self.ser.reset_input_buffer()

    def wait_ready(self, timeout=4.0):
        return True

    def read_block(self):
        while True:
            i = self.buf.find(SYNC)
            if i < 0:
                if len(self.buf) > 1:
                    del self.buf[:-1]
            else:
                if i > 0:
                    del self.buf[:i]
                    self.bad += 1
                if len(self.buf) >= PACKET:
                    payload = bytes(self.buf[2:PACKET])
                    del self.buf[:PACKET]
                    return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
            data = self.ser.read(4096)
            if not data:
                return None
            self.buf += data

    def read_block_with_stereo(self):
        return self.read_block(), None


class WifiMic:
    """ESP32 over WiFi (UDP). Supports both 1-mic mono and 2-mic stereo ('S2') packets."""

    def __init__(self, ip, port=WIFI_PORT, mic_mode="sum", mic_spacing_cm=4.0):
        self.addr = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
        except OSError:
            pass
        if hasattr(socket, "SIO_UDP_CONNRESET"):
            try:
                self.sock.ioctl(socket.SIO_UDP_CONNRESET, False)
            except OSError:
                pass
        self.sock.bind(("", 0))
        self.sock.settimeout(0.1)
        self.last_seq = None
        self.bad = 0                          # packets lost so far
        self.last_hello = 0.0
        self.mic_mode = mic_mode
        self.beamformer = DualMicBeamformer(mode=mic_mode, sr=SR, spacing_cm=mic_spacing_cm)
        self.channels = 1
        self.last_rms_l = 0.0
        self.last_rms_r = 0.0
        self._mono_buf = np.zeros(0, dtype=np.float32)
        self._stereo_buf = np.zeros((0, 2), dtype=np.float32)
        self._hello()

    def _hello(self):
        try:
            self.sock.sendto(b"H", self.addr)
        except OSError:
            pass
        self.last_hello = time.time()

    def write(self, data):
        if isinstance(data, str):
            data = data.encode("ascii", "replace")
        try:
            self.sock.sendto(b"T" + data.rstrip(b"\r\n"), self.addr)
        except OSError:
            pass

    def reset_input_buffer(self):
        self.sock.setblocking(False)
        try:
            while self.sock.recvfrom(2048):
                pass
        except (BlockingIOError, ConnectionResetError, OSError):
            pass
        finally:
            self.sock.settimeout(0.1)
        self.last_seq = None
        self.bad = 0
        self._mono_buf = np.zeros(0, dtype=np.float32)
        self._stereo_buf = np.zeros((0, 2), dtype=np.float32)
        self.beamformer.reset()

    def wait_ready(self, timeout=4.0):
        """Confirm bidirectional UDP link with the ESP32-S3 before testing."""
        t0 = time.time()
        next_h = 0.0
        while time.time() - t0 < timeout:
            now = time.time()
            if now >= next_h:
                self._hello()
                next_h = now + 0.35
            b = self.read_raw_block()
            if b is not None:
                return True
        return False

    def _track_seq(self, seq: int) -> None:
        if self.last_seq is not None:
            gap = (seq - self.last_seq - 1) & 0xFFFF
            if 0 < gap < 1000:
                self.bad += gap
        self.last_seq = seq

    def read_raw_block(self):
        """Read one raw UDP packet: returns (256, 2) for stereo 'S2', (512,) for mono, or None."""
        if time.time() - self.last_hello > 1.0:
            self._hello()
        try:
            data, _ = self.sock.recvfrom(2048)
        except (socket.timeout, ConnectionResetError, OSError):
            return None

        if len(data) == STEREO_PACKET and data[:2] == STEREO_MAGIC:
            seq = int.from_bytes(data[2:4], "little")
            self._track_seq(seq)
            stereo = (
                np.frombuffer(data[4:], dtype="<i2")
                .reshape(STEREO_SAMPLES, 2)
                .astype(np.float32)
                / 32768.0
            )
            self.channels = 2
            self.last_rms_l = float(np.sqrt(np.mean(stereo[:, 0] ** 2)))
            self.last_rms_r = float(np.sqrt(np.mean(stereo[:, 1] ** 2)))
            return stereo

        if len(data) == 2 + SAMPLES * 2:
            seq = int.from_bytes(data[:2], "little")
            self._track_seq(seq)
            mono = np.frombuffer(data[2:], dtype="<i2").astype(np.float32) / 32768.0
            self.channels = 1
            self.last_rms_l = float(np.sqrt(np.mean(mono ** 2)))
            self.last_rms_r = 0.0
            return mono

        return None

    def read_block_with_stereo(self):
        """Read one 512-sample mono block AND matching (512, 2) [L, R] block if stereo."""
        while len(self._mono_buf) < SAMPLES:
            raw = self.read_raw_block()
            if raw is None:
                return None, None
            if raw.ndim == 1:
                self._stereo_buf = np.zeros((0, 2), dtype=np.float32)
                if len(self._mono_buf) == 0 and len(raw) == SAMPLES:
                    return raw, None
                self._mono_buf = np.concatenate((self._mono_buf, raw)) if len(self._mono_buf) else raw
            else:
                mono_part = self.beamformer.process(raw)
                self._mono_buf = (
                    np.concatenate((self._mono_buf, mono_part))
                    if len(self._mono_buf)
                    else mono_part
                )
                self._stereo_buf = (
                    np.concatenate((self._stereo_buf, raw), axis=0)
                    if len(self._stereo_buf)
                    else raw
                )
        out_mono = self._mono_buf[:SAMPLES].copy()
        self._mono_buf = self._mono_buf[SAMPLES:]
        out_stereo = None
        if len(self._stereo_buf) >= SAMPLES:
            out_stereo = self._stereo_buf[:SAMPLES].copy()
            self._stereo_buf = self._stereo_buf[SAMPLES:]
        return out_mono, out_stereo

    def read_block(self):
        """Read one mono block of exact length SAMPLES (512 samples = 32 ms)."""
        out_mono, _ = self.read_block_with_stereo()
        return out_mono


class MacMic:
    """Fallback: the host/laptop's own microphone."""

    def __init__(self):
        import sounddevice as sd

        self.q = queue.Queue()
        self.stream = sd.InputStream(
            samplerate=SR,
            channels=1,
            dtype="float32",
            blocksize=SAMPLES,
            callback=lambda d, f, t, s: self.q.put(d[:, 0].copy()),
        )
        self.stream.start()
        self.bad = 0
        self.channels = 1

    def write(self, data):
        pass

    def reset_input_buffer(self):
        pass

    def wait_ready(self, timeout=4.0):
        return True

    def read_block(self):
        try:
            return self.q.get(timeout=0.1)
        except queue.Empty:
            return None

    def read_block_with_stereo(self):
        return self.read_block(), None


def open_mic(port=None, wifi=None, udp_port=WIFI_PORT, mic_mode="sum", mic_spacing_cm=4.0):
    if wifi:
        return WifiMic(wifi, port=udp_port, mic_mode=mic_mode, mic_spacing_cm=mic_spacing_cm)
    if port:
        return SerialMic(port)
    return MacMic()


def _write_wav(path: Path, audio: np.ndarray, channels: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="ESP32 USB port, e.g. COM3")
    ap.add_argument("--wifi", default=None, help="ESP32 WiFi IP, e.g. 192.168.4.1")
    ap.add_argument("--udp-port", type=int, default=WIFI_PORT, help="ESP32 UDP port (default: 5005)")
    ap.add_argument(
        "--mic-mode",
        default="sum",
        choices=VALID_MIC_MODES,
        help="Dual-mic combining mode: sum, cardioid, nlms, left, right (default: sum)",
    )
    ap.add_argument(
        "--mic-spacing",
        type=float,
        default=4.0,
        help="Physical spacing in cm between front/rear mics for cardioid (default: 4.0)",
    )
    ap.add_argument("--out", default="test_mic.wav", help="Output mono WAV path (default: test_mic.wav)")
    ap.add_argument("--lcd-test", default=None, help="Send a 2-row '|'-separated test message to 16x2 LCD")
    ap.add_argument("--seconds", type=float, default=5)
    a = ap.parse_args()

    mic = open_mic(a.port, a.wifi, a.udp_port, mic_mode=a.mic_mode, mic_spacing_cm=a.mic_spacing)
    print("Source:", f"{a.wifi}:{a.udp_port}" if a.wifi else (a.port or "Local microphone"))
    if a.wifi:
        print(f"Connecting to ESP32-S3 at {a.wifi}:{a.udp_port}...")
        if not mic.wait_ready(timeout=4.0):
            raise SystemExit(
                f"\n[ERROR] No UDP response from {a.wifi}:{a.udp_port}!\n"
                "  1. Switch your Wi-Fi from your normal network to 'Translator-Pod' (password: 12345678).\n"
                "  2. If Windows says 'No internet', click 'Keep / Connect anyway' so it doesn't switch back.\n"
                "  3. Check that the ESP32-S3 LCD shows 'IP: 192.168.4.1'."
            )
        print(f"Connected to ESP32-S3 UDP pod! (detected {mic.channels}ch stream, mic_mode={a.mic_mode})")

    if a.lcd_test is not None:
        frame_bytes = (a.lcd_test + "\n").encode("ascii", "replace")
        print(f"Displaying on 16x2 LCD: {a.lcd_test!r}")
        print("Holding text on LCD (adjust blue contrast knob if needed). Press Ctrl+C to stop...")
        try:
            while True:
                mic.write(frame_bytes)
                time.sleep(1.5)
        except KeyboardInterrupt:
            print("\nDone.")
        raise SystemExit(0)
    print(f"Recording {a.seconds}s - speak now...\n")

    raw_blocks, mono_blocks, t0, n = [], [], time.time(), 0
    read_fn = mic.read_raw_block if hasattr(mic, "read_raw_block") else mic.read_block
    while time.time() - t0 < a.seconds:
        b = read_fn()
        if b is None:
            continue
        if b.ndim == 2:
            raw_blocks.append(b)
            mono_blocks.append(mic.beamformer.process(b))
        else:
            mono_blocks.append(b)
        n += 1
        if n % 8 == 0:
            if b.ndim == 2:
                lv_l = float(np.sqrt(np.mean(b[:, 0] ** 2)))
                lv_r = float(np.sqrt(np.mean(b[:, 1] ** 2)))
                bar_l = "#" * min(int(lv_l * 400), 25)
                bar_r = "#" * min(int(lv_r * 400), 25)
                print(f"L:{bar_l:<25} {lv_l:.4f} | R:{bar_r:<25} {lv_r:.4f}")
            else:
                level = float(np.sqrt(np.mean(b ** 2)))
                print(f"{'#' * min(int(level * 400), 60):<60} {level:.4f}")

    if not mono_blocks:
        raise SystemExit("No audio received. Check the connection and the firmware.")

    out_path = Path(a.out)
    audio = np.concatenate(mono_blocks)
    _write_wav(out_path, audio, channels=1)
    print(f"\nSaved {out_path} | {len(audio)/SR:.1f}s | peak {np.abs(audio).max():.3f} | lost/resync {mic.bad}")

    if raw_blocks:
        stereo = np.concatenate(raw_blocks, axis=0)
        stereo_path = out_path.with_name(f"{out_path.stem}_stereo{out_path.suffix}")
        _write_wav(stereo_path, stereo, channels=2)
        l_ch, r_ch = stereo[:, 0], stereo[:, 1]
        l_rms = float(np.sqrt(np.mean(l_ch ** 2)))
        r_rms = float(np.sqrt(np.mean(r_ch ** 2)))
        l_pk = float(np.abs(l_ch).max())
        r_pk = float(np.abs(r_ch).max())
        diff_rms = float(np.sqrt(np.mean((l_ch - r_ch) ** 2)))
        lc = l_ch - float(np.mean(l_ch))
        rc = r_ch - float(np.mean(r_ch))
        corr = float(np.dot(lc, rc)) / (float(np.linalg.norm(lc) * np.linalg.norm(rc)) + 1e-8)

        print(f"Saved {stereo_path} (2ch raw)")
        print("\n=== Dual-Mic Verification Report ===")
        print(f"  Mic L (GND):  peak={l_pk:.4f}  rms={l_rms:.5f}")
        print(f"  Mic R (3V3):  peak={r_pk:.4f}  rms={r_rms:.5f}")
        print(f"  L-R diff rms: {diff_rms:.5f}")
        print(f"  L/R corr:     {corr:+.3f}")
        if l_pk < 1e-4 and r_pk < 1e-4:
            print("  [WARN] Both mics appear silent (check 3V3, GND, SCK=4, WS=5, SD=6).")
        elif l_pk < 1e-4:
            print("  [WARN] Mic L (GND) is silent — check Mic 1 wiring (VDD=3V3, L/R=GND, SD=6).")
        elif r_pk < 1e-4:
            print("  [WARN] Mic R (3V3) is silent — check Mic 2 L/R is tied to 3V3 (not GND) and SD/SCK/WS connections.")
        elif diff_rms < 1e-5:
            print("  [WARN] Mic L and Mic R are nearly identical — check that one mic has L/R=GND and the other has L/R=3V3.")
        else:
            print("  [OK] Both INMP441 mics are active and independent!")
            if corr < -0.25:
                print("  [NOTE] Mics have inverted polarity (corr < 0); 'sum' mode auto-flips R so speech adds instead of cancelling.")
