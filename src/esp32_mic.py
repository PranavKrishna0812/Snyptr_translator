import argparse, queue, socket, time, wave
import numpy as np

SR = 16000
SAMPLES = 512                    # must match the ESP32 firmware
PACKET = 2 + SAMPLES * 2         # USB: 2 sync bytes + 512 int16 samples
SYNC = b"\xa5\x5a"
WIFI_PORT = 5005


class SerialMic:
    """ESP32 over USB serial (debug link)."""

    def __init__(self, port, baud=921600):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.1)
        self.buf = bytearray()
        self.bad = 0

    def write(self, data):                    # text frame to the LCD
        self.ser.write(data)

    def send_packet(self, prefix, data):
        if isinstance(data, str):
            data = data.encode("ascii", "replace")
        self.ser.write(data)

    def reset_input_buffer(self):
        self.ser.reset_input_buffer()

    def wait_ready(self, timeout=4.0):
        return True

    def consume_session_reset(self):
        return False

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


class WifiMic:
    """ESP32 over WiFi (UDP).
    Supports both legacy client mode (connect to ESP32 AP IP) and
    listen/server mode (bind 0.0.0.0:port for Jetson Hotspot)."""

    def __init__(self, ip, port=WIFI_PORT):
        self.listen_mode = ip in ("listen", "0.0.0.0", "*")
        self.port = port
        self.addr = None if self.listen_mode else (ip, port)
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
        self.sock.bind(("", port if self.listen_mode else 0))
        self.sock.settimeout(0.1)
        self.last_seq = None
        self.bad = 0                          # packets lost so far
        self.last_hello = 0.0
        self.last_ack = 0.0
        self.last_rx = 0.0
        self._session_reset = False
        if not self.listen_mode:
            self._hello()

    def _hello(self):
        if self.addr is None:
            return
        try:
            self.sock.sendto(b"H", self.addr) # registers us + keeps link alive
        except OSError:
            pass
        self.last_hello = time.time()

    def _send_ack(self):
        if self.addr is None:
            return
        try:
            self.sock.sendto(b"A", self.addr) # confirms Jetson listener is alive
        except OSError:
            pass
        self.last_ack = time.time()

    def consume_session_reset(self):
        if self._session_reset:
            self._session_reset = False
            return True
        return False

    def write(self, data):                    # text frame to the LCD
        if self.addr is None:
            return
        if isinstance(data, str):
            data = data.encode("ascii", "replace")
        try:
            self.sock.sendto(b"T" + data.rstrip(b"\r\n"), self.addr)
        except OSError:
            pass

    def send_packet(self, prefix, data):      # typed UDP frame (b"T", b"P", b"S")
        if self.addr is None:
            return
        if isinstance(data, str):
            data = data.encode("ascii", "replace")
        try:
            self.sock.sendto(prefix + data.rstrip(b"\r\n"), self.addr)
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
        self.last_rx = 0.0

    def wait_ready(self, timeout=4.0):
        """Confirm bidirectional UDP link with the ESP32-P4 / ESP32-S3."""
        t0 = time.time()
        next_h = 0.0
        while time.time() - t0 < timeout:
            if not self.listen_mode:
                now = time.time()
                if now >= next_h:
                    self._hello()
                    next_h = now + 0.35
            b = self.read_block()
            if b is not None:
                return True
        return False

    def read_block(self):
        if not self.listen_mode:
            now = time.time()
            hello_interval = 0.20 if (now - self.last_rx > 1.0) else 1.0
            if now - self.last_hello >= hello_interval:
                self._hello()
        try:
            data, peer = self.sock.recvfrom(2048)
        except (socket.timeout, ConnectionResetError, OSError):
            return None

        if self.listen_mode:
            if len(data) >= 1 and data[:1] == b"H":
                self.addr = peer
                self.last_rx = time.time()
                if data.startswith(b"H!"):
                    self._session_reset = True
                    self.last_seq = None
                self._send_ack()
                return None
            if len(data) >= 1 and data[:1] == b"X":
                self.addr = peer
                self._session_reset = True
                self.last_seq = None
                return None

        if len(data) != 2 + SAMPLES * 2:
            return None

        now = time.time()
        self.last_rx = now
        if self.listen_mode:
            self.addr = peer
            if now - self.last_ack >= 1.0:
                self._send_ack()

        seq = int.from_bytes(data[:2], "little")
        if self.last_seq is not None:
            gap = (seq - self.last_seq - 1) & 0xFFFF
            if 0 < gap < 1000:
                self.bad += gap
        self.last_seq = seq
        return np.frombuffer(data[2:], dtype="<i2").astype(np.float32) / 32768.0


class MacMic:
    """Fallback: the laptop's own microphone."""

    def __init__(self):
        import sounddevice as sd
        self.q = queue.Queue()
        self.stream = sd.InputStream(
            samplerate=SR, channels=1, dtype="float32", blocksize=SAMPLES,
            callback=lambda d, f, t, s: self.q.put(d[:, 0].copy()))
        self.stream.start()
        self.bad = 0

    def write(self, data):
        pass

    def send_packet(self, prefix, data):
        pass

    def reset_input_buffer(self):
        pass

    def wait_ready(self, timeout=4.0):
        return True

    def consume_session_reset(self):
        return False

    def read_block(self):
        try:
            return self.q.get(timeout=0.1)
        except queue.Empty:
            return None


def open_mic(port=None, wifi=None, udp_port=WIFI_PORT):
    if wifi:
        return WifiMic(wifi, port=udp_port)
    if port:
        return SerialMic(port)
    return MacMic()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="ESP32 USB port, e.g. COM3")
    ap.add_argument("--wifi", default=None, help="ESP32 WiFi IP, e.g. 192.168.4.1")
    ap.add_argument("--udp-port", type=int, default=WIFI_PORT, help="ESP32 UDP port (default: 5005)")
    ap.add_argument("--lcd-test", default=None, help="Send a 2-row '|'-separated test message to 16x2 LCD")
    ap.add_argument("--seconds", type=float, default=5)
    a = ap.parse_args()

    mic = open_mic(a.port, a.wifi, a.udp_port)
    print("Source:", f"{a.wifi}:{a.udp_port}" if a.wifi else (a.port or "Local microphone"))
    if a.wifi:
        print(f"Connecting to ESP32-P4 / ESP32-S3 at {a.wifi}:{a.udp_port}...")
        if not mic.wait_ready(timeout=4.0):
            raise SystemExit(
                f"\n[ERROR] No UDP response from {a.wifi}:{a.udp_port}!\n"
                "  1. Switch your laptop/Jetson Wi-Fi from your normal network to 'Translator-Pod' (password: 12345678).\n"
                "  2. If OS says 'No internet', click 'Keep / Connect anyway' so it doesn't switch back.\n"
                "  3. Check that the ESP32-P4 / ESP32-S3 display shows 'IP: 192.168.4.1'."
            )
        print("Connected to ESP32-P4 / ESP32-S3 UDP pod!")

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

    blocks, t0, n = [], time.time(), 0
    while time.time() - t0 < a.seconds:
        b = mic.read_block()
        if b is None:
            continue
        blocks.append(b)
        n += 1
        if n % 8 == 0:
            level = float(np.sqrt(np.mean(b ** 2)))
            print(f"{'#' * min(int(level * 400), 60):<60} {level:.4f}")

    if not blocks:
        raise SystemExit("No audio received. Check the connection and the firmware.")
    audio = np.concatenate(blocks)
    with wave.open("test_mic.wav", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"\nSaved test_mic.wav | {len(audio)/SR:.1f}s | peak {np.abs(audio).max():.3f} | lost/resync {mic.bad}")
