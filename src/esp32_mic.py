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

    def reset_input_buffer(self):
        self.ser.reset_input_buffer()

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
    """ESP32 over WiFi (UDP). The pod is the access point; we say hello to it."""

    def __init__(self, ip, port=WIFI_PORT):
        self.addr = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", 0))
        self.sock.settimeout(0.1)
        self.last_seq = None
        self.bad = 0                          # packets lost so far
        self.last_hello = 0.0
        self._hello()

    def _hello(self):
        self.sock.sendto(b"H", self.addr)     # registers us + keeps link alive
        self.last_hello = time.time()

    def write(self, data):                    # text frame to the LCD
        self.sock.sendto(b"T" + data.rstrip(b"\r\n"), self.addr)

    def reset_input_buffer(self):
        pass

    def read_block(self):
        if time.time() - self.last_hello > 1.0:
            self._hello()
        try:
            data, _ = self.sock.recvfrom(2048)
        except socket.timeout:
            return None
        if len(data) != 2 + SAMPLES * 2:
            return None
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

    def reset_input_buffer(self):
        pass

    def read_block(self):
        try:
            return self.q.get(timeout=0.1)
        except queue.Empty:
            return None


def open_mic(port=None, wifi=None):
    if wifi:
        return WifiMic(wifi)
    if port:
        return SerialMic(port)
    return MacMic()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="ESP32 USB port")
    ap.add_argument("--wifi", default=None, help="ESP32 WiFi IP, e.g. 192.168.4.1")
    ap.add_argument("--seconds", type=float, default=5)
    a = ap.parse_args()

    mic = open_mic(a.port, a.wifi)
    print("Source:", a.wifi or a.port or "Mac microphone")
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
