"""
Local ESP32-S3 Wi-Fi UDP Pod Simulator (for testing without physical hardware).

Speaks the exact same UDP protocol on port 5005 as esp32s3_udp_translator.ino:
  - Waits for 'H' hello/keepalive from src/lcd_main.py or src/esp32_mic.py
  - Streams 512-sample 16 kHz int16 UDP packets (2B seq + 1024B PCM) from a WAV file or PC mic
  - Receives 'Trow0|row1|row2|row3' packets and prints the simulated 20x4 LCD frames
"""
import argparse, socket, struct, time, wave
import numpy as np

SR = 16000
SAMPLES = 512
COLS, ROWS = 16, 2


def draw_lcd(frame_str):
    parts = (frame_str.split("|") + [""] * ROWS)[:ROWS]
    print("\n[SIMULATED ESP32-S3 16x2 LCD]")
    print("+" + "-" * COLS + "+")
    for r in parts:
        print("|" + r[:COLS].ljust(COLS) + "|")
    print("+" + "-" * COLS + "+")


def draw_p4_hud(sentence):
    print("\n[SIMULATED ESP32-P4 3.5\" HUD]")
    print("=" * 48)
    print(sentence)
    print("=" * 48)


def load_wav_16k(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == SR, f"Expected {SR} Hz WAV, got {w.getframerate()} Hz"
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        if w.getnchannels() > 1:
            raw = raw.reshape(-1, w.getnchannels())[:, 0]
        return raw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--wav", default=None, help="16 kHz WAV file to stream (followed by silence)")
    ap.add_argument("--exit-after-t", type=int, default=0, help="Exit after receiving N non-boot LCD 'T' frames")
    a = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((a.bind, a.port))
    sock.settimeout(0.005)
    print(f"Simulated ESP32-S3 UDP Pod listening on {a.bind}:{a.port}...")

    wav_pcm = load_wav_16k(a.wav) if a.wav else None
    wav_pos = 0
    client = None
    last_hello = 0.0
    seq = 0
    t_frames = 0
    next_tick = time.perf_counter()

    mic_stream, mic_q = None, None
    if wav_pcm is None:
        import queue, sounddevice as sd
        mic_q = queue.Queue()
        mic_stream = sd.InputStream(
            samplerate=SR, channels=1, dtype="float32", blocksize=SAMPLES,
            callback=lambda d, f, t, s: mic_q.put((np.clip(d[:, 0], -1, 1) * 32767).astype("<i2"))
        )
        mic_stream.start()

    try:
        while True:
            try:
                while True:
                    data, addr = sock.recvfrom(2048)
                    if not data:
                        continue
                    if data[:1] == b"H":
                        if client != addr:
                            print(f"Laptop connected from {addr[0]}:{addr[1]}")
                        client = addr
                        last_hello = time.time()
                    elif data[:1] == b"T":
                        last_hello = time.time()
                        text = data[1:].decode("ascii", "replace")
                        draw_lcd(text)
                        if "SYSTEM READY" not in text and text.strip("| "):
                            t_frames += 1
                            if a.exit_after_t and t_frames >= a.exit_after_t:
                                print("Received target LCD translation frame(s); exiting simulator.")
                                raise SystemExit(0)
                    elif data[:1] == b"P":
                        last_hello = time.time()
                        text = data[1:].decode("ascii", "replace")
                        draw_p4_hud(text)
                        if text.strip():
                            t_frames += 1
                            if a.exit_after_t and t_frames >= a.exit_after_t:
                                print("Received target P4 translation frame(s); exiting simulator.")
                                raise SystemExit(0)
                    elif data[:1] == b"S":
                        last_hello = time.time()
                        status = data[1:].decode("ascii", "replace")
                        print(f"[P4 STATUS] {status}")
            except socket.timeout:
                pass

            if client and (time.time() - last_hello > 5.0):
                client = None

            if not client:
                next_tick = time.perf_counter() + (SAMPLES / SR)
                time.sleep(0.01)
                continue

            if wav_pcm is not None:
                now = time.perf_counter()
                if now < next_tick:
                    time.sleep(max(0.0, next_tick - now))
                next_tick += SAMPLES / SR

                # Send 1.2s of quiet room tone first for noise calibration, then WAV, then silence
                lead_blocks = int(1.2 * SR / SAMPLES)
                if seq < lead_blocks:
                    block = np.zeros(SAMPLES, dtype="<i2")
                elif wav_pos < len(wav_pcm):
                    chunk = wav_pcm[wav_pos : wav_pos + SAMPLES]
                    wav_pos += SAMPLES
                    block = np.pad(chunk, (0, max(0, SAMPLES - len(chunk)))) if len(chunk) < SAMPLES else chunk
                else:
                    block = np.zeros(SAMPLES, dtype="<i2")
            else:
                block = mic_q.get()

            pkt = struct.pack("<H", seq & 0xFFFF) + block.astype("<i2").tobytes()
            sock.sendto(pkt, client)
            seq = (seq + 1) & 0xFFFF
    except KeyboardInterrupt:
        print("\nSimulator stopped.")
