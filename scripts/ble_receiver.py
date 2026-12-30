"""
BLE 5.0 GATT File Receiver for Waveshare ESP32-P4 Translator Pod (Snyptr-P4-Pod).

Usage:
  pip install bleak
  python scripts/ble_receiver.py --list
  python scripts/ble_receiver.py --get 1.txt
  python scripts/ble_receiver.py --get-all
  python scripts/ble_receiver.py --listen
"""
import argparse
import asyncio
from pathlib import Path

from bleak import BleakClient, BleakScanner

DEVICE_NAME = "Snyptr-P4-Pod"
SVC_UUID = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
RX_UUID = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
TX_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"


class PodBleSession:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.buf = bytearray()
        self.active_file = None  # dict(name, expected, data)
        self.listed = []
        self.list_done = asyncio.Event()
        self.file_done = asyncio.Event()

    def on_notify(self, _sender, data: bytearray):
        self.buf.extend(data)
        self._drain()

    def _drain(self):
        while self.buf:
            if self.active_file is not None:
                need = self.active_file["expected"] - len(self.active_file["data"])
                take = min(need, len(self.buf))
                self.active_file["data"].extend(self.buf[:take])
                del self.buf[:take]
                if len(self.active_file["data"]) >= self.active_file["expected"]:
                    dest = self.out_dir / self.active_file["name"]
                    dest.write_bytes(self.active_file["data"])
                    print(f"[SAVED] {dest} ({len(self.active_file['data'])} bytes)")
                    self.active_file = None
                    self.file_done.set()
                continue

            nl = self.buf.find(b"\n")
            if nl < 0:
                break
            line = self.buf[:nl].decode("utf-8", "replace").rstrip("\r")
            del self.buf[: nl + 1]
            if not line:
                continue

            if line.startswith("FILE:"):
                parts = line.split(":")
                if len(parts) >= 3:
                    self.listed.append((parts[1], int(parts[2])))
            elif line == "ENDLIST":
                self.list_done.set()
            elif line.startswith("BEGIN:"):
                parts = line.split(":")
                name = parts[1]
                expected = int(parts[2])
                print(f"[RX] Receiving {name} ({expected} bytes)...")
                self.active_file = {"name": name, "expected": expected, "data": bytearray()}
                if expected == 0:
                    (self.out_dir / name).write_bytes(b"")
                    print(f"[SAVED] {self.out_dir / name} (0 bytes)")
                    self.active_file = None
                    self.file_done.set()
            elif line.startswith("END:"):
                pass
            else:
                print(f"[POD] {line}")


async def run(args):
    print(f"Scanning for '{DEVICE_NAME}'...")
    dev = await BleakScanner.find_device_by_filter(
        lambda d, adv: (d.name == DEVICE_NAME)
        or (SVC_UUID in [u.lower() for u in (adv.service_uuids or [])]),
        timeout=12.0,
    )
    if not dev:
        raise SystemExit(
            f"Could not find '{DEVICE_NAME}'. Enable Bluetooth in Settings > BT on the ESP32-P4 pod."
        )

    session = PodBleSession(Path(args.out_dir))
    async with BleakClient(dev) as client:
        print(f"Connected to {dev.name} ({dev.address})")
        await client.start_notify(TX_UUID, session.on_notify)

        if args.list or args.get_all:
            session.listed.clear()
            session.list_done.clear()
            await client.write_gatt_char(RX_UUID, b"LIST\n", response=False)
            await asyncio.wait_for(session.list_done.wait(), timeout=10.0)
            print(f"\nFiles on pod ({len(session.listed)}):")
            for name, sz in session.listed:
                print(f"  - {name:<10} {sz:>8} B")

        if args.get:
            session.file_done.clear()
            await client.write_gatt_char(RX_UUID, f"GET:{args.get}\n".encode(), response=False)
            await asyncio.wait_for(session.file_done.wait(), timeout=60.0)

        if args.get_all:
            for name, _ in list(session.listed):
                session.file_done.clear()
                await client.write_gatt_char(RX_UUID, f"GET:{name}\n".encode(), response=False)
                await asyncio.wait_for(session.file_done.wait(), timeout=60.0)

        if args.listen:
            print("Listening for pushed files (tap BT SEND in Storage app on pod). Ctrl+C to stop...")
            await client.write_gatt_char(RX_UUID, b"PULL\n", response=False)
            try:
                while client.is_connected:
                    await asyncio.sleep(0.5)
            except KeyboardInterrupt:
                print("\nStopped.")

        await client.stop_notify(TX_UUID)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="received_translations", help="Output folder for saved files")
    ap.add_argument("--list", action="store_true", help="List translation files on the pod")
    ap.add_argument("--get", default=None, help="Download a single file, e.g. 1.txt")
    ap.add_argument("--get-all", action="store_true", help="Download all translation files")
    ap.add_argument("--listen", action="store_true", help="Stay connected and auto-save files pushed via BT SEND")
    args = ap.parse_args()
    if not (args.list or args.get or args.get_all or args.listen):
        args.list = True
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
