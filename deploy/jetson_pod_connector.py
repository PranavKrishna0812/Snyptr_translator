#!/usr/bin/env python3
"""Event-driven D-Bus auto-connector from Jetson Orin to ESP32-P4 'Translator-Pod'.

Replaces raw `iw scan` / `nmcli` shell polling (which deadlocks on rtl88x2ce nl80211
while wpa_supplicant owns the interface) with direct, timeout-bounded D-Bus calls
against wpa_supplicant (fi.w1.wpa_supplicant1) and NetworkManager
(org.freedesktop.NetworkManager).

Features:
- Single-channel 2412 MHz active probe via wpa_supplicant (progressive fallback)
- Zero scanning while connected to Translator-Pod (no UDP audio jitter)
- Fresh BSS age check (<= 5s) so stale entries never cause false switches
- Fast teardown (3.5s grace) to restore home Wi-Fi promptly when Stop Rec is tapped
- systemd Type=notify + WatchdogSec=15 heartbeat
- Self-reload on script mtime change (after git pull)
"""

import os
import signal
import socket
import sys
import time

from dbus.mainloop.glib import DBusGMainLoop

DBusGMainLoop(set_as_default=True)

import dbus
from gi.repository import GLib

NM_BUS = "org.freedesktop.NetworkManager"
NM_PATH = "/org/freedesktop/NetworkManager"
NM_IFACE = "org.freedesktop.NetworkManager"
NM_DEV_IFACE = "org.freedesktop.NetworkManager.Device"
NM_WIFI_IFACE = "org.freedesktop.NetworkManager.Device.Wireless"
NM_AP_IFACE = "org.freedesktop.NetworkManager.AccessPoint"
NM_SETTINGS_PATH = "/org/freedesktop/NetworkManager/Settings"
NM_SETTINGS_IFACE = "org.freedesktop.NetworkManager.Settings"
NM_CONN_IFACE = "org.freedesktop.NetworkManager.Settings.Connection"
NM_ACTIVE_IFACE = "org.freedesktop.NetworkManager.Connection.Active"
PROPS_IFACE = "org.freedesktop.DBus.Properties"

WPA_BUS = "fi.w1.wpa_supplicant1"
WPA_PATH = "/fi/w1/wpa_supplicant1"
WPA_IFACE = "fi.w1.wpa_supplicant1"
WPA_DEV_IFACE = "fi.w1.wpa_supplicant1.Interface"
WPA_BSS_IFACE = "fi.w1.wpa_supplicant1.BSS"

NM_DEVICE_TYPE_WIFI = 2
NM_ACTIVE_STATE_ACTIVATED = 2
NM_ACTIVE_STATE_ACTIVATING = 1
NM_ACTIVE_STATE_DEACTIVATING = 3
NM_ACTIVE_STATE_DEACTIVATED = 4

DBUS_TIMEOUT = 2.0
ACTIVATE_TIMEOUT = 5.0
DEACTIVATE_TIMEOUT = 3.0
MAX_BSS_AGE_SEC = 5
NM_FALLBACK_EVERY_TICKS = 10
WATCHDOG_INTERVAL_MS = 4000
COOLDOWN_SEC = 2.0

DISCONNECTED_WPA_STATES = frozenset(
    ("disconnected", "scanning", "inactive", "interface_disabled")
)

POD_SSID = os.environ.get("POD_SSID", "Translator-Pod")
POD_SSID_BYTES = POD_SSID.encode("utf-8")
POD_FREQ = int(os.environ.get("POD_FREQ", "2412"))
SCAN_INTERVAL_MS = int(os.environ.get("SCAN_INTERVAL_MS", "1500"))
DISCONNECT_GRACE_SEC = float(os.environ.get("DISCONNECT_GRACE_SEC", "3.5"))
CONNECT_TIMEOUT_SEC = float(os.environ.get("CONNECT_TIMEOUT_SEC", "10.0"))
CONFIGURED_WIFI_DEV = os.environ.get("WIFI_DEV", "").strip()


def log(msg: str) -> None:
    print(f"[CONNECTOR] {msg}", flush=True)


def sd_notify(message: str) -> None:
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sock.sendto(message.encode("utf-8"), addr)
    except OSError:
        pass
    finally:
        sock.close()


def _bytes_to_bytes(val) -> bytes:
    if isinstance(val, (bytes, bytearray)):
        return bytes(val)
    try:
        return bytes(int(b) & 0xFF for b in val)
    except Exception:
        return b""


class PodConnector:
    def __init__(self) -> None:
        self.bus = dbus.SystemBus()
        self.loop = GLib.MainLoop()
        self.script_path = os.path.abspath(__file__)
        try:
            self.script_mtime = os.stat(self.script_path).st_mtime
        except OSError:
            self.script_mtime = 0.0

        self.wifi_dev_name = CONFIGURED_WIFI_DEV
        self.nm_dev_path = None
        self.wpa_iface_path = None
        self.wpa_signal_matches = []
        self.nm_signal_matches = []

        self.scan_mode = 0  # 0: active+SSID+freq+noRoam, 1: drop AllowRoam, 2: drop Channels
        self.scan_in_flight = False
        self.tick_count = 0

        self.state = "WATCHING"  # WATCHING | CONNECTING | CONNECTED
        self.connect_started = 0.0
        self.active_conn_path = None
        self.disconnect_since = None
        self.cooldown_until = 0.0

        self._resolve_interfaces()

    def _clear_signal_matches(self, matches) -> None:
        for m in matches:
            try:
                m.remove()
            except Exception:
                pass
        matches.clear()

    def _get_prop(self, bus_name: str, path: str, iface: str, prop: str):
        obj = self.bus.get_object(bus_name, path, introspect=False)
        props = dbus.Interface(obj, PROPS_IFACE)
        return props.Get(iface, prop, timeout=DBUS_TIMEOUT)

    def _get_all_props(self, bus_name: str, path: str, iface: str):
        obj = self.bus.get_object(bus_name, path, introspect=False)
        props = dbus.Interface(obj, PROPS_IFACE)
        return props.GetAll(iface, timeout=DBUS_TIMEOUT)

    def _resolve_nm_device(self) -> bool:
        try:
            nm_obj = self.bus.get_object(NM_BUS, NM_PATH, introspect=False)
            nm = dbus.Interface(nm_obj, NM_IFACE)
            dev_path = None
            if self.wifi_dev_name:
                try:
                    dev_path = str(nm.GetDeviceByIpIface(self.wifi_dev_name, timeout=DBUS_TIMEOUT))
                except dbus.DBusException:
                    dev_path = None

            if not dev_path:
                for cand in nm.GetDevices(timeout=DBUS_TIMEOUT):
                    try:
                        dtype = int(self._get_prop(NM_BUS, str(cand), NM_DEV_IFACE, "DeviceType"))
                        if dtype == NM_DEVICE_TYPE_WIFI:
                            dev_path = str(cand)
                            self.wifi_dev_name = str(
                                self._get_prop(NM_BUS, dev_path, NM_DEV_IFACE, "Interface")
                            )
                            break
                    except dbus.DBusException:
                        continue

            if not dev_path:
                return False

            if dev_path != self.nm_dev_path:
                self._clear_signal_matches(self.nm_signal_matches)
                self.nm_dev_path = dev_path
                m = self.bus.add_signal_receiver(
                    self._on_nm_ap_added,
                    signal_name="AccessPointAdded",
                    dbus_interface=NM_WIFI_IFACE,
                    bus_name=NM_BUS,
                    path=self.nm_dev_path,
                )
                self.nm_signal_matches.append(m)
                log(f"Bound NetworkManager device '{self.wifi_dev_name}' ({self.nm_dev_path})")
            return True
        except dbus.DBusException as exc:
            log(f"NM resolve error: {exc}")
            self.nm_dev_path = None
            return False

    def _resolve_wpa_iface(self) -> bool:
        if not self.wifi_dev_name:
            return False
        try:
            wpa_obj = self.bus.get_object(WPA_BUS, WPA_PATH, introspect=False)
            wpa = dbus.Interface(wpa_obj, WPA_IFACE)
            iface_path = str(wpa.GetInterface(self.wifi_dev_name, timeout=DBUS_TIMEOUT))
            if iface_path != self.wpa_iface_path:
                self._clear_signal_matches(self.wpa_signal_matches)
                self.wpa_iface_path = iface_path
                self.scan_in_flight = False
                self.wpa_signal_matches.append(
                    self.bus.add_signal_receiver(
                        self._on_wpa_bss_added,
                        signal_name="BSSAdded",
                        dbus_interface=WPA_DEV_IFACE,
                        bus_name=WPA_BUS,
                        path=self.wpa_iface_path,
                    )
                )
                self.wpa_signal_matches.append(
                    self.bus.add_signal_receiver(
                        self._on_wpa_scan_done,
                        signal_name="ScanDone",
                        dbus_interface=WPA_DEV_IFACE,
                        bus_name=WPA_BUS,
                        path=self.wpa_iface_path,
                    )
                )
                log(f"Bound wpa_supplicant interface '{self.wifi_dev_name}' ({self.wpa_iface_path})")
            return True
        except dbus.DBusException as exc:
            log(f"wpa_supplicant resolve error: {exc}")
            self.wpa_iface_path = None
            self.scan_in_flight = False
            return False

    def _resolve_interfaces(self) -> bool:
        ok_nm = self._resolve_nm_device()
        ok_wpa = self._resolve_wpa_iface() if ok_nm else False
        return ok_nm and ok_wpa

    def _get_active_wifi_conn(self):
        """Return (active_conn_path, id, state) for the Wi-Fi device, or (None, '', 0)."""
        if not self.nm_dev_path:
            return None, "", 0
        try:
            ac_path = str(self._get_prop(NM_BUS, self.nm_dev_path, NM_DEV_IFACE, "ActiveConnection"))
            if not ac_path or ac_path == "/":
                return None, "", 0
            ac_id = str(self._get_prop(NM_BUS, ac_path, NM_ACTIVE_IFACE, "Id"))
            ac_state = int(self._get_prop(NM_BUS, ac_path, NM_ACTIVE_IFACE, "State"))
            return ac_path, ac_id, ac_state
        except dbus.DBusException:
            return None, "", 0

    def _find_saved_pod_conn(self):
        try:
            s_obj = self.bus.get_object(NM_BUS, NM_SETTINGS_PATH, introspect=False)
            settings = dbus.Interface(s_obj, NM_SETTINGS_IFACE)
            for c_path in settings.ListConnections(timeout=DBUS_TIMEOUT):
                c_path_s = str(c_path)
                try:
                    c_obj = self.bus.get_object(NM_BUS, c_path_s, introspect=False)
                    c_iface = dbus.Interface(c_obj, NM_CONN_IFACE)
                    cfg = c_iface.GetSettings(timeout=DBUS_TIMEOUT)
                    if str(cfg.get("connection", {}).get("id", "")) == POD_SSID:
                        return c_path_s
                except dbus.DBusException:
                    continue
        except dbus.DBusException as exc:
            log(f"ListConnections error: {exc}")
        return None

    def _sync_state_with_nm(self) -> None:
        ac_path, ac_id, ac_state = self._get_active_wifi_conn()
        if ac_id == POD_SSID:
            if ac_state == NM_ACTIVE_STATE_ACTIVATED:
                if self.state != "CONNECTED":
                    if self.state == "CONNECTING" and self.connect_started > 0:
                        elapsed = time.monotonic() - self.connect_started
                        log(f"Connected to '{POD_SSID}' in {elapsed:.2f}s")
                    else:
                        log(f"Already connected to '{POD_SSID}'")
                    self.state = "CONNECTED"
                    self.disconnect_since = None
                self.active_conn_path = ac_path
                return
            if ac_state == NM_ACTIVE_STATE_ACTIVATING:
                if self.state != "CONNECTING":
                    self.state = "CONNECTING"
                    self.connect_started = time.monotonic()
                self.active_conn_path = ac_path
                return

        if self.state == "CONNECTED":
            log(f"'{POD_SSID}' connection ended (active='{ac_id or 'none'}') -> WATCHING")
            self.state = "WATCHING"
            self.active_conn_path = None
            self.disconnect_since = None
            self.cooldown_until = time.monotonic() + COOLDOWN_SEC
        elif self.state == "CONNECTING":
            if ac_id != POD_SSID and (time.monotonic() - self.connect_started) >= 1.5:
                log(f"Connection attempt to '{POD_SSID}' did not activate (active='{ac_id or 'none'}') -> WATCHING")
                self.state = "WATCHING"
                self.active_conn_path = None
                self.cooldown_until = time.monotonic() + COOLDOWN_SEC
            elif (time.monotonic() - self.connect_started) >= CONNECT_TIMEOUT_SEC:
                log(f"Connection attempt to '{POD_SSID}' timed out after {CONNECT_TIMEOUT_SEC:.1f}s -> WATCHING")
                self.state = "WATCHING"
                self.active_conn_path = None
                self.cooldown_until = time.monotonic() + COOLDOWN_SEC

    def _find_fresh_pod_bss(self):
        if not self.wpa_iface_path:
            return None
        try:
            bsses = self._get_prop(WPA_BUS, self.wpa_iface_path, WPA_DEV_IFACE, "BSSs")
        except dbus.DBusException:
            self.wpa_iface_path = None
            return None

        for bss_path in bsses:
            try:
                props = self._get_all_props(WPA_BUS, str(bss_path), WPA_BSS_IFACE)
                ssid = _bytes_to_bytes(props.get("SSID", b""))
                if ssid != POD_SSID_BYTES:
                    continue
                age = int(props.get("Age", 0))
                if age <= MAX_BSS_AGE_SEC:
                    freq = int(props.get("Frequency", 0))
                    signal_dbm = int(props.get("Signal", 0))
                    return (str(bss_path), freq, signal_dbm, age)
            except dbus.DBusException:
                continue
        return None

    def _check_nm_aps_fallback(self) -> bool:
        if not self.nm_dev_path:
            return False
        try:
            dev_obj = self.bus.get_object(NM_BUS, self.nm_dev_path, introspect=False)
            wifi = dbus.Interface(dev_obj, NM_WIFI_IFACE)
            aps = wifi.GetAllAccessPoints(timeout=DBUS_TIMEOUT)
        except dbus.DBusException:
            return False

        now_boot = time.monotonic()
        for ap_path in aps:
            try:
                props = self._get_all_props(NM_BUS, str(ap_path), NM_AP_IFACE)
                ssid = _bytes_to_bytes(props.get("Ssid", b""))
                if ssid != POD_SSID_BYTES:
                    continue
                last_seen = int(props.get("LastSeen", -1))
                # NM LastSeen is CLOCK_BOOTTIME seconds; ignore stale entries > 6s old
                if last_seen >= 0 and (now_boot - last_seen) > (MAX_BSS_AGE_SEC + 1):
                    continue
                return True
            except dbus.DBusException:
                continue
        return False

    def _trigger_wpa_scan(self) -> None:
        if not self.wpa_iface_path or self.scan_in_flight:
            return

        while self.scan_mode <= 2:
            args = {
                "Type": dbus.String("active"),
                "SSIDs": dbus.Array([dbus.ByteArray(POD_SSID_BYTES)], signature="ay"),
            }
            if self.scan_mode in (0, 1):
                args["Channels"] = dbus.Array(
                    [dbus.Struct((dbus.UInt32(POD_FREQ), dbus.UInt32(20)), signature="uu")],
                    signature="(uu)",
                )
            if self.scan_mode == 0:
                args["AllowRoam"] = dbus.Boolean(False)

            try:
                wpa_obj = self.bus.get_object(WPA_BUS, self.wpa_iface_path, introspect=False)
                wpa_dev = dbus.Interface(wpa_obj, WPA_DEV_IFACE)
                wpa_dev.Scan(args, timeout=DBUS_TIMEOUT)
                self.scan_in_flight = True
                return
            except dbus.DBusException as exc:
                err_name = str(exc.get_dbus_name() or "")
                err_msg = str(exc).lower()
                if "invalidargs" in err_name.lower() or "invalid" in err_msg:
                    log(f"wpa scan mode {self.scan_mode} rejected ({err_name}); trying fallback mode {self.scan_mode + 1}")
                    self.scan_mode += 1
                    continue
                if "already" in err_msg or "busy" in err_msg or "reject" in err_msg:
                    return
                log(f"wpa Scan error: {exc}")
                self.wpa_iface_path = None
                return

    def _activate_pod(self, reason: str) -> None:
        if self.state != "WATCHING":
            return
        if time.monotonic() < self.cooldown_until:
            return
        if not self.nm_dev_path:
            return

        conn_path = self._find_saved_pod_conn()
        if not conn_path:
            log(f"Saved NetworkManager profile '{POD_SSID}' not found! Re-run install_wifi_autoswitch.sh.")
            self.cooldown_until = time.monotonic() + 5.0
            return

        _, active_id, _ = self._get_active_wifi_conn()
        log(f"Detected '{POD_SSID}' ({reason}) -> switching from '{active_id or 'none'}'...")
        try:
            nm_obj = self.bus.get_object(NM_BUS, NM_PATH, introspect=False)
            nm = dbus.Interface(nm_obj, NM_IFACE)
            ac_path = nm.ActivateConnection(
                dbus.ObjectPath(conn_path),
                dbus.ObjectPath(self.nm_dev_path),
                dbus.ObjectPath("/"),
                timeout=ACTIVATE_TIMEOUT,
            )
            self.active_conn_path = str(ac_path)
            self.state = "CONNECTING"
            self.connect_started = time.monotonic()
            self.disconnect_since = None
        except dbus.DBusException as exc:
            log(f"ActivateConnection failed: {exc}")
            self.cooldown_until = time.monotonic() + COOLDOWN_SEC

    def _check_connected_health(self) -> None:
        if not self.wpa_iface_path:
            return
        try:
            wpa_state = str(self._get_prop(WPA_BUS, self.wpa_iface_path, WPA_DEV_IFACE, "State"))
        except dbus.DBusException:
            self.wpa_iface_path = None
            return

        if wpa_state in DISCONNECTED_WPA_STATES:
            now = time.monotonic()
            if self.disconnect_since is None:
                self.disconnect_since = now
            elif (now - self.disconnect_since) >= DISCONNECT_GRACE_SEC:
                log(
                    f"'{POD_SSID}' link lost (wpa_state={wpa_state}) for "
                    f"{now - self.disconnect_since:.1f}s -> deactivating to restore home Wi-Fi"
                )
                self._deactivate_pod()
        else:
            self.disconnect_since = None

    def _deactivate_pod(self) -> None:
        ac_path = self.active_conn_path
        if ac_path and ac_path != "/":
            try:
                nm_obj = self.bus.get_object(NM_BUS, NM_PATH, introspect=False)
                nm = dbus.Interface(nm_obj, NM_IFACE)
                nm.DeactivateConnection(dbus.ObjectPath(ac_path), timeout=DEACTIVATE_TIMEOUT)
            except dbus.DBusException as exc:
                log(f"DeactivateConnection error (harmless if already down): {exc}")
        self.state = "WATCHING"
        self.active_conn_path = None
        self.disconnect_since = None
        self.cooldown_until = time.monotonic() + COOLDOWN_SEC

    def _on_wpa_bss_added(self, bss_path, properties) -> None:
        if self.state != "WATCHING":
            return
        ssid = _bytes_to_bytes(properties.get("SSID", b""))
        if ssid != POD_SSID_BYTES:
            return
        age = int(properties.get("Age", 0))
        if age > MAX_BSS_AGE_SEC:
            return
        freq = int(properties.get("Frequency", 0))
        sig = int(properties.get("Signal", 0))
        self._activate_pod(f"BSSAdded {freq}MHz {sig}dBm age={age}s")

    def _on_wpa_scan_done(self, success) -> None:
        self.scan_in_flight = False
        if self.state != "WATCHING":
            return
        if not bool(success):
            return
        found = self._find_fresh_pod_bss()
        if found:
            _, freq, sig, age = found
            self._activate_pod(f"ScanDone {freq}MHz {sig}dBm age={age}s")

    def _on_nm_ap_added(self, ap_path) -> None:
        if self.state != "WATCHING":
            return
        try:
            props = self._get_all_props(NM_BUS, str(ap_path), NM_AP_IFACE)
            ssid = _bytes_to_bytes(props.get("Ssid", b""))
            if ssid == POD_SSID_BYTES:
                self._activate_pod("NM AccessPointAdded")
        except dbus.DBusException:
            pass

    def _check_self_reload(self) -> None:
        if self.script_mtime <= 0:
            return
        try:
            cur_mtime = os.stat(self.script_path).st_mtime
        except OSError:
            return
        if cur_mtime != self.script_mtime:
            log("Script updated -> reloading...")
            os.execv(sys.executable, [sys.executable, "-u", self.script_path, *sys.argv[1:]])

    def _on_watchdog(self) -> bool:
        sd_notify("WATCHDOG=1")
        return True

    def _on_tick(self) -> bool:
        self._check_self_reload()

        if not self.nm_dev_path:
            if not self._resolve_nm_device():
                return True
        if not self.wpa_iface_path:
            self._resolve_wpa_iface()

        self._sync_state_with_nm()

        if self.state == "CONNECTED":
            # Never scan while connected to Translator-Pod (keeps UDP jitter zero).
            self._check_connected_health()
            return True

        if self.state == "CONNECTING":
            return True

        # WATCHING
        found = self._find_fresh_pod_bss()
        if found:
            _, freq, sig, age = found
            self._activate_pod(f"BSS {freq}MHz {sig}dBm age={age}s")
            return True

        self.tick_count += 1
        if self.tick_count % NM_FALLBACK_EVERY_TICKS == 0:
            if self._check_nm_aps_fallback():
                self._activate_pod("NM AP fallback")
                return True

        self._trigger_wpa_scan()
        return True

    def _handle_stop(self, signum, _frame) -> None:
        log(f"Received signal {signum} -> stopping cleanly")
        sd_notify("STOPPING=1")
        self.loop.quit()

    def run(self) -> None:
        signal.signal(signal.SIGTERM, self._handle_stop)
        signal.signal(signal.SIGINT, self._handle_stop)

        log(
            f"Watching '{self.wifi_dev_name or 'auto'}' for SSID='{POD_SSID}' "
            f"({POD_FREQ}MHz) every {SCAN_INTERVAL_MS}ms via D-Bus (no raw iw)"
        )
        sd_notify("READY=1")

        GLib.timeout_add(WATCHDOG_INTERVAL_MS, self._on_watchdog)
        GLib.timeout_add(SCAN_INTERVAL_MS, self._on_tick)
        # Kick off an immediate first check without blocking READY=1
        GLib.idle_add(self._on_tick_once)
        self.loop.run()

    def _on_tick_once(self) -> bool:
        self._on_tick()
        return False


if __name__ == "__main__":
    PodConnector().run()
