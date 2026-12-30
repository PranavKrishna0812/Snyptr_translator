#!/usr/bin/env bash
# Installs and starts snyptr-wifi-autoswitch.service so the Jetson automatically
# switches from internet Wi-Fi to 'Translator-Pod' whenever the ESP32-P4 starts recording.
#
# Usage:
#   sudo bash deploy/install_wifi_autoswitch.sh

set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    exec sudo bash "$0" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
POD_SSID="${POD_SSID:-Translator-Pod}"
POD_PASS="${POD_PASS:-12345678}"
AUTOSWITCH_SCRIPT="${REPO_ROOT}/deploy/jetson_pod_autoswitch.sh"
CONNECTOR_SCRIPT="${REPO_ROOT}/deploy/jetson_pod_connector.py"
SERVICE_PATH="/etc/systemd/system/snyptr-wifi-autoswitch.service"

chmod +x "${CONNECTOR_SCRIPT}" "${AUTOSWITCH_SCRIPT}"

# Ensure NetworkManager has the Translator-Pod profile saved with fast-connect settings
if nmcli -t -f NAME con show | grep -Fxq "${POD_SSID}"; then
    echo "[INFO] Updating existing NetworkManager profile '${POD_SSID}'..."
else
    nmcli con add type wifi ifname "*" con-name "${POD_SSID}" ssid "${POD_SSID}" \
        wifi-sec.key-mgmt wpa-psk wifi-sec.psk "${POD_PASS}" \
        connection.autoconnect yes connection.autoconnect-priority 100
    echo "[INFO] Created NetworkManager profile '${POD_SSID}'"
fi

nmcli con mod "${POD_SSID}" \
    connection.autoconnect yes \
    connection.autoconnect-priority 100 \
    802-11-wireless.band bg \
    802-11-wireless.powersave 2 \
    802-11-wireless.mac-address-randomization 1 \
    ipv6.method disabled \
    ipv4.method manual \
    ipv4.addresses 192.168.4.10/24 \
    ipv4.gateway 192.168.4.1 \
    ipv4.ignore-auto-dns yes
# Best-effort channel hint (some NM versions only accept channel for AP mode)
nmcli con mod "${POD_SSID}" 802-11-wireless.channel 1 2>/dev/null || true
echo "[INFO] Configured fast-connect settings for '${POD_SSID}' (2.4GHz, no IPv6, static 192.168.4.10/24)"

cat > "${SERVICE_PATH}" <<EOF
[Unit]
Description=Auto-switch Jetson Wi-Fi to Translator-Pod AP when ESP32-P4 starts recording
After=NetworkManager.service wpa_supplicant.service
Wants=NetworkManager.service wpa_supplicant.service

[Service]
Type=notify
ExecStart=/usr/bin/python3 -u ${CONNECTOR_SCRIPT}
Restart=always
RestartSec=2
WatchdogSec=15
TimeoutStopSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable snyptr-wifi-autoswitch.service
systemctl restart snyptr-wifi-autoswitch.service
sleep 2

echo "[INFO] Service status: $(systemctl is-active snyptr-wifi-autoswitch.service)"
echo "[INFO] Active Wi-Fi:   $(nmcli -t -f NAME,TYPE con show --active | awk -F: '$2=="802-11-wireless"{print $1; exit}')"
echo "[INFO] Recent connector logs:"
journalctl -u snyptr-wifi-autoswitch.service -n 8 --no-pager
