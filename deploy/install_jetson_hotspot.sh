#!/usr/bin/env bash
# Configures the Jetson Orin as an always-on Wi-Fi Hotspot ('Snyptr-Jetson',
# 10.42.0.1/24, 2.4 GHz Ch 1) and switches snyptr-translator.service to UDP
# listen mode (0.0.0.0:5005) so the ESP32-P4 connects instantaneously as a client.
#
# Usage:
#   sudo bash deploy/install_jetson_hotspot.sh

set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    exec sudo bash "$0" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

AP_SSID="${AP_SSID:-Snyptr-Jetson}"
AP_PASS="${AP_PASS:-12345678}"
AP_IP="${AP_IP:-10.42.0.1/24}"
AP_CHAN="${AP_CHAN:-1}"
RUN_USER="${RUN_USER:-snyptr2006}"
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
SERVICE_PATH="/etc/systemd/system/snyptr-translator.service"

WIFI_DEV="$(nmcli -t -f DEVICE,TYPE dev status 2>/dev/null | awk -F: '$2=="wifi"{print $1; exit}')"
WIFI_DEV="${WIFI_DEV:-wlP1p1s0}"

echo "[1/4] Disabling legacy Jetson auto-switcher daemon..."
systemctl disable --now snyptr-wifi-autoswitch.service 2>/dev/null || true

if nmcli -t -f NAME con show | grep -Fxq "Translator-Pod"; then
    nmcli con mod "Translator-Pod" connection.autoconnect no 2>/dev/null || true
    echo "[INFO] Disabled autoconnect on legacy 'Translator-Pod' profile"
fi

echo "[2/4] Creating NetworkManager hotspot profile '${AP_SSID}' (${AP_IP}, Ch ${AP_CHAN}) on '${WIFI_DEV}'..."
nmcli con delete "${AP_SSID}" >/dev/null 2>&1 || true
nmcli con add type wifi ifname "${WIFI_DEV}" mode ap con-name "${AP_SSID}" ssid "${AP_SSID}" \
    802-11-wireless.band bg \
    802-11-wireless.channel "${AP_CHAN}" \
    802-11-wireless.powersave 2 \
    wifi-sec.key-mgmt wpa-psk \
    wifi-sec.proto rsn \
    wifi-sec.pairwise ccmp \
    wifi-sec.group ccmp \
    wifi-sec.psk "${AP_PASS}" \
    ipv4.method shared \
    ipv4.addresses "${AP_IP}" \
    ipv6.method disabled \
    connection.autoconnect yes \
    connection.autoconnect-priority 100

echo "[3/4] Updating snyptr-translator.service to UDP listen mode (--wifi listen --udp-port 5005)..."
cat > "${SERVICE_PATH}" <<EOF
[Unit]
Description=Snyptr Real-Time Speech Translator
After=NetworkManager.service
Wants=NetworkManager.service

[Service]
Type=simple
User=${RUN_USER}
WorkingDirectory=${REPO_ROOT}
Environment=PYTHONUNBUFFERED=1
ExecStart=${PYTHON_BIN} ${REPO_ROOT}/src/lcd_main.py --wifi listen --udp-port 5005 --src zh --out hinglish --no-separate
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable snyptr-translator.service
systemctl restart snyptr-translator.service
echo "[INFO] snyptr-translator.service status: $(systemctl is-active snyptr-translator.service)"

echo ""
echo "====================================================================="
echo "  [4/4] Activating hotspot '${AP_SSID}' (password: ${AP_PASS})"
echo "  NOTE: Your SSH session on 192.168.1.128 will drop now!"
echo "  To reconnect later:"
echo "    - Join Wi-Fi '${AP_SSID}' -> ssh ${RUN_USER}@10.42.0.1"
echo "    - OR use USB-C cable       -> ssh ${RUN_USER}@192.168.55.1"
echo "    - To restore home Wi-Fi:   sudo bash ${REPO_ROOT}/deploy/switch_jetson_wifi.sh home"
echo "====================================================================="
sleep 1

nmcli --wait 10 con up "${AP_SSID}"
echo "[SUCCESS] Hotspot '${AP_SSID}' is ACTIVE at ${AP_IP}!"
