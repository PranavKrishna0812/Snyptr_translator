#!/usr/bin/env bash
# Automatically switches Jetson Wi-Fi to the ESP32-P4 'Translator-Pod' AP
# whenever it starts broadcasting (Live -> Start Rec), without scanning
# while already connected to avoid UDP audio jitter.

set -u

POLL_SEC="${POLL_SEC:-3}"
POD_SSID="${POD_SSID:-Translator-Pod}"
POD_PASS="${POD_PASS:-12345678}"

echo "[AUTOSWITCH] Watching for SSID='${POD_SSID}' every ${POLL_SEC}s..."

while true; do
    active_ssid="$(nmcli -t -f NAME,TYPE con show --active 2>/dev/null | awk -F: '$2=="802-11-wireless"{print $1; exit}')"

    if [ "${active_ssid}" = "${POD_SSID}" ]; then
        # Already linked to the pod — do not scan during live UDP streaming.
        sleep "${POLL_SEC}"
        continue
    fi

    if nmcli -t -f SSID dev wifi list --rescan yes 2>/dev/null | grep -Fxq "${POD_SSID}"; then
        echo "[AUTOSWITCH] Detected ${POD_SSID} -> switching Wi-Fi (from '${active_ssid:-none}')..."
        if nmcli --wait 10 con up "${POD_SSID}" 2>/dev/null; then
            echo "[AUTOSWITCH] Connected to ${POD_SSID}"
        elif nmcli --wait 10 dev wifi connect "${POD_SSID}" password "${POD_PASS}"; then
            echo "[AUTOSWITCH] Connected to ${POD_SSID} (via wifi connect)"
        else
            echo "[AUTOSWITCH] Failed to connect to ${POD_SSID}; will retry."
        fi
    fi

    sleep "${POLL_SEC}"
done
