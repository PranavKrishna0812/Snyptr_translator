#!/usr/bin/env bash
# Automatically switches Jetson Wi-Fi to the ESP32-P4 'Translator-Pod' AP
# whenever it starts broadcasting (Live -> Start Rec), using a fast single-channel
# active probe on 2412 MHz (Channel 1) instead of throttled full-band NM scans.
# Never scans while already connected to avoid UDP audio jitter.

set -u

POLL_SEC="${POLL_SEC:-1}"
CONNECTED_POLL_SEC="${CONNECTED_POLL_SEC:-3}"
POD_SSID="${POD_SSID:-Translator-Pod}"
POD_PASS="${POD_PASS:-12345678}"
POD_FREQ="${POD_FREQ:-2412}"
FALLBACK_EVERY=6

WIFI_DEV="$(nmcli -t -f DEVICE,TYPE dev status 2>/dev/null | awk -F: '$2=="wifi"{print $1; exit}')"
WIFI_DEV="${WIFI_DEV:-wlP1p1s0}"
SCRIPT_MTIME="$(stat -c %Y "$0" 2>/dev/null || echo 0)"
poll_count=0

echo "[AUTOSWITCH] Watching '${WIFI_DEV}' for SSID='${POD_SSID}' (${POD_FREQ}MHz) every ${POLL_SEC}s..."

scan_for_pod() {
    local out
    if command -v iw >/dev/null 2>&1 && [ -n "${WIFI_DEV}" ]; then
        out="$(iw dev "${WIFI_DEV}" scan freq "${POD_FREQ}" ssid "${POD_SSID}" 2>/dev/null)"
        if [ $? -eq 0 ]; then
            printf '%s\n' "${out}" | grep -Eq "^[[:space:]]*SSID: ${POD_SSID}$"
            return $?
        fi
        out="$(iw dev "${WIFI_DEV}" scan freq "${POD_FREQ}" 2>/dev/null)"
        if [ $? -eq 0 ]; then
            printf '%s\n' "${out}" | grep -Eq "^[[:space:]]*SSID: ${POD_SSID}$"
            return $?
        fi
        # iw failed (e.g. -EBUSY); fall back to NM scan below
        nmcli -t -f SSID dev wifi list --rescan auto 2>/dev/null | grep -Fxq "${POD_SSID}"
        return $?
    fi
    nmcli -t -f SSID dev wifi list --rescan auto 2>/dev/null | grep -Fxq "${POD_SSID}"
}

while true; do
    cur_mtime="$(stat -c %Y "$0" 2>/dev/null || echo 0)"
    if [ "${cur_mtime}" != "${SCRIPT_MTIME}" ] && [ "${cur_mtime}" != "0" ]; then
        echo "[AUTOSWITCH] Script updated -> reloading..."
        exec /usr/bin/env bash "$0" "$@"
    fi

    active_ssid="$(nmcli -t -f NAME,TYPE con show --active 2>/dev/null | awk -F: '$2=="802-11-wireless"{print $1; exit}')"

    if [ "${active_ssid}" = "${POD_SSID}" ]; then
        # Already linked to the pod — do not scan during live UDP streaming.
        poll_count=0
        sleep "${CONNECTED_POLL_SEC}"
        continue
    fi

    poll_count=$((poll_count + 1))
    detected=0
    if scan_for_pod; then
        detected=1
    elif [ $((poll_count % FALLBACK_EVERY)) -eq 0 ]; then
        if nmcli -t -f SSID dev wifi list --rescan auto 2>/dev/null | grep -Fxq "${POD_SSID}"; then
            detected=1
        fi
    fi

    if [ "${detected}" -eq 1 ]; then
        echo "[AUTOSWITCH] Detected ${POD_SSID} on ${POD_FREQ}MHz -> switching Wi-Fi (from '${active_ssid:-none}')..."
        if nmcli --wait 8 con up "${POD_SSID}" 2>/dev/null; then
            echo "[AUTOSWITCH] Connected to ${POD_SSID}"
        elif nmcli --wait 8 dev wifi connect "${POD_SSID}" password "${POD_PASS}"; then
            echo "[AUTOSWITCH] Connected to ${POD_SSID} (via wifi connect)"
        else
            echo "[AUTOSWITCH] Failed to connect to ${POD_SSID}; will retry."
        fi
        poll_count=0
    fi

    sleep "${POLL_SEC}"
done
