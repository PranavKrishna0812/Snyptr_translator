#!/usr/bin/env bash
# Switches Jetson Orin Wi-Fi between the always-on 'Snyptr-Jetson' hotspot
# and your home Wi-Fi (for internet access / git pulls).
#
# Usage:
#   sudo bash deploy/switch_jetson_wifi.sh hotspot
#   sudo bash deploy/switch_jetson_wifi.sh home [SSID]

set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    exec sudo bash "$0" "$@"
fi

MODE="${1:-}"
AP_SSID="${AP_SSID:-Snyptr-Jetson}"
HOME_SSID="${2:-TSBB 5G_5G_EXT}"

case "${MODE}" in
    hotspot)
        nmcli con mod "${AP_SSID}" connection.autoconnect yes connection.autoconnect-priority 100
        nmcli --wait 10 con up "${AP_SSID}"
        echo "[INFO] Switched to hotspot '${AP_SSID}' (10.42.0.1)"
        ;;
    home)
        if nmcli -t -f NAME con show | grep -Fxq "${AP_SSID}"; then
            nmcli con mod "${AP_SSID}" connection.autoconnect no
        fi
        nmcli --wait 15 con up "${HOME_SSID}"
        echo "[INFO] Switched to home Wi-Fi '${HOME_SSID}'"
        echo "[INFO] IP: $(hostname -I | awk '{print $1}')"
        ;;
    *)
        echo "Usage: sudo bash $0 hotspot | home [SSID]" >&2
        exit 1
        ;;
esac
