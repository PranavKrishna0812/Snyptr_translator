#!/usr/bin/env bash
# Jetson Orin Nano Super 8 GB (JetPack 6.x / CUDA 12.6) Air-Gap & Security Setup
# Usage:
#   bash deploy/jetson_setup_airgap.sh             # Keeps SSH (22/tcp) + ESP32-Pod UDP (5005:5006) + DHCP open
#   bash deploy/jetson_setup_airgap.sh --lock-ssh  # Strictest air-gap (denies incoming SSH too; physical console only)
set -euo pipefail

LOCK_SSH=0
if [[ "${1:-}" == "--lock-ssh" ]]; then
  LOCK_SSH=1
fi

echo "[1/4] Enabling MAXN Super power mode & max clocks (if supported)..."
sudo nvpmodel -m 0 || true
sudo jetson_clocks || true

echo "[2/4] Setting strict offline environment variables..."
cat << 'EOF' | sudo tee /etc/profile.d/snyptr_offline.sh >/dev/null
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
EOF

echo "[3/4] Locking Jetson firewall (deny outbound internet, allow ESP32 pod subnet)..."
if command -v ufw >/dev/null 2>&1; then
  sudo ufw --force reset
  sudo ufw default deny incoming
  sudo ufw default deny outgoing
  sudo ufw allow in on lo
  sudo ufw allow out on lo
  # Allow DHCP client renewal against ESP32 Translator-Pod AP + UDP mic/LCD/wristband ports
  sudo ufw allow out proto udp to any port 67
  sudo ufw allow in proto udp from any port 67 to any port 68
  sudo ufw allow out proto udp to 192.168.4.0/24 port 5005:5006
  sudo ufw allow in proto udp from 192.168.4.0/24 port 5005:5006
  if [[ "$LOCK_SSH" -eq 0 ]]; then
    sudo ufw allow in 22/tcp
    sudo ufw allow out proto tcp from any port 22
    echo "    (SSH 22/tcp kept open; pass --lock-ssh on final field deployment to close SSH)"
  fi
  sudo ufw --force enable
fi

echo "[4/4] Done. Jetson configured for offline field operation."
