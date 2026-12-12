#!/usr/bin/env bash
# One-time setup of a drone's Raspberry Pi 5 (Raspberry Pi OS Bookworm, 64-bit).
#   git clone https://github.com/kartikeyyyyyaa/Rakshak /home/pi/Rakshak
#   sudo bash /home/pi/Rakshak/deploy/pi/install_pi.sh D1
# Installs the detector service (ml/) and the drone agent for drone D1/D2/D3, both
# started at boot. Needs internet once, at home -- never on the competition field.
set -euo pipefail
DRONE="${1:?usage: install_pi.sh D1|D2|D3}"
ROOT=/home/pi/Rakshak
[ -d "$ROOT/flight" ] || { echo "clone the repo to $ROOT first"; exit 1; }

echo "== UART for the Pixhawk (TELEM2): serial hardware on, login console off"
raspi-config nonint do_serial_hw 0 || true
raspi-config nonint do_serial_cons 1 || true

echo "== packages"
apt-get update -q
apt-get install -y -q python3-venv python3-pip python3-picamera2 python3-opencv git

echo "== Python environment (system site packages: picamera2 / Hailo come from apt)"
sudo -u pi python3 -m venv --system-site-packages "$ROOT/.venv"
sudo -u pi "$ROOT/.venv/bin/pip" install -q pymavlink
sudo -u pi "$ROOT/.venv/bin/pip" install -q -e "$ROOT/ml"
# NCNN runtime for the detector on the Pi 5 CPU (parts list of 12 Dec: no AI HAT).
sudo -u pi "$ROOT/.venv/bin/pip" install -q ncnn
# Keep the CPU at full clock in flight (the active cooler holds it below throttling):
echo 'GOVERNOR="performance"' > /etc/default/cpufrequtils 2>/dev/null || true
# Hailo AI HAT+ (only if one is fitted): follow Raspberry Pi's guide (sudo apt install hailo-all), then reboot.

echo "== services"
mkdir -p /etc/rakshak
[ -f /etc/rakshak/agent.env ] || cp "$ROOT/deploy/pi/agent.env.example" /etc/rakshak/agent.env
cp "$ROOT/deploy/pi/rakshak-agent@.service" /etc/systemd/system/
cp "$ROOT/ml/deploy/rakshak-perception@.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable "rakshak-perception@auto-$DRONE" "rakshak-agent@$DRONE"

echo
echo "Done. Next:"
echo "  1. put the model bundle in $ROOT/ml/models/deploy/ (see ml/docs/HANDOFF.md)"
echo "  2. edit /etc/rakshak/agent.env (link type, pose offset)"
echo "  3. reboot, then:  journalctl -u rakshak-agent@$DRONE -f"
