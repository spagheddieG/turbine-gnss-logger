#!/bin/sh
# Make this Pi a field unit that records from power-on to power-off.
#   sudo deploy/install.sh turbine-footprint [normal|inverted]     (or turbine-reference)
# The second word is the LED polarity: normal on a Pi 3 or 4, inverted on a Pi 5. Left out, it keeps the
# polarity already installed, or inverted on a first install.
# Sets the hostname, keeps cloud-init from changing it back, and installs and starts the service.
set -e
name="$1"
case "$name" in
  *footprint*|*reference*) ;;
  *) echo "usage: sudo $0 turbine-footprint|turbine-reference (the name must contain footprint or reference)" >&2; exit 2 ;;
esac
[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 2; }
dir="$(cd "$(dirname "$0")/.." && pwd)"
user="${SUDO_USER:-pi}"
unit=/etc/systemd/system/turbine-logger.service
led="$2"
if [ -z "$led" ] && [ -f "$unit" ]; then
  led="$(sed -n 's/^ExecStart=.*--led  *\([a-z]*\).*/\1/p' "$unit")"
fi
led="${led:-inverted}"
case "$led" in
  normal|inverted) ;;
  *) echo "LED polarity must be normal or inverted, not '$led'" >&2; exit 2 ;;
esac

hostnamectl set-hostname "$name"
if grep -q '^127\.0\.1\.1' /etc/hosts; then
  sed -i "s/^127\.0\.1\.1.*/127.0.1.1 $name/" /etc/hosts
else
  echo "127.0.1.1 $name" >> /etc/hosts
fi
if [ -d /etc/cloud/cloud.cfg.d ]; then
  # cloud-init otherwise resets the hostname from the SD card's user-data at every boot
  printf 'preserve_hostname: true\nmanage_etc_hosts: false\n' > /etc/cloud/cloud.cfg.d/99-turbine-hostname.cfg
fi

if getent group dialout >/dev/null 2>&1; then
  usermod -aG dialout "$user"
fi
chmod +x "$dir/deploy/led-setup.sh"
sed -e "s|@USER@|$user|g" -e "s|@DIR@|$dir|g" -e "s|@LED@|$led|g" "$dir/deploy/turbine-logger.service" > "$unit"
systemctl daemon-reload
systemctl enable turbine-logger
systemctl restart turbine-logger
echo "Installed. Unit name: $name. LED: $led. Data: ~$user/field_data. Status: systemctl status turbine-logger; log: journalctl -u turbine-logger -f"
