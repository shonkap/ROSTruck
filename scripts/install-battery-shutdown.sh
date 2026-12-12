#!/usr/bin/env bash
# Let the truck software power the Jetson off when the battery is low.
# Run once ON the Jetson:   ./scripts/install-battery-shutdown.sh
# Undo:                     ./scripts/install-battery-shutdown.sh --remove
#
# The watchdog runs in a container and can't switch the host off. It writes a
# request file into its ~/.ros volume; this installs a root service that waits
# for that file and powers off. The request must carry the id of the current
# boot, so a leftover file can't switch the Jetson off at every start.
set -euo pipefail
REQ=/var/lib/docker/volumes/docker_truck-ros-home/_data/poweroff_request
UNIT=/etc/systemd/system/rctruck-poweroff
if [ "${1:-}" = "--remove" ]; then
    sudo systemctl disable --now rctruck-poweroff.path || true
    sudo rm -f $UNIT.path $UNIT.service /usr/local/sbin/rctruck-poweroff
    sudo systemctl daemon-reload
    echo "removed"; exit 0
fi
sudo tee /usr/local/sbin/rctruck-poweroff >/dev/null <<SCRIPT
#!/bin/sh
want=\$(head -c 64 "$REQ" 2>/dev/null)
rm -f "$REQ"
if [ "\$want" = "\$(cat /proc/sys/kernel/random/boot_id)" ]; then
    logger -t rctruck "low battery: powering off"
    systemctl poweroff
else
    logger -t rctruck "ignored an old power-off request"
fi
SCRIPT
sudo chmod 755 /usr/local/sbin/rctruck-poweroff
sudo tee $UNIT.service >/dev/null <<UNIT_EOF
[Unit]
Description=Power off on request of the truck's battery watchdog

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/rctruck-poweroff
UNIT_EOF
sudo tee $UNIT.path >/dev/null <<UNIT_EOF
[Unit]
Description=Watch for the truck's low-battery power-off request

[Path]
PathExists=$REQ

[Install]
WantedBy=multi-user.target
UNIT_EOF
sudo systemctl daemon-reload
sudo systemctl enable --now rctruck-poweroff.path
systemctl is-active rctruck-poweroff.path
echo "installed: the Jetson powers off when the watchdog asks for it."
