#!/usr/bin/env bash
set -eu

SERVICE="${NIA_SERVICE:-nia-supervisor}"
STOP="${NIA_STOP:-/var/lib/nia/NIA_STOP}"

mkdir -p "$(dirname "$STOP")"
touch "$STOP"
echo "stop requested: $STOP"

for _ in $(seq 1 180); do
    if ! systemctl is-active --quiet "$SERVICE"; then
        echo "service stopped"
        exit 0
    fi
    sleep 2
done

echo "service still active after 360s; sending systemctl stop" >&2
systemctl stop "$SERVICE"
