#!/usr/bin/env bash
set -eu

SERVICE="${NIA_SERVICE:-nia-supervisor}"
LOG="${NIA_LOG:-/var/log/nia/supervisor.log}"
STOP="${NIA_STOP:-/var/lib/nia/NIA_STOP}"

echo "== service =="
systemctl --no-pager --full status "$SERVICE" || true
echo
echo "== recent log =="
if [ -r "$LOG" ]; then
    tail -n 50 "$LOG"
else
    journalctl -u "$SERVICE" -n 50 --no-pager || true
fi
echo
echo "== understanding =="
"$(dirname "$0")/understanding.sh" || true
echo
echo "== stop file =="
if [ -e "$STOP" ]; then
    ls -l "$STOP"
else
    echo "no stop file (running)"
fi
