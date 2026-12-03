#!/usr/bin/env bash
set -eu

SERVICE="${NIA_SERVICE:-nia-supervisor}"
STOP="${NIA_STOP:-/var/lib/nia/NIA_STOP}"

rm -f "$STOP"
systemctl start "$SERVICE"
systemctl --no-pager --full status "$SERVICE"
