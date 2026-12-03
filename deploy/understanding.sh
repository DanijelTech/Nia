#!/usr/bin/env bash
set -eu

ROOT="${NIA_ROOT:-/opt/nia}"
if [ -n "${NIA_PYTHON:-}" ]; then
    PYTHON="$NIA_PYTHON"
elif [ -x "$ROOT/.venv/bin/python" ]; then
    PYTHON="$ROOT/.venv/bin/python"
else
    PYTHON="python3"
fi

exec "$PYTHON" -m nia.status \
    --memory "${NIA_MEMORY:-/var/lib/nia/memory.sqlite}" \
    --journal "${NIA_JOURNAL:-/var/lib/nia/journal.sqlite}" \
    "$@"
