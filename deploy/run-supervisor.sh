#!/usr/bin/env bash
# Production entry point for the NIA supervisor.
#
# It reuses an existing mechanism memory when one is present, so a restart does
# not re-bootstrap every source.  systemd owns process-level restarts; the
# Python supervisor owns cycle-level restarts and MTTR.
set -eu

ROOT="${NIA_ROOT:-/opt/nia}"
if [ -n "${NIA_PYTHON:-}" ]; then
    PYTHON="$NIA_PYTHON"
elif [ -x "$ROOT/.venv/bin/python" ]; then
    PYTHON="$ROOT/.venv/bin/python"
else
    PYTHON="python3"
fi
STATE="${NIA_STATE:-/var/lib/nia}"
LOGS="${NIA_LOGS:-/var/log/nia}"
MEMORY="${NIA_MEMORY:-$STATE/memory.sqlite}"
JOURNAL="${NIA_JOURNAL:-$STATE/journal.sqlite}"
STOP="${NIA_STOP:-$STATE/NIA_STOP}"

mkdir -p "$STATE" "$LOGS"

EXTRA=""
if "$PYTHON" - "$MEMORY" <<'PY'
import sqlite3
import sys

try:
    con = sqlite3.connect(sys.argv[1])
    n = con.execute(
        "SELECT COUNT(*) FROM items WHERE kind = 'mechanism'").fetchone()[0]
except Exception:
    n = 0
raise SystemExit(0 if n else 1)
PY
then
    EXTRA="--no-bootstrap"
fi

if [ "${NIA_CROSSCHECK:-0}" = "1" ]; then
    EXTRA="$EXTRA --crosscheck"
fi

DURATION="${NIA_DURATION:-}"
if [ -z "$DURATION" ]; then
    if [ -n "${NIA_DAYS:-}" ]; then
        DURATION="${NIA_DAYS}d"
    else
        DURATION="7d"
    fi
fi

exec "$PYTHON" -m nia.supervise \
    --allow-external \
    --duration "$DURATION" \
    --cycle-seconds "${NIA_CYCLE_SECONDS:-0}" \
    --idle-seconds "${NIA_IDLE_SECONDS:-30}" \
    --evidence-max-age "${NIA_EVIDENCE_MAX_AGE:-900}" \
    --max-steps "${NIA_MAX_STEPS:-10}" \
    --max-seconds "${NIA_MAX_SECONDS:-300}" \
    --journal "$JOURNAL" \
    --memory "$MEMORY" \
    --stop-file "$STOP" \
    --log-file "$LOGS/supervisor.log" \
    --log-level "${NIA_LOG_LEVEL:-INFO}" \
    $EXTRA
