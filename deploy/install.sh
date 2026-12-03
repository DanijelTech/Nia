#!/usr/bin/env bash
# Install NIA runtime dependencies into a local virtual environment.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
EXTRAS="data"
if [ "${1:-}" = "--with-test" ]; then
    EXTRAS="test,data"
fi

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "error: $PYTHON not found; install Python 3.11+ first" >&2
    exit 1
fi

"$PYTHON" - <<'PY'
import sys
if sys.version_info < (3, 11):
    raise SystemExit(
        "error: NIA requires Python 3.11+, found %s" % sys.version.split()[0])
print("python", sys.version.split()[0])
PY

if [ ! -d .venv ]; then
    "$PYTHON" -m venv .venv
fi

# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[${EXTRAS}]"

echo
echo "installed into $ROOT/.venv"
echo "activate:  . .venv/bin/activate"
echo "verify:    python -m pytest -q          (needs --with-test)"
echo "run:       python -m nia.supervise --allow-external --duration 7d"
