FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NIA_ROOT=/app \
    NIA_STATE=/data \
    NIA_LOGS=/data/logs \
    NIA_DURATION=7d \
    NIA_CYCLE_SECONDS=0 \
    NIA_IDLE_SECONDS=30 \
    NIA_EVIDENCE_MAX_AGE=900 \
    NIA_MAX_STEPS=10 \
    NIA_MAX_SECONDS=300

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates procps \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY nia ./nia
COPY deploy ./deploy

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -e ".[data]" \
    && chmod +x /app/deploy/*.sh

RUN useradd --create-home --uid 10001 nia \
    && mkdir -p /data/logs \
    && chown -R nia:nia /app /data

USER nia
VOLUME ["/data"]
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=60s --timeout=10s --start-period=120s --retries=3 \
    CMD pgrep -f "nia.supervise" >/dev/null || exit 1

CMD ["/app/deploy/run-supervisor.sh"]
