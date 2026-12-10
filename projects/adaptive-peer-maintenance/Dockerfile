FROM python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3 AS base

FROM base AS dependencies
WORKDIR /tmp/build
COPY requirements.txt .
RUN python -m pip install --disable-pip-version-check --no-cache-dir --index-url https://pypi.org/simple \
    --only-binary=:all: --require-hashes --target /opt/peer-maintenance-deps -r requirements.txt

FROM base AS runtime
ENV PYTHONPATH=/opt/peer-maintenance-deps \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PEER_RL_DB=/var/lib/peer-maintenance/leases.sqlite3
RUN groupadd --gid 10001 peer-maintenance \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /var/lib/peer-maintenance --shell /usr/sbin/nologin peer-maintenance \
    && install -d -o 10001 -g 10001 -m 0700 /var/lib/peer-maintenance \
    && python -m pip uninstall --yes pip
COPY --from=dependencies /opt/peer-maintenance-deps /opt/peer-maintenance-deps
WORKDIR /opt/peer-maintenance
COPY peer_maintenance/ ./peer_maintenance/
USER 10001:10001
EXPOSE 8095
HEALTHCHECK --interval=10s --timeout=4s --start-period=5s --retries=4 CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8095/readyz', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "peer_maintenance.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8095", "--http", "h11", "--ws", "none", "--no-proxy-headers", "--no-access-log", "--limit-concurrency", "64", "--backlog", "128", "--h11-max-incomplete-event-size", "16384", "--timeout-keep-alive", "5", "--timeout-graceful-shutdown", "10"]
