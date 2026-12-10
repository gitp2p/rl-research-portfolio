FROM python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3 AS python-base

FROM python-base AS dependencies
WORKDIR /tmp/build
COPY service-requirements.txt .
RUN python -m pip install --disable-pip-version-check --no-cache-dir --index-url https://pypi.org/simple \
    --only-binary=:all: --require-hashes --target /opt/scheduler-deps -r service-requirements.txt

FROM python-base AS runtime
ENV PYTHONPATH=/opt/scheduler-deps \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    SCHEDULER_DB=/var/lib/cluster-scheduler/decisions.sqlite3
RUN groupadd --gid 10001 scheduler \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /var/lib/cluster-scheduler --shell /usr/sbin/nologin scheduler \
    && install -d -o 10001 -g 10001 -m 0700 /var/lib/cluster-scheduler \
    && python -m pip uninstall --yes pip
WORKDIR /opt/cluster-scheduler
COPY --from=dependencies /opt/scheduler-deps /opt/scheduler-deps
COPY environment.py .
COPY service/ ./service/
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=4s --start-period=5s --retries=3 CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8080/readyz', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "service.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080", "--http", "h11", "--ws", "none", "--no-proxy-headers", "--no-access-log", "--limit-concurrency", "64", "--backlog", "128", "--h11-max-incomplete-event-size", "16384", "--timeout-keep-alive", "5", "--timeout-graceful-shutdown", "10"]
