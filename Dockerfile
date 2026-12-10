FROM python:3.12-slim-bookworm AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/data \
    XDG_CACHE_HOME=/data/.cache \
    WORKBENCH_DEVICE=cpu

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates tzdata libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 workbench \
    && useradd --uid 10001 --gid 10001 --home-dir /data --no-create-home --shell /usr/sbin/nologin workbench \
    && install -d -o workbench -g workbench /data /data/.cache \
    && python -m venv /opt/workbench

WORKDIR /app
COPY requirements.txt ./

EXPOSE 8765
HEALTHCHECK --interval=15s --timeout=4s --start-period=10s --retries=3 \
    CMD ["/opt/workbench/bin/python", "-c", "import http.client; conn = http.client.HTTPConnection('127.0.0.1', 8765, timeout=3); conn.request('GET', '/health/live'); assert conn.getresponse().status == 200"]
ENTRYPOINT ["/bin/sh", "/app/docker/entrypoint.sh"]

FROM base AS cpu-deps
RUN /opt/workbench/bin/python -m pip install -r requirements.txt 'onnxruntime==1.24.4' \
    && /opt/workbench/bin/python -m pip check

FROM base AS gpu-deps
ENV WORKBENCH_DEVICE=cuda
RUN /opt/workbench/bin/python -m pip install -r requirements.txt 'onnxruntime-gpu[cuda,cudnn]==1.24.4' \
    && /opt/workbench/bin/python -m pip check

FROM scratch AS application
COPY *.py /app/
COPY web/ /app/web/
COPY docker/entrypoint.sh /app/docker/entrypoint.sh

FROM gpu-deps AS gpu
COPY --from=application /app/ /app/
USER 10001:10001

FROM cpu-deps AS cpu
COPY --from=application /app/ /app/
USER 10001:10001
