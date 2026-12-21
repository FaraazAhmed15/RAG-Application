# syntax=docker/dockerfile:1.6
# TraceRAG API + dashboard images.
#
# GPU builds: the builder uses CPU-only PyTorch wheels via TORCH_INDEX
# (default https://download.pytorch.org/whl/cpu). For a GPU image set
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121
# and override the base image with
#   --build-arg PY_BASE=nvidia/cuda:12.1.3-runtime-ubuntu22.04
# (image grows by ~4 GB; keep CPU for CI/small hosts).

ARG PY_BASE=python:3.11.11-slim-bookworm
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

# ---------- builder: install deps into an isolated venv ----------
FROM ${PY_BASE} AS builder
ARG TORCH_INDEX
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY pyproject.toml README.md /app/
COPY src /app/src
WORKDIR /app
RUN pip install --index-url "${TORCH_INDEX}" --extra-index-url https://pypi.org/simple \
        torch --upgrade && \
    pip install .

# ---------- final: api runtime ----------
FROM python:3.11.11-slim-bookworm AS runtime-api
RUN useradd --create-home --uid 10001 tracerag
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/src /app/src
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN chmod +x /usr/local/bin/entrypoint.sh && \
    mkdir -p /data/index /data/db /data/uploads && chown -R tracerag /data
USER tracerag
WORKDIR /app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys;r=urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4);sys.exit(0 if r.status==200 else 1)"]
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]

# ---------- final: dashboard runtime (shares builder layers) ----------
FROM python:3.11.11-slim-bookworm AS runtime-dashboard
RUN useradd --create-home --uid 10001 tracerag
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/src /app/src
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
USER tracerag
WORKDIR /app
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys;r=urllib.request.urlopen('http://127.0.0.1:8501/_stalker/health',timeout=4);sys.exit(0 if r.status==200 else 1)"]
ENTRYPOINT ["streamlit", "run", "/app/src/tracerag/dashboards/app.py", "--server.headless", "true", "--server.port", "8501", "--server.address", "0.0.0.0"]
