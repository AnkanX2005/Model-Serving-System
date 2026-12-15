# syntax=docker/dockerfile:1
# Two-stage build: the heavy training tools stay in stage 1 and never ship.

# ---------- Stage 1: train the model and export ONNX ----------
FROM python:3.11-slim AS trainer
WORKDIR /build
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY app ./app
COPY scripts ./scripts
RUN python -m scripts.train_model --output-dir artifacts \
 && python -m scripts.export_onnx --model-dir artifacts

# ---------- Stage 2: slim runtime image ----------
FROM python:3.11-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd --create-home --uid 10001 appuser      # never run as root
WORKDIR /srv
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY --from=trainer /build/artifacts ./artifacts
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health/ready').status==200 else 1)"
# ONE worker per container on purpose: Prometheus counters are per-process, and we
# scale by adding containers behind the load balancer, not by forking workers.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
