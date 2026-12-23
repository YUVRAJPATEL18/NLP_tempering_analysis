# Build the React frontend, then copy the static build into the API image.
FROM node:22-alpine AS ui
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci --no-fund --no-audit; else npm install --no-fund --no-audit; fi
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS api
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install -r /app/backend/requirements.txt

COPY backend/ /app/backend/
COPY --from=ui /app/frontend/dist /app/frontend/dist
COPY artifacts/benchmarks/ /app/artifacts/benchmarks/
COPY aiforge_unet_inference_reference.py /app/aiforge_unet_inference_reference.py

ENV FRONTEND_DIST=/app/frontend/dist \
    BENCHMARK_METRICS_PATH=/app/artifacts/benchmarks/metrics.json \
    BENCHMARK_PREDICTIONS_PATH=/app/artifacts/benchmarks/predictions.csv \
    BENCHMARK_HISTORY_PATH=/app/artifacts/benchmarks/history.json \
    PARITY_REFERENCE_PATH=/app/aiforge_unet_inference_reference.py \
    MODEL_CHECKPOINT_PATH=/models/unet_best.pt \
    CORS_ALLOW_ORIGINS=""

WORKDIR /app/backend
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8000')+'/ready', timeout=4)"

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --proxy-headers"]

FROM api AS render
COPY private-model/unet_best.pt /models/unet_best.pt
ENV MODEL_CHECKPOINT_SHA256=03bdfe0a08356f611869f22b548c1422f1fb6e00e2b1bb1f8b3e49df1ac5231b INFERENCE_BATCH_SIZE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
RUN echo "$MODEL_CHECKPOINT_SHA256  /models/unet_best.pt" | sha256sum -c -
