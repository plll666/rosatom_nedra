FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/index.html frontend/tsconfig.json ./
COPY frontend/src ./src
COPY frontend/public ./public
RUN npm run build

FROM python:3.11-slim-bookworm AS runtime
WORKDIR /srv
ENV STATIC_DIR=/srv/static DATA_DIR=/srv/data PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    DINO_MODEL_DIR=/srv/models/dinov2-small HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt backend/requirements-dinov2.txt ./
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 -r requirements.txt \
    && pip install --no-cache-dir --default-timeout=120 --retries 10 torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --default-timeout=120 --retries 10 -r requirements-dinov2.txt
COPY section_engine ./section_engine
COPY backend ./backend
RUN python -m backend.app.download_dino /srv/models/dinov2-small
COPY --from=frontend /build/dist ./static
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
