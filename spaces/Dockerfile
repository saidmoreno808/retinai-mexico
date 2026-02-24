# ─────────────────────────────────────────────────────────────────────────────
# RetinAI México v2 — HuggingFace Space Dockerfile
# Serves: React SPA (frontend/dist) + FastAPI REST endpoints on port 7860
#
# Models: MedSigLIP zero-shot (CPU) on startup; MedGemma R2 if GPU available
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 0: Build React frontend ────────────────────────────────────────────
FROM node:22-slim AS node-builder

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci --prefer-offline 2>/dev/null || npm install
COPY frontend/ ./
RUN npm run build

# ── Stage 1: Python runtime ───────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# System libs (audio, OpenCV headless, curl for healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 libgomp1 curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip wheel

# Torch CPU (smaller, works on HF free tier)
RUN pip install --no-cache-dir \
    torch==2.4.0 torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# Core ML + App dependencies
RUN pip install --no-cache-dir \
    "transformers>=4.50.0" \
    accelerate \
    peft \
    pillow \
    numpy \
    scikit-learn \
    plotly \
    fastapi \
    "uvicorn[standard]" \
    python-multipart \
    python-dotenv \
    sentencepiece \
    opencv-python-headless \
    safetensors

# Copy React SPA build
COPY --from=node-builder /frontend/dist ./frontend/dist

# Copy Python source
COPY src/ ./src/
COPY app/ ./app/
COPY pyproject.toml ./

RUN mkdir -p models data logs

# Non-root user (HF Space security requirement)
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
# HF Spaces routes external traffic to app_port (7860)
ENV PORT=7860

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=15s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:7860/api/health || exit 1

CMD ["python", "app/api.py"]
