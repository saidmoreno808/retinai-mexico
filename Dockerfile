# ─────────────────────────────────────────────────────────────────────────────
# RetinAI México v2 — Dockerfile
# Multi-stage: node-builder → python-builder → runtime
#
# Build:
#   docker build -t retinai-mexico:latest .
#
# Run (FastAPI + React):
#   docker run -p 8080:8080 \
#     -e HF_TOKEN=$HF_TOKEN \
#     -v $(pwd)/models:/app/models:ro \
#     retinai-mexico:latest python app/api.py
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 0: Node.js frontend builder ────────────────────────────────────────
FROM node:22-slim AS node-builder

WORKDIR /frontend

COPY frontend/package*.json ./
RUN npm ci --prefer-offline 2>/dev/null || npm install

COPY frontend/ ./
RUN npm run build

# ── Stage 1: Python builder (instala dependencias) ───────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Dependencias del sistema para torch, librosa, soundfile, Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1 \
    libgomp1 \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# pip actualizado + wheel
RUN pip install --no-cache-dir --upgrade pip wheel

# Copiar solo archivos de dependencias primero (cache layer)
COPY pyproject.toml ./
COPY requirements.txt* ./

# Instalar dependencias Python (sin modelos — estos se montan en volumen)
# torch CPU primero (más pequeño); GPU se activa por CUDA en runtime si disponible
RUN pip install --no-cache-dir \
    torch==2.4.0 \
    torchvision \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
    transformers>=4.50.0 \
    accelerate \
    peft \
    bitsandbytes \
    datasets \
    gradio>=4.40.0 \
    streamlit>=1.38.0 \
    fastapi>=0.100.0 \
    uvicorn[standard] \
    python-multipart \
    fastmcp \
    langgraph>=0.2.0 \
    langchain-core>=0.3.0 \
    fhir-resources \
    librosa \
    soundfile \
    pillow \
    numpy \
    scikit-learn \
    plotly \
    pandas \
    python-dotenv \
    sentencepiece \
    pytest

# ── Stage 2: Runtime (imagen mínima) ─────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Solo librerías de sistema necesarias en runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copiar paquetes instalados del builder
COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin /usr/local/bin

# Copiar frontend compilado (React SPA)
COPY --from=node-builder /frontend/dist ./frontend/dist

# Copiar código fuente
COPY src/ ./src/
COPY app/ ./app/
COPY edge/ ./edge/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY pyproject.toml ./

# Directorios que se montarán como volúmenes
RUN mkdir -p models data logs data/fhir

# Usuario no-root para seguridad
RUN useradd --create-home --shell /bin/bash retinai
RUN chown -R retinai:retinai /app
USER retinai

# Variables de entorno por defecto
ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860
ENV PORT=8080

EXPOSE 7860 8080 8501 8000 8001

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/ || exit 1

CMD ["python", "app/gradio_app.py"]
