# ──────────────────────────────────────────────────────────────────────────────
# Stage 1 – builder: install Python dependencies into a venv
# ──────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

# System deps for Pillow / torch
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ libffi-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy only requirements first to exploit layer caching
COPY requirements.txt .

RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --upgrade pip && \
    /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ──────────────────────────────────────────────────────────────────────────────
# Stage 2 – runtime: minimal image with the venv copied in
# ──────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Non-root user for security
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /home/appuser

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv

# Copy application source
COPY app/ ./app/
COPY models/ ./models/

# HuggingFace cache directory inside the image (weights are downloaded at startup
# unless pre-baked via a build-time ARG + RUN below)
ENV TRANSFORMERS_CACHE=/home/appuser/.cache/huggingface
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ── Optional: pre-download model weights at build time ────────────────────────
# ARG PREBAKE_MODEL=false
# RUN if [ "$PREBAKE_MODEL" = "true" ]; then \
#       python -c "from transformers import ViTForImageClassification, ViTImageProcessor; \
#                  ViTImageProcessor.from_pretrained('google/vit-base-patch16-224'); \
#                  ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')"; \
#     fi

RUN chown -R appuser:appuser /home/appuser
USER appuser

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
