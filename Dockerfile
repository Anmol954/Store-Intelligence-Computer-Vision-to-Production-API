# ============================================================
# Store Intelligence - Multi-stage Docker Build
# ============================================================

# ---- Stage 1: Builder ----
FROM python:3.12-slim AS builder

LABEL maintainer="Store Intelligence Team"
LABEL description="Store Intelligence API - Real-time retail analytics from CCTV footage"
LABEL version="1.0.0"

WORKDIR /app

# Install system dependencies needed for building Python packages
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        gcc \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy API requirements first for Docker layer caching
COPY requirements.api.txt .

# Install Python dependencies into a local directory using uv for speed and reliability
ENV UV_HTTP_TIMEOUT=1200
RUN pip install uv && \
    uv pip install --system --no-cache --prefix=/install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.api.txt

# ---- Stage 2: Runtime ----
FROM python:3.12-slim AS runtime

LABEL maintainer="Store Intelligence Team"
LABEL description="Store Intelligence API - Real-time retail analytics from CCTV footage"
LABEL version="1.0.0"
LABEL org.opencontainers.image.source="https://github.com/store-intelligence/store-intelligence"
LABEL org.opencontainers.image.title="Store Intelligence API"

WORKDIR /app

# Install only runtime system dependencies (no build tools)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder stage
COPY --from=builder /install /usr/local

# Copy the entire project
COPY . .

# Create data directory if it doesn't exist
RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
