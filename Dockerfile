FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    IN_DOCKER=1

WORKDIR /app

# Install minimal system tools (curl for healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && (pip install --no-cache-dir llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu || true)

# Copy application source and data
COPY src ./src
COPY data ./data
COPY main.py .

# Expose ports
# 8000: FastAPI Gateway
# 7860: Gradio Web UI
EXPOSE 8000 7860

# Default command: FastAPI backend
CMD ["python", "main.py"]

