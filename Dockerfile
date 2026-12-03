# ClimateScope — Reproducible CPU Container (CLI + Thin Streamlit Demo)
# Build: docker build -t climatescope .
# Run Streamlit UI: docker run -p 7860:7860 -e CLIMATESCOPE_MODEL_ID=<hf_id> -e GROQ_API_KEY=<key> climatescope
# Run CLI:          docker run --rm -v "$PWD/output:/app/output" climatescope python -m climatescope.inference.predict --help

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    HF_HOME=/tmp/huggingface

WORKDIR /app

# Minimal OS libs for PyMuPDF / pdfplumber
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep the container slim (~3x smaller than CUDA wheels)
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch>=2.2.0

# Install ClimateScope Python dependencies
COPY requirements.txt pyproject.toml ./
RUN grep -vE '^(torch|wandb)' requirements.txt > /tmp/reqs_cpu.txt && \
    pip install -r /tmp/reqs_cpu.txt && \
    rm -f /tmp/reqs_cpu.txt

# Copy source code, configs, docs, tests, and thin Streamlit entrypoint
COPY src/ ./src/
COPY configs/ ./configs/
COPY app.py README.md ./
COPY docs/ ./docs/
COPY tests/ ./tests/

RUN pip install --no-deps -e .

# Non-root user compatible with Hugging Face Spaces Docker / Streamlit conventions
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl --fail http://localhost:7860/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
