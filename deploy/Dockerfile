FROM python:3.11-slim AS builder

RUN pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra api --extra local --no-install-project

COPY src/ src/
COPY scripts/ scripts/

FROM python:3.11-slim

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /app/scripts /app/scripts
COPY pyproject.toml .

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app"

# Pre-built index is mounted/copied to this path
ENV CHROMA_PERSIST_DIR="/app/data/chroma_db"
ENV RFC_DIR="/app/data/rfcs"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import httpx; httpx.get('http://localhost:8000/health').raise_for_status()"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
