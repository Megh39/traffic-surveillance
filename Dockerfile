# One-container demo deployment: FastAPI runs locally and Streamlit is the
# public web process. PostgreSQL is supplied by a managed service or Compose.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY dashboard ./dashboard
COPY config ./config
COPY docker ./docker
COPY deploy ./deploy

RUN pip install --upgrade pip \
    && pip install .

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data/uploads /app/outputs/uploaded_videos \
    && chown -R appuser:appuser /app

USER appuser

ENV PORT=7860 \
    API_PORT=8000 \
    API_BASE_URL=http://127.0.0.1:8000

EXPOSE 7860

ENTRYPOINT ["sh", "/app/deploy/start.sh"]
