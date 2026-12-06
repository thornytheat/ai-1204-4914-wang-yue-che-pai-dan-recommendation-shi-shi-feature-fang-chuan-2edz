FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    RIDE_FEATURES_HOST=0.0.0.0 \
    RIDE_FEATURES_PORT=8000 \
    RIDE_FEATURES_DB=/tmp/ride_eta_features.sqlite3 \
    RIDE_FEATURES_EXPORT_DIR=/tmp/ride_eta_exports

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY configs ./configs
COPY src ./src
COPY sample_data ./sample_data
COPY tests ./tests
COPY docs ./docs

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)" || exit 1

CMD ["python3", "-m", "ride_eta_features.api"]
