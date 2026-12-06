FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FLASK_ENV=production \
    PORT=5000 \
    AEGIS_DATABASE_PATH=/app/instance/aegisbank.db \
    MODEL_APPROVAL_DATABASE_PATH=/app/instance/model_approvals.db \
    DATABASE_AUTO_CREATE=true \
    SEED_DEMO_USERS=false \
    MODEL_RETRAINING_ENABLED=false

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# Reconstruct only the preprocessing artifact for the committed champion.
# This validates its feature schema/hash and does not train or replace a model.
RUN python -m src.prepare_inference_artifact

# Run as an unprivileged user while retaining write access only to runtime data.
RUN useradd --system --create-home --uid 10001 appuser \
    && mkdir -p /app/instance /app/outputs /app/logs /app/reports \
    && chown -R appuser:appuser /app/instance /app/outputs /app/logs /app/reports
USER appuser

EXPOSE 5000
# Render supplies PORT (typically 10000); local Docker/Compose defaults to 5000.
CMD ["sh", "-c", "exec gunicorn --chdir webapp --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 8 app:app"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '5000') + '/health', timeout=3)" || exit 1
