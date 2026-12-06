FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FLASK_ENV=production \
    AEGIS_DATABASE_PATH=/app/instance/aegisbank.db \
    MODEL_APPROVAL_DATABASE_PATH=/app/instance/model_approvals.db \
    DATABASE_AUTO_CREATE=true \
    SEED_DEMO_USERS=false \
    MODEL_RETRAINING_ENABLED=false

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# Run as an unprivileged user while retaining write access only to runtime data.
RUN useradd --system --create-home --uid 10001 appuser \
    && mkdir -p /app/instance /app/outputs /app/logs /app/reports \
    && chown -R appuser:appuser /app/instance /app/outputs /app/logs /app/reports
USER appuser

EXPOSE 5000
# The Flask application module lives in webapp/app.py.
CMD ["gunicorn", "--chdir", "webapp", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "8", "app:app"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)" || exit 1
