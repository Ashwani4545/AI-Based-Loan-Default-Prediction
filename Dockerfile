FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

EXPOSE 5000
# The Flask application module lives in webapp/app.py.
CMD ["gunicorn", "--chdir", "webapp", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "8", "app:app"]
