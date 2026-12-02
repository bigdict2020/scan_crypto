FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scan_futures.py .

# Runtime files are expected as bind mounts:
#   .env, future_coins.txt, scanning_logs.txt, state.json
CMD ["python", "scan_futures.py"]
