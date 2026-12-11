FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    DATA_DIR=/app/data \
    PORT=8000

# onnxruntime needs libgomp; RapidOCR's OpenCV needs libgl.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-ocr.txt ./
RUN pip install -r requirements.txt -r requirements-ocr.txt

COPY . .

EXPOSE 8000
CMD ["sh", "-c", "uvicorn documind.main:app --host 0.0.0.0 --port ${PORT}"]
