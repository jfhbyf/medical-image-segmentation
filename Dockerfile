FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/outputs/attention_unet.onnx \
    META_PATH=/app/outputs/model_metadata.json

COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

COPY webapp ./webapp
COPY outputs/attention_unet.onnx ./outputs/attention_unet.onnx
COPY outputs/model_metadata.json ./outputs/model_metadata.json

EXPOSE 8000 8501
CMD ["uvicorn", "webapp.api:app", "--host", "0.0.0.0", "--port", "8000"]
