# Stage 1: Download model weights
FROM python:3.13-slim AS downloader

RUN pip install --no-cache-dir transformers torch torchvision einops kornia timm

ARG MODEL_NAME=ZhengPeng7/BiRefNet
ENV HF_HOME=/model-cache

RUN python -c "from transformers import AutoModelForImageSegmentation; \
    AutoModelForImageSegmentation.from_pretrained('${MODEL_NAME}', trust_remote_code=True)"

# Stage 2: Runtime
FROM python:3.13-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd -m -u 1000 appuser

COPY --from=downloader /model-cache /home/appuser/.cache/huggingface

COPY app/ ./app/

RUN chown -R appuser:appuser /app /home/appuser/.cache
USER appuser

ENV HF_HOME=/home/appuser/.cache/huggingface

ENV DEVICE=cpu
ENV PORT=9001

EXPOSE 9001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9001"]
