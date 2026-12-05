FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY api/requirements.txt ./api/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r api/requirements.txt

COPY --chown=user:user src ./src
COPY --chown=user:user api ./api
COPY --chown=user:user web ./web
RUN mkdir -p onnx_models && chown -R user:user /home/user/app

USER user
# Bake the verified ONNX bundle into the image so Cloud Run cold starts have zero network download
RUN python -c "from src.onnx_predictor import ensure_model_files; ensure_model_files('onnx_models', hf_repo='SalvatoreBenedict/breast-usg-onnx')"

EXPOSE 8080

CMD ["sh", "-c", "uvicorn api.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
