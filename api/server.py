"""FastAPI inference server for Breast Ultrasound Screening (ONNX Runtime, zero TensorFlow)."""
import base64
from contextlib import asynccontextmanager
import io
import logging
import os
import time

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.onnx_predictor import OnnxBusiPredictor, ensure_model_files

logger = logging.getLogger("busi_api")

MODELS_DIR = os.getenv("BUSI_ONNX_DIR", "onnx_models")
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024)


def _encode_bool_mask_png_b64(mask):
    img = Image.fromarray((np.asarray(mask, dtype=bool).astype(np.uint8)) * 255, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_float_map_png_b64(arr):
    clipped = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    img = Image.fromarray(np.round(clipped * 255.0).astype(np.uint8), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    hf_repo = os.getenv("HF_MODEL_REPO", "SalvatoreBenedict/breast-usg-onnx")
    hf_revision = os.getenv("HF_MODEL_REVISION", "main")
    hf_token = os.getenv("HF_TOKEN")

    try:
        ensure_model_files(
            models_dir=MODELS_DIR, hf_repo=hf_repo, revision=hf_revision, token=hf_token
        )
        cls_path = os.path.join(MODELS_DIR, "busi_classifier.onnx")
        seg_path = os.path.join(MODELS_DIR, "busi_segmenter.onnx")
        app_instance.state.predictor = OnnxBusiPredictor(
            classifier_path=cls_path, segmenter_path=seg_path, warmup=True
        )
        app_instance.state.load_error = None
        logger.info("Loaded ONNX models from %s", MODELS_DIR)
    except Exception as exc:
        app_instance.state.predictor = None
        app_instance.state.load_error = str(exc)
        logger.warning("ONNX models not loaded at startup: %s", exc)

    yield


app = FastAPI(
    title="Breast USG AI Inference API",
    version="1.0.0",
    description="Fast ONNX Runtime breast ultrasound classification & lesion segmentation API.",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "service": "Breast USG AI Inference API",
        "runtime": "onnxruntime",
        "health": "/health",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    predictor = getattr(app.state, "predictor", None)
    loaded = predictor is not None
    return {
        "status": "ok" if loaded else "degraded",
        "models_loaded": loaded,
        "runtime": "onnxruntime",
        "calibrated": bool(getattr(predictor, "is_calibrated", False)) if loaded else False,
        "gradcam_available": bool(getattr(predictor, "gradcam_available", False)) if loaded else False,
        "detail": None if loaded else getattr(app.state, "load_error", "Models not loaded."),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    return_gradcam: bool = Form(True),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    expected_key = os.getenv("BUSI_API_KEY")
    if expected_key and x_api_key != expected_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")

    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        detail = getattr(app.state, "load_error", None) or "ONNX models are not loaded."
        raise HTTPException(status_code=503, detail=detail)

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw)) as pil_img:
            image = np.array(ImageOps.exif_transpose(pil_img).convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    t0 = time.perf_counter()
    res = predictor.predict(image, return_gradcam=return_gradcam)
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    gradcam_b64 = (
        _encode_float_map_png_b64(res["gradcam"]) if res.get("gradcam") is not None else None
    )
    return {
        "label": res["label"],
        "confidence": res["confidence"],
        "probabilities": res["probabilities"],
        "lesion_area_pct": res["lesion_area_pct"],
        "note": res["note"],
        "calibrated": res["calibrated"],
        "temperature": res["temperature"],
        "mask_png_b64": _encode_bool_mask_png_b64(res["mask"]),
        "gradcam_png_b64": gradcam_b64,
        "inference_ms": inference_ms,
    }
