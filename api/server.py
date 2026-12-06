"""FastAPI inference server for Breast Ultrasound Screening (ONNX Runtime, zero TensorFlow)."""
import base64
from contextlib import asynccontextmanager
import io
import logging
import os
import time

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.case_store import CaseStore
from src.onnx_predictor import OnnxBusiPredictor, ensure_model_files

logger = logging.getLogger("busi_api")

MODELS_DIR = os.getenv("BUSI_ONNX_DIR", "onnx_models")
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024)
WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
WEB_INDEX_PATH = os.path.join(WEB_DIR, "index.html")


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

_cors_raw = os.getenv("CORS_ORIGINS", "*")
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)
app.state.case_store = CaseStore(os.getenv("BUSI_CASES_DIR", "saved_cases"))

if os.path.isdir(WEB_DIR):
    app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


@app.get("/")
def root():
    if os.path.isfile(WEB_INDEX_PATH):
        return FileResponse(WEB_INDEX_PATH, media_type="text/html")
    return api_info()


@app.get("/api")
def api_info():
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


def _get_case_store() -> CaseStore:
    store = getattr(app.state, "case_store", None)
    if store is None:
        store = CaseStore(os.getenv("BUSI_CASES_DIR", "saved_cases"))
        app.state.case_store = store
    return store


@app.get("/cases")
def list_cases():
    return _get_case_store().list_cases()


@app.post("/cases")
async def create_case(request: Request):
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

    try:
        saved = _get_case_store().save_case(
            image_b64=payload.get("image_png_b64"),
            result=payload.get("result") or {},
            filename=payload.get("filename") or "scan.png",
            source=payload.get("source") or "upload",
            gt_mask_b64=payload.get("gt_mask_png_b64"),
            gt_label=payload.get("gt_label"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(status_code=201, content=saved)


@app.get("/cases/{case_id}")
def get_case(case_id: str):
    case = _get_case_store().get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    return case


@app.get("/cases/{case_id}/{filename}")
def get_case_file(case_id: str, filename: str):
    raw = _get_case_store().get_case_file(case_id, filename)
    if raw is None:
        raise HTTPException(status_code=404, detail="Case file not found.")
    return Response(content=raw, media_type="image/png")


@app.delete("/cases/{case_id}")
def delete_case(case_id: str):
    if not _get_case_store().delete_case(case_id):
        raise HTTPException(status_code=404, detail="Case not found.")
    return {"deleted": True, "id": case_id}
