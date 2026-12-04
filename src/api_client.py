"""HTTP client for calling the remote Breast USG ONNX FastAPI inference server."""
import base64
import io

import numpy as np
from PIL import Image
import requests

from src.image_utils import _to_rgb_uint8


def _decode_b64_png(b64_str):
    raw = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw)) as img:
        return np.array(img.convert("L"))


class RemoteBusiPredictor:
    """Drop-in replacement for BusiPredictor backed by a remote FastAPI /predict endpoint."""

    def __init__(self, api_url, api_key=None, timeout=30.0):
        if not api_url or not str(api_url).strip():
            raise ValueError("api_url must be a non-empty URL.")
        self.api_url = str(api_url).rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)

    def predict(self, image, return_gradcam=False):
        rgb = _to_rgb_uint8(image)
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        buf.seek(0)

        headers = {"X-API-Key": self.api_key} if self.api_key else {}
        try:
            resp = requests.post(
                f"{self.api_url}/predict",
                files={"file": ("upload.png", buf, "image/png")},
                data={"return_gradcam": "true" if return_gradcam else "false"},
                headers=headers,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not reach inference API at {self.api_url}: {exc}") from exc

        if resp.status_code != 200:
            detail = resp.text
            try:
                detail = resp.json().get("detail", detail)
            except ValueError:
                pass
            raise RuntimeError(f"Inference API error ({resp.status_code}): {detail}")

        payload = resp.json()
        mask = _decode_b64_png(payload["mask_png_b64"]) > 127
        result = {
            "label": payload["label"],
            "confidence": float(payload["confidence"]),
            "probabilities": {k: float(v) for k, v in payload["probabilities"].items()},
            "mask": mask,
            "lesion_area_pct": float(payload["lesion_area_pct"]),
            "note": payload.get("note"),
            "calibrated": bool(payload.get("calibrated", False)),
            "temperature": float(payload.get("temperature", 1.0)),
        }
        if payload.get("gradcam_png_b64") is not None:
            result["gradcam"] = _decode_b64_png(payload["gradcam_png_b64"]).astype(np.float32) / 255.0
        return result
