"""Web app: upload a breast ultrasound image, see the class and where the lesion is.

Run from the project root:
    python -m streamlit run app.py
"""
import glob
import json
import os
import random

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.api_client import RemoteBusiPredictor
from src.image_utils import CLASSES, overlay, overlay_heatmap

st.set_page_config(page_title="BUSI Screening", page_icon="🩺", layout="wide")


DEFAULT_API_URL = "https://breast-usg-api-qvlnar2aza-as.a.run.app"


def _get_config(name):
    val = os.getenv(name)
    if val:
        return val
    try:
        return st.secrets.get(name)
    except Exception:
        return None


_raw_api_url = _get_config("BUSI_API_URL")
if _raw_api_url and _raw_api_url.strip().lower() == "local":
    API_URL = None
else:
    API_URL = _raw_api_url or DEFAULT_API_URL
API_KEY = _get_config("BUSI_API_KEY")

COLORS = {"normal": "#1f9d55", "benign": "#d98b00", "malignant": "#d63939"}
MEANING = {
    "normal": "No lesion detected.",
    "benign": "A lesion that looks non-cancerous.",
    "malignant": "A lesion that looks cancerous. Needs urgent follow-up.",
}


@st.cache_resource
def load_predictor(api_url, api_key):
    if api_url:
        return RemoteBusiPredictor(api_url, api_key=api_key)
    from src.predictor import BusiPredictor

    return BusiPredictor()


def load_metrics(path):
    try:
        with open(path) as f:
            return json.load(f)["test"]
    except (OSError, KeyError, json.JSONDecodeError):
        return None


def ground_truth_mask(image_path, shape):
    """Combine every *_mask*.png that belongs to a dataset image (same rule as data_loader)."""
    from src.data_loader import load_combined_mask

    return load_combined_mask(image_path, target_hw=shape[:2]) > 0.5


def open_rgb_image(source):
    """Open an uploaded or dataset image with EXIF orientation applied as RGB numpy array."""
    with Image.open(source) as pil_img:
        return np.array(ImageOps.exif_transpose(pil_img).convert("RGB"))


# ---------------------------------------------------------------------------
# Sidebar: what this is, and how good it honestly is
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("How it works")
    st.write(
        "Two models look at the same image:\n"
        "1. **MobileNetV2-U-Net segmenter**: which pixels belong to the lesion\n"
        "2. **Mask-guided EfficientNetV2B0 classifier**: normal, benign or malignant"
    )
    cls = load_metrics(os.path.join("outputs", "classification", "metrics.json"))
    seg = load_metrics(os.path.join("outputs", "segmentation", "metrics.json"))
    if cls or seg:
        st.header("Honest test results")
        st.caption("Measured on 156 images the models never saw during training.")
        if cls:
            st.metric("Classifier accuracy", f"{cls['accuracy']:.1%}")
            st.metric("Malignant recall", f"{cls['per_class']['malignant']['recall']:.1%}",
                      help="Share of cancers the classifier caught.")
        if seg:
            st.metric("Segmentation Dice (lesions)", f"{seg['lesion_dice']:.2f}",
                      help="1.0 = perfect outline, 0 = no overlap.")
            st.caption(f"The lesion was completely missed in {seg['lesion_missed_pct']:.0f}% of test images.")

    demo_images = sorted(
        p for p in glob.glob(os.path.join("dataset", "*", "*.png")) if "_mask" not in os.path.basename(p)
    )
    if demo_images:
        st.header("Demo")
        if st.button("Use a random dataset image"):
            st.session_state["demo_path"] = random.choice(demo_images)
        st.caption("Dataset images may include training images, so they are for showing the app, "
                   "not for judging accuracy.")

    st.header("Explainability")
    show_gradcam = st.checkbox("Show classifier Grad-CAM heatmap", value=True)
    mode_label = f"Remote ONNX API ({API_URL})" if API_URL else "Local TensorFlow"
    st.caption(f"Inference mode: **{mode_label}**")

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("🩺 Breast Ultrasound Screening")
st.warning(
    "Student project for learning purposes. This is **not a medical device** and must never be used "
    "to diagnose anyone. Always consult a qualified doctor."
)

try:
    predictor = load_predictor(API_URL, API_KEY)
except (FileNotFoundError, RuntimeError, ValueError) as err:
    st.error(str(err))
    st.stop()

uploaded = st.file_uploader("Upload an ultrasound image", type=["png", "jpg", "jpeg", "bmp"])

image, demo_path = None, None
try:
    if uploaded is not None:
        image = open_rgb_image(uploaded)
        st.session_state.pop("demo_path", None)
    elif "demo_path" in st.session_state:
        demo_path = st.session_state["demo_path"]
        image = open_rgb_image(demo_path)
except (UnidentifiedImageError, OSError, ValueError) as err:
    st.error(f"Could not read image: {err}")
    st.stop()

if image is None:
    st.info("Upload an image to start" + (", or press **Use a random dataset image** in the sidebar." if demo_images else "."))
    st.stop()

with st.spinner("Analysing..."):
    try:
        result = predictor.predict(image, return_gradcam=show_gradcam)
    except RuntimeError as err:
        st.error(str(err))
        st.stop()

label = result["label"]
conf_label = "calibrated confidence" if result.get("calibrated") else "raw confidence (uncalibrated)"
st.markdown(
    f"<div style='padding:14px 18px;border-radius:12px;background:{COLORS[label]};color:white'>"
    f"<span style='font-size:26px;font-weight:700'>{label.upper()}</span>"
    f"<span style='font-size:16px'> &nbsp;·&nbsp; {result['confidence']:.0%} {conf_label}</span><br>"
    f"<span>{MEANING[label]}</span></div>",
    unsafe_allow_html=True,
)
if result["note"]:
    st.warning(result["note"])

has_gradcam = show_gradcam and result.get("gradcam") is not None
num_cols = 2 + int(has_gradcam) + int(bool(demo_path))
columns = st.columns(num_cols)
columns[0].image(image, caption="Uploaded image")
columns[1].image(
    overlay(image, result["mask"]),
    caption=f"Predicted lesion (red), {result['lesion_area_pct']:.1f}% of the image",
)
col_idx = 2
if has_gradcam:
    columns[col_idx].image(
        overlay_heatmap(image, result["gradcam"]),
        caption=f"Classifier focus (Grad-CAM: {label})",
    )
    col_idx += 1
if demo_path:
    try:
        columns[col_idx].image(
            overlay(image, ground_truth_mask(demo_path, image.shape), color=(31, 157, 85)),
            caption=f"Doctor's annotation (green): {os.path.basename(demo_path)}",
        )
    except (OSError, ValueError) as err:
        columns[col_idx].warning(f"Could not load annotation mask: {err}")

st.subheader("Classifier probabilities")
for c in CLASSES:
    st.progress(result["probabilities"][c], text=f"{c}: {result['probabilities'][c]:.1%}")
