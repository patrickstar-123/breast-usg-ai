"""Web app: upload a breast ultrasound image, see the class and where the lesion is.

Run from the project root:
    python -m streamlit run app.py
"""
import glob
import json
import os
import random

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.data_loader import CLASSES
from src.predictor import BusiPredictor, overlay

st.set_page_config(page_title="BUSI Screening", page_icon="🩺", layout="wide")

COLORS = {"normal": "#1f9d55", "benign": "#d98b00", "malignant": "#d63939"}
MEANING = {
    "normal": "No lesion detected.",
    "benign": "A lesion that looks non-cancerous.",
    "malignant": "A lesion that looks cancerous. Needs urgent follow-up.",
}


@st.cache_resource
def load_predictor():
    return BusiPredictor()


def load_metrics(path):
    try:
        with open(path) as f:
            return json.load(f)["test"]
    except (OSError, KeyError, json.JSONDecodeError):
        return None


def ground_truth_mask(image_path, shape):
    """Combine every *_mask*.png that belongs to a dataset image (same rule as data_loader)."""
    base = os.path.splitext(image_path)[0]
    combined = np.zeros(shape[:2], dtype=bool)
    for m_path in glob.glob(f"{base}_mask*.png"):
        m = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE)
        combined |= cv2.resize(m, (shape[1], shape[0])) > 127
    return combined


# ---------------------------------------------------------------------------
# Sidebar: what this is, and how good it honestly is
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("How it works")
    st.write(
        "Two models look at the same image:\n"
        "1. **MobileNetV2 classifier**: normal, benign or malignant\n"
        "2. **U-Net segmenter**: which pixels belong to the lesion"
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

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("🩺 Breast Ultrasound Screening")
st.warning(
    "Student project for learning purposes. This is **not a medical device** and must never be used "
    "to diagnose anyone. Always consult a qualified doctor."
)

try:
    predictor = load_predictor()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

uploaded = st.file_uploader("Upload an ultrasound image", type=["png", "jpg", "jpeg", "bmp"])

image, demo_path = None, None
if uploaded is not None:
    image = np.array(Image.open(uploaded).convert("RGB"))
    st.session_state.pop("demo_path", None)
elif "demo_path" in st.session_state:
    demo_path = st.session_state["demo_path"]
    image = np.array(Image.open(demo_path).convert("RGB"))

if image is None:
    st.info("Upload an image to start" + (", or press **Use a random dataset image** in the sidebar." if demo_images else "."))
    st.stop()

with st.spinner("Analysing..."):
    result = predictor.predict(image)

label = result["label"]
st.markdown(
    f"<div style='padding:14px 18px;border-radius:12px;background:{COLORS[label]};color:white'>"
    f"<span style='font-size:26px;font-weight:700'>{label.upper()}</span>"
    f"<span style='font-size:16px'> &nbsp;·&nbsp; {result['confidence']:.0%} confident</span><br>"
    f"<span>{MEANING[label]}</span></div>",
    unsafe_allow_html=True,
)
if result["note"]:
    st.warning(result["note"])

columns = st.columns(3 if demo_path else 2)
columns[0].image(image, caption="Uploaded image")
columns[1].image(
    overlay(image, result["mask"]),
    caption=f"Predicted lesion (red), {result['lesion_area_pct']:.1f}% of the image",
)
if demo_path:
    columns[2].image(
        overlay(image, ground_truth_mask(demo_path, image.shape), color=(31, 157, 85)),
        caption=f"Doctor's annotation (green): {os.path.basename(demo_path)}",
    )

st.subheader("Classifier probabilities")
for c in CLASSES:
    st.progress(result["probabilities"][c], text=f"{c}: {result['probabilities'][c]:.1%}")
