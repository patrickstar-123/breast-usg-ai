"""One ultrasound image in -> class probabilities + lesion mask out.

Used by app.py (the web UI) and by the tests. Both trained models are loaded once:
    saved_models/busi_classifier.keras   normal / benign / malignant
    saved_models/busi_segmenter.keras    where the lesion is (pixel mask)
"""
import os

import cv2
import numpy as np
import tensorflow as tf

from src.data_loader import CLASSES, IMG_SIZE

CLASSIFIER_PATH = os.path.join("saved_models", "busi_classifier.keras")
SEGMENTER_PATH = os.path.join("saved_models", "busi_segmenter.keras")
MASK_THRESHOLD = 0.5      # a pixel counts as lesion when the segmenter is >50% sure
MIN_LESION_AREA = 0.005   # below 0.5% of the image we treat the mask as "nothing found"
MIN_CONFIDENCE = 0.60     # fixed in advance (not tuned on the test set): below this, ask a human


def preprocess(image):
    """Any image -> (256, 256, 3) float32 in 0..1, exactly like data_loader prepares training data.

    Accepts grayscale (H, W), (H, W, 1), RGB (H, W, 3) or RGBA (H, W, 4); uint8 0..255 or float 0..1.
    """
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[-1] == 1:
        img = cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2RGB)
    elif img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img.astype(np.float32) / 255.0


def overlay(image, mask, color=(230, 57, 70), alpha=0.35):
    """Draw the mask on the image: a transparent fill plus a solid outline. Returns RGB uint8."""
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    if img.ndim == 2 or img.shape[-1] == 1:
        img = cv2.cvtColor(img.squeeze(), cv2.COLOR_GRAY2RGB)
    elif img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    out = img.copy()
    m = mask.astype(bool)
    out[m] = (out[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thickness = max(1, round(max(img.shape[:2]) / 250))
    cv2.drawContours(out, contours, -1, color, thickness)
    return out


def disagreement_note(label, lesion_area, confidence=1.0):
    """When the system is unsure, say so honestly instead of hiding it: that case needs a human.

    Two reasons to ask for review:
      1. The classifier itself is unsure (top probability below MIN_CONFIDENCE).
      2. The two models, trained separately, disagree about whether there is a lesion.
    Returns None when neither applies.
    """
    if confidence < MIN_CONFIDENCE:
        return f"Low confidence ({confidence:.0%}): the classifier is unsure. Needs review."
    found_lesion = lesion_area >= MIN_LESION_AREA
    if label == "normal" and found_lesion:
        return "Models disagree: classified as normal, but the segmenter marked a region. Needs review."
    if label != "normal" and not found_lesion:
        return "Models disagree: classified as a lesion, but the segmenter could not locate it. Needs review."
    return None


class BusiPredictor:
    def __init__(self, classifier_path=CLASSIFIER_PATH, segmenter_path=SEGMENTER_PATH):
        for path in (classifier_path, segmenter_path):
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"{path} not found. Train it first (python -m src.train_classifier / "
                    "python -m src.train_segmenter) or put the .keras file from the team there."
                )
        # compile=False: we only predict, so the custom training loss is not needed
        self.classifier = tf.keras.models.load_model(classifier_path, compile=False)
        self.segmenter = tf.keras.models.load_model(segmenter_path, compile=False)

    def predict(self, image):
        original = np.asarray(image)
        height, width = original.shape[:2]
        x = preprocess(original)[None]  # add the batch dimension: (1, 256, 256, 3)

        probs = self.classifier(x, training=False).numpy()[0]
        mask_prob = self.segmenter(x, training=False).numpy()[0, ..., 0]
        mask = mask_prob > MASK_THRESHOLD
        lesion_area = float(mask.mean())

        label = CLASSES[int(probs.argmax())]
        note = disagreement_note(label, lesion_area, float(probs.max()))

        # Resize the mask back to the uploaded image's own size for display
        mask_full = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        return {
            "label": label,
            "confidence": float(probs.max()),
            "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
            "mask": mask_full.astype(bool),
            "lesion_area_pct": lesion_area * 100,
            "note": note,
        }
