"""One ultrasound image in -> class probabilities + lesion mask out.

Used by app.py (the web UI) and by the tests. Both trained models are loaded once:
    saved_models/busi_classifier.keras   normal / benign / malignant
    saved_models/busi_segmenter.keras    where the lesion is (pixel mask)
"""
import os

import cv2
import numpy as np
import tensorflow as tf

from src.calibration import apply_temperature, default_calibration_path, load_calibration
from src.data_loader import CLASSES, IMG_SIZE
from src.image_utils import (
    BENIGN_MALIGNANT_REVIEW_THRESHOLD,
    MASK_THRESHOLD,
    MIN_CONFIDENCE,
    MIN_LESION_AREA,
    MIN_PEAK_MASK_PROB,
    _to_rgb_uint8,
    disagreement_note,
    overlay,
    overlay_heatmap,
    preprocess,
)
from src.model_io import load_keras_model

CLASSIFIER_PATH = os.path.join("saved_models", "busi_classifier.keras")
SEGMENTER_PATH = os.path.join("saved_models", "busi_segmenter.keras")

__all__ = [
    "BENIGN_MALIGNANT_REVIEW_THRESHOLD",
    "BusiPredictor",
    "CLASSIFIER_PATH",
    "MASK_THRESHOLD",
    "MIN_CONFIDENCE",
    "MIN_LESION_AREA",
    "MIN_PEAK_MASK_PROB",
    "SEGMENTER_PATH",
    "_to_rgb_uint8",
    "compute_gradcam",
    "disagreement_note",
    "overlay",
    "overlay_heatmap",
    "preprocess",
]


def compute_gradcam(classifier, x_preprocessed, class_idx=None):
    """Compute a normalized (IMG_SIZE, IMG_SIZE) Grad-CAM map from the classifier backbone."""
    x_tensor = tf.convert_to_tensor(x_preprocessed, dtype=tf.float32)
    if x_tensor.ndim == 3:
        x_tensor = x_tensor[None]

    target_layer_idx = None
    for idx, layer in enumerate(classifier.layers):
        if isinstance(layer, tf.keras.Model):
            target_layer_idx = idx
            break
    if target_layer_idx is None:
        for idx, layer in enumerate(classifier.layers):
            out_shape = getattr(getattr(layer, "output", None), "shape", None)
            if out_shape is not None and len(out_shape) == 4 and idx > 0:
                target_layer_idx = idx
    if target_layer_idx is None:
        raise ValueError("Could not locate a 4D convolutional backbone layer for Grad-CAM.")

    h = x_tensor
    for layer in classifier.layers[:target_layer_idx]:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        h = layer(h, training=False)

    with tf.GradientTape() as tape:
        conv_out = classifier.layers[target_layer_idx](h, training=False)
        tape.watch(conv_out)
        y = conv_out
        for layer in classifier.layers[target_layer_idx + 1 :]:
            y = layer(y, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(y[0]).numpy())
        score = y[:, class_idx]

    grads = tape.gradient(score, conv_out)
    if grads is None:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.reduce_sum(weights * conv_out, axis=-1)[0]
    cam = tf.nn.relu(cam).numpy()
    max_val = float(cam.max())
    if max_val > 1e-8:
        cam = cam / max_val
    return cv2.resize(cam.astype(np.float32), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)


class BusiPredictor:
    def __init__(
        self,
        classifier_path=CLASSIFIER_PATH,
        segmenter_path=SEGMENTER_PATH,
        checksums_path=None,
        calibration_path=None,
    ):
        self.classifier = load_keras_model(classifier_path, checksums_path=checksums_path)
        self.segmenter = load_keras_model(segmenter_path, checksums_path=checksums_path)

        cal_path = calibration_path or default_calibration_path(classifier_path)
        cal = load_calibration(cal_path)
        self.temperature = float(cal.get("temperature", 1.0))
        self.is_calibrated = bool(cal.get("calibrated", False))
        self.min_confidence = float(cal.get("min_confidence", MIN_CONFIDENCE))
        self.min_lesion_area = float(cal.get("min_lesion_area", MIN_LESION_AREA))
        self.min_peak_mask_prob = float(cal.get("min_peak_mask_prob", MIN_PEAK_MASK_PROB))
        self.benign_malignant_review_threshold = float(
            cal.get("benign_malignant_review_threshold", BENIGN_MALIGNANT_REVIEW_THRESHOLD)
        )

    def predict(self, image, return_gradcam=False):
        original = np.asarray(image)
        height, width = original.shape[:2]
        x = preprocess(original)[None]  # add the batch dimension: (1, 256, 256, 3)

        raw_probs = self.classifier(x, training=False).numpy()[0]
        probs = apply_temperature(raw_probs[None], self.temperature)[0]
        mask_prob = self.segmenter(x, training=False).numpy()[0, ..., 0]
        mask = mask_prob > MASK_THRESHOLD
        lesion_area = float(mask.mean())
        peak_mask_prob = float(mask_prob.max())

        label = CLASSES[int(probs.argmax())]
        prob_dict = {c: float(p) for c, p in zip(CLASSES, probs)}
        note = disagreement_note(
            label,
            lesion_area,
            float(probs.max()),
            probabilities=prob_dict,
            peak_mask_prob=peak_mask_prob,
            min_confidence=self.min_confidence,
            min_lesion_area=self.min_lesion_area,
            min_peak_mask_prob=self.min_peak_mask_prob,
            benign_malignant_review_threshold=self.benign_malignant_review_threshold,
        )

        # Resize the mask back to the uploaded image's own size for display
        mask_full = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        result = {
            "label": label,
            "confidence": float(probs.max()),
            "probabilities": prob_dict,
            "mask": mask_full.astype(bool),
            "lesion_area_pct": lesion_area * 100,
            "note": note,
            "calibrated": self.is_calibrated,
            "temperature": self.temperature,
        }
        if return_gradcam:
            cam = compute_gradcam(self.classifier, x, class_idx=int(probs.argmax()))
            result["gradcam"] = cv2.resize(cam, (width, height), interpolation=cv2.INTER_LINEAR)
        return result
