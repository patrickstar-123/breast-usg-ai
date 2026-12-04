"""One ultrasound image in -> class probabilities + lesion mask out."""
import os

import cv2
import numpy as np
import tensorflow as tf

from src.calibration import apply_temperature, default_calibration_path, load_calibration
from src.data_loader import CLASSES, IMG_SIZE
from src.image_utils import (
    BENIGN_MALIGNANT_REVIEW_THRESHOLD,
    MASK_THRESHOLD,
    MIN_BLOB_PIXELS,
    MIN_CONFIDENCE,
    MIN_LESION_AREA,
    MIN_PEAK_MASK_PROB,
    _to_rgb_uint8,
    disagreement_note,
    filter_small_components,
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
    "MIN_BLOB_PIXELS",
    "MIN_CONFIDENCE",
    "MIN_LESION_AREA",
    "MIN_PEAK_MASK_PROB",
    "SEGMENTER_PATH",
    "_to_rgb_uint8",
    "compute_gradcam",
    "disagreement_note",
    "filter_small_components",
    "overlay",
    "overlay_heatmap",
    "preprocess",
]


def _is_mask_guided_classifier(classifier):
    return len(getattr(classifier, "inputs", ())) == 2


def _compute_gradcam_dual(classifier, x_tensor, mask_prob, class_idx=None):
    """Grad-CAM for dual-input [image, mask] classifier relative to `gradcam_target`."""
    if mask_prob is None:
        m_tensor = tf.zeros((tf.shape(x_tensor)[0], IMG_SIZE, IMG_SIZE, 1), dtype=tf.float32)
    else:
        m_arr = np.asarray(mask_prob, dtype=np.float32)
        if m_arr.ndim == 2:
            m_arr = m_arr[None, ..., None]
        elif m_arr.ndim == 3:
            m_arr = m_arr[..., None] if m_arr.shape[-1] != 1 else m_arr[None]
        m_tensor = tf.convert_to_tensor(m_arr, dtype=tf.float32)

    backbone_submodel = tf.keras.Model(
        classifier.inputs[0], classifier.get_layer("gradcam_target").output
    )
    conv_out = backbone_submodel(x_tensor, training=False)

    with tf.GradientTape() as tape:
        tape.watch(conv_out)
        m8 = classifier.get_layer("mask_downsample")(m_tensor, training=False)
        masked_conv = classifier.get_layer("mask_guided_features")([conv_out, m8])
        gap_g = classifier.get_layer("gap_global")(conv_out)
        gap_l = classifier.get_layer("gap_lesion")(masked_conv)
        m_mean = classifier.get_layer("mask_area_stat")(m8)
        m_peak = classifier.get_layer("mask_peak_stat")(m8)
        fused = classifier.get_layer("fuse_features")([gap_g, gap_l, m_mean, m_peak])
        h = classifier.get_layer("head_dense_1")(fused)
        y = classifier.get_layer("head_probs")(h)
        if class_idx is None:
            class_idx = int(tf.argmax(y[0]).numpy())
        score = y[:, class_idx]

    grads = tape.gradient(score, conv_out)
    return grads, conv_out


def compute_gradcam(classifier, x_preprocessed, mask_prob=None, class_idx=None):
    """Compute a normalized (IMG_SIZE, IMG_SIZE) Grad-CAM map from the classifier backbone."""
    x_tensor = tf.convert_to_tensor(x_preprocessed, dtype=tf.float32)
    if x_tensor.ndim == 3:
        x_tensor = x_tensor[None]

    if _is_mask_guided_classifier(classifier):
        grads, conv_out = _compute_gradcam_dual(
            classifier, x_tensor, mask_prob=mask_prob, class_idx=class_idx
        )
    else:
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
        self.min_blob_pixels = int(cal.get("min_blob_pixels", MIN_BLOB_PIXELS))
        self.min_confidence = float(cal.get("min_confidence", MIN_CONFIDENCE))
        self.min_confidence_by_class = cal.get("min_confidence_by_class")
        self.min_lesion_area = float(cal.get("min_lesion_area", MIN_LESION_AREA))
        self.min_peak_mask_prob = float(cal.get("min_peak_mask_prob", MIN_PEAK_MASK_PROB))
        self.benign_malignant_review_threshold = float(
            cal.get("benign_malignant_review_threshold", BENIGN_MALIGNANT_REVIEW_THRESHOLD)
        )

    def predict(self, image, return_gradcam=False):
        original = np.asarray(image)
        height, width = original.shape[:2]
        x = preprocess(original)[None]
        x_pair = np.concatenate([x, x[:, :, ::-1, :]], axis=0)

        # Segmenter first with horizontal-flip TTA
        seg_out = self.segmenter(x_pair, training=False).numpy()
        mask_prob = 0.5 * (seg_out[0, ..., 0] + seg_out[1, :, ::-1, 0])
        mask, lesion_area, peak_mask_prob = filter_small_components(
            mask_prob, threshold=MASK_THRESHOLD, min_pixels=self.min_blob_pixels
        )

        # Classifier with horizontal-flip TTA (and mask guidance if dual-input)
        if _is_mask_guided_classifier(self.classifier):
            m0 = mask_prob[None, ..., None]
            m1 = mask_prob[:, ::-1][None, ..., None]
            mask_pair = np.concatenate([m0, m1], axis=0)
            raw_pair = self.classifier([x_pair, mask_pair], training=False).numpy()
        else:
            raw_pair = self.classifier(x_pair, training=False).numpy()

        raw_probs = 0.5 * (raw_pair[0] + raw_pair[1])
        probs = apply_temperature(raw_probs[None], self.temperature)[0]

        label = CLASSES[int(probs.argmax())]
        prob_dict = {c: float(p) for c, p in zip(CLASSES, probs)}
        note = disagreement_note(
            label,
            lesion_area,
            float(probs.max()),
            probabilities=prob_dict,
            peak_mask_prob=peak_mask_prob,
            min_confidence=self.min_confidence,
            min_confidence_by_class=self.min_confidence_by_class,
            min_lesion_area=self.min_lesion_area,
            min_peak_mask_prob=self.min_peak_mask_prob,
            benign_malignant_review_threshold=self.benign_malignant_review_threshold,
        )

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
            cam = compute_gradcam(
                self.classifier,
                x,
                mask_prob=mask_prob[None, ..., None],
                class_idx=int(probs.argmax()),
            )
            result["gradcam"] = cv2.resize(cam, (width, height), interpolation=cv2.INTER_LINEAR)
        return result
