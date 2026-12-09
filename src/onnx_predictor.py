"""Fast, TensorFlow-free ONNX Runtime predictor with analytical NumPy Grad-CAM."""
import os

import cv2
import numpy as np
import onnxruntime as ort
import requests

from src.calibration import apply_temperature, default_calibration_path, load_calibration
from src.image_utils import (
    BENIGN_MALIGNANT_REVIEW_THRESHOLD,
    CLASSES,
    IMG_SIZE,
    MASK_THRESHOLD,
    MIN_BLOB_PIXELS,
    MIN_CONFIDENCE,
    MIN_LESION_AREA,
    MIN_PEAK_MASK_PROB,
    disagreement_note,
    extract_lesion_roi_and_morph,
    filter_small_components,
    preprocess,
    preprocess_full_clahe,
)
from src.model_io import CHECKSUMS_FILENAME, verify_model_checksum

ONNX_CLASSIFIER_PATH = os.path.join("onnx_models", "busi_classifier.onnx")
ONNX_SEGMENTER_PATH = os.path.join("onnx_models", "busi_segmenter.onnx")
GRADCAM_HEAD_PATH = os.path.join("onnx_models", "gradcam_head.npz")

REQUIRED_HF_FILES = ("busi_classifier.onnx", "busi_segmenter.onnx")
OPTIONAL_HF_FILES = ("calibration.json", "checksums.json", "gradcam_head.npz")


def ensure_model_files(models_dir="onnx_models", hf_repo=None, revision="main", token=None):
    """Download ONNX model artifacts from a Hugging Face repo when missing locally."""
    if not hf_repo:
        return
    os.makedirs(models_dir, exist_ok=True)
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    for filename in REQUIRED_HF_FILES + OPTIONAL_HF_FILES:
        dest = os.path.join(models_dir, filename)
        if os.path.exists(dest):
            continue
        url = f"https://huggingface.co/{hf_repo}/resolve/{revision}/{filename}"
        with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
            if resp.status_code == 404 and filename in OPTIONAL_HF_FILES:
                continue
            resp.raise_for_status()
            tmp_dest = dest + ".part"
            with open(tmp_dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp_dest, dest)


def _downsample_mask_to_feature_grid(mask_prob, h_f, w_f):
    """Pool (H, W) mask_prob to (h_f, w_f) matching AveragePooling2D when divisible."""
    m = np.asarray(mask_prob, dtype=np.float32)
    if m.ndim == 4:
        m = m[0, ..., 0]
    elif m.ndim == 3:
        m = m[..., 0] if m.shape[-1] == 1 else m[0]
    h, w = m.shape
    if h % h_f == 0 and w % w_f == 0:
        sh, sw = h // h_f, w // w_f
        return m.reshape(h_f, sh, w_f, sw).mean(axis=(1, 3)).astype(np.float32)
    return cv2.resize(m, (w_f, h_f), interpolation=cv2.INTER_AREA).astype(np.float32)


def compute_analytical_gradcam(conv_out, class_idx, w1, b1, w2, probs=None, mask_prob=None):
    """Exact pure-NumPy chain-rule Grad-CAM through GAP -> Dense(relu) -> Dense."""
    feat = np.asarray(conv_out, dtype=np.float32)
    if feat.ndim == 4:
        feat = feat[0]

    h_f, w_f, c_dim = feat.shape
    gap_global = feat.mean(axis=(0, 1))

    is_mask_guided = w1.shape[0] == (2 * c_dim + 2)
    if is_mask_guided:
        if mask_prob is None:
            m8 = np.zeros((h_f, w_f), dtype=np.float32)
        else:
            m8 = _downsample_mask_to_feature_grid(mask_prob, h_f, w_f)
        gap_lesion = (feat * m8[:, :, None]).mean(axis=(0, 1))
        fused = np.concatenate(
            [gap_global, gap_lesion, np.array([m8.mean(), m8.max()], dtype=np.float32)]
        )
    else:
        fused = gap_global

    hidden_pre = fused @ w1 + b1
    relu_mask = (hidden_pre > 0).astype(np.float32)

    if probs is not None:
        p = np.asarray(probs, dtype=np.float32).ravel()
        head_grad = w2[:, class_idx] - (w2 @ p)
    else:
        head_grad = w2[:, class_idx]

    d_fused = w1 @ (head_grad * relu_mask)
    if is_mask_guided:
        d_global = d_fused[:c_dim]
        d_lesion = d_fused[c_dim : 2 * c_dim]
        weights = d_global + float(m8.mean()) * d_lesion
    else:
        weights = d_fused

    cam = np.tensordot(feat, weights, axes=([-1], [0]))
    cam = np.maximum(0.0, cam)
    max_val = float(cam.max())
    if max_val > 1e-8:
        cam = cam / max_val
    return cv2.resize(cam.astype(np.float32), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)


class OnnxBusiPredictor:
    def __init__(
        self,
        classifier_path=ONNX_CLASSIFIER_PATH,
        segmenter_path=ONNX_SEGMENTER_PATH,
        calibration_path=None,
        checksums_path=None,
        gradcam_head_path=None,
        warmup=True,
    ):
        for path in (classifier_path, segmenter_path):
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"{path} not found. Run `python -m src.export_onnx` or set HF_MODEL_REPO."
                )
            verify_model_checksum(
                path,
                checksums_path=checksums_path
                or os.path.join(os.path.dirname(path) or ".", CHECKSUMS_FILENAME),
            )

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = min(4, os.cpu_count() or 2)

        self.cls_session = ort.InferenceSession(
            classifier_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.seg_session = ort.InferenceSession(
            segmenter_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.cls_inputs = [inp.name for inp in self.cls_session.get_inputs()]
        self.cls_outputs = [out.name for out in self.cls_session.get_outputs()]
        self.seg_input = self.seg_session.get_inputs()[0].name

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

        head_path = gradcam_head_path or os.path.join(
            os.path.dirname(classifier_path) or ".", "gradcam_head.npz"
        )
        self.gradcam_head = None
        if os.path.exists(head_path) and "conv_out" in self.cls_outputs:
            with np.load(head_path) as data:
                self.gradcam_head = {k: data[k] for k in ("w1", "b1", "w2")}

        if warmup:
            dummy_img = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
            self.seg_session.run(None, {self.seg_input: dummy_img})
            if len(self.cls_inputs) == 4:
                dummy_mask = np.zeros((1, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
                dummy_morph = np.zeros((1, 8), dtype=np.float32)
                self.cls_session.run(
                    None,
                    {
                        self.cls_inputs[0]: dummy_img,
                        self.cls_inputs[1]: dummy_mask,
                        self.cls_inputs[2]: dummy_img,
                        self.cls_inputs[3]: dummy_morph,
                    },
                )
            elif len(self.cls_inputs) == 2:
                dummy_mask = np.zeros((1, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
                self.cls_session.run(
                    None, {self.cls_inputs[0]: dummy_img, self.cls_inputs[1]: dummy_mask}
                )
            else:
                self.cls_session.run(None, {self.cls_inputs[0]: dummy_img})

    @property
    def gradcam_available(self):
        return "gradcam_all" in self.cls_outputs or (
            self.gradcam_head is not None and "conv_out" in self.cls_outputs
        )

    def predict(self, image, return_gradcam=False):
        original = np.asarray(image)
        height, width = original.shape[:2]
        full_clahe = preprocess_full_clahe(original)
        x = cv2.resize(full_clahe, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
        x = x[None]
        x_pair = np.concatenate([x, x[:, :, ::-1, :]], axis=0)

        seg_out = self.seg_session.run(None, {self.seg_input: x_pair})[0]
        mask_prob = 0.5 * (seg_out[0, ..., 0] + seg_out[1, :, ::-1, 0])
        mask, lesion_area, peak_mask_prob = filter_small_components(
            mask_prob, threshold=MASK_THRESHOLD, min_pixels=self.min_blob_pixels
        )

        if len(self.cls_inputs) == 4:
            m0 = mask_prob[None, ..., None]
            m1 = mask_prob[:, ::-1][None, ..., None]
            mask_pair = np.concatenate([m0, m1], axis=0)
            roi0, morph0 = extract_lesion_roi_and_morph(full_clahe, mask_prob)
            roi1, morph1 = extract_lesion_roi_and_morph(full_clahe[:, ::-1, :], mask_prob[:, ::-1])
            roi_pair = np.stack([roi0, roi1], axis=0).astype(np.float32)
            morph_pair = np.stack([morph0, morph1], axis=0).astype(np.float32)
            cls_feed = {
                self.cls_inputs[0]: x_pair,
                self.cls_inputs[1]: mask_pair,
                self.cls_inputs[2]: roi_pair,
                self.cls_inputs[3]: morph_pair,
            }
        elif len(self.cls_inputs) == 2:
            m0 = mask_prob[None, ..., None]
            m1 = mask_prob[:, ::-1][None, ..., None]
            mask_pair = np.concatenate([m0, m1], axis=0)
            cls_feed = {self.cls_inputs[0]: x_pair, self.cls_inputs[1]: mask_pair}
        else:
            cls_feed = {self.cls_inputs[0]: x_pair}

        cls_out = self.cls_session.run(None, cls_feed)
        cls_map = dict(zip(self.cls_outputs, cls_out))
        raw_probs_pair = cls_map["probs"]
        raw_probs = 0.5 * (raw_probs_pair[0] + raw_probs_pair[1])
        probs = apply_temperature(raw_probs[None], self.temperature)[0]

        class_idx = int(probs.argmax())
        label = CLASSES[class_idx]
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

        mask_full = cv2.resize(
            mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
        )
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
        if return_gradcam and self.gradcam_available:
            if "gradcam_all" in cls_map:
                cam_small = np.clip(cls_map["gradcam_all"][0, class_idx], 0.0, 1.0).astype(np.float32)
                cam = cv2.resize(cam_small, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
            else:
                cam = compute_analytical_gradcam(
                    cls_map["conv_out"][:1],
                    class_idx,
                    self.gradcam_head["w1"],
                    self.gradcam_head["b1"],
                    self.gradcam_head["w2"],
                    probs=raw_probs_pair[0],
                    mask_prob=mask_prob,
                )
            result["gradcam"] = cv2.resize(cam, (width, height), interpolation=cv2.INTER_LINEAR)
        return result
