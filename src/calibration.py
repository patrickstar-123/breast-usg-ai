"""Probability calibration (temperature scaling) and validation threshold tuning."""
import json
import os

import numpy as np

from src.image_utils import MIN_BLOB_PIXELS, filter_small_components

CALIBRATION_FILENAME = "calibration.json"


def default_calibration_path(model_path):
    return os.path.join(os.path.dirname(model_path) or ".", CALIBRATION_FILENAME)


def apply_temperature(probs, temperature=1.0):
    """Apply temperature scaling in log-probability space and renormalize rows to sum to 1."""
    temp = float(temperature)
    if temp <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}.")

    p = np.asarray(probs, dtype=np.float64)
    if temp == 1.0:
        row_sums = p.sum(axis=-1, keepdims=True)
        return np.where(row_sums > 0, p / np.maximum(row_sums, 1e-12), p).astype(np.float32)

    p = np.clip(p, 1e-7, 1.0)
    scaled = np.log(p) / temp
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp_scaled = np.exp(scaled)
    calibrated = exp_scaled / exp_scaled.sum(axis=-1, keepdims=True)
    return calibrated.astype(np.float32)


def nll_loss(probs, y_true):
    """Mean negative log-likelihood for integer labels."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    y = np.asarray(y_true, dtype=np.int64)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def expected_calibration_error(probs, y_true, n_bins=10):
    """Compute top-label Expected Calibration Error (ECE)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    confidences = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        if high == 1.0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences >= low) & (confidences < high)
        count = int(in_bin.sum())
        if count > 0:
            acc = float(correct[in_bin].mean())
            conf = float(confidences[in_bin].mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def fit_temperature(val_probs, y_val, t_min=0.25, t_max=5.0):
    """Fit scalar temperature on validation predictions only to minimize NLL."""
    val_probs = np.asarray(val_probs, dtype=np.float64)
    y_val = np.asarray(y_val, dtype=np.int64)

    grid = np.geomspace(t_min, t_max, 100)
    losses = [nll_loss(apply_temperature(val_probs, t), y_val) for t in grid]
    best_idx = int(np.argmin(losses))

    low = float(grid[max(0, best_idx - 1)])
    high = float(grid[min(len(grid) - 1, best_idx + 1)])
    phi = (np.sqrt(5.0) - 1.0) / 2.0

    for _ in range(30):
        c = high - phi * (high - low)
        d = low + phi * (high - low)
        if nll_loss(apply_temperature(val_probs, c), y_val) < nll_loss(
            apply_temperature(val_probs, d), y_val
        ):
            high = d
        else:
            low = c

    best_t = float((low + high) / 2.0)
    cal_probs = apply_temperature(val_probs, best_t)
    return {
        "temperature": round(best_t, 6),
        "val_nll_before": round(nll_loss(val_probs, y_val), 6),
        "val_nll_after": round(nll_loss(cal_probs, y_val), 6),
        "val_ece_before": round(expected_calibration_error(val_probs, y_val), 6),
        "val_ece_after": round(expected_calibration_error(cal_probs, y_val), 6),
    }


def _needs_review(
    label,
    probabilities,
    lesion_area,
    peak_mask_prob,
    *,
    min_confidence,
    min_confidence_by_class=None,
    min_lesion_area,
    min_peak_mask_prob,
    benign_malignant_review_threshold,
):
    confidence = max(probabilities.values())
    effective_min_conf = (
        float(min_confidence_by_class.get(label, min_confidence))
        if min_confidence_by_class
        else float(min_confidence)
    )
    if confidence < effective_min_conf:
        return True
    if label == "benign" and probabilities.get("malignant", 0.0) >= benign_malignant_review_threshold:
        return True
    found_lesion = (lesion_area >= min_lesion_area) or (
        label == "normal" and peak_mask_prob >= min_peak_mask_prob
    )
    if label == "normal" and found_lesion:
        return True
    if label != "normal" and lesion_area < min_lesion_area:
        return True
    return False


def tune_review_thresholds(
    val_probs,
    val_mask_probs,
    y_val,
    classes,
    mask_threshold=0.5,
    min_confidence=0.60,
):
    """Select review thresholds strictly on validation outputs to minimize missed cancers."""
    val_probs = np.asarray(val_probs, dtype=np.float32)
    val_mask_probs = np.asarray(val_mask_probs, dtype=np.float32)
    if val_mask_probs.ndim == 4:
        val_mask_probs = val_mask_probs[..., 0]
    y_val = np.asarray(y_val, dtype=np.int64)

    normal_idx = classes.index("normal")
    malignant_idx = classes.index("malignant")
    preds = val_probs.argmax(axis=1)
    prob_dicts = [{c: float(p) for c, p in zip(classes, row)} for row in val_probs]

    h, w = val_mask_probs.shape[1:3]
    blob_candidates = (64, 100, MIN_BLOB_PIXELS, 160, 200) if (h * w) >= 64 * 64 else (1,)
    filtered_by_blob = {}
    for min_px in blob_candidates:
        areas_px = np.zeros(len(val_mask_probs), dtype=np.float32)
        peaks_px = np.zeros(len(val_mask_probs), dtype=np.float32)
        for i in range(len(val_mask_probs)):
            _, areas_px[i], peaks_px[i] = filter_small_components(
                val_mask_probs[i], threshold=mask_threshold, min_pixels=min_px
            )
        filtered_by_blob[min_px] = (areas_px, peaks_px)

    is_mal = y_val == malignant_idx
    is_lesion = y_val != normal_idx
    is_normal = y_val == normal_idx
    called_normal = preds == normal_idx
    normal_total = max(1, int(is_normal.sum()))

    best_score = None
    best_params = None
    best_counts = None

    for min_px, (areas, peaks) in filtered_by_blob.items():
        for min_conf_normal in (0.45, 0.50, 0.55, 0.60):
            for min_conf_benign in (0.55, 0.60, 0.65, 0.70):
                conf_map = {
                    "normal": min_conf_normal,
                    "benign": min_conf_benign,
                    "malignant": 0.55,
                }
                for bm_thresh in (0.10, 0.15, 0.20, 0.25, 0.30):
                    for min_area in (0.002, 0.003, 0.005):
                        for min_peak in (0.70, 0.80, 0.90):
                            flagged = np.array([
                                _needs_review(
                                    classes[preds[i]],
                                    prob_dicts[i],
                                    float(areas[i]),
                                    float(peaks[i]),
                                    min_confidence=min_confidence,
                                    min_confidence_by_class=conf_map,
                                    min_lesion_area=min_area,
                                    min_peak_mask_prob=min_peak,
                                    benign_malignant_review_threshold=bm_thresh,
                                )
                                for i in range(len(y_val))
                            ])
                            mal_norm_unflagged = int((is_mal & called_normal & ~flagged).sum())
                            mal_unflagged = int((is_mal & (preds != malignant_idx) & ~flagged).sum())
                            lesions_missed_unflagged = int((is_lesion & called_normal & ~flagged).sum())
                            normal_flagged_rate = float((is_normal & flagged).sum() / normal_total)
                            total_flagged_rate = float(flagged.mean()) if len(flagged) else 0.0
                            score = (
                                mal_norm_unflagged,
                                mal_unflagged,
                                lesions_missed_unflagged,
                                normal_flagged_rate,
                                total_flagged_rate,
                            )

                            if best_score is None or score < best_score:
                                best_score = score
                                best_params = {
                                    "min_blob_pixels": int(min_px),
                                    "min_confidence": float(min_confidence),
                                    "min_confidence_by_class": conf_map,
                                    "benign_malignant_review_threshold": bm_thresh,
                                    "min_lesion_area": min_area,
                                    "min_peak_mask_prob": min_peak,
                                }
                                best_counts = {
                                    "val_malignant_unflagged_errors": mal_unflagged,
                                    "val_normal_flagged_pct": round(normal_flagged_rate * 100.0, 2),
                                    "val_total_flagged_pct": round(total_flagged_rate * 100.0, 2),
                                }

    return {**best_params, **best_counts}


def save_calibration(data, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def load_calibration(path):
    if not path or not os.path.exists(path):
        return {"temperature": 1.0, "calibrated": False}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("temperature", 1.0)
    data["calibrated"] = True
    return data
