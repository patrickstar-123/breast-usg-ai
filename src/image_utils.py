"""TensorFlow-free image preprocessing, visualization, and review-rule helpers."""
import cv2
import numpy as np

IMG_SIZE = 256
MORPH_DIM = 8
CLASSES = ["normal", "benign", "malignant"]

MASK_THRESHOLD = 0.5                     # a pixel counts as lesion when the segmenter is >50% sure
MIN_BLOB_PIXELS = 120                    # drop tiny isolated speckles (<0.18% of 256x256) before area/peak checks
MIN_LESION_AREA = 0.005                  # below 0.5% of the image we treat the mask as "nothing found"
MIN_PEAK_MASK_PROB = 0.70                # catches small, sharp normal-vs-lesion disagreements
MIN_CONFIDENCE = 0.60                    # fixed in advance (or tuned on validation): below this, ask a human
BENIGN_MALIGNANT_REVIEW_THRESHOLD = 0.20 # flag benign predictions when P(malignant) is still elevated


def _to_rgb_uint8(image):
    """Validate image dimensions/channels/range and convert to (H, W, 3) uint8 RGB."""
    img = np.asarray(image)
    if img.ndim not in (2, 3) or img.size == 0:
        raise ValueError(f"Expected non-empty 2D or 3D image, got shape {img.shape}.")
    if img.ndim == 3 and img.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Unsupported channel count: {img.shape[-1]} (expected 1, 3, or 4).")

    if img.dtype == np.uint8:
        pass
    elif img.dtype == np.uint16:
        img = np.round(img.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
    elif np.issubdtype(img.dtype, np.floating):
        if not np.all(np.isfinite(img)):
            raise ValueError("Image contains NaN or Inf values.")
        min_val, max_val = float(img.min()), float(img.max())
        if min_val < 0.0:
            raise ValueError(f"Floating-point image contains negative values (min={min_val}).")
        if max_val <= 1.0:
            img = np.round(img * 255.0).astype(np.uint8)
        elif max_val <= 255.0:
            img = np.round(img).astype(np.uint8)
        else:
            raise ValueError(
                f"Floating-point image max value {max_val} exceeds 255.0; expected [0, 1] or [0, 255]."
            )
    elif np.issubdtype(img.dtype, np.integer):
        min_val, max_val = int(img.min()), int(img.max())
        if 0 <= min_val and max_val <= 255:
            img = img.astype(np.uint8)
        elif 0 <= min_val and max_val <= 65535:
            img = np.round(img.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
        else:
            raise ValueError(
                f"Integer image values [{min_val}, {max_val}] out of supported [0, 65535] range."
            )
    else:
        raise ValueError(f"Unsupported image dtype: {img.dtype}.")

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[-1] == 1:
        img = cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2RGB)
    elif img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img


def apply_ultrasound_clahe(rgb_uint8, clip_limit=1.5, tile_grid_size=(8, 8)):
    """Apply mild CLAHE contrast normalization on L channel in LAB space (keeps spatial alignment)."""
    if int(rgb_uint8.max()) - int(rgb_uint8.min()) < 2:
        return rgb_uint8
    lab = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    if int(l_ch.max()) - int(l_ch.min()) < 2:
        return rgb_uint8
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def filter_small_components(mask_prob, threshold=MASK_THRESHOLD, min_pixels=MIN_BLOB_PIXELS):
    """Keep connected components >= min_pixels and return (clean_mask, lesion_area, peak_prob)."""
    prob = np.asarray(mask_prob, dtype=np.float32)
    if prob.ndim == 3 and prob.shape[-1] == 1:
        prob = prob[..., 0]
    if prob.ndim != 2 or prob.size == 0:
        raise ValueError(f"Expected 2D mask probability map, got shape {prob.shape}.")

    raw = (prob > float(threshold)).astype(np.uint8)
    min_px = int(min_pixels)
    if min_px <= 1:
        clean = raw.astype(bool)
    else:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
        clean = np.zeros_like(raw, dtype=bool)
        for cid in range(1, num_labels):
            if int(stats[cid, cv2.CC_STAT_AREA]) >= min_px:
                clean[labels == cid] = True

    lesion_area = float(clean.mean())
    peak_prob = float(prob[clean].max()) if clean.any() else 0.0
    return clean, lesion_area, peak_prob


def preprocess_full_clahe(image, apply_clahe=True):
    """Validate/normalize an image to (H, W, 3) uint8 RGB with optional LAB CLAHE at native size."""
    img = _to_rgb_uint8(image)
    if apply_clahe:
        img = apply_ultrasound_clahe(img)
    return img


def preprocess(image, apply_clahe=True):
    """Any image -> (256, 256, 3) float32 in 0..1, exactly like data_loader prepares training data.

    Accepts grayscale (H, W), (H, W, 1), RGB (H, W, 3) or RGBA (H, W, 4); uint8, uint16, or float.
    """
    img = preprocess_full_clahe(image, apply_clahe=apply_clahe)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img.astype(np.float32) / 255.0


def extract_lesion_roi_and_morph(
    full_rgb_uint8,
    mask_prob_256,
    out_size=IMG_SIZE,
    pad_ratio=0.35,
    min_crop_frac=0.35,
    min_blob_pixels=64,
):
    """Extract a native-resolution square ROI crop and 8-d BI-RADS morphology vector."""
    img = _to_rgb_uint8(full_rgb_uint8)
    h_img, w_img = img.shape[:2]

    prob = np.asarray(mask_prob_256, dtype=np.float32)
    if prob.ndim == 4:
        prob = prob[0, ..., 0]
    elif prob.ndim == 3:
        prob = prob[..., 0] if prob.shape[-1] == 1 else prob[0]
    mh, mw = prob.shape

    clean_mask, lesion_area, peak_prob = filter_small_components(
        prob, threshold=MASK_THRESHOLD, min_pixels=min_blob_pixels
    )

    if clean_mask.any():
        fg = clean_mask
    elif float(prob.max()) > 0.25:
        fg = prob > 0.25
    else:
        fg = None

    if fg is not None and fg.any():
        ys, xs = np.where(fg)
        y1 = float(ys.min()) / mh * h_img
        y2 = float(ys.max() + 1) / mh * h_img
        x1 = float(xs.min()) / mw * w_img
        x2 = float(xs.max() + 1) / mw * w_img
        cy = 0.5 * (y1 + y2)
        cx = 0.5 * (x1 + x2)
        side = max(y2 - y1, x2 - x1) * (1.0 + 2.0 * float(pad_ratio))
        side = max(side, float(min_crop_frac) * min(h_img, w_img))
    else:
        cy = 0.5 * h_img
        cx = 0.5 * w_img
        side = 0.75 * min(h_img, w_img)

    side_h = min(float(h_img), side)
    side_w = min(float(w_img), side)
    top = int(round(max(0.0, min(h_img - side_h, cy - 0.5 * side_h))))
    left = int(round(max(0.0, min(w_img - side_w, cx - 0.5 * side_w))))
    bottom = min(h_img, max(top + 1, int(round(top + side_h))))
    right = min(w_img, max(left + 1, int(round(left + side_w))))

    crop = img[top:bottom, left:right]
    roi = cv2.resize(crop, (int(out_size), int(out_size)), interpolation=cv2.INTER_LINEAR)
    roi = roi.astype(np.float32) / 255.0

    morph = np.zeros(MORPH_DIM, dtype=np.float32)
    if clean_mask.any():
        ys_c, xs_c = np.where(clean_mask)
        bh = float(ys_c.max() - ys_c.min() + 1)
        bw = float(xs_c.max() - xs_c.min() + 1)
        aspect_ratio = min(bh / max(bw, 1.0), 3.0) / 3.0

        contours, _ = cv2.findContours(
            clean_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area_c = float(cv2.contourArea(largest))
            hull = cv2.convexHull(largest)
            hull_area = float(cv2.contourArea(hull))
            perim = float(cv2.arcLength(largest, True))
            solidity = float(np.clip(area_c / max(hull_area, 1.0), 0.0, 1.0))
            circularity = float(np.clip(4.0 * np.pi * area_c / max(perim * perim, 1.0), 0.0, 1.0))
        else:
            solidity = 0.0
            circularity = 0.0

        img_small = cv2.resize(img, (mw, mh), interpolation=cv2.INTER_AREA)
        luma = img_small.mean(axis=-1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        dilated = cv2.dilate(clean_mask.astype(np.uint8), kernel) > 0
        ring = dilated & (~clean_mask)
        if ring.any():
            border_contrast = float(
                np.clip((luma[ring].mean() - luma[clean_mask].mean()) / 255.0, -1.0, 1.0)
            )
        else:
            border_contrast = 0.0

        morph[0] = 1.0
        morph[1] = float(np.log1p(lesion_area * 100.0) / 5.0)
        morph[2] = float(np.clip(peak_prob, 0.0, 1.0))
        morph[3] = float(np.clip(prob[clean_mask].mean(), 0.0, 1.0))
        morph[4] = float(aspect_ratio)
        morph[5] = solidity
        morph[6] = circularity
        morph[7] = border_contrast

    return roi, morph


def overlay(image, mask, color=(230, 57, 70), alpha=0.35):
    """Draw the mask on the image: a transparent fill plus a solid outline. Returns RGB uint8."""
    out = _to_rgb_uint8(image).copy()
    m = np.asarray(mask, dtype=bool)
    if m.ndim == 3 and m.shape[-1] == 1:
        m = m[..., 0]
    if m.shape != out.shape[:2]:
        raise ValueError(f"Mask shape {m.shape} does not match image spatial shape {out.shape[:2]}.")
    out[m] = (out[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thickness = max(1, round(max(out.shape[:2]) / 250))
    cv2.drawContours(out, contours, -1, color, thickness)
    return out


def overlay_heatmap(image, heatmap, alpha=0.40):
    """Blend a [0, 1] heatmap onto an image using a JET colormap. Returns RGB uint8."""
    base = _to_rgb_uint8(image)
    h, w = base.shape[:2]
    hm = np.asarray(heatmap, dtype=np.float32)
    hm = np.clip(hm, 0.0, 1.0)
    hm_resized = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)
    hm_uint8 = np.round(hm_resized * 255.0).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = base.astype(np.float32) * (1.0 - alpha) + colored_rgb.astype(np.float32) * alpha
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def disagreement_note(
    label,
    lesion_area,
    confidence=1.0,
    *,
    probabilities=None,
    peak_mask_prob=0.0,
    min_confidence=MIN_CONFIDENCE,
    min_confidence_by_class=None,
    min_lesion_area=MIN_LESION_AREA,
    min_peak_mask_prob=MIN_PEAK_MASK_PROB,
    benign_malignant_review_threshold=BENIGN_MALIGNANT_REVIEW_THRESHOLD,
):
    """When the system is unsure, say so honestly instead of hiding it: that case needs a human.

    Reasons to ask for review:
      1. The classifier itself is unsure (top probability below min_confidence for the predicted class).
      2. Classified as benign while P(malignant) exceeds benign_malignant_review_threshold.
      3. The two models, trained separately, disagree about whether there is a lesion.
    Returns None when none apply.
    """
    effective_min_conf = (
        float(min_confidence_by_class.get(label, min_confidence))
        if min_confidence_by_class
        else float(min_confidence)
    )
    if confidence < effective_min_conf:
        return f"Low confidence ({confidence:.0%}): the classifier is unsure. Needs review."
    if probabilities is not None and label == "benign":
        mal_prob = float(probabilities.get("malignant", 0.0))
        if mal_prob >= benign_malignant_review_threshold:
            return (
                f"Borderline malignancy risk ({mal_prob:.0%} malignant probability): needs review."
            )
    found_lesion = (lesion_area >= min_lesion_area) or (
        label == "normal" and peak_mask_prob >= min_peak_mask_prob
    )
    if label == "normal" and found_lesion:
        return "Models disagree: classified as normal, but the segmenter marked a region. Needs review."
    if label != "normal" and lesion_area < min_lesion_area:
        return "Models disagree: classified as a lesion, but the segmenter could not locate it. Needs review."
    return None
