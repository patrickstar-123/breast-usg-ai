"""Tests for the BUSI pipeline. Run from the project root:
    python -m pytest -v

Tests that need the real dataset or the trained .keras files are skipped automatically
when those are missing, so the suite also runs on a fresh clone.
"""
import json
import os

import cv2
import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from src.calibration import (
    apply_temperature,
    fit_temperature,
    load_calibration,
    save_calibration,
    tune_review_thresholds,
)
from src.data_loader import (
    CLASSES,
    IMG_SIZE,
    compute_dhash,
    group_near_duplicates,
    load_busbra_extra,
    load_busi_dataset,
    load_busi_splits,
    load_busuclm_extra,
    load_combined_mask,
)
from src.evaluate_pipeline import evaluate_system
from src.image_utils import MORPH_DIM, extract_lesion_roi_and_morph, preprocess_full_clahe
from src.model_io import load_keras_model, record_model_checksum
from src.predictor import (
    BusiPredictor,
    compute_gradcam,
    disagreement_note,
    filter_small_components,
    overlay,
    overlay_heatmap,
    preprocess,
)
from src.train_classifier import FINE_TUNE_FROM_LAYER, build_classifier, unfreeze_from_block
from src.train_segmenter import (
    UNET_FINE_TUNE_FROM_LAYER,
    bce_dice_loss,
    build_unet,
    dice_coef,
    iou_coef,
    random_artifact_occlusion,
    unfreeze_unet_encoder,
)

HAS_DATASET = all(os.path.isdir(os.path.join("dataset", c)) for c in CLASSES)
HAS_MODELS = all(
    os.path.exists(os.path.join("saved_models", f))
    for f in ("busi_classifier.keras", "busi_segmenter.keras")
)
HAS_ONNX_MODELS = all(
    os.path.exists(os.path.join("onnx_models", f))
    for f in ("busi_classifier.onnx", "busi_segmenter.onnx")
)

ONES = tf.ones((1, 4, 4, 1))                                                     # 16 lesion pixels
ZEROS = tf.zeros((1, 4, 4, 1))                                                   # 0 lesion pixels
TOP_HALF = tf.concat([tf.ones((1, 2, 4, 1)), tf.zeros((1, 2, 4, 1))], axis=1)   # 8 lesion pixels


def _make_synthetic_busi(root):
    """Create a tiny 30-image synthetic BUSI directory (including multi-mask and [1] filename)."""
    for cls in CLASSES:
        os.makedirs(os.path.join(root, cls), exist_ok=True)
    for i in range(10):
        for cls_idx, cls in enumerate(CLASSES):
            stem = "benign [1]" if (cls == "benign" and i == 0) else f"{cls} ({i})"
            img = np.full((64, 80, 3), 20 * i + cls_idx * 5, dtype=np.uint8)
            cv2.imwrite(os.path.join(root, cls, f"{stem}.png"), img)
            if cls != "normal":
                m1 = np.zeros((64, 80), dtype=np.uint8)
                m1[10:25, 10:25] = 255
                cv2.imwrite(os.path.join(root, cls, f"{stem}_mask.png"), m1)
                if i == 0:
                    m2 = np.zeros((64, 80), dtype=np.uint8)
                    m2[30:45, 30:45] = 255
                    cv2.imwrite(os.path.join(root, cls, f"{stem}_mask_1.png"), m2)


# ---------------------------------------------------------------------------
# Metrics: known answers worked out by hand
# ---------------------------------------------------------------------------
def test_dice_known_values():
    assert float(dice_coef(ONES, ONES)) == pytest.approx(1.0)
    assert float(dice_coef(ONES, ZEROS)) == pytest.approx(1 / 17)           # only smooth keeps it above 0
    assert float(dice_coef(ONES, TOP_HALF)) == pytest.approx(17 / 25)       # (2*8+1) / (16+8+1)


def test_iou_known_values():
    assert float(iou_coef(ONES, ONES)) == pytest.approx(1.0)
    assert float(iou_coef(ONES, TOP_HALF)) == pytest.approx(9 / 17)         # (8+1) / (16+8-8+1)


def test_iou_is_never_above_dice():
    for pred in (ONES, ZEROS, TOP_HALF):
        assert float(iou_coef(ONES, pred)) <= float(dice_coef(ONES, pred)) + 1e-6


# ---------------------------------------------------------------------------
# Models: right shapes, valid outputs
# ---------------------------------------------------------------------------
def test_unet_keeps_image_size():
    model = build_unet(base_filters=4, pretrained=False)
    out = model(np.zeros((2, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), training=False).numpy()
    assert out.shape == (2, IMG_SIZE, IMG_SIZE, 1)
    assert out.min() >= 0 and out.max() <= 1  # sigmoid probabilities


def test_classifier_outputs_probabilities():
    model, _ = build_classifier(pretrained=False)  # no download needed for a shape test
    imgs = np.zeros((2, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    masks = np.zeros((2, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
    out = model([imgs, masks], training=False).numpy()
    assert out.shape == (2, len(CLASSES))
    np.testing.assert_allclose(out.sum(axis=1), 1.0, rtol=1e-5)  # softmax rows sum to 1


# ---------------------------------------------------------------------------
# Data loader: deterministic splits, manifests, multi-mask, corrupt file guards
# ---------------------------------------------------------------------------
def test_load_busi_splits_manifests_and_multimask(tmp_path):
    ds_dir = tmp_path / "dataset"
    splits_dir = tmp_path / "splits"
    _make_synthetic_busi(str(ds_dir))

    s1 = load_busi_splits(dataset_dir=str(ds_dir), splits_dir=str(splits_dir))
    for name in ("train", "val", "test"):
        assert (splits_dir / f"{name}.txt").exists()

    s2 = load_busi_splits(dataset_dir=str(ds_dir), splits_dir=str(splits_dir))
    for name in ("train", "val", "test"):
        for arr_a, arr_b in zip(s1[name], s2[name]):
            np.testing.assert_array_equal(arr_a, arr_b)

    total = sum(len(s1[name][0]) for name in ("train", "val", "test"))
    assert total == 30

    merged = load_combined_mask(str(ds_dir / "benign" / "benign [1].png"), target_hw=(IMG_SIZE, IMG_SIZE))
    assert set(np.unique(merged)) <= {0.0, 1.0}
    assert merged[int(15 * IMG_SIZE / 64), int(15 * IMG_SIZE / 80)] == 1.0
    assert merged[int(35 * IMG_SIZE / 64), int(35 * IMG_SIZE / 80)] == 1.0


def test_load_busi_splits_rejects_overlapping_manifests(tmp_path):
    ds_dir = tmp_path / "dataset"
    splits_dir = tmp_path / "splits"
    _make_synthetic_busi(str(ds_dir))
    load_busi_splits(dataset_dir=str(ds_dir), splits_dir=str(splits_dir))

    first_val = (splits_dir / "val.txt").read_text(encoding="utf-8").splitlines()[0]
    with open(splits_dir / "test.txt", "a", encoding="utf-8") as f:
        f.write(first_val + "\n")

    with pytest.raises(ValueError, match="overlap"):
        load_busi_splits(dataset_dir=str(ds_dir), splits_dir=str(splits_dir))


def test_load_busi_dataset_and_corrupt_file_guards(tmp_path):
    ds_dir = tmp_path / "dataset"
    _make_synthetic_busi(str(ds_dir))

    X_tr, X_va, M_tr, M_va, y_tr, y_va = load_busi_dataset(dataset_dir=str(ds_dir))
    assert len(X_tr) + len(X_va) == 30
    assert set(np.unique(M_tr)) <= {0.0, 1.0}

    bad_img = ds_dir / "normal" / "corrupt.png"
    bad_img.write_bytes(b"")
    with pytest.raises(ValueError, match="corrupt.png"):
        load_busi_splits(dataset_dir=str(ds_dir), splits_dir=None)
    bad_img.unlink()

    bad_mask = ds_dir / "normal" / "normal (0)_mask.png"
    bad_mask.write_bytes(b"")
    with pytest.raises(ValueError, match="normal \\(0\\)_mask\\.png"):
        load_combined_mask(str(ds_dir / "normal" / "normal (0).png"))


# ---------------------------------------------------------------------------
# Predictor: preprocessing, overlay, checksum loading, end-to-end plumbing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape,dtype", [
    ((300, 410), np.uint8),        # grayscale, odd size
    ((300, 410, 1), np.uint8),     # single-channel 3D
    ((300, 410, 3), np.uint8),     # RGB
    ((300, 410, 4), np.uint8),     # RGBA (PNG with transparency)
    ((300, 410, 3), np.float32),   # already 0..1
])
def test_preprocess_matches_training_format(shape, dtype):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, shape).astype(dtype)
    if dtype == np.float32:
        img /= 255.0
    x = preprocess(img)
    assert x.shape == (IMG_SIZE, IMG_SIZE, 3)
    assert x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_preprocess_dtype_ranges_and_validation():
    f255 = np.full((64, 64, 3), 128.0, dtype=np.float32)
    assert abs(float(preprocess(f255).mean()) - (128.0 / 255.0)) < 0.01

    u16 = np.full((64, 64), 32768, dtype=np.uint16)
    assert abs(float(preprocess(u16).mean()) - 0.5) < 0.01

    for bad in (
        np.zeros((10, 10, 2), dtype=np.uint8),
        np.array([[[np.nan]]], dtype=np.float32),
        np.full((10, 10, 3), -0.1, dtype=np.float32),
        np.full((10, 10, 3), 300.0, dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            preprocess(bad)


def test_preprocess_matches_data_loader_numerically(tmp_path):
    from src.data_loader import _load_entries

    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, (180, 220, 3), dtype=np.uint8)
    png_path = tmp_path / "sample.png"
    cv2.imwrite(str(png_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    x_loaded, _, _ = _load_entries([("benign/sample.png", str(png_path), 1)])
    from_loader = x_loaded[0]

    with Image.open(png_path) as pim:
        from_preprocess = preprocess(np.array(pim.convert("RGB")))

    np.testing.assert_allclose(from_loader, from_preprocess, atol=1e-6)


def test_overlay_keeps_size_and_marks_pixels():
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    mask = np.zeros((100, 120), dtype=bool)
    mask[30:60, 40:80] = True
    out = overlay(img, mask)
    assert out.shape == img.shape
    assert out[45, 60].sum() > 0          # inside the mask is coloured
    assert out[5, 5].sum() == 0           # far outside stays untouched


def test_overlay_edge_cases():
    tiny = np.zeros((1, 1, 1), dtype=np.uint8)
    out = overlay(tiny, np.array([[True]]))
    assert out.shape == (1, 1, 3)

    with pytest.raises(ValueError):
        overlay(np.zeros((10, 10, 3), dtype=np.uint8), np.zeros((8, 8), dtype=bool))


def test_model_io_checksum_roundtrip_and_mismatch(tmp_path):
    seg_path = tmp_path / "seg.keras"
    checksums_path = tmp_path / "checksums.json"
    build_unet(base_filters=4, pretrained=False).save(seg_path)

    digest = record_model_checksum(str(seg_path), checksums_path=str(checksums_path))
    assert len(digest) == 64
    loaded = load_keras_model(str(seg_path), checksums_path=str(checksums_path))
    assert loaded is not None

    checksums_path.write_text(json.dumps({"seg.keras": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_keras_model(str(seg_path), checksums_path=str(checksums_path))


def test_predictor_end_to_end_with_tiny_models(tmp_path):
    """Untrained tiny models: checks the plumbing, not the accuracy."""
    cls_path, seg_path = tmp_path / "cls.keras", tmp_path / "seg.keras"
    build_classifier(pretrained=False)[0].save(cls_path)
    build_unet(base_filters=4, pretrained=False).save(seg_path)

    predictor = BusiPredictor(str(cls_path), str(seg_path))
    image = np.random.default_rng(1).integers(0, 256, (333, 444), dtype=np.uint8)
    result = predictor.predict(image)

    assert result["label"] in CLASSES
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert result["mask"].shape == (333, 444)   # mask comes back at the uploaded size
    assert 0 <= result["lesion_area_pct"] <= 100


def test_review_rules():
    assert disagreement_note("malignant", 0.10, 0.90) is None              # confident + lesion found: agree
    assert disagreement_note("normal", 0.0, 0.95) is None                  # confident normal, nothing found
    assert "Low confidence" in disagreement_note("benign", 0.10, 0.45)      # unsure classifier -> review
    assert "disagree" in disagreement_note("normal", 0.10, 0.90)           # normal but segmenter found a lesion
    assert "disagree" in disagreement_note("malignant", 0.0, 0.90)         # lesion but segmenter found nothing


def test_predictor_explains_missing_model_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train it first"):
        BusiPredictor(str(tmp_path / "nope.keras"), str(tmp_path / "nope2.keras"))


def test_evaluate_system_outputs_metrics_and_missed_cases(tmp_path):
    class DummyModel:
        def __init__(self, out):
            self._out = out

        def predict(self, x, batch_size=16, verbose=0):
            return self._out

    # 4 cases: [malignant rescued, malignant missed, normal ok, benign ok]
    X = np.zeros((4, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    M = np.zeros((4, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
    M[0, 50:100, 50:100, 0] = 1.0
    M[1, 50:100, 50:100, 0] = 1.0
    M[3, 50:100, 50:100, 0] = 1.0
    y = np.array([2, 2, 0, 1], dtype=np.int32)

    probs = np.array([
        [0.85, 0.10, 0.05],  # malignant called normal (conf 0.85) -> rescued by mask
        [0.85, 0.10, 0.05],  # malignant called normal (conf 0.85) -> missed (empty mask)
        [0.90, 0.05, 0.05],  # normal called normal -> ok
        [0.05, 0.90, 0.05],  # benign called benign -> ok
    ], dtype=np.float32)
    seg_out = np.zeros((4, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
    seg_out[0, 50:100, 50:100, 0] = 0.9
    seg_out[3, 50:100, 50:100, 0] = 0.9

    metrics = evaluate_system(X, M, y, DummyModel(probs), DummyModel(seg_out), out_dir=str(tmp_path))
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "missed_cases.png").exists()
    assert metrics["malignant_called_normal"] == 2
    assert metrics["malignant_called_normal_but_flagged"] == 1
    assert metrics["malignant_missed_by_whole_system"] == 1
    assert metrics["normal_images_flagged"] == 0


def test_calibration_temperature_scaling_and_roundtrip(tmp_path):
    # Overconfident wrong predictions should be softened (T > 1) by fit_temperature
    val_probs = np.array([
        [0.95, 0.03, 0.02],
        [0.02, 0.95, 0.03],
        [0.90, 0.08, 0.02],  # wrong if true=1 -> high NLL when overconfident
        [0.02, 0.03, 0.95],
    ], dtype=np.float32)
    y_val = np.array([0, 1, 1, 2], dtype=np.int32)

    cal = fit_temperature(val_probs, y_val)
    assert cal["temperature"] > 1.0
    assert cal["val_nll_after"] <= cal["val_nll_before"]

    scaled = apply_temperature(val_probs, cal["temperature"])
    np.testing.assert_allclose(scaled.sum(axis=1), 1.0, atol=1e-5)

    cal_path = tmp_path / "calibration.json"
    save_calibration(cal, str(cal_path))
    loaded = load_calibration(str(cal_path))
    assert loaded["calibrated"] is True
    assert loaded["temperature"] == pytest.approx(cal["temperature"])


def test_tune_review_thresholds_on_validation():
    val_probs = np.array([
        [0.05, 0.70, 0.25],  # true malignant called benign (P(mal)=0.25)
        [0.90, 0.05, 0.05],  # true normal
    ], dtype=np.float32)
    val_masks = np.zeros((2, 16, 16, 1), dtype=np.float32)
    val_masks[0, 2:6, 2:6, 0] = 0.9
    y_val = np.array([2, 0], dtype=np.int32)

    tuned = tune_review_thresholds(val_probs, val_masks, y_val, CLASSES)
    assert tuned["val_malignant_unflagged_errors"] == 0
    assert tuned["benign_malignant_review_threshold"] <= 0.25


def test_review_rules_borderline_malignant_and_peak_prob():
    # Benign with elevated P(malignant)=0.25 -> flagged as borderline malignancy risk
    note = disagreement_note(
        "benign",
        0.10,
        0.70,
        probabilities={"normal": 0.05, "benign": 0.70, "malignant": 0.25},
    )
    assert note is not None and "Borderline malignancy" in note

    # Normal classification with tiny (<0.5%) area but high peak probability -> flagged
    note_small = disagreement_note("normal", 0.001, 0.85, peak_mask_prob=0.85)
    assert note_small is not None and "disagree" in note_small


def test_near_duplicate_grouping_keeps_duplicates_in_same_split(tmp_path):
    ds_dir = tmp_path / "dataset"
    splits_dir = tmp_path / "splits"
    for cls in CLASSES:
        os.makedirs(ds_dir / cls, exist_ok=True)

    rng = np.random.default_rng(42)
    base_pattern = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    entries = []
    for i in range(6):
        for cls in CLASSES:
            if cls == "benign" and i < 2:
                # Two identical copies in benign: must stay in the exact same split
                arr = base_pattern.copy()
            else:
                arr = rng.integers(0, 256, (64, 64), dtype=np.uint8)
            p = ds_dir / cls / f"{cls}_{i}.png"
            cv2.imwrite(str(p), arr)
            entries.append((f"{cls}/{cls}_{i}.png", str(p), CLASSES.index(cls)))

    gids = group_near_duplicates(entries)
    b0 = entries.index((f"benign/benign_0.png", str(ds_dir / "benign" / "benign_0.png"), 1))
    b1 = entries.index((f"benign/benign_1.png", str(ds_dir / "benign" / "benign_1.png"), 1))
    assert gids[b0] == gids[b1]

    load_busi_splits(dataset_dir=str(ds_dir), splits_dir=str(splits_dir), deduplicate=True)
    split_membership = {}
    for name in ("train", "val", "test"):
        for line in (splits_dir / f"{name}.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                split_membership[line.strip()] = name
    assert split_membership["benign/benign_0.png"] == split_membership["benign/benign_1.png"]


def test_unet_groupnorm_and_per_image_bce_dice_loss():
    model = build_unet(base_filters=4, pretrained=False)
    assert any(isinstance(l, tf.keras.layers.GroupNormalization) for l in model.layers)
    assert not any(isinstance(l, tf.keras.layers.BatchNormalization) for l in model.layers)

    y_true = tf.concat([ONES, ZEROS], axis=0)
    y_pred = tf.concat([TOP_HALF, ZEROS], axis=0)
    loss_val = float(bce_dice_loss(y_true, y_pred))
    assert np.isfinite(loss_val) and loss_val >= 0.0

    occluded = random_artifact_occlusion(tf.zeros((64, 64, 3), dtype=tf.float32))
    assert occluded.shape == (64, 64, 3)


def test_unet_unfreeze_keeps_bn_frozen():
    model = build_unet(base_filters=4, pretrained=False)
    start_idx = unfreeze_unet_encoder(model, UNET_FINE_TUNE_FROM_LAYER)
    encoder = model.get_layer("mobilenetv2_encoder")
    assert start_idx > 0
    for idx, layer in enumerate(encoder.layers):
        if idx < start_idx or isinstance(layer, tf.keras.layers.BatchNormalization):
            assert not layer.trainable
    assert any(
        layer.trainable and not isinstance(layer, tf.keras.layers.BatchNormalization)
        for layer in encoder.layers[start_idx:]
    )


def test_classifier_unfreeze_from_block_keeps_bn_frozen():
    _, base = build_classifier(pretrained=False)
    start_idx = unfreeze_from_block(base, FINE_TUNE_FROM_LAYER)
    assert start_idx > 0
    for idx, layer in enumerate(base.layers):
        if idx < start_idx or isinstance(layer, tf.keras.layers.BatchNormalization):
            assert not layer.trainable
    assert any(
        layer.trainable and not isinstance(layer, tf.keras.layers.BatchNormalization)
        for layer in base.layers[start_idx:]
    )


def test_gradcam_and_heatmap_overlay(tmp_path):
    cls_path, seg_path = tmp_path / "cls.keras", tmp_path / "seg.keras"
    cls_model, _ = build_classifier(pretrained=False)
    cls_model.save(cls_path)
    build_unet(base_filters=4, pretrained=False).save(seg_path)

    x = np.random.default_rng(3).random((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    m = np.zeros((1, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
    m[:, 64:160, 64:160, :] = 0.85
    cam = compute_gradcam(cls_model, x, mask_prob=m)
    assert cam.shape == (IMG_SIZE, IMG_SIZE)
    assert 0.0 <= float(cam.min()) and float(cam.max()) <= 1.0

    predictor = BusiPredictor(str(cls_path), str(seg_path))
    img = np.random.default_rng(4).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    res = predictor.predict(img, return_gradcam=True)
    assert res["gradcam"].shape == (120, 160)
    hm_img = overlay_heatmap(img, res["gradcam"])
    assert hm_img.shape == (120, 160, 3) and hm_img.dtype == np.uint8


def test_analytical_gradcam_matches_tensorflow_gradient_tape():
    cls_model, _ = build_classifier(pretrained=False)
    rng = np.random.default_rng(11)
    x = rng.random((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    m = np.zeros((1, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
    m[0, 64:192, 64:192, 0] = 0.8

    backbone_submodel = tf.keras.Model(
        cls_model.inputs[0], cls_model.get_layer("gradcam_target").output
    )
    conv_out = backbone_submodel(tf.convert_to_tensor(x), training=False).numpy()
    probs = cls_model([x, m], training=False).numpy()[0]
    class_idx = int(np.argmax(probs))

    w1, b1 = cls_model.get_layer("head_dense_1").get_weights()
    w2, _ = cls_model.get_layer("head_probs").get_weights()

    from src.onnx_predictor import compute_analytical_gradcam

    cam_tf = compute_gradcam(cls_model, x, mask_prob=m, class_idx=class_idx)
    cam_np = compute_analytical_gradcam(
        conv_out, class_idx, w1, b1, w2, probs=probs, mask_prob=m[0, ..., 0]
    )
    np.testing.assert_allclose(cam_np, cam_tf, atol=1e-4)


def test_filter_small_components_and_per_class_confidence():
    mask_prob = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    mask_prob[10:15, 10:15] = 0.95      # 25 px speckle -> should be dropped (< 120)
    mask_prob[100:120, 100:120] = 0.85  # 400 px lesion -> should be kept (>= 120)

    clean, area, peak = filter_small_components(mask_prob, threshold=0.5, min_pixels=120)
    assert clean[12, 12] == False
    assert clean[110, 110] == True
    assert area == pytest.approx(400.0 / (IMG_SIZE * IMG_SIZE), abs=1e-6)
    assert peak == pytest.approx(0.85, abs=1e-6)

    speckle_only = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    speckle_only[5:10, 5:10] = 0.95
    clean2, area2, peak2 = filter_small_components(speckle_only, threshold=0.5, min_pixels=120)
    assert not clean2.any() and area2 == 0.0 and peak2 == 0.0

    per_class = {"normal": 0.45, "benign": 0.65, "malignant": 0.55}
    assert disagreement_note("normal", 0.0, 0.50, min_confidence_by_class=per_class) is None
    note = disagreement_note("benign", 0.05, 0.60, min_confidence_by_class=per_class)
    assert note is not None and "Low confidence" in note


def test_load_busbra_extra_filters_near_duplicates(tmp_path):
    root = tmp_path / "BUSBRA"
    (root / "Images").mkdir(parents=True)
    (root / "Masks").mkdir(parents=True)

    rng = np.random.default_rng(9)
    dup_img = rng.integers(0, 256, (80, 90, 3), dtype=np.uint8)
    uniq_img = rng.integers(0, 256, (80, 90, 3), dtype=np.uint8)
    mask = np.zeros((80, 90), dtype=np.uint8)
    mask[20:50, 20:50] = 255

    cv2.imwrite(str(root / "Images" / "bus_0001-l.png"), dup_img)
    cv2.imwrite(str(root / "Masks" / "mask_0001-l.png"), mask)
    cv2.imwrite(str(root / "Images" / "bus_0002-l.png"), uniq_img)
    cv2.imwrite(str(root / "Masks" / "mask_0002-l.png"), mask)

    csv_text = (
        "ID,Pathology\n"
        "bus_0001-l,benign\n"
        "bus_0002-l,malignant\n"
    )
    (root / "bus_data.csv").write_text(csv_text, encoding="utf-8")

    dup_gray = cv2.cvtColor(dup_img, cv2.COLOR_BGR2GRAY)
    exclude = {compute_dhash(dup_gray)}

    X, M, y = load_busbra_extra(extra_dir=str(tmp_path), exclude_hashes=exclude, max_hamming=6)
    assert len(X) == 1
    assert X.shape == (1, IMG_SIZE, IMG_SIZE, 3)
    assert M.shape == (1, IMG_SIZE, IMG_SIZE, 1)
    assert y.tolist() == [CLASSES.index("malignant")]


def test_extract_lesion_roi_and_morph():
    rng = np.random.default_rng(12)
    full = preprocess_full_clahe(rng.integers(30, 180, (360, 480, 3), dtype=np.uint8))

    # Empty mask fallback -> center crop + zero morphology
    empty_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    roi_e, morph_e = extract_lesion_roi_and_morph(full, empty_mask)
    assert roi_e.shape == (IMG_SIZE, IMG_SIZE, 3) and roi_e.dtype == np.float32
    assert 0.0 <= float(roi_e.min()) and float(roi_e.max()) <= 1.0
    assert morph_e.shape == (MORPH_DIM,) and np.all(morph_e == 0.0)

    # Lesion zoom + exact H-flip morphology symmetry
    les_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    les_mask[80:140, 100:150] = 0.92
    roi_l, morph_l = extract_lesion_roi_and_morph(full, les_mask)
    roi_f, morph_f = extract_lesion_roi_and_morph(full[:, ::-1, :], les_mask[:, ::-1])
    assert roi_l.shape == (IMG_SIZE, IMG_SIZE, 3) and roi_f.shape == (IMG_SIZE, IMG_SIZE, 3)
    assert morph_l[0] == 1.0 and morph_l[1] > 0.0 and morph_l[4] > 0.0
    np.testing.assert_allclose(morph_l, morph_f, atol=1e-5)


def test_load_busuclm_extra_rgb_masks_and_dhash(tmp_path):
    root = tmp_path / "bus_uclm"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir(parents=True)

    rng = np.random.default_rng(21)
    dup_img = rng.integers(0, 256, (100, 120, 3), dtype=np.uint8)
    norm_img = rng.integers(0, 256, (100, 120, 3), dtype=np.uint8)
    ben_img = rng.integers(0, 256, (100, 120, 3), dtype=np.uint8)
    mal_img = rng.integers(0, 256, (100, 120, 3), dtype=np.uint8)

    m_norm = np.zeros((100, 120, 3), dtype=np.uint8)
    m_ben = np.zeros((100, 120, 3), dtype=np.uint8)
    m_ben[25:65, 30:70, 1] = 255   # Green channel in BGR -> benign
    m_mal = np.zeros((100, 120, 3), dtype=np.uint8)
    m_mal[25:65, 30:70, 2] = 255   # Red channel in BGR -> malignant

    cv2.imwrite(str(root / "images" / "case_dup.png"), dup_img)
    cv2.imwrite(str(root / "masks" / "case_dup.png"), m_ben)
    cv2.imwrite(str(root / "images" / "case_norm.png"), norm_img)
    cv2.imwrite(str(root / "masks" / "case_norm.png"), m_norm)
    cv2.imwrite(str(root / "images" / "case_ben.png"), ben_img)
    cv2.imwrite(str(root / "masks" / "case_ben.png"), m_ben)
    cv2.imwrite(str(root / "images" / "case_mal.png"), mal_img)
    cv2.imwrite(str(root / "masks" / "case_mal.png"), m_mal)

    exclude = {compute_dhash(cv2.cvtColor(dup_img, cv2.COLOR_BGR2GRAY))}
    X, M, y = load_busuclm_extra(extra_dir=str(tmp_path), exclude_hashes=exclude, max_hamming=6)
    assert len(X) == 3
    assert M.shape == (3, IMG_SIZE, IMG_SIZE, 1)
    assert y.tolist() == [
        CLASSES.index("benign"),
        CLASSES.index("malignant"),
        CLASSES.index("normal"),
    ]
    assert M[2].sum() == 0.0 and M[0].sum() > 0.0 and M[1].sum() > 0.0


def test_fastapi_health_predict_auth_and_errors():
    import io
    from fastapi.testclient import TestClient
    import api.server as srv

    class StubPredictor:
        is_calibrated = True
        gradcam_available = True

        def predict(self, image, return_gradcam=False):
            h, w = image.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            mask[10:20, 10:20] = True
            out = {
                "label": "malignant",
                "confidence": 0.88,
                "probabilities": {"normal": 0.04, "benign": 0.08, "malignant": 0.88},
                "mask": mask,
                "lesion_area_pct": float(mask.mean() * 100),
                "note": None,
                "calibrated": True,
                "temperature": 1.5,
            }
            if return_gradcam:
                out["gradcam"] = np.full((h, w), 0.5, dtype=np.float32)
            return out

    old_pred = getattr(srv.app.state, "predictor", None)
    old_key = os.environ.get("BUSI_API_KEY")
    try:
        os.environ.pop("BUSI_API_KEY", None)
        client = TestClient(srv.app)
        srv.app.state.predictor = StubPredictor()

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["models_loaded"] is True

        buf = io.BytesIO()
        Image.new("RGB", (60, 40), color=(80, 90, 100)).save(buf, format="PNG")
        r_pred = client.post(
            "/predict",
            files={"file": ("scan.png", buf.getvalue(), "image/png")},
            data={"return_gradcam": "true"},
        )
        assert r_pred.status_code == 200
        body = r_pred.json()
        assert body["label"] == "malignant"
        assert body["gradcam_png_b64"] is not None

        r_bad = client.post(
            "/predict",
            files={"file": ("bad.png", b"not-a-png", "image/png")},
        )
        assert r_bad.status_code == 400

        os.environ["BUSI_API_KEY"] = "secret-key"
        assert client.post(
            "/predict", files={"file": ("scan.png", buf.getvalue(), "image/png")}
        ).status_code == 401
        assert client.post(
            "/predict",
            files={"file": ("scan.png", buf.getvalue(), "image/png")},
            headers={"X-API-Key": "secret-key"},
        ).status_code == 200
    finally:
        srv.app.state.predictor = old_pred
        if old_key is None:
            os.environ.pop("BUSI_API_KEY", None)
        else:
            os.environ["BUSI_API_KEY"] = old_key


def test_remote_api_client_roundtrip():
    import types
    from fastapi.testclient import TestClient
    import api.server as srv
    import src.api_client as ac

    class StubPredictor:
        is_calibrated = True
        gradcam_available = True

        def predict(self, image, return_gradcam=False):
            h, w = image.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            mask[5:15, 5:15] = True
            return {
                "label": "benign",
                "confidence": 0.77,
                "probabilities": {"normal": 0.10, "benign": 0.77, "malignant": 0.13},
                "mask": mask,
                "lesion_area_pct": float(mask.mean() * 100),
                "note": None,
                "calibrated": True,
                "temperature": 1.2,
                "gradcam": np.full((h, w), 0.4, dtype=np.float32) if return_gradcam else None,
            }

    old_pred = getattr(srv.app.state, "predictor", None)
    old_post = ac.requests.post
    try:
        client = TestClient(srv.app)
        srv.app.state.predictor = StubPredictor()

        def fake_post(url, files=None, data=None, headers=None, timeout=None):
            path = "/" + url.split("://", 1)[1].split("/", 1)[1]
            fname, fobj, ctype = files["file"]
            resp = client.post(path, files={"file": (fname, fobj.read(), ctype)}, data=data, headers=headers)
            return types.SimpleNamespace(status_code=resp.status_code, text=resp.text, json=resp.json)

        ac.requests.post = fake_post
        remote = ac.RemoteBusiPredictor("http://example.invalid")
        img = np.zeros((45, 70, 3), dtype=np.uint8)
        res = remote.predict(img, return_gradcam=True)
        assert res["label"] == "benign"
        assert res["mask"].shape == (45, 70) and res["mask"].dtype == bool
        assert res["gradcam"].shape == (45, 70) and res["gradcam"].dtype == np.float32
    finally:
        ac.requests.post = old_post
        srv.app.state.predictor = old_pred


def test_fastapi_serves_web_ui_and_assets():
    from fastapi.testclient import TestClient
    import api.server as srv

    client = TestClient(srv.app)
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Breast Ultrasound Screening" in r_index.text

    assert client.get("/assets/styles.css").status_code == 200
    assert client.get("/assets/app.js").status_code == 200

    r_api = client.get("/api")
    assert r_api.status_code == 200
    assert r_api.json()["runtime"] == "onnxruntime"


def test_local_web_server_serves_ui_and_demo_endpoints(tmp_path):
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from src.local_web import DEFAULT_WEB_DIR, build_demo_sample_payload, make_handler

    ds_dir = tmp_path / "dataset"
    _make_synthetic_busi(str(ds_dir))
    sample = build_demo_sample_payload(str(ds_dir))
    assert sample is not None and sample["image_png_b64"]

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_handler(
            web_dir=DEFAULT_WEB_DIR,
            dataset_dir=str(ds_dir),
            cases_dir=str(tmp_path / "cases"),
        ),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            assert b"Breast Ultrasound Screening" in resp.read()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/demo-available", timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["available"] is True
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/demo-sample", timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["filename"] and payload["image_png_b64"]
    finally:
        server.shutdown()
        server.server_close()


def test_case_store_persistence_triage_and_delete(tmp_path):
    import base64
    import io
    from src.case_store import CaseStore, compute_triage

    assert compute_triage("malignant", None)["priority"] == "urgent"
    assert compute_triage("normal", "Disagree")["priority"] == "review"
    assert compute_triage("benign", None)["priority"] == "routine"
    assert compute_triage("normal", None)["priority"] == "clear"

    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color=(50, 60, 70)).save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    store = CaseStore(str(tmp_path / "saved_cases"))
    c1 = store.save_case(
        image_b64=img_b64,
        result={"label": "normal", "confidence": 0.91, "note": None, "lesion_area_pct": 0.0},
        filename="clear.png",
    )
    c2 = store.save_case(
        image_b64=img_b64,
        result={"label": "benign", "confidence": 0.84, "note": None, "lesion_area_pct": 4.2},
        filename="routine.png",
    )
    c3 = store.save_case(
        image_b64=img_b64,
        result={"label": "normal", "confidence": 0.52, "note": "Low confidence", "lesion_area_pct": 1.0},
        filename="review.png",
    )
    c4 = store.save_case(
        image_b64=img_b64,
        result={"label": "malignant", "confidence": 0.89, "note": None, "lesion_area_pct": 9.5},
        filename="urgent.png",
    )
    assert [c["id"] for c in (c1, c2, c3, c4)] == ["USG-0001", "USG-0002", "USG-0003", "USG-0004"]

    reloaded = CaseStore(str(tmp_path / "saved_cases"))
    listed = reloaded.list_cases()
    assert [c["id"] for c in listed["cases"]] == ["USG-0004", "USG-0003", "USG-0002", "USG-0001"]
    assert listed["counts"] == {"all": 4, "urgent": 1, "review": 1, "routine": 1, "clear": 1}

    loaded = reloaded.get_case("USG-0004")
    assert loaded is not None and loaded["image_png_b64"]
    assert reloaded.get_case("../etc") is None
    assert reloaded.get_case_file("USG-0004", "result.json") is None
    assert reloaded.get_case_file("USG-0004", "scan.png") is not None

    assert reloaded.delete_case("USG-0003") is True
    assert reloaded.delete_case("USG-0003") is False
    assert not (tmp_path / "saved_cases" / "USG-0003").exists()
    assert [c["id"] for c in reloaded.list_cases()["cases"]] == ["USG-0004", "USG-0002", "USG-0001"]


def test_cases_endpoints_fastapi_and_local_web(tmp_path):
    import base64
    import io
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from fastapi.testclient import TestClient
    import api.server as srv
    from src.case_store import CaseStore
    from src.local_web import DEFAULT_WEB_DIR, make_handler

    buf = io.BytesIO()
    Image.new("RGB", (20, 20), color=(90, 90, 90)).save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # FastAPI endpoints
    old_store = getattr(srv.app.state, "case_store", None)
    try:
        srv.app.state.case_store = CaseStore(str(tmp_path / "api_cases"))
        client = TestClient(srv.app)
        assert client.get("/cases").json()["counts"]["all"] == 0
        r_post = client.post(
            "/cases",
            json={
                "image_png_b64": img_b64,
                "result": {"label": "malignant", "confidence": 0.9, "lesion_area_pct": 8.0},
                "filename": "scan_a.png",
            },
        )
        assert r_post.status_code == 201
        cid = r_post.json()["id"]
        assert cid == "USG-0001"
        assert client.get(f"/cases/{cid}/scan.png").status_code == 200
        assert client.delete(f"/cases/{cid}").status_code == 200
        assert client.get(f"/cases/{cid}").status_code == 404
    finally:
        srv.app.state.case_store = old_store

    # Local stdlib server endpoints
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_handler(web_dir=DEFAULT_WEB_DIR, cases_dir=str(tmp_path / "local_cases")),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/cases",
            data=json.dumps(
                {
                    "image_png_b64": img_b64,
                    "result": {"label": "benign", "confidence": 0.8, "lesion_area_pct": 3.0},
                    "filename": "scan_b.png",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 201
            cid = json.loads(resp.read().decode("utf-8"))["id"]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/cases", timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["counts"]["routine"] == 1
        del_req = urllib.request.Request(f"http://127.0.0.1:{port}/cases/{cid}", method="DELETE")
        with urllib.request.urlopen(del_req, timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["deleted"] is True
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# Real data and real trained models (skipped when not available)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_DATASET, reason="dataset/ folder not present")
def test_data_loader_split_and_masks():
    X_train, X_val, M_train, M_val, y_train, y_val = load_busi_dataset()
    assert (len(X_train), len(X_val)) == (624, 156)
    assert X_train.shape[1:] == (IMG_SIZE, IMG_SIZE, 3) and M_train.shape[1:] == (IMG_SIZE, IMG_SIZE, 1)
    assert set(np.unique(M_train)) <= {0.0, 1.0}                       # masks are strictly 0/1
    normal = CLASSES.index("normal")
    assert M_train[y_train == normal].sum() == 0                       # normal images have no lesion
    assert all((M_train[y_train == c].reshape((y_train == c).sum(), -1).sum(1) > 0).all()
               for c in (CLASSES.index("benign"), CLASSES.index("malignant")))  # every lesion has a mask


@pytest.mark.skipif(not (HAS_DATASET and HAS_MODELS), reason="needs dataset/ and both trained models")
def test_trained_models_on_a_real_malignant_image():
    import glob

    path = sorted(p for p in glob.glob(os.path.join("dataset", "malignant", "*.png")) if "_mask" not in p)[0]
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    result = BusiPredictor().predict(image)
    assert result["label"] in CLASSES
    assert result["mask"].shape == image.shape[:2]


@pytest.mark.skipif(
    not (HAS_DATASET and HAS_ONNX_MODELS),
    reason="needs dataset/ and exported ONNX models",
)
def test_onnx_predictor_on_real_malignant_image():
    import glob
    from src.onnx_predictor import OnnxBusiPredictor

    path = sorted(
        p for p in glob.glob(os.path.join("dataset", "malignant", "*.png")) if "_mask" not in p
    )[0]
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    predictor = OnnxBusiPredictor(warmup=False)
    result = predictor.predict(image, return_gradcam=True)
    assert result["label"] in CLASSES
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert result["mask"].shape == image.shape[:2] and result["mask"].dtype == bool
    assert result["gradcam"].shape == image.shape[:2]
    assert 0.0 <= float(result["gradcam"].min()) and float(result["gradcam"].max()) <= 1.0
    assert result["calibrated"] is True
