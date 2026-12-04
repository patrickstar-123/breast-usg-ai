"""Tests for the BUSI pipeline. Run from the project root:
    python -m pytest -v

Tests that need the dataset or the trained .keras files are skipped automatically
when those are missing, so the suite also runs on a fresh clone.
"""
import os

import numpy as np
import pytest
import tensorflow as tf

from src.data_loader import CLASSES, IMG_SIZE
from src.predictor import BusiPredictor, overlay, preprocess
from src.train_classifier import build_classifier
from src.train_segmenter import build_unet, dice_coef, iou_coef

HAS_DATASET = all(os.path.isdir(os.path.join("dataset", c)) for c in CLASSES)
HAS_MODELS = all(
    os.path.exists(os.path.join("saved_models", f))
    for f in ("busi_classifier.keras", "busi_segmenter.keras")
)

ONES = tf.ones((1, 4, 4, 1))                                                     # 16 lesion pixels
ZEROS = tf.zeros((1, 4, 4, 1))                                                   # 0 lesion pixels
TOP_HALF = tf.concat([tf.ones((1, 2, 4, 1)), tf.zeros((1, 2, 4, 1))], axis=1)   # 8 lesion pixels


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
    model = build_unet(base_filters=4)
    out = model(np.zeros((2, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)).numpy()
    assert out.shape == (2, IMG_SIZE, IMG_SIZE, 1)
    assert out.min() >= 0 and out.max() <= 1  # sigmoid probabilities


def test_classifier_outputs_probabilities():
    model, _ = build_classifier(pretrained=False)  # no download needed for a shape test
    out = model(np.zeros((2, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), training=False).numpy()
    assert out.shape == (2, len(CLASSES))
    np.testing.assert_allclose(out.sum(axis=1), 1.0, rtol=1e-5)  # softmax rows sum to 1


# ---------------------------------------------------------------------------
# Predictor: preprocessing and the full image -> result path
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape,dtype", [
    ((300, 410), np.uint8),        # grayscale, odd size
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


def test_overlay_keeps_size_and_marks_pixels():
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    mask = np.zeros((100, 120), dtype=bool)
    mask[30:60, 40:80] = True
    out = overlay(img, mask)
    assert out.shape == img.shape
    assert out[45, 60].sum() > 0          # inside the mask is coloured
    assert out[5, 5].sum() == 0           # far outside stays untouched


def test_predictor_end_to_end_with_tiny_models(tmp_path):
    """Untrained tiny models: checks the plumbing, not the accuracy."""
    cls_path, seg_path = tmp_path / "cls.keras", tmp_path / "seg.keras"
    build_classifier(pretrained=False)[0].save(cls_path)
    build_unet(base_filters=4).save(seg_path)

    predictor = BusiPredictor(str(cls_path), str(seg_path))
    image = np.random.default_rng(1).integers(0, 256, (333, 444), dtype=np.uint8)
    result = predictor.predict(image)

    assert result["label"] in CLASSES
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert result["mask"].shape == (333, 444)   # mask comes back at the uploaded size
    assert 0 <= result["lesion_area_pct"] <= 100


def test_review_rules():
    from src.predictor import disagreement_note

    assert disagreement_note("malignant", 0.10, 0.90) is None              # confident + lesion found: agree
    assert disagreement_note("normal", 0.0, 0.95) is None                  # confident normal, nothing found
    assert "Low confidence" in disagreement_note("benign", 0.10, 0.45)      # unsure classifier -> review
    assert "disagree" in disagreement_note("normal", 0.10, 0.90)           # normal but segmenter found a lesion
    assert "disagree" in disagreement_note("malignant", 0.0, 0.90)         # lesion but segmenter found nothing


def test_predictor_explains_missing_model_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train it first"):
        BusiPredictor(str(tmp_path / "nope.keras"), str(tmp_path / "nope2.keras"))


# ---------------------------------------------------------------------------
# Real data and real trained models (skipped when not available)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_DATASET, reason="dataset/ folder not present")
def test_data_loader_split_and_masks():
    from src.data_loader import load_busi_dataset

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

    import cv2

    path = sorted(p for p in glob.glob(os.path.join("dataset", "malignant", "*.png")) if "_mask" not in p)[0]
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    result = BusiPredictor().predict(image)
    assert result["label"] in CLASSES
    assert result["mask"].shape == image.shape[:2]
