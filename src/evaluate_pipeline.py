"""Evaluate the WHOLE system (classifier + segmenter + "needs review" rule) on the test set.

Run from the project root, after both models are trained:
    python -m src.evaluate_pipeline

The question it answers: the classifier alone sends some cancers home as "normal".
How many of those does the segmenter catch, by disagreeing and triggering "needs review"?
And what does that safety net cost in false alarms on truly normal images?

Writes outputs/pipeline/metrics.json and outputs/pipeline/missed_cases.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.calibration import apply_temperature, default_calibration_path, load_calibration
from src.data_loader import CLASSES, load_busi_splits
from src.model_io import load_keras_model
from src.predictor import (
    BENIGN_MALIGNANT_REVIEW_THRESHOLD,
    CLASSIFIER_PATH,
    MASK_THRESHOLD,
    MIN_CONFIDENCE,
    MIN_LESION_AREA,
    MIN_PEAK_MASK_PROB,
    SEGMENTER_PATH,
    disagreement_note,
    overlay,
)

OUT_DIR = os.path.join("outputs", "pipeline")


def evaluate_system(
    X_test,
    M_test,
    y_test,
    classifier,
    segmenter,
    out_dir=OUT_DIR,
    temperature=1.0,
    review_thresholds=None,
):
    """Run whole-system evaluation, write metrics.json & missed_cases.png, and return metrics."""
    os.makedirs(out_dir, exist_ok=True)
    raw_probs = classifier.predict(X_test, batch_size=16, verbose=0)
    probs = apply_temperature(raw_probs, temperature=temperature)
    mask_probs = segmenter.predict(X_test, batch_size=8, verbose=0)[..., 0]
    masks = mask_probs > MASK_THRESHOLD

    thresholds = review_thresholds or {}
    min_conf = float(thresholds.get("min_confidence", MIN_CONFIDENCE))
    min_area = float(thresholds.get("min_lesion_area", MIN_LESION_AREA))
    min_peak = float(thresholds.get("min_peak_mask_prob", MIN_PEAK_MASK_PROB))
    bm_thresh = float(
        thresholds.get("benign_malignant_review_threshold", BENIGN_MALIGNANT_REVIEW_THRESHOLD)
    )

    pred = probs.argmax(axis=1)
    lesion_area = masks.reshape(len(masks), -1).mean(axis=1)
    peak_mask_prob = mask_probs.reshape(len(mask_probs), -1).max(axis=1)
    confidence = probs.max(axis=1)
    flagged = np.array([
        disagreement_note(
            CLASSES[p],
            a,
            c,
            probabilities={cls: float(prob) for cls, prob in zip(CLASSES, row)},
            peak_mask_prob=float(pk),
            min_confidence=min_conf,
            min_lesion_area=min_area,
            min_peak_mask_prob=min_peak,
            benign_malignant_review_threshold=bm_thresh,
        )
        is not None
        for p, a, c, pk, row in zip(pred, lesion_area, confidence, peak_mask_prob, probs)
    ])
    # Wrong answers the system gave WITHOUT asking for review: the dangerous ones
    wrong_unflagged = (pred != y_test) & ~flagged

    normal, benign, malignant = (CLASSES.index(c) for c in ("normal", "benign", "malignant"))
    is_lesion = y_test != normal
    called_normal = pred == normal

    # Lesions the classifier sent home, split into "rescued by the flag" and "truly missed"
    sent_home = is_lesion & called_normal
    rescued = sent_home & flagged
    missed = sent_home & ~flagged

    metrics = {
        "test_images": int(len(y_test)),
        "classifier_accuracy": float((pred == y_test).mean()),
        "malignant_called_normal": int(((y_test == malignant) & called_normal).sum()),
        "malignant_called_normal_but_flagged": int(((y_test == malignant) & called_normal & flagged).sum()),
        "lesions_called_normal": int(sent_home.sum()),
        "lesions_called_normal_but_flagged": int(rescued.sum()),
        "lesions_missed_by_whole_system": int(missed.sum()),
        "malignant_missed_by_whole_system": int((missed & (y_test == malignant)).sum()),
        # The price of the safety net
        "normal_images_flagged": int((flagged & (y_test == normal)).sum()),
        "normal_images": int((y_test == normal).sum()),
        "all_images_flagged_for_review": int(flagged.sum()),
        # Of the classifier's wrong answers, how many were confidently wrong (no review asked)?
        "classifier_wrong": int((pred != y_test).sum()),
        "classifier_wrong_without_review": int(wrong_unflagged.sum()),
        "malignant_called_benign_without_review": int(
            ((y_test == malignant) & (pred == benign) & ~flagged).sum()
        ),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Picture every lesion the classifier called normal: was it rescued or missed?
    cases = np.where(sent_home)[0]
    if len(cases):
        fig, axes = plt.subplots(len(cases), 2, figsize=(6.5, 3.2 * len(cases)))
        axes = np.atleast_2d(axes)
        for row, i in enumerate(cases):
            status = "RESCUED (needs review)" if flagged[i] else "MISSED"
            axes[row, 0].imshow(overlay(X_test[i], M_test[i, ..., 0], color=(31, 157, 85)))
            axes[row, 0].set_title(f"{CLASSES[y_test[i]]}: doctor's mask")
            axes[row, 1].imshow(overlay(X_test[i], masks[i]))
            axes[row, 1].set_title(f"called normal → {status}")
            for ax in axes[row]:
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "missed_cases.png"), dpi=100)
        plt.close(fig)

    return metrics


def main():
    classifier = load_keras_model(CLASSIFIER_PATH)
    segmenter = load_keras_model(SEGMENTER_PATH)
    cal = load_calibration(default_calibration_path(CLASSIFIER_PATH))

    splits = load_busi_splits()
    X_test, M_test, y_test = splits["test"]  # the same 156 test images as both trainings

    m = evaluate_system(
        X_test,
        M_test,
        y_test,
        classifier,
        segmenter,
        out_dir=OUT_DIR,
        temperature=cal.get("temperature", 1.0),
        review_thresholds=cal,
    )
    print("\n=== WHOLE SYSTEM ON THE TEST SET ===")
    print(f"Classifier alone: {m['malignant_called_normal']} malignant called normal")
    print(f"  of which the segmenter flagged for review: {m['malignant_called_normal_but_flagged']}")
    print(f"All lesions called normal: {m['lesions_called_normal']} | rescued by the flag: "
          f"{m['lesions_called_normal_but_flagged']} | missed by the whole system: {m['lesions_missed_by_whole_system']}")
    print(f"Cost: {m['normal_images_flagged']} of {m['normal_images']} normal images flagged for review; "
          f"{m['all_images_flagged_for_review']} of {m['test_images']} images flagged in total")
    print(f"Classifier wrong on {m['classifier_wrong']} images; wrong WITHOUT asking for review: "
          f"{m['classifier_wrong_without_review']} (malignant called benign unflagged: "
          f"{m['malignant_called_benign_without_review']})")
    print(f"Report files: {OUT_DIR}/")


if __name__ == "__main__":
    main()
