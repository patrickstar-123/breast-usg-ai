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
import tensorflow as tf

from src.data_loader import CLASSES, load_busi_dataset
from src.predictor import CLASSIFIER_PATH, MASK_THRESHOLD, SEGMENTER_PATH, disagreement_note, overlay

OUT_DIR = os.path.join("outputs", "pipeline")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    _, X_test, _, M_test, _, y_test = load_busi_dataset()  # the same 156 test images as both trainings

    classifier = tf.keras.models.load_model(CLASSIFIER_PATH, compile=False)
    segmenter = tf.keras.models.load_model(SEGMENTER_PATH, compile=False)
    probs = classifier.predict(X_test, batch_size=16, verbose=0)
    masks = segmenter.predict(X_test, batch_size=8, verbose=0)[..., 0] > MASK_THRESHOLD

    pred = probs.argmax(axis=1)
    lesion_area = masks.reshape(len(masks), -1).mean(axis=1)
    confidence = probs.max(axis=1)
    flagged = np.array([
        disagreement_note(CLASSES[p], a, c) is not None for p, a, c in zip(pred, lesion_area, confidence)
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
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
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
        fig.savefig(os.path.join(OUT_DIR, "missed_cases.png"), dpi=100)
        plt.close(fig)

    m = metrics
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
