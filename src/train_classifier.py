"""Train the classifier: normal / benign / malignant (MobileNetV2 transfer learning).

Run from the project root:
    python -m src.train_classifier

What it produces:
    saved_models/busi_classifier.keras   the best model (lowest validation loss)
    outputs/classification/              metrics, confusion matrix, training curves

Same honest split as the segmenter:
    data_loader gives 624 "train" + 156 "val" images.
    The 156 are our TEST set: never trained on, never used to pick the best epoch.
    The 624 are split again: 85% to train, 15% to validate.

Training happens in two phases:
    1. Head only: MobileNetV2 stays frozen, only the new layers on top learn.
    2. Fine-tune: the top of MobileNetV2 is unfrozen and learns slowly (tiny learning rate),
       so it adapts from everyday photos to ultrasound images without forgetting what it knew.
"""
import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")  # save figures to files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.data_loader import CLASSES, IMG_SIZE, load_busi_dataset

SEED = 42
MODEL_PATH = os.path.join("saved_models", "busi_classifier.keras")
OUT_DIR = os.path.join("outputs", "classification")
FINE_TUNE_FROM = 100  # MobileNetV2 has ~154 layers; layers from here up get unfrozen in phase 2


def build_classifier(pretrained=True):
    """MobileNetV2 (pretrained on ImageNet) + a small new head for our 3 classes."""
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet" if pretrained else None,
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    # Augmentation: only active during training, switched off automatically at prediction time
    x = tf.keras.layers.RandomFlip("horizontal", seed=SEED)(inputs)
    x = tf.keras.layers.RandomRotation(0.05, seed=SEED)(x)
    x = tf.keras.layers.RandomZoom(0.1, seed=SEED)(x)
    # data_loader gives pixels in 0..1, but MobileNetV2 was trained on -1..1.
    # Without this line the pretrained weights see images "in the wrong colours".
    x = tf.keras.layers.Rescaling(2.0, offset=-1.0)(x)
    # training=False keeps MobileNetV2's BatchNorm statistics fixed, even when fine-tuning
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="mobilenetv2_busi"), base


def compile_model(model, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


# ---------------------------------------------------------------------------
# Evaluation and figures
# ---------------------------------------------------------------------------
def evaluate_on_test(model, X_test, y_test):
    probs = model.predict(X_test, batch_size=16, verbose=0)
    preds = probs.argmax(axis=1)
    report = classification_report(
        y_test, preds, labels=range(len(CLASSES)), target_names=CLASSES,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_test, preds, labels=range(len(CLASSES)))
    malignant, normal = CLASSES.index("malignant"), CLASSES.index("normal")
    metrics = {
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {
            c: {k: float(report[c][k]) for k in ("precision", "recall", "f1-score", "support")}
            for c in CLASSES
        },
        # The worst mistake for a screening tool: a cancer sent home as "normal"
        "malignant_called_normal": int(cm[malignant, normal]),
        "confusion_matrix": cm.tolist(),
    }
    return metrics, cm


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Test set (images never seen in training)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(histories, path):
    h = {k: sum((hist.history[k] for hist in histories), []) for k in histories[0].history}
    head_epochs = len(histories[0].history["loss"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")):
        ax.plot(h[key], label="train")
        ax.plot(h[f"val_{key}"], label="validation")
        ax.axvline(head_epochs - 0.5, color="grey", linestyle="--", label="fine-tuning starts")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train the BUSI classifier (MobileNetV2).")
    parser.add_argument("--epochs-head", type=int, default=10, help="phase 1: frozen MobileNetV2")
    parser.add_argument("--epochs-finetune", type=int, default=10, help="phase 2: top layers unfrozen")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="random weights instead of ImageNet (only for offline testing; much worse)")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    print("GPU:", tf.config.list_physical_devices("GPU") or "none, training on CPU")

    # --- data (same split as the segmenter) ---
    X_rest, X_test, _, _, y_rest, y_test = load_busi_dataset()
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.15, random_state=SEED, stratify=y_rest
    )
    del X_rest
    print(f"train {len(X_train)} | validation {len(X_val)} | test {len(X_test)} images")

    # Benign has ~2x more images than malignant or normal; weights stop the model favouring it
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights = dict(enumerate(weights))

    model, base = build_classifier(pretrained=not args.no_pretrained)

    # One checkpoint object for both phases, so it keeps the best epoch overall
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH, monitor="val_loss", mode="min", save_best_only=True, verbose=1
    )

    def early_stop():
        return tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        )

    fit_args = dict(
        x=X_train, y=y_train, validation_data=(X_val, y_val),
        batch_size=args.batch_size, class_weight=class_weights,
    )
    start = time.time()

    # --- phase 1: train the new head only ---
    compile_model(model, 1e-3)
    print("\n=== Phase 1: head only (MobileNetV2 frozen) ===")
    hist_head = model.fit(**fit_args, epochs=args.epochs_head, callbacks=[checkpoint, early_stop()])

    # --- phase 2: unfreeze the top of MobileNetV2, learn slowly ---
    base.trainable = True
    for layer in base.layers[:FINE_TUNE_FROM]:
        layer.trainable = False
    compile_model(model, 1e-5)  # must recompile after changing what is trainable
    print(f"\n=== Phase 2: fine-tuning MobileNetV2 layers {FINE_TUNE_FROM}+ ===")
    hist_ft = model.fit(**fit_args, epochs=args.epochs_finetune, callbacks=[checkpoint, early_stop()])
    minutes = (time.time() - start) / 60

    # --- test: load the saved file exactly as the web app will ---
    best = tf.keras.models.load_model(MODEL_PATH, compile=False)
    metrics, cm = evaluate_on_test(best, X_test, y_test)

    summary = {
        "model_file": MODEL_PATH,
        "pretrained": not args.no_pretrained,
        "images": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "epochs_run": {"head": len(hist_head.history["loss"]), "fine_tune": len(hist_ft.history["loss"])},
        "training_minutes": round(minutes, 1),
        "test": metrics,
        "settings": vars(args),
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    plot_confusion(cm, os.path.join(OUT_DIR, "confusion_matrix.png"))
    plot_history([hist_head, hist_ft], os.path.join(OUT_DIR, "training_curves.png"))

    print("\n=== TEST RESULTS (images never seen in training) ===")
    print(f"Accuracy {metrics['accuracy']:.3f} | macro F1 {metrics['macro_f1']:.3f}")
    for c in CLASSES:
        pc = metrics["per_class"][c]
        print(f"  {c:9s} precision {pc['precision']:.2f} | recall {pc['recall']:.2f} | n={int(pc['support'])}")
    print(f"Malignant images predicted as normal: {metrics['malignant_called_normal']}")
    print(f"Saved model: {MODEL_PATH}  |  report files: {OUT_DIR}/  |  {minutes:.1f} min")


if __name__ == "__main__":
    main()
