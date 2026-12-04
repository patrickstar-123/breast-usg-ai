"""Train the mask-guided EfficientNetV2B0 classifier (normal / benign / malignant).

Run from the project root (after training the segmenter):
    python -m src.train_classifier

What it produces:
    saved_models/busi_classifier.keras   best model (lowest validation loss)
    saved_models/calibration.json        temperature + validation-tuned review thresholds
    outputs/classification/              metrics, confusion matrix, training curves
"""
import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from src.calibration import (
    apply_temperature,
    default_calibration_path,
    fit_temperature,
    save_calibration,
    tune_review_thresholds,
)
from src.data_loader import (
    CLASSES,
    IMG_SIZE,
    SEED,
    compute_split_dhashes,
    load_busbra_extra,
    load_busi_splits,
)
from src.model_io import load_keras_model, record_model_checksum
from src.train_segmenter import (
    MODEL_PATH as SEGMENTER_PATH,
    predict_masks_tta,
    random_artifact_occlusion,
)

MODEL_PATH = os.path.join("saved_models", "busi_classifier.keras")
OUT_DIR = os.path.join("outputs", "classification")
FINE_TUNE_FROM_LAYER = "block6a_expand_conv"


def build_classifier(pretrained=True):
    """Build dual-input [image, mask] EfficientNetV2B0 classifier with mask-guided pooling."""
    image_input = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image_input")
    mask_input = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="mask_input")

    # Apply exact ImageNet channel normalization to [0, 1] inputs via a frozen 1x1 Conv2D so
    # tf2onnx folds constants cleanly without emitting non-folded Normalization graph inputs.
    norm_layer = tf.keras.layers.Conv2D(
        3, 1, use_bias=True, trainable=False, name="imagenet_norm"
    )
    x_norm = norm_layer(image_input)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    for c in range(3):
        kernel[0, 0, c, c] = 1.0 / std[c]
    bias = (-mean / std).astype(np.float32)
    norm_layer.set_weights([kernel, bias])

    base = tf.keras.applications.EfficientNetV2B0(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet" if pretrained else None,
        include_preprocessing=False,
    )
    base.trainable = False

    conv_out = tf.keras.layers.Activation("linear", name="gradcam_target")(
        base(x_norm, training=False)
    )
    # 256 / 32 = 8 -> matches EfficientNetV2B0 (8, 8, 1280) feature map size cleanly
    m8 = tf.keras.layers.AveragePooling2D(pool_size=32, strides=32, name="mask_downsample")(
        mask_input
    )
    masked_conv = tf.keras.layers.Multiply(name="mask_guided_features")([conv_out, m8])

    gap_global = tf.keras.layers.GlobalAveragePooling2D(name="gap_global")(conv_out)
    gap_lesion = tf.keras.layers.GlobalAveragePooling2D(name="gap_lesion")(masked_conv)
    mask_mean = tf.keras.layers.GlobalAveragePooling2D(name="mask_area_stat")(m8)
    mask_peak = tf.keras.layers.GlobalMaxPooling2D(name="mask_peak_stat")(m8)

    fused = tf.keras.layers.Concatenate(name="fuse_features")(
        [gap_global, gap_lesion, mask_mean, mask_peak]
    )
    x = tf.keras.layers.Dropout(0.35)(fused)
    x = tf.keras.layers.Dense(128, activation="relu", name="head_dense_1")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="head_probs")(x)
    model = tf.keras.Model([image_input, mask_input], outputs, name="effnetv2b0_maskguided_busi")
    return model, base


def unfreeze_from_block(base, layer_name=FINE_TUNE_FROM_LAYER):
    """Unfreeze backbone from a clean block start while keeping all BatchNorm layers frozen."""
    names = [layer.name for layer in base.layers]
    if layer_name not in names:
        raise ValueError(f"Layer {layer_name!r} not found in backbone.")
    start_idx = names.index(layer_name)

    base.trainable = True
    for idx, layer in enumerate(base.layers):
        if idx < start_idx or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return start_idx


def compile_model(model, learning_rate, label_smoothing=0.05):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )


# ---------------------------------------------------------------------------
# Coupled image + mask augmentation and dataset construction
# ---------------------------------------------------------------------------
_cls_geo_augment = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal", seed=SEED),
        tf.keras.layers.RandomRotation(0.025, fill_mode="constant", seed=SEED),
        tf.keras.layers.RandomZoom(0.1, fill_mode="constant", seed=SEED),
    ],
    name="cls_geo_augment",
)


def _augment_sample(inputs, target, sample_weight):
    image, mask = inputs
    stacked = tf.concat([image, mask], axis=-1)
    stacked = _cls_geo_augment(stacked, training=True)
    image, mask = stacked[..., :3], stacked[..., 3:]

    image = tf.clip_by_value(image, 0.0, 1.0)
    gamma = tf.random.uniform([], 0.88, 1.12)
    image = tf.pow(tf.maximum(image, 1e-6), gamma)
    image = tf.image.random_brightness(image, 0.08)
    image = tf.image.random_contrast(image, 0.85, 1.15)
    image = random_artifact_occlusion(image)
    image = tf.clip_by_value(image, 0.0, 1.0)

    # Mask regularization: 20% random mask dropout + scale jitter so classifier handles weak masks
    drop = tf.random.uniform([]) < 0.20
    scale = tf.random.uniform([], 0.7, 1.1)
    mask = tf.where(drop, tf.zeros_like(mask), tf.clip_by_value(mask * scale, 0.0, 1.0))
    return (image, mask), target, sample_weight


def _compute_mixed_class_weights(y_busi, y_extra, busi_weight=0.55):
    """Compute balanced class weights accounting for mixed BUSI + BUS-BRA sampling ratio."""
    num_classes = len(CLASSES)
    freq = np.zeros(num_classes, dtype=np.float64)
    busi_counts = np.bincount(y_busi, minlength=num_classes).astype(np.float64)
    busi_dist = busi_counts / max(1.0, busi_counts.sum())

    if len(y_extra) > 0:
        extra_counts = np.bincount(y_extra, minlength=num_classes).astype(np.float64)
        extra_dist = extra_counts / max(1.0, extra_counts.sum())
        freq = busi_weight * busi_dist + (1.0 - busi_weight) * extra_dist
    else:
        freq = busi_dist

    raw_weights = 1.0 / np.maximum(freq * num_classes, 1e-6)
    return {c: float(raw_weights[c]) for c in range(num_classes)}


def make_cls_datasets(
    X_train,
    M_train,
    y_train,
    X_extra,
    M_extra,
    y_extra,
    X_val,
    M_val,
    y_val,
    batch_size,
    extra_per_epoch=600,
):
    """Build domain-balanced training dataset and clean validation dataset."""
    class_weights = _compute_mixed_class_weights(y_train, y_extra, busi_weight=0.55)
    num_classes = len(CLASSES)

    y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes).astype(np.float32)
    w_train = np.array([class_weights[int(c)] * 1.3 for c in y_train], dtype=np.float32)
    ds_busi = (
        tf.data.Dataset.from_tensor_slices(((X_train, M_train), y_train_oh, w_train))
        .shuffle(len(X_train), seed=SEED, reshuffle_each_iteration=True)
        .repeat()
    )

    if len(X_extra) > 0:
        y_extra_oh = tf.keras.utils.to_categorical(y_extra, num_classes).astype(np.float32)
        w_extra = np.array([class_weights[int(c)] for c in y_extra], dtype=np.float32)
        ds_extra = (
            tf.data.Dataset.from_tensor_slices(((X_extra, M_extra), y_extra_oh, w_extra))
            .shuffle(len(X_extra), seed=SEED + 1, reshuffle_each_iteration=True)
            .repeat()
        )
        mixed = tf.data.Dataset.sample_from_datasets(
            [ds_busi, ds_extra], weights=[0.55, 0.45], seed=SEED
        )
        steps_per_epoch = max(1, (len(X_train) + extra_per_epoch) // batch_size)
    else:
        mixed = ds_busi
        steps_per_epoch = max(1, int(np.ceil(len(X_train) / batch_size)))

    train_ds = (
        mixed.map(_augment_sample, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    y_val_oh = tf.keras.utils.to_categorical(y_val, num_classes).astype(np.float32)
    val_ds = (
        tf.data.Dataset.from_tensor_slices(((X_val, M_val), y_val_oh))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds, steps_per_epoch, class_weights


# ---------------------------------------------------------------------------
# Inference with TTA & evaluation
# ---------------------------------------------------------------------------
def predict_classifier_tta(model, X, mask_probs, batch_size=16):
    """Average predicted probabilities over original and horizontally flipped image+mask."""
    p_orig = model.predict([X, mask_probs], batch_size=batch_size, verbose=0)
    p_flip = model.predict(
        [X[:, :, ::-1, :], mask_probs[:, :, ::-1, :]], batch_size=batch_size, verbose=0
    )
    return 0.5 * (p_orig + p_flip)


def evaluate_on_test(model, X_test, mask_test, y_test, temperature=1.0, use_tta=True):
    raw_probs = (
        predict_classifier_tta(model, X_test, mask_test, batch_size=16)
        if use_tta
        else model.predict([X_test, mask_test], batch_size=16, verbose=0)
    )
    probs = apply_temperature(raw_probs, temperature=temperature)
    preds = probs.argmax(axis=1)
    report = classification_report(
        y_test,
        preds,
        labels=range(len(CLASSES)),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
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


def main():
    parser = argparse.ArgumentParser(
        description="Train the mask-guided EfficientNetV2B0 classifier."
    )
    parser.add_argument("--epochs-head", type=int, default=12)
    parser.add_argument("--epochs-finetune", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--extra-per-epoch", type=int, default=600)
    parser.add_argument("--segmenter-path", default=SEGMENTER_PATH)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-extra-data", action="store_true")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    print("GPU:", tf.config.list_physical_devices("GPU") or "none, training on CPU")

    splits = load_busi_splits()
    X_train, _, y_train = splits["train"]
    X_val, _, y_val = splits["val"]
    X_test, _, y_test = splits["test"]

    if args.no_extra_data:
        X_extra = np.empty((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        y_extra = np.empty((0,), dtype=np.int32)
    else:
        val_test_hashes = compute_split_dhashes()
        X_extra, _, y_extra = load_busbra_extra(exclude_hashes=val_test_hashes)

    print(
        f"BUSI train {len(X_train)} | BUS-BRA extra {len(X_extra)} | "
        f"val {len(X_val)} | test {len(X_test)}"
    )

    print(f"Generating segmenter probability masks from {args.segmenter_path} ...")
    segmenter = load_keras_model(args.segmenter_path)
    mask_train = predict_masks_tta(segmenter, X_train, batch_size=8)
    mask_extra = (
        predict_masks_tta(segmenter, X_extra, batch_size=8)
        if len(X_extra) > 0
        else np.empty((0, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
    )
    mask_val = predict_masks_tta(segmenter, X_val, batch_size=8)
    mask_test = predict_masks_tta(segmenter, X_test, batch_size=8)

    train_ds, val_ds, steps_per_epoch, class_weights = make_cls_datasets(
        X_train,
        mask_train,
        y_train,
        X_extra,
        mask_extra,
        y_extra,
        X_val,
        mask_val,
        y_val,
        args.batch_size,
        extra_per_epoch=args.extra_per_epoch,
    )
    print("Mixed class weights:", {CLASSES[k]: round(v, 3) for k, v in class_weights.items()})

    model, base = build_classifier(pretrained=not args.no_pretrained)
    print(f"EfficientNetV2B0 mask-guided params: {model.count_params():,} | steps/epoch={steps_per_epoch}")

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH, monitor="val_loss", mode="min", save_best_only=True, verbose=1
    )

    def early_stop():
        return tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        )

    start = time.time()

    compile_model(model, 1e-3)
    print("\n=== Phase 1: head only (EfficientNetV2B0 frozen) ===")
    hist_head = model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        epochs=args.epochs_head,
        callbacks=[checkpoint, early_stop()],
    )

    start_idx = unfreeze_from_block(base, FINE_TUNE_FROM_LAYER)
    compile_model(model, 5e-5)
    ft_lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1
    )
    print(f"\n=== Phase 2: fine-tuning EfficientNetV2B0 from {FINE_TUNE_FROM_LAYER} (layer {start_idx}+) ===")
    hist_ft = model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        epochs=args.epochs_finetune,
        callbacks=[checkpoint, early_stop(), ft_lr_scheduler],
    )
    minutes = (time.time() - start) / 60

    model_sha256 = record_model_checksum(MODEL_PATH)
    best = load_keras_model(MODEL_PATH)
    val_probs = predict_classifier_tta(best, X_val, mask_val, batch_size=16)
    cal = fit_temperature(val_probs, y_val)
    val_cal_probs = apply_temperature(val_probs, temperature=cal["temperature"])
    review_cfg = tune_review_thresholds(val_cal_probs, mask_val, y_val, CLASSES)
    cal_bundle = {**cal, **review_cfg}
    save_calibration(cal_bundle, default_calibration_path(MODEL_PATH))

    metrics, cm = evaluate_on_test(
        best, X_test, mask_test, y_test, temperature=cal["temperature"], use_tta=True
    )

    summary = {
        "model_file": MODEL_PATH,
        "model_sha256": model_sha256,
        "backbone": "EfficientNetV2B0",
        "mask_guided": True,
        "tta": True,
        "pretrained": not args.no_pretrained,
        "calibration": cal_bundle,
        "images": {
            "busi_train": len(X_train),
            "busbra_extra": len(X_extra),
            "validation": len(X_val),
            "test": len(X_test),
        },
        "epochs_run": {
            "head": len(hist_head.history["loss"]),
            "fine_tune": len(hist_ft.history["loss"]),
        },
        "training_minutes": round(minutes, 1),
        "test": metrics,
        "settings": vars(args),
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    plot_confusion(cm, os.path.join(OUT_DIR, "confusion_matrix.png"))
    plot_history([hist_head, hist_ft], os.path.join(OUT_DIR, "training_curves.png"))

    print("\n=== TEST RESULTS (images never seen in training) ===")
    print(f"Accuracy {metrics['accuracy']:.3f} | macro F1 {metrics['macro_f1']:.3f}")
    for c in CLASSES:
        pc = metrics["per_class"][c]
        print(
            f"  {c:9s} precision {pc['precision']:.2f} | recall {pc['recall']:.2f} | n={int(pc['support'])}"
        )
    print(f"Malignant images predicted as normal: {metrics['malignant_called_normal']}")
    print(f"Saved model: {MODEL_PATH}  |  calibration: {default_calibration_path(MODEL_PATH)}  |  {minutes:.1f} min")


if __name__ == "__main__":
    main()
