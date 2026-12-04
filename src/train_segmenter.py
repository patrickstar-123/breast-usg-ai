"""Train a pretrained MobileNetV2-encoder U-Net for breast lesion segmentation.

Run from the project root:
    python -m src.train_segmenter

What it produces:
    saved_models/busi_segmenter.keras   best model by validation score
    outputs/segmentation/               training curves, sample predictions, test metrics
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

from src.data_loader import (
    CLASSES,
    IMG_SIZE,
    SEED,
    compute_split_dhashes,
    load_busbra_extra,
    load_busi_splits,
)
from src.image_utils import MIN_BLOB_PIXELS, filter_small_components
from src.model_io import load_keras_model, record_model_checksum

MODEL_PATH = os.path.join("saved_models", "busi_segmenter.keras")
OUT_DIR = os.path.join("outputs", "segmentation")
THRESHOLD = 0.5
UNET_FINE_TUNE_FROM_LAYER = "block_10_expand"


# ---------------------------------------------------------------------------
# 1. Metrics and loss
# ---------------------------------------------------------------------------
def dice_coef(y_true, y_pred, smooth=1.0):
    """Dice = (2 * |A intersect B| + smooth) / (|A| + |B| + smooth)."""
    y_true_flat = tf.reshape(y_true, [-1])
    y_pred_flat = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_flat * y_pred_flat)
    total = tf.reduce_sum(y_true_flat) + tf.reduce_sum(y_pred_flat)
    return (2.0 * intersection + smooth) / (total + smooth)


def iou_coef(y_true, y_pred, smooth=1.0):
    """IoU (Jaccard) = |A intersect B| / |A union B|."""
    y_true_flat = tf.reshape(y_true, [-1])
    y_pred_flat = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_flat * y_pred_flat)
    union = tf.reduce_sum(y_true_flat) + tf.reduce_sum(y_pred_flat) - intersection
    return (intersection + smooth) / (union + smooth)


def per_image_dice_loss(y_true, y_pred, smooth=1.0):
    """Per-sample soft Dice loss averaged across the batch."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=(1, 2, 3))
    total = tf.reduce_sum(y_true, axis=(1, 2, 3)) + tf.reduce_sum(y_pred, axis=(1, 2, 3))
    dice_per_image = (2.0 * intersection + smooth) / (total + smooth)
    return 1.0 - tf.reduce_mean(dice_per_image)


def bce_dice_loss(y_true, y_pred, smooth=1.0):
    """BCE + hybrid batch/lesion Dice + direct false-positive penalty on empty (normal) masks."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))

    batch_dice_loss = 1.0 - dice_coef(y_true, y_pred, smooth=smooth)

    y_sum = tf.reduce_sum(y_true, axis=(1, 2, 3))
    has_lesion = tf.cast(y_sum > 0.5, tf.float32)
    inter = tf.reduce_sum(y_true * y_pred, axis=(1, 2, 3))
    total = y_sum + tf.reduce_sum(y_pred, axis=(1, 2, 3))
    lesion_dice = (2.0 * inter + smooth) / (total + smooth)
    lesion_dice_loss = tf.reduce_sum((1.0 - lesion_dice) * has_lesion) / tf.maximum(
        tf.reduce_sum(has_lesion), 1.0
    )

    is_empty = 1.0 - has_lesion
    mean_pred_per_img = tf.reduce_mean(y_pred, axis=(1, 2, 3))
    empty_fp_loss = tf.reduce_sum(mean_pred_per_img * is_empty) / tf.maximum(
        tf.reduce_sum(is_empty), 1.0
    )

    return bce + 0.5 * batch_dice_loss + 0.5 * lesion_dice_loss + 2.0 * empty_fp_loss


# ---------------------------------------------------------------------------
# 2. Pretrained MobileNetV2-Encoder U-Net
# ---------------------------------------------------------------------------
def conv_block(x, filters):
    """Two 3x3 convolutions with GroupNorm (batch-size independent) and ReLU."""
    groups = min(8, filters)
    for _ in range(2):
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal"
        )(x)
        x = tf.keras.layers.GroupNormalization(groups=groups)(x)
        x = tf.keras.layers.Activation("relu")(x)
    return x


def decoder_block(x, skip, filters):
    """Upsample 2x, concatenate matching encoder skip features, and refine."""
    x = tf.keras.layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
    x = tf.keras.layers.Concatenate()([x, skip])
    return conv_block(x, filters)


def build_unet(base_filters=16, dropout=0.3, pretrained=True):
    """Build a U-Net with a pretrained MobileNetV2 encoder and GroupNorm decoder."""
    f = base_filters
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x_scaled = tf.keras.layers.Rescaling(2.0, offset=-1.0)(inputs)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet" if pretrained else None,
    )
    skip_names = [
        "block_1_expand_relu",   # (128, 128, 96)
        "block_3_expand_relu",   # (64, 64, 144)
        "block_6_expand_relu",   # (32, 32, 192)
        "block_13_expand_relu",  # (16, 16, 576)
        "out_relu",              # (8, 8, 1280)
    ]
    encoder = tf.keras.Model(
        base.inputs[0],
        [base.get_layer(name).output for name in skip_names],
        name="mobilenetv2_encoder",
    )
    encoder.trainable = False
    s1, s2, s3, s4, b = encoder(x_scaled, training=False)

    b = tf.keras.layers.Dropout(dropout)(b)
    b = conv_block(b, f * 16)          # 8 x 8
    d4 = decoder_block(b, s4, f * 8)   # 16 x 16
    d3 = decoder_block(d4, s3, f * 4)  # 32 x 32
    d2 = decoder_block(d3, s2, f * 2)  # 64 x 64
    d1 = decoder_block(d2, s1, f * 2)  # 128 x 128

    out_up = tf.keras.layers.Conv2DTranspose(f, 2, strides=2, padding="same")(d1)  # 256 x 256
    d0 = conv_block(out_up, f)
    outputs = tf.keras.layers.Conv2D(1, 1, activation="sigmoid")(d0)
    return tf.keras.Model(inputs, outputs, name="unet_mobilenetv2_busi")


def unfreeze_unet_encoder(model, layer_name=UNET_FINE_TUNE_FROM_LAYER):
    """Unfreeze upper encoder blocks while keeping all BatchNormalization layers frozen."""
    encoder = model.get_layer("mobilenetv2_encoder")
    names = [layer.name for layer in encoder.layers]
    if layer_name not in names:
        raise ValueError(f"Layer {layer_name!r} not found in encoder.")
    start_idx = names.index(layer_name)

    encoder.trainable = True
    for idx, layer in enumerate(encoder.layers):
        if idx < start_idx or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return start_idx


# ---------------------------------------------------------------------------
# 3. Data pipeline with augmentation
# ---------------------------------------------------------------------------
geometric_augment = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal", seed=SEED),
        tf.keras.layers.RandomRotation(0.03, fill_mode="constant", seed=SEED),
        tf.keras.layers.RandomZoom(0.1, fill_mode="constant", seed=SEED),
    ],
    name="geometric_augment",
)


def random_artifact_occlusion(image):
    """Randomly paint 1-2 small bright scanner-text/caliper rectangles on the image only."""
    shape = tf.shape(image)
    h, w = shape[0], shape[1]
    ys = tf.range(h)[:, None]
    xs = tf.range(w)[None, :]

    def add_box(img):
        bh = tf.random.uniform([], 6, 18, dtype=tf.int32)
        bw = tf.random.uniform([], 16, 56, dtype=tf.int32)
        y0 = tf.random.uniform([], 0, tf.maximum(1, h - bh), dtype=tf.int32)
        x0 = tf.random.uniform([], 0, tf.maximum(1, w - bw), dtype=tf.int32)
        box = (ys >= y0) & (ys < y0 + bh) & (xs >= x0) & (xs < x0 + bw)
        box = box[:, :, None]
        fill_val = tf.random.uniform([], 0.80, 1.0)
        return tf.where(box, fill_val, img)

    image = tf.cond(tf.random.uniform([]) < 0.5, lambda: add_box(image), lambda: image)
    image = tf.cond(tf.random.uniform([]) < 0.25, lambda: add_box(image), lambda: image)
    return image


def augment(image, mask):
    stacked = tf.concat([image, mask], axis=-1)
    stacked = geometric_augment(stacked, training=True)
    image, mask = stacked[..., :3], stacked[..., 3:]
    mask = tf.cast(mask > 0.5, tf.float32)

    image = tf.clip_by_value(image, 0.0, 1.0)
    gamma = tf.random.uniform([], 0.85, 1.15)
    image = tf.pow(tf.maximum(image, 1e-6), gamma)
    image = tf.image.random_brightness(image, 0.1)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = random_artifact_occlusion(image)
    return tf.clip_by_value(image, 0.0, 1.0), mask


def make_dataset(images, masks, batch_size, training):
    ds = tf.data.Dataset.from_tensor_slices((images, masks))
    if training:
        ds = ds.shuffle(len(images), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def make_balanced_train_dataset(
    X_busi, M_busi, y_busi, X_extra, M_extra, batch_size, extra_per_epoch=600
):
    """Combine BUSI (with normal-class oversampling) and cycling BUS-BRA training scans."""
    normal_idx = np.where(y_busi == CLASSES.index("normal"))[0]
    X_busi_bal = np.concatenate([X_busi, X_busi[normal_idx], X_busi[normal_idx]], axis=0)
    M_busi_bal = np.concatenate([M_busi, M_busi[normal_idx], M_busi[normal_idx]], axis=0)

    if len(X_extra) == 0:
        steps_per_epoch = max(1, int(np.ceil(len(X_busi_bal) / batch_size)))
        ds = tf.data.Dataset.from_tensor_slices((X_busi_bal, M_busi_bal))
        ds = ds.shuffle(len(X_busi_bal), seed=SEED, reshuffle_each_iteration=True).repeat()
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), steps_per_epoch

    ds_busi = (
        tf.data.Dataset.from_tensor_slices((X_busi_bal, M_busi_bal))
        .shuffle(len(X_busi_bal), seed=SEED, reshuffle_each_iteration=True)
        .repeat()
    )
    ds_extra = (
        tf.data.Dataset.from_tensor_slices((X_extra, M_extra))
        .shuffle(len(X_extra), seed=SEED + 1, reshuffle_each_iteration=True)
        .repeat()
    )
    mixed = tf.data.Dataset.sample_from_datasets(
        [ds_busi, ds_extra], weights=[0.55, 0.45], seed=SEED
    )
    mixed = mixed.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    mixed = mixed.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    steps_per_epoch = max(1, (len(X_busi_bal) + extra_per_epoch) // batch_size)
    return mixed, steps_per_epoch


# ---------------------------------------------------------------------------
# 4. Evaluation with H-flip TTA and blob filtering
# ---------------------------------------------------------------------------
def predict_masks_tta(model, X, batch_size=8):
    """Average predicted probability maps across original and horizontally flipped scans."""
    p_orig = model.predict(X, batch_size=batch_size, verbose=0)
    p_flip = model.predict(X[:, :, ::-1, :], batch_size=batch_size, verbose=0)[:, :, ::-1, :]
    return 0.5 * (p_orig + p_flip)


def per_image_scores(true_mask, pred_mask):
    """Hard Dice and IoU for one image (masks are 0/1 numpy arrays)."""
    t, p = true_mask.ravel(), pred_mask.ravel()
    inter = float((t * p).sum())
    total = float(t.sum() + p.sum())
    if total == 0:
        return 1.0, 1.0
    return 2 * inter / total, inter / (total - inter)


def evaluate_on_test(
    model, X_test, M_test, y_test, use_tta=True, min_blob_pixels=MIN_BLOB_PIXELS
):
    probs = (
        predict_masks_tta(model, X_test, batch_size=8)
        if use_tta
        else model.predict(X_test, batch_size=8, verbose=0)
    )
    preds = np.zeros_like(probs, dtype=np.float32)
    dice = np.zeros(len(X_test))
    iou = np.zeros(len(X_test))
    for i in range(len(X_test)):
        clean_mask, _, _ = filter_small_components(
            probs[i, ..., 0], threshold=THRESHOLD, min_pixels=min_blob_pixels
        )
        preds[i, ..., 0] = clean_mask.astype(np.float32)
        dice[i], iou[i] = per_image_scores(M_test[i], preds[i])

    normal = y_test == CLASSES.index("normal")
    lesion = ~normal
    pred_area = preds.reshape(len(preds), -1).mean(axis=1)

    metrics = {
        "lesion_images": int(lesion.sum()),
        "lesion_dice": float(dice[lesion].mean()),
        "lesion_iou": float(iou[lesion].mean()),
        "lesion_dice_median": float(np.median(dice[lesion])),
        "lesion_missed_pct": float((dice[lesion] < 0.1).mean() * 100),
        "normal_images": int(normal.sum()),
        "normal_left_empty_pct": float((pred_area[normal] == 0).mean() * 100),
        "normal_mean_false_area_pct": float(pred_area[normal].mean() * 100),
    }
    for name in ("benign", "malignant"):
        idx = y_test == CLASSES.index(name)
        metrics[f"{name}_dice"] = float(dice[idx].mean())
        metrics[f"{name}_iou"] = float(iou[idx].mean())
    return metrics, preds, dice


# ---------------------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------------------
def plot_history(histories, path):
    h = {k: sum((hist.history.get(k, []) for hist in histories), []) for k in histories[0].history}
    head_epochs = len(histories[0].history["loss"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h["loss"], label="train")
    axes[0].plot(h["val_loss"], label="validation")
    axes[0].set_title("Loss (BCE + Dice + empty FP)")
    axes[1].plot(h["dice_coef"], label="train")
    axes[1].plot(h["val_dice_coef"], label="validation")
    axes[1].set_title("Dice coefficient")
    for ax in axes:
        if len(histories) > 1:
            ax.axvline(head_epochs - 0.5, color="grey", linestyle="--", label="encoder fine-tuning")
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_examples(indices, X, M, preds, y, dice, title, path):
    fig, axes = plt.subplots(len(indices), 3, figsize=(9, 3 * len(indices)))
    axes = np.atleast_2d(axes)
    for row, i in enumerate(indices):
        axes[row, 0].imshow(X[i])
        axes[row, 0].set_title(f"{CLASSES[y[i]]}")
        axes[row, 1].imshow(X[i])
        axes[row, 1].imshow(M[i, ..., 0], cmap="Greens", alpha=0.45 * M[i, ..., 0])
        axes[row, 1].set_title("ground truth")
        axes[row, 2].imshow(X[i])
        axes[row, 2].imshow(preds[i, ..., 0], cmap="Reds", alpha=0.45 * preds[i, ..., 0])
        axes[row, 2].set_title(f"prediction (Dice {dice[i]:.2f})")
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Callbacks & Main
# ---------------------------------------------------------------------------
class WarmupLearningRate(tf.keras.callbacks.Callback):
    """Linearly ramp learning rate from 10% to 100% over warmup_epochs."""

    def __init__(self, target_lr, warmup_epochs=2):
        super().__init__()
        self.target_lr = float(target_lr)
        self.warmup_epochs = max(1, int(warmup_epochs))

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            scale = 0.1 + 0.9 * ((epoch + 1) / self.warmup_epochs)
            lr = self.target_lr * scale
            opt = self.model.optimizer
            if hasattr(opt.learning_rate, "assign"):
                opt.learning_rate.assign(lr)
            else:
                opt.learning_rate = lr


class LesionValDiceCheckpoint(tf.keras.callbacks.Callback):
    """Checkpoint best model balancing lesion Dice and normal-image false-positive rate."""

    def __init__(
        self, X_val, M_val, y_val, model_path, threshold=THRESHOLD, min_blob_pixels=MIN_BLOB_PIXELS
    ):
        super().__init__()
        self.X_val = X_val
        self.M_val = M_val
        self.y_val = y_val
        self.model_path = model_path
        self.threshold = threshold
        self.min_blob_pixels = min_blob_pixels
        self.best = -1e9

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        probs = self.model.predict(self.X_val, batch_size=8, verbose=0)
        normal_idx = CLASSES.index("normal")
        lesion_scores = []
        normal_empty = []
        normal_clean = []
        normal_fp_area = []
        for i in range(len(self.X_val)):
            clean_mask, area, _ = filter_small_components(
                probs[i, ..., 0], threshold=self.threshold, min_pixels=self.min_blob_pixels
            )
            if self.y_val[i] == normal_idx:
                normal_empty.append(float(not clean_mask.any()))
                normal_clean.append(float(area < 0.005))
                normal_fp_area.append(area)
            else:
                d, _ = per_image_scores(self.M_val[i, ..., 0], clean_mask.astype(np.float32))
                lesion_scores.append(d)

        val_lesion_dice = float(np.mean(lesion_scores)) if lesion_scores else 0.0
        val_normal_empty = float(np.mean(normal_empty) * 100.0) if normal_empty else 100.0
        val_normal_clean = float(np.mean(normal_clean)) if normal_clean else 1.0
        val_normal_fp_area = float(np.mean(normal_fp_area)) if normal_fp_area else 0.0
        val_seg_score = val_lesion_dice - 0.15 * (1.0 - val_normal_clean) - 1.0 * val_normal_fp_area

        logs["val_lesion_dice"] = val_lesion_dice
        logs["val_normal_empty_pct"] = val_normal_empty
        logs["val_normal_clean_pct"] = val_normal_clean * 100.0
        logs["val_normal_fp_area_pct"] = val_normal_fp_area * 100.0
        logs["val_seg_score"] = val_seg_score

        if val_seg_score > self.best:
            self.best = val_seg_score
            self.model.save(self.model_path)
            print(
                f"\nEpoch {epoch + 1}: val_seg_score={val_seg_score:.4f} "
                f"(lesion_dice={val_lesion_dice:.4f}, normal_clean={val_normal_clean * 100:.1f}%, "
                f"normal_empty={val_normal_empty:.1f}%); saving {self.model_path}"
            )


def compile_segmenter(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=bce_dice_loss,
        metrics=[dice_coef, iou_coef],
    )


def main():
    parser = argparse.ArgumentParser(description="Train pretrained MobileNetV2-encoder U-Net.")
    parser.add_argument("--epochs-head", type=int, default=12)
    parser.add_argument("--epochs-finetune", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base-filters", type=int, default=16)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--extra-per-epoch", type=int, default=600)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-extra-data", action="store_true")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    print("GPU:", tf.config.list_physical_devices("GPU") or "none, training on CPU")

    splits = load_busi_splits()
    X_train, M_train, y_train = splits["train"]
    X_val, M_val, y_val = splits["val"]
    X_test, M_test, y_test = splits["test"]

    if args.no_extra_data:
        X_extra = np.empty((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        M_extra = np.empty((0, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
    else:
        val_test_hashes = compute_split_dhashes()
        X_extra, M_extra, _ = load_busbra_extra(exclude_hashes=val_test_hashes)

    print(
        f"BUSI train {len(X_train)} | BUS-BRA extra {len(X_extra)} | "
        f"val {len(X_val)} | test {len(X_test)}"
    )

    train_ds, steps_per_epoch = make_balanced_train_dataset(
        X_train, M_train, y_train, X_extra, M_extra, args.batch_size, args.extra_per_epoch
    )
    val_ds = make_dataset(X_val, M_val, args.batch_size, training=False)

    model = build_unet(base_filters=args.base_filters, pretrained=not args.no_pretrained)
    print(f"MobileNetV2-U-Net parameters: {model.count_params():,} | steps/epoch={steps_per_epoch}")

    ckpt = LesionValDiceCheckpoint(X_val, M_val, y_val, MODEL_PATH, threshold=THRESHOLD)
    csv_logger = tf.keras.callbacks.CSVLogger(os.path.join(OUT_DIR, "history.csv"))

    start = time.time()

    # --- Phase 1: train decoder with frozen ImageNet encoder ---
    compile_segmenter(model, args.lr_head)
    print("\n=== Phase 1: decoder warmup (MobileNetV2 encoder frozen) ===")
    hist_head = model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        epochs=args.epochs_head,
        callbacks=[
            WarmupLearningRate(args.lr_head, warmup_epochs=2),
            ckpt,
            tf.keras.callbacks.EarlyStopping(
                monitor="val_seg_score", mode="max", patience=5, restore_best_weights=True
            ),
            csv_logger,
        ],
        shuffle=False,
    )

    # --- Phase 2: fine-tune top encoder blocks with frozen BatchNorm ---
    start_idx = unfreeze_unet_encoder(model, UNET_FINE_TUNE_FROM_LAYER)
    compile_segmenter(model, args.lr_finetune)
    print(f"\n=== Phase 2: fine-tuning encoder from {UNET_FINE_TUNE_FROM_LAYER} (layer {start_idx}+) ===")
    hist_ft = model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        epochs=args.epochs_finetune,
        callbacks=[
            ckpt,
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_seg_score", mode="max", patience=6, restore_best_weights=True
            ),
        ],
        shuffle=False,
    )
    minutes = (time.time() - start) / 60

    model_sha256 = record_model_checksum(MODEL_PATH)
    best = load_keras_model(MODEL_PATH)
    metrics, preds, dice = evaluate_on_test(
        best, X_test, M_test, y_test, use_tta=True, min_blob_pixels=MIN_BLOB_PIXELS
    )

    all_val_scores = (hist_head.history.get("val_seg_score") or []) + (
        hist_ft.history.get("val_seg_score") or []
    )
    all_val_dice = (hist_head.history.get("val_lesion_dice") or []) + (
        hist_ft.history.get("val_lesion_dice") or []
    )
    best_idx = int(np.argmax(all_val_scores)) if all_val_scores else 0
    summary = {
        "model_file": MODEL_PATH,
        "model_sha256": model_sha256,
        "backbone": "MobileNetV2",
        "pretrained": not args.no_pretrained,
        "tta": True,
        "min_blob_pixels": MIN_BLOB_PIXELS,
        "parameters": int(best.count_params()),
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
        "best_epoch": best_idx + 1,
        "best_val_seg_score": float(all_val_scores[best_idx]) if all_val_scores else 0.0,
        "best_val_lesion_dice": float(all_val_dice[best_idx]) if all_val_dice else 0.0,
        "training_minutes": round(minutes, 1),
        "threshold": THRESHOLD,
        "test": metrics,
        "settings": vars(args),
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_history([hist_head, hist_ft], os.path.join(OUT_DIR, "training_curves.png"))
    rng = np.random.default_rng(SEED)
    random_picks = []
    for name, n in (("benign", 2), ("malignant", 2), ("normal", 1)):
        idx = np.where(y_test == CLASSES.index(name))[0]
        random_picks += rng.choice(idx, size=n, replace=False).tolist()
    plot_examples(
        random_picks,
        X_test,
        M_test,
        preds,
        y_test,
        dice,
        "Random test images (MobileNetV2-U-Net + TTA)",
        os.path.join(OUT_DIR, "test_samples.png"),
    )
    lesion_idx = np.where(y_test != CLASSES.index("normal"))[0]
    worst = lesion_idx[np.argsort(dice[lesion_idx])[:4]].tolist()
    plot_examples(
        worst,
        X_test,
        M_test,
        preds,
        y_test,
        dice,
        "Hardest test images (lowest Dice)",
        os.path.join(OUT_DIR, "test_worst.png"),
    )

    print("\n=== TEST RESULTS (images never seen in training) ===")
    print(f"Lesion images ({metrics['lesion_images']}): Dice {metrics['lesion_dice']:.3f} | IoU {metrics['lesion_iou']:.3f}")
    print(f"  benign    Dice {metrics['benign_dice']:.3f} | malignant Dice {metrics['malignant_dice']:.3f}")
    print(f"  median Dice {metrics['lesion_dice_median']:.3f} | missed {metrics['lesion_missed_pct']:.1f}%")
    print(f"Normal images ({metrics['normal_images']}): {metrics['normal_left_empty_pct']:.1f}% left empty | FP area {metrics['normal_mean_false_area_pct']:.2f}%")
    print(f"Saved model: {MODEL_PATH}  |  report files: {OUT_DIR}/  |  {minutes:.1f} min")


if __name__ == "__main__":
    main()
