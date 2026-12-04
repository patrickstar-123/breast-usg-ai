"""Train a U-Net that segments the lesion in breast ultrasound images (BUSI).

Run from the project root:
    python -m src.train_segmenter              # default: up to 40 epochs, early stopping
    python -m src.train_segmenter --epochs 20  # shorter run

What it produces:
    saved_models/busi_segmenter.keras   the best model (highest validation Dice)
    outputs/segmentation/               training curves, sample predictions, test metrics

How the data is split (the team's split from data_loader stays the same):
    data_loader gives 624 "train" + 156 "val" images.
    We keep those 156 as our TEST set: the model never trains on them and they
    never decide when to stop, so the final score is honest.
    The 624 are split again: 85% to train, 15% to validate (early stopping).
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

from src.data_loader import CLASSES, IMG_SIZE, SEED, load_busi_splits
from src.model_io import load_keras_model, record_model_checksum

MODEL_PATH = os.path.join("saved_models", "busi_segmenter.keras")
OUT_DIR = os.path.join("outputs", "segmentation")
THRESHOLD = 0.5  # a pixel counts as lesion when the model's probability is above this


# ---------------------------------------------------------------------------
# 1. Metrics and loss
# ---------------------------------------------------------------------------
def dice_coef(y_true, y_pred, smooth=1.0):
    """Dice = (2 * |A ∩ B| + smooth) / (|A| + |B| + smooth).

    1.0 = predicted mask matches the true mask exactly, 0.0 = no overlap at all.
    """
    y_true_flat = tf.reshape(y_true, [-1])
    y_pred_flat = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_flat * y_pred_flat)
    total = tf.reduce_sum(y_true_flat) + tf.reduce_sum(y_pred_flat)  # |A| + |B|, not the union
    dice = (2.0 * intersection + smooth) / (total + smooth)
    return dice


def iou_coef(y_true, y_pred, smooth=1.0):
    """IoU (Jaccard) = |A ∩ B| / |A ∪ B|. Stricter than Dice: IoU = Dice / (2 - Dice)."""
    y_true_flat = tf.reshape(y_true, [-1])
    y_pred_flat = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_flat * y_pred_flat)
    union = tf.reduce_sum(y_true_flat) + tf.reduce_sum(y_pred_flat) - intersection  # overlap counted once
    iou = (intersection + smooth) / (union + smooth)
    return iou


def per_image_dice_loss(y_true, y_pred, smooth=1.0):
    """Per-sample soft Dice loss averaged across the batch (less dominated by large lesions)."""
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

    # Batch-level Dice penalizes false positives on empty masks via the shared denominator
    batch_dice_loss = 1.0 - dice_coef(y_true, y_pred, smooth=smooth)

    # Per-image Dice on lesion images prevents large lesions from drowning out small ones
    y_sum = tf.reduce_sum(y_true, axis=(1, 2, 3))
    has_lesion = tf.cast(y_sum > 0.5, tf.float32)
    inter = tf.reduce_sum(y_true * y_pred, axis=(1, 2, 3))
    total = y_sum + tf.reduce_sum(y_pred, axis=(1, 2, 3))
    lesion_dice = (2.0 * inter + smooth) / (total + smooth)
    lesion_dice_loss = tf.reduce_sum((1.0 - lesion_dice) * has_lesion) / tf.maximum(
        tf.reduce_sum(has_lesion), 1.0
    )

    # Direct linear FP penalty on normal (empty-mask) images
    is_empty = 1.0 - has_lesion
    mean_pred_per_img = tf.reduce_mean(y_pred, axis=(1, 2, 3))
    empty_fp_loss = tf.reduce_sum(mean_pred_per_img * is_empty) / tf.maximum(
        tf.reduce_sum(is_empty), 1.0
    )

    return bce + 0.5 * batch_dice_loss + 0.5 * lesion_dice_loss + 2.0 * empty_fp_loss


# ---------------------------------------------------------------------------
# 2. The U-Net
# ---------------------------------------------------------------------------
def conv_block(x, filters):
    """Two 3x3 convolutions, each followed by GroupNorm (stable at small batch sizes) and ReLU."""
    groups = min(8, filters)
    for _ in range(2):
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal"
        )(x)
        x = tf.keras.layers.GroupNormalization(groups=groups)(x)
        x = tf.keras.layers.Activation("relu")(x)
    return x


def encoder_block(x, filters):
    """Learn features, then halve the image size. Returns (features for the skip, pooled)."""
    skip = conv_block(x, filters)
    return skip, tf.keras.layers.MaxPooling2D()(skip)


def decoder_block(x, skip, filters):
    """Double the image size, glue on the matching encoder features, learn again."""
    x = tf.keras.layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
    x = tf.keras.layers.Concatenate()([x, skip])
    return conv_block(x, filters)


def build_unet(base_filters=32, dropout=0.3):
    f = base_filters
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    s1, p1 = encoder_block(inputs, f)      # 256 -> 128
    s2, p2 = encoder_block(p1, f * 2)      # 128 -> 64
    s3, p3 = encoder_block(p2, f * 4)      #  64 -> 32
    s4, p4 = encoder_block(p3, f * 8)      #  32 -> 16

    b = conv_block(p4, f * 16)             # bottleneck, 16 x 16
    b = tf.keras.layers.Dropout(dropout)(b)

    d4 = decoder_block(b, s4, f * 8)       #  16 -> 32
    d3 = decoder_block(d4, s3, f * 4)      #  32 -> 64
    d2 = decoder_block(d3, s2, f * 2)      #  64 -> 128
    d1 = decoder_block(d2, s1, f)          # 128 -> 256

    # One channel, sigmoid: probability that each pixel is lesion
    outputs = tf.keras.layers.Conv2D(1, 1, activation="sigmoid")(d1)
    return tf.keras.Model(inputs, outputs, name="unet_busi")


# ---------------------------------------------------------------------------
# 3. Data pipeline with augmentation
# ---------------------------------------------------------------------------
# Geometric changes must hit the image and its mask identically, so both are
# stacked into one 4-channel tensor (RGB + mask) and transformed together.
# No vertical flip: in ultrasound the probe is always at the top of the image.
geometric_augment = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal", seed=SEED),
        tf.keras.layers.RandomRotation(0.03, fill_mode="constant", seed=SEED),  # about +-11 degrees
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
    mask = tf.cast(mask > 0.5, tf.float32)  # rotation/zoom blur the edges; make it 0/1 again

    # Intensity, gamma, and artifact occlusion change only the image, never the mask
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


# ---------------------------------------------------------------------------
# 4. Evaluation on the held-out test set
# ---------------------------------------------------------------------------
def per_image_scores(true_mask, pred_mask):
    """Hard Dice and IoU for one image (masks are 0/1 numpy arrays)."""
    t, p = true_mask.ravel(), pred_mask.ravel()
    inter = float((t * p).sum())
    total = float(t.sum() + p.sum())
    if total == 0:  # both empty: a normal image correctly left blank
        return 1.0, 1.0
    return 2 * inter / total, inter / (total - inter)


def evaluate_on_test(model, X_test, M_test, y_test):
    probs = model.predict(X_test, batch_size=8, verbose=0)
    preds = (probs > THRESHOLD).astype(np.float32)

    dice = np.zeros(len(X_test))
    iou = np.zeros(len(X_test))
    for i in range(len(X_test)):
        dice[i], iou[i] = per_image_scores(M_test[i], preds[i])

    normal = y_test == CLASSES.index("normal")
    lesion = ~normal
    pred_area = preds.reshape(len(preds), -1).mean(axis=1)  # share of pixels predicted as lesion

    metrics = {
        "lesion_images": int(lesion.sum()),
        "lesion_dice": float(dice[lesion].mean()),
        "lesion_iou": float(iou[lesion].mean()),
        "lesion_dice_median": float(np.median(dice[lesion])),
        "lesion_missed_pct": float((dice[lesion] < 0.1).mean() * 100),  # lesion not found at all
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
# 5. Figures for the report
# ---------------------------------------------------------------------------
def plot_history(history, path):
    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h["loss"], label="train")
    axes[0].plot(h["val_loss"], label="validation")
    axes[0].set_title("Loss (BCE + Dice)")
    axes[1].plot(h["dice_coef"], label="train")
    axes[1].plot(h["val_dice_coef"], label="validation")
    axes[1].set_title("Dice coefficient")
    for ax in axes:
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
# 6. Main
# ---------------------------------------------------------------------------
class WarmupLearningRate(tf.keras.callbacks.Callback):
    """Linearly ramp learning rate from 10% to 100% over warmup_epochs."""

    def __init__(self, target_lr, warmup_epochs=3):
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

    def __init__(self, X_val, M_val, y_val, model_path, threshold=THRESHOLD):
        super().__init__()
        self.X_val = X_val
        self.M_val = M_val
        self.y_val = y_val
        self.model_path = model_path
        self.threshold = threshold
        self.best = -1e9

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        probs = self.model.predict(self.X_val, batch_size=8, verbose=0)
        preds = (probs > self.threshold).astype(np.float32)
        normal_idx = CLASSES.index("normal")
        lesion_scores = []
        normal_empty = []
        normal_clean = []
        normal_fp_area = []
        for i in range(len(self.X_val)):
            if self.y_val[i] == normal_idx:
                area = float(preds[i].mean())
                normal_empty.append(float(preds[i].sum() == 0))
                normal_clean.append(float(area < 0.005))
                normal_fp_area.append(area)
            else:
                d, _ = per_image_scores(self.M_val[i], preds[i])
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


def main():
    parser = argparse.ArgumentParser(description="Train the BUSI lesion segmenter (U-Net).")
    parser.add_argument("--epochs", type=int, default=40, help="maximum epochs (early stopping may end sooner)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-filters", type=int, default=16, help="filters in the first U-Net level (32 = bigger, slower)")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    print("GPU:", tf.config.list_physical_devices("GPU") or "none, training on CPU")

    # --- data ---
    splits = load_busi_splits()
    X_train, M_train, y_train = splits["train"]
    X_val, M_val, y_val = splits["val"]
    X_test, M_test, y_test = splits["test"]
    print(f"train {len(X_train)} | validation {len(X_val)} | test {len(X_test)} images")

    train_ds = make_dataset(X_train, M_train, args.batch_size, training=True)
    val_ds = make_dataset(X_val, M_val, args.batch_size, training=False)

    # --- model ---
    model = build_unet(base_filters=args.base_filters)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.lr),
        loss=bce_dice_loss,
        metrics=[dice_coef, iou_coef],
    )
    print(f"U-Net parameters: {model.count_params():,}")

    callbacks = [
        WarmupLearningRate(args.lr, warmup_epochs=3),
        # Keep only the epoch with the best composite lesion-Dice + normal-specificity score
        LesionValDiceCheckpoint(X_val, M_val, y_val, MODEL_PATH, threshold=THRESHOLD),
        # Stop when composite score has not improved for 10 epochs
        tf.keras.callbacks.EarlyStopping(
            monitor="val_seg_score", mode="max", patience=10, restore_best_weights=True
        ),
        # Halve the learning rate when validation loss stalls for 4 epochs
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(os.path.join(OUT_DIR, "history.csv")),
    ]

    start = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        shuffle=False,  # train_ds already shuffles itself every epoch (see make_dataset)
    )
    minutes = (time.time() - start) / 60

    # --- test: load the saved file exactly as the web app will ---
    model_sha256 = record_model_checksum(MODEL_PATH)
    best = load_keras_model(MODEL_PATH)
    metrics, preds, dice = evaluate_on_test(best, X_test, M_test, y_test)

    val_scores = history.history.get("val_seg_score") or history.history["val_dice_coef"]
    val_dice = history.history.get("val_lesion_dice") or history.history["val_dice_coef"]
    best_idx = int(np.argmax(val_scores))
    summary = {
        "model_file": MODEL_PATH,
        "model_sha256": model_sha256,
        "parameters": int(best.count_params()),
        "images": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "epochs_run": len(val_dice),
        "best_epoch": best_idx + 1,
        "best_val_seg_score": float(val_scores[best_idx]),
        "best_val_lesion_dice": float(val_dice[best_idx]),
        "training_minutes": round(minutes, 1),
        "threshold": THRESHOLD,
        "test": metrics,
        "settings": vars(args),
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_history(history, os.path.join(OUT_DIR, "training_curves.png"))
    rng = np.random.default_rng(SEED)  # random picks, not hand-picked good ones
    random_picks = []
    for name, n in (("benign", 2), ("malignant", 2), ("normal", 1)):
        idx = np.where(y_test == CLASSES.index(name))[0]
        random_picks += rng.choice(idx, size=n, replace=False).tolist()
    plot_examples(random_picks, X_test, M_test, preds, y_test, dice,
                  "Random test images", os.path.join(OUT_DIR, "test_samples.png"))
    lesion_idx = np.where(y_test != CLASSES.index("normal"))[0]
    worst = lesion_idx[np.argsort(dice[lesion_idx])[:4]].tolist()
    plot_examples(worst, X_test, M_test, preds, y_test, dice,
                  "Hardest test images (lowest Dice)", os.path.join(OUT_DIR, "test_worst.png"))

    print("\n=== TEST RESULTS (images never seen in training) ===")
    print(f"Lesion images ({metrics['lesion_images']}): Dice {metrics['lesion_dice']:.3f} | IoU {metrics['lesion_iou']:.3f}")
    print(f"  benign    Dice {metrics['benign_dice']:.3f} | malignant Dice {metrics['malignant_dice']:.3f}")
    print(f"  median Dice {metrics['lesion_dice_median']:.3f} | lesion completely missed in {metrics['lesion_missed_pct']:.0f}% of images")
    print(f"Normal images ({metrics['normal_images']}): {metrics['normal_left_empty_pct']:.0f}% left completely empty")
    print(f"Saved model: {MODEL_PATH}  |  report files: {OUT_DIR}/  |  {minutes:.1f} min")


if __name__ == "__main__":
    main()
