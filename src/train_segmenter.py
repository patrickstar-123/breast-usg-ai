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
from sklearn.model_selection import train_test_split

from src.data_loader import CLASSES, IMG_SIZE, load_busi_dataset

SEED = 42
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


def bce_dice_loss(y_true, y_pred):
    """BCE judges every pixel on its own; Dice judges the overlap of the whole shape.

    The lesion is usually a small part of the image, so BCE alone can score well by
    predicting "background" everywhere. Adding Dice punishes missing the lesion.
    """
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    return bce + (1.0 - dice_coef(y_true, y_pred))


# ---------------------------------------------------------------------------
# 2. The U-Net
# ---------------------------------------------------------------------------
def conv_block(x, filters):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU."""
    for _ in range(2):
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal"
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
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


def augment(image, mask):
    stacked = tf.concat([image, mask], axis=-1)
    stacked = geometric_augment(stacked, training=True)
    image, mask = stacked[..., :3], stacked[..., 3:]
    mask = tf.cast(mask > 0.5, tf.float32)  # rotation/zoom blur the edges; make it 0/1 again

    # Brightness and contrast change only the image, never the mask
    image = tf.image.random_brightness(image, 0.1)
    image = tf.image.random_contrast(image, 0.8, 1.2)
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
    X_rest, X_test, M_rest, M_test, y_rest, y_test = load_busi_dataset()
    X_train, X_val, M_train, M_val, y_train, y_val = train_test_split(
        X_rest, M_rest, y_rest, test_size=0.15, random_state=SEED, stratify=y_rest
    )
    del X_rest, M_rest  # free memory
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
        # Keep only the epoch with the best validation Dice
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_dice_coef", mode="max", save_best_only=True, verbose=1
        ),
        # Stop when validation Dice has not improved for 10 epochs
        tf.keras.callbacks.EarlyStopping(
            monitor="val_dice_coef", mode="max", patience=10, restore_best_weights=True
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
    best = tf.keras.models.load_model(MODEL_PATH, compile=False)
    metrics, preds, dice = evaluate_on_test(best, X_test, M_test, y_test)

    val_dice = history.history["val_dice_coef"]
    summary = {
        "model_file": MODEL_PATH,
        "parameters": int(best.count_params()),
        "images": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "epochs_run": len(val_dice),
        "best_epoch": int(np.argmax(val_dice)) + 1,
        "best_val_dice": float(np.max(val_dice)),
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
