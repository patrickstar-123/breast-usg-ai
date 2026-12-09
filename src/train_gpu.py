"""GPU-accelerated 5-fold OOF training, dual-view ROI fusion, ensembling, and ONNX export.

Run modular stages from project root:
    python -m src.train_gpu --stage seg
    python -m src.train_gpu --stage cls --backbones convnext_tiny efficientnet_v2_s swin_v2_t
    python -m src.train_gpu --stage ensemble_export
    python -m src.train_gpu --stage eval_test
"""
import argparse
import copy
import json
import os
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv

from src.calibration import (
    apply_temperature,
    fit_temperature,
    save_calibration,
    tune_review_thresholds,
)
from src.data_loader import (
    CLASSES,
    IMG_SIZE,
    SEED,
    compute_dhash,
    compute_split_dhashes,
    group_near_duplicates,
    load_busbra_extra,
    load_busi_split_paths,
    load_busuclm_extra,
    load_combined_mask,
)
from src.image_utils import (
    MASK_THRESHOLD,
    MORPH_DIM,
    extract_lesion_roi_and_morph,
    filter_small_components,
    preprocess_full_clahe,
)
from src.model_io import record_model_checksum

CKPT_DIR = os.path.join("saved_models", "gpu_ckpts")
ONNX_DIR = "onnx_models"


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Data Loading & Strict 5-Fold Dev CV (zero splits/test.txt leakage)
# ---------------------------------------------------------------------------
def _load_full_clahe_list(paths, max_side=640):
    """Load native images, apply LAB CLAHE, and cap max dimension for compact RAM cache."""
    out = []
    for p in paths:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read image: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        full = preprocess_full_clahe(rgb, apply_clahe=True)
        h, w = full.shape[:2]
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            full = cv2.resize(
                full,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        out.append(full)
    return out


def prepare_dev_and_extra_data(cache_dir=CKPT_DIR):
    """Load 624 BUSI dev scans (train+val) + leak-free BUS-BRA & BUS-UCLM caches."""
    os.makedirs(cache_dir, exist_ok=True)
    sp = load_busi_split_paths()
    dev_entries = list(sp["train"]) + list(sp["val"])

    busi_imgs, busi_masks, busi_labels, busi_paths = [], [], [], []
    for _, path, lbl in dev_entries:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read BUSI image: {path}")
        full = preprocess_full_clahe(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), apply_clahe=True)
        h, w = full.shape[:2]
        if max(h, w) > 640:
            scale = 640.0 / float(max(h, w))
            full = cv2.resize(
                full, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA
            )
        img256 = cv2.resize(full, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
        m256 = load_combined_mask(path, target_hw=(IMG_SIZE, IMG_SIZE))[..., None]
        busi_imgs.append(img256)
        busi_masks.append(m256)
        busi_labels.append(lbl)
        busi_paths.append(full)

    busi_x = np.asarray(busi_imgs, dtype=np.float32)
    busi_m = np.asarray(busi_masks, dtype=np.float32)
    busi_y = np.asarray(busi_labels, dtype=np.int32)

    # 5 stratified dHash-grouped folds strictly over the 624 BUSI dev set
    gids = group_near_duplicates(dev_entries, max_hamming=6)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = np.zeros(len(dev_entries), dtype=np.int32)
    for k, (_, val_idx) in enumerate(sgkf.split(busi_x, busi_y, gids)):
        folds[val_idx] = k

    # Filter external BUS-BRA & BUS-UCLM against ALL BUSI hashes (train+val+test)
    all_busi_hashes = compute_split_dhashes(split_names=("train", "val", "test"))
    bra_x, bra_m, bra_y, bra_paths = load_busbra_extra(
        exclude_hashes=all_busi_hashes, max_hamming=8, return_paths=True
    )
    uclm_x, uclm_m, uclm_y, uclm_paths = load_busuclm_extra(
        exclude_hashes=all_busi_hashes, max_hamming=8, return_paths=True
    )
    bra_full = _load_full_clahe_list(bra_paths)
    uclm_full = _load_full_clahe_list(uclm_paths)

    return {
        "busi_x": busi_x,
        "busi_m": busi_m,
        "busi_y": busi_y,
        "busi_full": busi_paths,
        "folds": folds,
        "bra_x": bra_x,
        "bra_m": bra_m,
        "bra_y": bra_y,
        "bra_full": bra_full,
        "uclm_x": uclm_x,
        "uclm_m": uclm_m,
        "uclm_y": uclm_y,
        "uclm_full": uclm_full,
    }


# ---------------------------------------------------------------------------
# 2. Vectorized GPU Ultrasound Augmentations
# ---------------------------------------------------------------------------
def augment_seg_batch_gpu(x_nchw, m_nchw):
    """Ultrasound-safe coupled image+mask augmentation on GPU (no vertical flip)."""
    b, _, h, w = x_nchw.shape
    device = x_nchw.device

    # Horizontal flip (p=0.5)
    flip = torch.rand(b, device=device) < 0.5
    if flip.any():
        x_nchw = torch.where(flip.view(b, 1, 1, 1), torch.flip(x_nchw, [3]), x_nchw)
        m_nchw = torch.where(flip.view(b, 1, 1, 1), torch.flip(m_nchw, [3]), m_nchw)

    # Random small rotation (+/-10 deg), scale (0.85..1.15), shift (+/-8%)
    angles = (torch.rand(b, device=device) * 2 - 1) * (10.0 * np.pi / 180.0)
    scales = 0.85 + torch.rand(b, device=device) * 0.30
    tx = (torch.rand(b, device=device) * 2 - 1) * 0.08
    ty = (torch.rand(b, device=device) * 2 - 1) * 0.08
    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    theta = torch.zeros((b, 2, 3), device=device, dtype=torch.float32)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x_nchw.shape, align_corners=False)
    x_nchw = F.grid_sample(x_nchw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    m_nchw = F.grid_sample(m_nchw, grid, mode="nearest", padding_mode="zeros", align_corners=False)

    # Photometric + ultrasound-specific noise & depth gain jitter
    gamma = (0.84 + torch.rand(b, 1, 1, 1, device=device) * 0.32)
    x_nchw = torch.pow(torch.clamp(x_nchw, 1e-5, 1.0), gamma)
    contrast = 0.80 + torch.rand(b, 1, 1, 1, device=device) * 0.40
    bright = (torch.rand(b, 1, 1, 1, device=device) * 2 - 1) * 0.09
    mean_v = x_nchw.mean(dim=(2, 3), keepdim=True)
    x_nchw = (x_nchw - mean_v) * contrast + mean_v + bright

    # Multiplicative speckle noise (p=0.5)
    speckle_mask = (torch.rand(b, 1, 1, 1, device=device) < 0.5).float()
    speckle = 1.0 + torch.randn(b, 1, h, w, device=device) * 0.06 * speckle_mask
    x_nchw = x_nchw * speckle

    # Subtle vertical TGC depth-attenuation ramp (p=0.5)
    depth = torch.linspace(0.0, 1.0, h, device=device).view(1, 1, h, 1)
    slope = (torch.rand(b, 1, 1, 1, device=device) * 2 - 1) * 0.16 * (
        torch.rand(b, 1, 1, 1, device=device) < 0.5
    ).float()
    x_nchw = x_nchw * (1.0 + slope * (depth - 0.5))

    # Bright scanner caliper/text box occlusion (p=0.45)
    for i in range(b):
        if torch.rand((), device=device) < 0.45:
            bh = int(torch.randint(6, 18, (1,), device=device).item())
            bw = int(torch.randint(16, 54, (1,), device=device).item())
            y0 = int(torch.randint(0, max(1, h - bh), (1,), device=device).item())
            x0 = int(torch.randint(0, max(1, w - bw), (1,), device=device).item())
            x_nchw[i, :, y0 : y0 + bh, x0 : x0 + bw] = float(
                0.82 + torch.rand((), device=device).item() * 0.18
            )

    return torch.clamp(x_nchw, 0.0, 1.0), (m_nchw > 0.5).float()


def augment_image_tensor_gpu(x_nchw, max_rot_deg=8.0):
    """Apply geometric/photometric/speckle ultrasound augmentation to an NCHW image batch."""
    b, _, h, w = x_nchw.shape
    device = x_nchw.device
    angles = (torch.rand(b, device=device) * 2 - 1) * (max_rot_deg * np.pi / 180.0)
    scales = 0.88 + torch.rand(b, device=device) * 0.24
    tx = (torch.rand(b, device=device) * 2 - 1) * 0.06
    ty = (torch.rand(b, device=device) * 2 - 1) * 0.06
    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    theta = torch.zeros((b, 2, 3), device=device, dtype=torch.float32)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x_nchw.shape, align_corners=False)
    x_nchw = F.grid_sample(x_nchw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    gamma = 0.86 + torch.rand(b, 1, 1, 1, device=device) * 0.28
    x_nchw = torch.pow(torch.clamp(x_nchw, 1e-5, 1.0), gamma)
    contrast = 0.84 + torch.rand(b, 1, 1, 1, device=device) * 0.32
    bright = (torch.rand(b, 1, 1, 1, device=device) * 2 - 1) * 0.07
    mean_v = x_nchw.mean(dim=(2, 3), keepdim=True)
    x_nchw = (x_nchw - mean_v) * contrast + mean_v + bright
    speckle = 1.0 + torch.randn(b, 1, h, w, device=device) * 0.05 * (
        torch.rand(b, 1, 1, 1, device=device) < 0.45
    ).float()
    x_nchw = x_nchw * speckle
    for i in range(b):
        if torch.rand((), device=device) < 0.25:
            bh = int(torch.randint(6, 16, (1,), device=device).item())
            bw = int(torch.randint(14, 48, (1,), device=device).item())
            y0 = int(torch.randint(0, max(1, h - bh), (1,), device=device).item())
            x0 = int(torch.randint(0, max(1, w - bw), (1,), device=device).item())
            x_nchw[i, :, y0 : y0 + bh, x0 : x0 + bw] = float(
                0.82 + torch.rand((), device=device).item() * 0.18
            )
    return torch.clamp(x_nchw, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 3. Stage 1 Model: EfficientNetV2-S U-Net with scSE Attention Decoder
# ---------------------------------------------------------------------------
class SCSEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(4, channels // reduction)
        self.cse = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid(),
        )
        self.sse = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cse(x) + x * self.sse(x)


class DecoderStage(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, dropout=0.0):
        super().__init__()
        groups = min(8, out_ch)
        while out_ch % groups != 0:
            groups -= 1
        layers = [
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers += [
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            SCSEBlock(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.block(x)


class EfficientNetV2SUNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = tv.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        self.encoder = tv.efficientnet_v2_s(weights=weights).features
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.bottleneck = nn.Sequential(
            nn.Conv2d(1280, 256, 1, bias=False),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Dropout2d(0.20),
        )
        self.dec4 = DecoderStage(256, 160, 192, dropout=0.10)  # 16x16
        self.dec3 = DecoderStage(192, 64, 128, dropout=0.05)   # 32x32
        self.dec2 = DecoderStage(128, 48, 64)                  # 64x64
        self.dec1 = DecoderStage(64, 24, 32)                   # 128x128
        self.dec0 = DecoderStage(32, 0, 24)                    # 256x256
        self.head = nn.Conv2d(24, 1, 1)

    def forward_logits(self, x_nhwc):
        x = (x_nhwc.permute(0, 3, 1, 2) - self.mean) / self.std
        skips = []
        h = x
        for i, layer in enumerate(self.encoder):
            h = layer(h)
            if i in (1, 2, 3, 5):
                skips.append(h)
        s1, s2, s3, s4 = skips
        b = self.bottleneck(h)
        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, None)
        return self.head(d0).permute(0, 2, 3, 1)  # (B, 256, 256, 1)

    def forward(self, x_nhwc):
        return torch.sigmoid(self.forward_logits(x_nhwc))


def seg_hybrid_loss(logits_nhwc, targets_nhwc):
    """BCEWithLogits + Focal Tversky + Per-Image Lesion Dice + Empty Normal FP penalty."""
    logits = logits_nhwc.permute(0, 3, 1, 2).float()
    targets = targets_nhwc.permute(0, 3, 1, 2).float()
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)

    y_sum = targets.sum(dim=(1, 2, 3))
    has_lesion = (y_sum > 0.5).float()
    is_empty = 1.0 - has_lesion

    # Focal Tversky on lesion images
    tp = (probs * targets).sum(dim=(1, 2, 3))
    fp = (probs * (1.0 - targets)).sum(dim=(1, 2, 3))
    fn = ((1.0 - probs) * targets).sum(dim=(1, 2, 3))
    tversky = (tp + 1.0) / (tp + 0.4 * fp + 0.6 * fn + 1.0)
    ft_loss = (torch.pow(1.0 - tversky, 1.33) * has_lesion).sum() / torch.clamp(has_lesion.sum(), min=1.0)

    # Per-image soft Dice on lesion images
    inter = 2.0 * tp + 1.0
    denom = y_sum + probs.sum(dim=(1, 2, 3)) + 1.0
    lesion_dice_loss = ((1.0 - inter / denom) * has_lesion).sum() / torch.clamp(has_lesion.sum(), min=1.0)

    # Strong penalty on false predictions on empty (normal) images
    mean_fp = probs.mean(dim=(1, 2, 3))
    empty_fp_loss = (mean_fp * is_empty).sum() / torch.clamp(is_empty.sum(), min=1.0)

    return 0.35 * bce + 0.35 * ft_loss + 0.30 * lesion_dice_loss + 1.8 * empty_fp_loss


@torch.no_grad()
def predict_seg_tta_pt(model, x_np, device, batch_size=16):
    model.eval()
    preds = []
    for i in range(0, len(x_np), batch_size):
        xb = torch.from_numpy(x_np[i : i + batch_size]).to(device)
        xb_flip = torch.flip(xb, [2])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p1 = model(xb)
            p2 = torch.flip(model(xb_flip), [2])
        preds.append((0.5 * (p1 + p2)).float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def _eval_seg_metrics(y_true_m, probs, y_cls, min_blob_pixels=64):
    normal_idx = CLASSES.index("normal")
    lesion_dice, lesion_iou, benign_d, mal_d = [], [], [], []
    normal_empty, normal_clean, normal_fp = [], [], []
    for i in range(len(probs)):
        clean, area, _ = filter_small_components(
            probs[i, ..., 0], threshold=MASK_THRESHOLD, min_pixels=min_blob_pixels
        )
        if y_cls[i] == normal_idx:
            normal_empty.append(float(not clean.any()))
            normal_clean.append(float(area < 0.005))
            normal_fp.append(area)
        else:
            t = y_true_m[i, ..., 0].ravel()
            p = clean.astype(np.float32).ravel()
            inter = float((t * p).sum())
            tot = float(t.sum() + p.sum())
            d = 1.0 if tot == 0 else (2.0 * inter / tot)
            iou = 1.0 if tot == 0 else (inter / (tot - inter))
            lesion_dice.append(d)
            lesion_iou.append(iou)
            if y_cls[i] == CLASSES.index("benign"):
                benign_d.append(d)
            else:
                mal_d.append(d)

    ld = float(np.mean(lesion_dice)) if lesion_dice else 0.0
    nc = float(np.mean(normal_clean)) if normal_clean else 1.0
    nfp = float(np.mean(normal_fp)) if normal_fp else 0.0
    score = ld - 0.15 * (1.0 - nc) - 1.0 * nfp
    return {
        "seg_score": score,
        "lesion_dice": ld,
        "lesion_dice_median": float(np.median(lesion_dice)) if lesion_dice else 0.0,
        "lesion_iou": float(np.mean(lesion_iou)) if lesion_iou else 0.0,
        "benign_dice": float(np.mean(benign_d)) if benign_d else 0.0,
        "malignant_dice": float(np.mean(mal_d)) if mal_d else 0.0,
        "lesion_missed_pct": float(np.mean([d < 0.1 for d in lesion_dice]) * 100.0) if lesion_dice else 0.0,
        "normal_left_empty_pct": float(np.mean(normal_empty) * 100.0) if normal_empty else 100.0,
        "normal_mean_false_area_pct": nfp * 100.0,
    }


def train_stage1_5fold(data, epochs=24, batch_size=16, ckpt_dir=CKPT_DIR):
    os.makedirs(ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    busi_x, busi_m, busi_y, folds = data["busi_x"], data["busi_m"], data["busi_y"], data["folds"]
    bra_x, bra_m, bra_y = data["bra_x"], data["bra_m"], data["bra_y"]
    uclm_x, uclm_m, uclm_y = data["uclm_x"], data["uclm_m"], data["uclm_y"]

    oof_masks = np.zeros_like(busi_m, dtype=np.float32)
    fold_scores, fold_best_epochs = [], []

    for k in range(5):
        val_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]

        # Build fold BUSI pool with 2.5x normal oversampling to curb shadow false positives
        tr_norm = tr_idx[busi_y[tr_idx] == CLASSES.index("normal")]
        busi_pool_idx = np.concatenate([tr_idx, tr_norm, tr_norm])

        # Normal indices in UCLM for balanced sampling
        uclm_norm = np.where(uclm_y == CLASSES.index("normal"))[0]
        uclm_les = np.where(uclm_y != CLASSES.index("normal"))[0]

        model = EfficientNetV2SUNet(pretrained=True).to(device)
        opt = torch.optim.AdamW(
            [
                {"params": model.encoder.parameters(), "lr": 2.2e-4},
                {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": 1.0e-3},
            ],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)

        rng = np.random.default_rng(SEED + k)
        steps_per_epoch = 80
        best_score = -1e9
        best_epoch = 1
        best_state = None
        t0 = time.time()

        print(f"\n=== Stage 1 Segmenter Fold {k+1}/5 (val={len(val_idx)}) ===")
        for ep in range(epochs):
            model.train()
            losses = []
            for _ in range(steps_per_epoch):
                n_busi = max(1, int(round(batch_size * 0.50)))
                n_bra = max(1, int(round(batch_size * 0.30))) if len(bra_x) > 0 else 0
                n_uclm = batch_size - n_busi - n_bra if len(uclm_x) > 0 else 0

                xs, ms = [], []
                bi = rng.choice(busi_pool_idx, size=n_busi, replace=True)
                xs.append(busi_x[bi])
                ms.append(busi_m[bi])
                if n_bra > 0:
                    ri = rng.integers(0, len(bra_x), size=n_bra)
                    xs.append(bra_x[ri])
                    ms.append(bra_m[ri])
                if n_uclm > 0:
                    half_n = n_uclm // 2
                    ui1 = rng.choice(uclm_norm, size=max(1, half_n), replace=True)
                    ui2 = rng.choice(uclm_les, size=max(0, n_uclm - len(ui1)), replace=True)
                    ui = np.concatenate([ui1, ui2]) if len(ui2) > 0 else ui1
                    xs.append(uclm_x[ui[:n_uclm]])
                    ms.append(uclm_m[ui[:n_uclm]])

                xb_np = np.concatenate(xs, axis=0)
                mb_np = np.concatenate(ms, axis=0)
                xb = torch.from_numpy(xb_np).to(device).permute(0, 3, 1, 2)
                mb = torch.from_numpy(mb_np).to(device).permute(0, 3, 1, 2)
                xb_aug, mb_aug = augment_seg_batch_gpu(xb, mb)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model.forward_logits(xb_aug.permute(0, 2, 3, 1))
                    loss = seg_hybrid_loss(logits, mb_aug.permute(0, 2, 3, 1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.item()))

            sched.step()
            if ep >= 6 or (ep + 1) % 3 == 0:
                val_probs = predict_seg_tta_pt(model, busi_x[val_idx], device, batch_size=16)
                m = _eval_seg_metrics(busi_m[val_idx], val_probs, busi_y[val_idx])
                if m["seg_score"] > best_score:
                    best_score = m["seg_score"]
                    best_epoch = ep + 1
                    best_state = {k_: v.detach().cpu().clone() for k_, v in model.state_dict().items()}
                if (ep + 1) in (6, 12, 18, epochs):
                    print(
                        f"  ep {ep+1:02d}/{epochs}: loss={np.mean(losses):.4f} "
                        f"val_dice={m['lesion_dice']:.3f} normal_empty={m['normal_left_empty_pct']:.1f}% "
                        f"best={best_score:.3f}"
                    )

        model.load_state_dict(best_state)
        ckpt_path = os.path.join(ckpt_dir, f"seg_fold{k}.pt")
        torch.save({"state_dict": best_state, "best_score": best_score, "best_epoch": best_epoch}, ckpt_path)
        val_oof = predict_seg_tta_pt(model, busi_x[val_idx], device, batch_size=16)
        oof_masks[val_idx] = val_oof
        fold_scores.append(best_score)
        fold_best_epochs.append(best_epoch)
        print(f"  Fold {k+1} done in {(time.time() - t0)/60:.1f} min | best_score={best_score:.4f} (ep {best_epoch})")
        del model
        torch.cuda.empty_cache()

    oof_metrics = _eval_seg_metrics(busi_m, oof_masks, busi_y)
    print("\n=== Stage 1 Full 624-Image BUSI OOF Segmentation ===")
    print(json.dumps(oof_metrics, indent=2))

    # Precompute 5-fold averaged masks on BUS-BRA & BUS-UCLM so Stage 2 uses predicted masks cleanly
    print("Generating 5-fold averaged segmenter masks on BUS-BRA & BUS-UCLM ...")
    bra_masks = np.zeros_like(bra_m, dtype=np.float32)
    uclm_masks = np.zeros_like(uclm_m, dtype=np.float32)
    for k in range(5):
        m_net = EfficientNetV2SUNet(pretrained=False).to(device)
        m_net.load_state_dict(torch.load(os.path.join(ckpt_dir, f"seg_fold{k}.pt"), map_location=device)["state_dict"])
        if len(bra_x) > 0:
            bra_masks += predict_seg_tta_pt(m_net, bra_x, device, batch_size=24) / 5.0
        if len(uclm_x) > 0:
            uclm_masks += predict_seg_tta_pt(m_net, uclm_x, device, batch_size=24) / 5.0
        del m_net
        torch.cuda.empty_cache()

    np.savez_compressed(
        os.path.join(ckpt_dir, "seg_oof_cache.npz"),
        oof_masks=oof_masks,
        bra_masks=bra_masks,
        uclm_masks=uclm_masks,
    )
    with open(os.path.join(ckpt_dir, "seg_oof_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"oof_624": oof_metrics, "fold_scores": fold_scores, "fold_best_epochs": fold_best_epochs}, f, indent=2)
    return oof_masks, bra_masks, uclm_masks, oof_metrics


# ---------------------------------------------------------------------------
# 4. Stage 2 Model: Dual-View (Full + Native ROI + BI-RADS Morph) Backbones
# ---------------------------------------------------------------------------
def _make_backbone(name, pretrained=True):
    if name == "convnext_tiny":
        weights = tv.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        m = tv.convnext_tiny(weights=weights)
        return m.features, None, 768
    if name == "efficientnet_v2_s":
        weights = tv.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        m = tv.efficientnet_v2_s(weights=weights)
        return m.features, None, 1280
    if name == "swin_v2_t":
        weights = tv.Swin_V2_T_Weights.DEFAULT if pretrained else None
        m = tv.swin_v2_t(weights=weights)
        return m.features, nn.Sequential(m.norm, m.permute), 768
    if name == "densenet121":
        weights = tv.DenseNet121_Weights.DEFAULT if pretrained else None
        m = tv.densenet121(weights=weights)
        return m.features, None, 1024
    if name == "resnet50":
        weights = tv.ResNet50_Weights.DEFAULT if pretrained else None
        m = tv.resnet50(weights=weights)
        return nn.Sequential(*list(m.children())[:-2]), None, 2048
    raise ValueError(f"Unsupported backbone: {name}")


class DualViewMaskClassifier(nn.Module):
    """Dual-view (full + native ROI + mask-guided pooling + 8-d BI-RADS morphology) classifier."""

    def __init__(self, backbone_name, pretrained=True, num_classes=len(CLASSES), morph_dim=MORPH_DIM):
        super().__init__()
        self.backbone_name = backbone_name
        self.features, self.tail, self.feat_dim = _make_backbone(backbone_name, pretrained=pretrained)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        in_dim = self.feat_dim * 3 + morph_dim
        self.head_norm = nn.BatchNorm1d(in_dim)
        self.drop1 = nn.Dropout(0.35)
        self.fc1 = nn.Linear(in_dim, 256)
        self.drop2 = nn.Dropout(0.25)
        self.fc2 = nn.Linear(256, num_classes)

    def encode(self, x_nhwc):
        x = (x_nhwc.permute(0, 3, 1, 2) - self.mean) / self.std
        f = self.features(x)
        if self.tail is not None:
            f = self.tail(f)
        return f  # (B, C, 8, 8)

    def forward_from_features(self, f_full, f_roi, mask_nhwc, morph):
        m8 = F.avg_pool2d(mask_nhwc.permute(0, 3, 1, 2), kernel_size=32, stride=32)
        gap_full = f_full.mean(dim=(2, 3))
        gap_lesion = (f_full * m8).mean(dim=(2, 3))
        gap_roi = f_roi.mean(dim=(2, 3))
        fused = torch.cat([gap_full, gap_lesion, gap_roi, morph], dim=1)
        x = self.head_norm(fused)
        x = F.relu(self.fc1(self.drop1(x)))
        logits = self.fc2(self.drop2(x))
        return logits

    def forward_logits(self, img_full, mask_nhwc, img_roi, morph):
        f_full = self.encode(img_full)
        f_roi = self.encode(img_roi)
        return self.forward_from_features(f_full, f_roi, mask_nhwc, morph)

    def forward(self, img_full, mask_nhwc, img_roi, morph):
        f_full = self.encode(img_full)
        f_roi = self.encode(img_roi)
        logits = self.forward_from_features(f_full, f_roi, mask_nhwc, morph)
        probs = F.softmax(logits, dim=1)
        return probs, f_full.permute(0, 2, 3, 1)


class ImageOnlyClassifier(nn.Module):
    """Pure image classifier sharing the 4-arg ONNX signature to break mask-shortcut errors."""

    def __init__(self, backbone_name, pretrained=True, num_classes=len(CLASSES)):
        super().__init__()
        self.backbone_name = backbone_name
        self.features, self.tail, self.feat_dim = _make_backbone(backbone_name, pretrained=pretrained)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.head_norm = nn.BatchNorm1d(self.feat_dim)
        self.drop1 = nn.Dropout(0.35)
        self.fc1 = nn.Linear(self.feat_dim, 256)
        self.drop2 = nn.Dropout(0.25)
        self.fc2 = nn.Linear(256, num_classes)

    def encode(self, x_nhwc):
        x = (x_nhwc.permute(0, 3, 1, 2) - self.mean) / self.std
        f = self.features(x)
        if self.tail is not None:
            f = self.tail(f)
        return f

    def forward_logits(self, img_full, mask_nhwc=None, img_roi=None, morph=None):
        f_full = self.encode(img_full)
        gap = f_full.mean(dim=(2, 3))
        x = self.head_norm(gap)
        x = F.relu(self.fc1(self.drop1(x)))
        return self.fc2(self.drop2(x))

    def forward(self, img_full, mask_nhwc, img_roi, morph):
        f_full = self.encode(img_full)
        gap = f_full.mean(dim=(2, 3))
        x = self.head_norm(gap)
        x = F.relu(self.fc1(self.drop1(x)))
        logits = self.fc2(self.drop2(x))
        return F.softmax(logits, dim=1), f_full.permute(0, 2, 3, 1)


def _precompute_roi_and_morph(full_list, masks_np):
    n = len(full_list)
    rois = np.empty((n, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    morphs = np.empty((n, MORPH_DIM), dtype=np.float32)
    for i in range(n):
        rois[i], morphs[i] = extract_lesion_roi_and_morph(full_list[i], masks_np[i, ..., 0])
    return rois, morphs


def _compute_mixed_weights(y_busi, y_bra, y_uclm, malignant_boost=1.15, busi_share=0.50):
    """Inverse-frequency balanced class weights under balanced batch sampling."""
    p_busi = np.bincount(y_busi, minlength=3).astype(np.float64)
    p_busi /= max(1.0, p_busi.sum())
    p_bra = np.bincount(y_bra, minlength=3).astype(np.float64) / max(1, len(y_bra)) if len(y_bra) else p_busi
    p_uclm = np.bincount(y_uclm, minlength=3).astype(np.float64) / max(1, len(y_uclm)) if len(y_uclm) else p_busi
    ext_share = 0.5 * (1.0 - busi_share)
    freq = busi_share * p_busi + ext_share * p_bra + ext_share * p_uclm
    w = 1.0 / np.maximum(freq * 3.0, 1e-6)
    w[2] *= float(malignant_boost)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict_cls_tta_pt(model, x_full, masks, roi, morph, device, batch_size=16):
    model.eval()
    probs_out = []
    # Also prepare flipped versions once (morph is exact symmetric under H-flip)
    for i in range(0, len(x_full), batch_size):
        sl = slice(i, i + batch_size)
        xf = torch.from_numpy(x_full[sl]).to(device)
        mf = torch.from_numpy(masks[sl]).to(device)
        rf = torch.from_numpy(roi[sl]).to(device)
        mp = torch.from_numpy(morph[sl]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p1, _ = model(xf, mf, rf, mp)
            p2, _ = model(torch.flip(xf, [2]), torch.flip(mf, [2]), torch.flip(rf, [2]), mp)
        probs_out.append((0.5 * (p1 + p2)).float().cpu().numpy())
    return np.concatenate(probs_out, axis=0)


def _cls_metrics(y_true, probs):
    preds = probs.argmax(axis=1)
    rep = classification_report(
        y_true, preds, labels=[0, 1, 2], target_names=CLASSES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2])
    eps = 1e-7
    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], eps, 1.0)).mean())
    return {
        "accuracy": float(rep["accuracy"]),
        "macro_f1": float(rep["macro avg"]["f1-score"]),
        "nll": nll,
        "malignant_called_normal": int(cm[2, 0]),
        "confusion_matrix": cm.tolist(),
        "per_class": {c: float(rep[c]["f1-score"]) for c in CLASSES},
    }


class ModelEMA:
    def __init__(self, model, decay=0.992):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.copy_(v * self.decay + src * (1.0 - self.decay))
            else:
                v.copy_(src)


def train_stage2_backbone(backbone_name, data, seg_cache, epochs=22, batch_size=16, ckpt_dir=CKPT_DIR):
    os.makedirs(ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    busi_x, busi_y, folds = data["busi_x"], data["busi_y"], data["folds"]
    bra_x, bra_y = data["bra_x"], data["bra_y"]
    uclm_x, uclm_y = data["uclm_x"], data["uclm_y"]

    busi_m = seg_cache["oof_masks"]
    bra_m = seg_cache["bra_masks"]
    uclm_m = seg_cache["uclm_masks"]

    print(f"\nPrecomputing native-resolution ROI & BI-RADS morphology for [{backbone_name}] ...")
    busi_roi, busi_morph = _precompute_roi_and_morph(data["busi_full"], busi_m)
    bra_roi, bra_morph = _precompute_roi_and_morph(data["bra_full"], bra_m)
    uclm_roi, uclm_morph = _precompute_roi_and_morph(data["uclm_full"], uclm_m)

    oof_probs = np.zeros((len(busi_x), len(CLASSES)), dtype=np.float32)
    fold_best_epochs = []

    for k in range(5):
        val_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]

        cls_w = _compute_mixed_weights(busi_y[tr_idx], bra_y, uclm_y).to(device)
        model = DualViewMaskClassifier(backbone_name, pretrained=True).to(device)

        head_params = [p for n, p in model.named_parameters() if not n.startswith("features.") and not n.startswith("tail.")]
        bb_params = [p for n, p in model.named_parameters() if n.startswith("features.") or n.startswith("tail.")]

        # 2-epoch head warmup with frozen pretrained backbone before unfreezing
        for p in bb_params:
            p.requires_grad_(False)
        ema = ModelEMA(model, decay=0.992)

        bb_lr = 6e-5 if backbone_name in ("convnext_tiny", "swin_v2_t") else 1.2e-4
        opt = torch.optim.AdamW(
            [
                {"params": bb_params, "lr": bb_lr},
                {"params": head_params, "lr": 6e-4},
            ],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, epochs - 2), eta_min=2e-6
        )

        rng = np.random.default_rng(SEED + 100 + k)
        steps_per_epoch = 75
        best_sel = -1e9
        best_epoch = 1
        best_state = None
        best_metrics = None
        t0 = time.time()

        print(f"=== Stage 2 [{backbone_name}] Fold {k+1}/5 (train={len(tr_idx)}, val={len(val_idx)}) ===")
        for ep in range(epochs):
            if ep == 2:
                for p in bb_params:
                    p.requires_grad_(True)
                ema = ModelEMA(model, decay=0.992)

            model.train()
            losses = []
            # Light mixup in middle epochs (off in final 5 epochs for sharp boundaries)
            use_mixup = 2 <= ep < (epochs - 5)

            for _ in range(steps_per_epoch):
                n_busi = max(1, int(round(batch_size * 0.50)))
                n_bra = max(1, int(round(batch_size * 0.25))) if len(bra_x) > 0 else 0
                n_uclm = batch_size - n_busi - n_bra if len(uclm_x) > 0 else 0

                bi = rng.choice(tr_idx, size=n_busi, replace=True)
                xs = [busi_x[bi]]
                ms = [busi_m[bi]]
                rs = [busi_roi[bi]]
                mps = [busi_morph[bi]]
                ys = [busi_y[bi]]
                dom_w = [np.full(n_busi, 1.25, dtype=np.float32)]

                if n_bra > 0:
                    ri = rng.integers(0, len(bra_x), size=n_bra)
                    xs.append(bra_x[ri]); ms.append(bra_m[ri])
                    rs.append(bra_roi[ri]); mps.append(bra_morph[ri])
                    ys.append(bra_y[ri])
                    dom_w.append(np.ones(n_bra, dtype=np.float32))
                if n_uclm > 0:
                    ui = rng.integers(0, len(uclm_x), size=n_uclm)
                    xs.append(uclm_x[ui]); ms.append(uclm_m[ui])
                    rs.append(uclm_roi[ui]); mps.append(uclm_morph[ui])
                    ys.append(uclm_y[ui])
                    dom_w.append(np.ones(n_uclm, dtype=np.float32))

                xb = torch.from_numpy(np.concatenate(xs)).to(device).permute(0, 3, 1, 2)
                mb = torch.from_numpy(np.concatenate(ms)).to(device).permute(0, 3, 1, 2)
                rb = torch.from_numpy(np.concatenate(rs)).to(device).permute(0, 3, 1, 2)
                mpb = torch.from_numpy(np.concatenate(mps)).to(device)
                yb = torch.from_numpy(np.concatenate(ys)).long().to(device)
                dwb = torch.from_numpy(np.concatenate(dom_w)).to(device)

                # Coupled augmentation for full+mask, independent slight crop jitter for ROI
                xb_a, mb_a = augment_seg_batch_gpu(xb, mb)
                flip_r = torch.rand(len(rb), device=device) < 0.5
                if flip_r.any():
                    rb = torch.where(flip_r.view(-1, 1, 1, 1), torch.flip(rb, [3]), rb)
                rb_a = augment_image_tensor_gpu(rb, max_rot_deg=6.0)

                # Regularize against mask failure (12% zero mask jitter)
                drop = torch.rand(len(mb_a), 1, 1, 1, device=device) < 0.12
                mb_a = torch.where(drop, torch.zeros_like(mb_a), mb_a)

                # Label smoothing target
                target = torch.full((len(yb), len(CLASSES)), 0.05 / (len(CLASSES) - 1), device=device)
                target.scatter_(1, yb.unsqueeze(1), 0.95)
                sw = cls_w[yb] * dwb

                xb_nhwc = xb_a.permute(0, 2, 3, 1)
                mb_nhwc = mb_a.permute(0, 2, 3, 1)
                rb_nhwc = rb_a.permute(0, 2, 3, 1)

                if use_mixup and torch.rand((), device=device) < 0.30:
                    lam = float(np.random.beta(0.2, 0.2))
                    perm = torch.randperm(len(yb), device=device)
                    xb_nhwc = lam * xb_nhwc + (1 - lam) * xb_nhwc[perm]
                    mb_nhwc = lam * mb_nhwc + (1 - lam) * mb_nhwc[perm]
                    rb_nhwc = lam * rb_nhwc + (1 - lam) * rb_nhwc[perm]
                    mpb = lam * mpb + (1 - lam) * mpb[perm]
                    target = lam * target + (1 - lam) * target[perm]
                    sw = lam * sw + (1 - lam) * sw[perm]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model.forward_logits(xb_nhwc, mb_nhwc, rb_nhwc, mpb)
                    log_p = F.log_softmax(logits.float(), dim=1)
                    per_sample = -(target * log_p).sum(dim=1) * sw
                    loss = per_sample.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ema.update(model)
                losses.append(float(loss.item()))

            if ep >= 2:
                sched.step()
            if ep >= 4:
                val_p = predict_cls_tta_pt(
                    ema.ema, busi_x[val_idx], busi_m[val_idx], busi_roi[val_idx], busi_morph[val_idx], device
                )
                m = _cls_metrics(busi_y[val_idx], val_p)
                sel = 0.65 * m["macro_f1"] + 0.35 * m["accuracy"] - 0.10 * m["nll"] - 0.05 * m["malignant_called_normal"]
                if sel > best_sel:
                    best_sel = sel
                    best_epoch = ep + 1
                    best_state = {k_: v.detach().cpu().clone() for k_, v in ema.ema.state_dict().items()}
                    best_metrics = m
                if (ep + 1) in (6, 12, 18, epochs):
                    print(
                        f"  ep {ep+1:02d}/{epochs}: loss={np.mean(losses):.4f} "
                        f"val_acc={m['accuracy']:.3f} val_f1={m['macro_f1']:.3f} "
                        f"nll={m['nll']:.3f} mal->norm={m['malignant_called_normal']}"
                    )

        eval_net = DualViewMaskClassifier(backbone_name, pretrained=False).to(device)
        eval_net.load_state_dict(best_state)
        fold_p = predict_cls_tta_pt(
            eval_net, busi_x[val_idx], busi_m[val_idx], busi_roi[val_idx], busi_morph[val_idx], device
        )
        oof_probs[val_idx] = fold_p
        torch.save(
            {"state_dict": best_state, "backbone": backbone_name, "best_metrics": best_metrics, "best_epoch": best_epoch},
            os.path.join(ckpt_dir, f"cls_{backbone_name}_fold{k}.pt"),
        )
        fold_best_epochs.append(best_epoch)
        print(
            f"  Fold {k+1} ({(time.time()-t0)/60:.1f} min) best val_acc={best_metrics['accuracy']:.3f} "
            f"val_f1={best_metrics['macro_f1']:.3f} (ep {best_epoch})"
        )
        del model, ema, eval_net
        torch.cuda.empty_cache()

    full_oof = _cls_metrics(busi_y, oof_probs)
    print(f"\n=== [{backbone_name}] Full 624 BUSI OOF Metrics ===")
    print(json.dumps(full_oof, indent=2))
    np.savez_compressed(
        os.path.join(ckpt_dir, f"cls_{backbone_name}_oof.npz"),
        oof_probs=oof_probs,
        best_epochs=np.array(fold_best_epochs, dtype=np.int32),
    )
    return oof_probs, full_oof


@torch.no_grad()
def _predict_imgonly_tta_pt(model, x_full, device, batch_size=16):
    model.eval()
    probs_out = []
    dummy_m = torch.zeros((batch_size, IMG_SIZE, IMG_SIZE, 1), device=device)
    dummy_mp = torch.zeros((batch_size, MORPH_DIM), device=device)
    for i in range(0, len(x_full), batch_size):
        xf = torch.from_numpy(x_full[i : i + batch_size]).to(device)
        cur = len(xf)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p1, _ = model(xf, dummy_m[:cur], xf, dummy_mp[:cur])
            xf_f = torch.flip(xf, [2])
            p2, _ = model(xf_f, dummy_m[:cur], xf_f, dummy_mp[:cur])
        probs_out.append((0.5 * (p1 + p2)).float().cpu().numpy())
    return np.concatenate(probs_out, axis=0)


def train_stage2_imgonly(backbone_name, data, epochs=20, batch_size=16, ckpt_dir=CKPT_DIR):
    """Train 5-fold ImageOnlyClassifier across identical BUSI folds to eliminate mask-shortcut errors."""
    os.makedirs(ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    busi_x, busi_y, folds = data["busi_x"], data["busi_y"], data["folds"]
    bra_x, bra_y = data["bra_x"], data["bra_y"]
    uclm_x, uclm_y = data["uclm_x"], data["uclm_y"]

    oof_probs = np.zeros((len(busi_x), len(CLASSES)), dtype=np.float32)
    fold_best_epochs = []

    for k in range(5):
        val_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]

        cls_w = _compute_mixed_weights(busi_y[tr_idx], bra_y, uclm_y, malignant_boost=1.0, busi_share=0.60).to(device)
        model = ImageOnlyClassifier(backbone_name, pretrained=True).to(device)

        head_params = [p for n, p in model.named_parameters() if not n.startswith("features.") and not n.startswith("tail.")]
        bb_params = [p for n, p in model.named_parameters() if n.startswith("features.") or n.startswith("tail.")]
        for p in bb_params:
            p.requires_grad_(False)
        ema = ModelEMA(model, decay=0.992)

        bb_lr = 6e-5 if backbone_name in ("convnext_tiny", "swin_v2_t") else 1.2e-4
        opt = torch.optim.AdamW(
            [{"params": bb_params, "lr": bb_lr}, {"params": head_params, "lr": 6e-4}],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, epochs - 2), eta_min=2e-6
        )

        rng = np.random.default_rng(SEED + 300 + k)
        steps_per_epoch = 75
        best_sel = -1e9
        best_epoch = 1
        best_state = None
        best_metrics = None
        t0 = time.time()

        print(f"=== Stage 2 Image-Only [{backbone_name}] Fold {k+1}/5 (train={len(tr_idx)}, val={len(val_idx)}) ===")
        for ep in range(epochs):
            if ep == 2:
                for p in bb_params:
                    p.requires_grad_(True)
                ema = ModelEMA(model, decay=0.992)

            model.train()
            losses = []
            use_mixup = 2 <= ep < (epochs - 5)

            for _ in range(steps_per_epoch):
                n_busi = max(1, int(round(batch_size * 0.60)))
                n_bra = max(1, int(round(batch_size * 0.20))) if len(bra_x) > 0 else 0
                n_uclm = batch_size - n_busi - n_bra if len(uclm_x) > 0 else 0

                bi = rng.choice(tr_idx, size=n_busi, replace=True)
                xs, ys = [busi_x[bi]], [busi_y[bi]]
                dom_w = [np.full(n_busi, 1.35, dtype=np.float32)]

                if n_bra > 0:
                    ri = rng.integers(0, len(bra_x), size=n_bra)
                    xs.append(bra_x[ri]); ys.append(bra_y[ri])
                    dom_w.append(np.ones(n_bra, dtype=np.float32))
                if n_uclm > 0:
                    ui = rng.integers(0, len(uclm_x), size=n_uclm)
                    xs.append(uclm_x[ui]); ys.append(uclm_y[ui])
                    dom_w.append(np.ones(n_uclm, dtype=np.float32))

                xb = torch.from_numpy(np.concatenate(xs)).to(device).permute(0, 3, 1, 2)
                yb = torch.from_numpy(np.concatenate(ys)).long().to(device)
                dwb = torch.from_numpy(np.concatenate(dom_w)).to(device)

                flip = torch.rand(len(xb), device=device) < 0.5
                if flip.any():
                    xb = torch.where(flip.view(-1, 1, 1, 1), torch.flip(xb, [3]), xb)
                xb_a = augment_image_tensor_gpu(xb, max_rot_deg=10.0)

                target = torch.full((len(yb), len(CLASSES)), 0.05 / (len(CLASSES) - 1), device=device)
                target.scatter_(1, yb.unsqueeze(1), 0.95)
                sw = cls_w[yb] * dwb
                xb_nhwc = xb_a.permute(0, 2, 3, 1)

                if use_mixup and torch.rand((), device=device) < 0.25:
                    lam = float(np.random.beta(0.2, 0.2))
                    perm = torch.randperm(len(yb), device=device)
                    xb_nhwc = lam * xb_nhwc + (1 - lam) * xb_nhwc[perm]
                    target = lam * target + (1 - lam) * target[perm]
                    sw = lam * sw + (1 - lam) * sw[perm]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model.forward_logits(xb_nhwc)
                    loss = (-(target * F.log_softmax(logits.float(), dim=1)).sum(dim=1) * sw).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ema.update(model)
                losses.append(float(loss.item()))

            if ep >= 2:
                sched.step()
            if ep >= 4:
                val_p = _predict_imgonly_tta_pt(ema.ema, busi_x[val_idx], device)
                m = _cls_metrics(busi_y[val_idx], val_p)
                sel = 0.65 * m["macro_f1"] + 0.35 * m["accuracy"] - 0.10 * m["nll"] - 0.05 * m["malignant_called_normal"]
                if sel > best_sel:
                    best_sel = sel
                    best_epoch = ep + 1
                    best_state = {k_: v.detach().cpu().clone() for k_, v in ema.ema.state_dict().items()}
                    best_metrics = m
                if (ep + 1) in (6, 12, 18, epochs):
                    print(
                        f"  ep {ep+1:02d}/{epochs}: loss={np.mean(losses):.4f} "
                        f"val_acc={m['accuracy']:.3f} val_f1={m['macro_f1']:.3f} "
                        f"nll={m['nll']:.3f} mal->norm={m['malignant_called_normal']}"
                    )

        eval_net = ImageOnlyClassifier(backbone_name, pretrained=False).to(device)
        eval_net.load_state_dict(best_state)
        oof_probs[val_idx] = _predict_imgonly_tta_pt(eval_net, busi_x[val_idx], device)
        torch.save(
            {"state_dict": best_state, "backbone": backbone_name, "best_metrics": best_metrics, "best_epoch": best_epoch},
            os.path.join(ckpt_dir, f"cls_imgonly_{backbone_name}_fold{k}.pt"),
        )
        fold_best_epochs.append(best_epoch)
        print(
            f"  Fold {k+1} ({(time.time()-t0)/60:.1f} min) best val_acc={best_metrics['accuracy']:.3f} "
            f"val_f1={best_metrics['macro_f1']:.3f} (ep {best_epoch})"
        )
        del model, ema, eval_net
        torch.cuda.empty_cache()

    full_oof = _cls_metrics(busi_y, oof_probs)
    print(f"\n=== [imgonly_{backbone_name}] Full 624 BUSI OOF Metrics ===")
    print(json.dumps(full_oof, indent=2))
    np.savez_compressed(
        os.path.join(ckpt_dir, f"cls_imgonly_{backbone_name}_oof.npz"),
        oof_probs=oof_probs,
        best_epochs=np.array(fold_best_epochs, dtype=np.int32),
    )
    return oof_probs, full_oof


# ---------------------------------------------------------------------------
# 5. OOF Ensemble Optimization & Calibration
# ---------------------------------------------------------------------------
def optimize_oof_and_calibrate(backbones, data, seg_cache, ckpt_dir=CKPT_DIR):
    busi_y = data["busi_y"]
    oof_masks = seg_cache["oof_masks"]

    probs_by_bb = {}
    for bb in backbones:
        p = np.load(os.path.join(ckpt_dir, f"cls_{bb}_oof.npz"))["oof_probs"]
        probs_by_bb[bb] = p
        m = _cls_metrics(busi_y, p)
        print(f"OOF [{bb:18s}]: acc={m['accuracy']:.4f} | macro_f1={m['macro_f1']:.4f} | nll={m['nll']:.4f} | mal->norm={m['malignant_called_normal']}")

    stack = np.stack([probs_by_bb[bb] for bb in backbones], axis=0)
    # Equal weights across active models
    w_opt = np.ones(len(backbones), dtype=np.float64) / float(max(1, len(backbones)))
    weights = {bb: float(round(float(w), 4)) for bb, w in zip(backbones, w_opt)}

    blend_oof = np.tensordot(w_opt, stack, axes=(0, 0)).astype(np.float32)
    ens_metrics = _cls_metrics(busi_y, blend_oof)
    print("\n=== OOF ENSEMBLE BEFORE TEMPERATURE ===")
    print("Weights:", weights)
    print(json.dumps(ens_metrics, indent=2))

    # Calibrate temperature + review thresholds strictly on 624 OOF predictions
    cal = fit_temperature(blend_oof, busi_y)
    cal_oof = apply_temperature(blend_oof, temperature=cal["temperature"])
    review_cfg = tune_review_thresholds(cal_oof, oof_masks, busi_y, CLASSES)
    cal_bundle = {**cal, **review_cfg}

    summary = {
        "weights": weights,
        "oof_metrics": ens_metrics,
        "calibration": cal_bundle,
    }
    with open(os.path.join(ckpt_dir, "oof_ensemble_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary, blend_oof


# ---------------------------------------------------------------------------
# 6. ONNX Export (Multi-Fold Segmenter + Multi-Backbone Classifier Ensemble)
# ---------------------------------------------------------------------------
class SegEnsembleOnnx(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x_nhwc):
        acc = self.models[0](x_nhwc)
        for m in self.models[1:]:
            acc = acc + m(x_nhwc)
        return acc / float(len(self.models))


class DualClsEnsembleOnnx(nn.Module):
    """Exports weighted classifier ensemble + primary backbone conv_out & exact Grad-CAM."""

    def __init__(self, members, weights):
        """members: list of nn.Module(DualViewMaskClassifier), first is primary for Grad-CAM."""
        super().__init__()
        self.members = nn.ModuleList(members)
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))

        p0 = members[0]
        bn = p0.head_norm
        inv_std = 1.0 / torch.sqrt(bn.running_var + bn.eps)
        scale = bn.weight * inv_std
        shift = bn.bias - bn.running_mean * scale
        w1_orig = p0.fc1.weight.detach()
        b1_orig = p0.fc1.bias.detach()
        w1_eff = (w1_orig * scale.unsqueeze(0)).t()
        b1_eff = b1_orig + torch.matmul(w1_orig, shift)
        w2_eff = p0.fc2.weight.detach().t()

        self.register_buffer("cam_w1", w1_eff.clone())
        self.register_buffer("cam_b1", b1_eff.clone())
        self.register_buffer("cam_w2", w2_eff.clone())
        self.primary_dim = int(p0.feat_dim)

    def forward(self, img_full, mask_nhwc, img_roi, morph):
        p0_net = self.members[0]
        f_full0 = p0_net.encode(img_full)
        f_roi0 = p0_net.encode(img_roi)
        logits0 = p0_net.forward_from_features(f_full0, f_roi0, mask_nhwc, morph)
        probs0 = F.softmax(logits0, dim=1)

        # Analytical Grad-CAM on primary member[0] across all classes -> (B, 3, 8, 8)
        m8 = F.avg_pool2d(mask_nhwc.permute(0, 3, 1, 2), kernel_size=32, stride=32)
        fused0 = torch.cat(
            [
                f_full0.mean(dim=(2, 3)),
                (f_full0 * m8).mean(dim=(2, 3)),
                f_roi0.mean(dim=(2, 3)),
                morph,
            ],
            dim=1,
        )
        relu_mask = (torch.matmul(fused0, self.cam_w1) + self.cam_b1 > 0).float()
        d_h = self.cam_w2.t().unsqueeze(0) * relu_mask.unsqueeze(1)  # (B, 3, 256)
        d_fused = torch.matmul(d_h, self.cam_w1.t())  # (B, 3, in_dim)
        d_global = d_fused[:, :, : self.primary_dim]
        d_lesion = d_fused[:, :, self.primary_dim : 2 * self.primary_dim]
        m8_mean = m8.mean(dim=(1, 2, 3)).view(-1, 1, 1)
        cam_weights = d_global + m8_mean * d_lesion
        cams = torch.einsum("bchw,bkc->bkhw", f_full0, cam_weights)
        cams = F.relu(cams)
        cams = cams / cams.amax(dim=(2, 3), keepdim=True).clamp(min=1e-8)

        probs_sum = probs0 * self.weights[0]
        for idx, m in enumerate(self.members[1:], start=1):
            p, _ = m(img_full, mask_nhwc, img_roi, morph)
            probs_sum = probs_sum + p * self.weights[idx]
        return probs_sum, f_full0.permute(0, 2, 3, 1), cams


def refit_full_dev_and_export(backbones, data, seg_cache, batch_size=16, ckpt_dir=CKPT_DIR, out_dir=ONNX_DIR):
    """Train compact full-dev (624 BUSI + BUS-BRA + BUS-UCLM) models using median CV epochs and OOF distillation, then export ONNX."""
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(ckpt_dir, "oof_ensemble_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(ckpt_dir, "seg_oof_metrics.json"), "r", encoding="utf-8") as f:
        seg_meta = json.load(f)

    # 1. Select top-2 best segmenter folds (or refit 1 full-dev segmenter) -> keep ONNX lean (~80-160 MB)
    seg_epochs = int(np.median(seg_meta.get("fold_best_epochs", [20])))
    busi_x, busi_m, busi_y = data["busi_x"], data["busi_m"], data["busi_y"]
    bra_x, bra_m, bra_y = data["bra_x"], data["bra_m"], data["bra_y"]
    uclm_x, uclm_m, uclm_y = data["uclm_x"], data["uclm_m"], data["uclm_y"]

    norm_idx = CLASSES.index("normal")
    busi_all = np.arange(len(busi_x))
    norm_all = busi_all[busi_y == norm_idx]
    busi_pool = np.concatenate([busi_all, norm_all, norm_all])
    uclm_norm = np.where(uclm_y == norm_idx)[0]
    uclm_les = np.where(uclm_y != norm_idx)[0]

    print(f"\n=== Refitting Compact Full-Dev Segmenter (epochs={seg_epochs}) ===")
    seg_full = EfficientNetV2SUNet(pretrained=True).to(device)
    opt_s = torch.optim.AdamW(
        [
            {"params": seg_full.encoder.parameters(), "lr": 2.2e-4},
            {"params": [p for n, p in seg_full.named_parameters() if not n.startswith("encoder.")], "lr": 1.0e-3},
        ],
        weight_decay=1e-4,
    )
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=max(1, seg_epochs), eta_min=5e-6)
    rng = np.random.default_rng(SEED + 999)
    for ep in range(seg_epochs):
        seg_full.train()
        for _ in range(85):
            n_busi = max(1, int(round(batch_size * 0.50)))
            n_bra = max(1, int(round(batch_size * 0.30))) if len(bra_x) > 0 else 0
            n_uclm = batch_size - n_busi - n_bra if len(uclm_x) > 0 else 0
            bi = rng.choice(busi_pool, size=n_busi, replace=True)
            xs, ms = [busi_x[bi]], [busi_m[bi]]
            if n_bra > 0:
                ri = rng.integers(0, len(bra_x), size=n_bra)
                xs.append(bra_x[ri]); ms.append(bra_m[ri])
            if n_uclm > 0:
                half_n = n_uclm // 2
                ui1 = rng.choice(uclm_norm, size=max(1, half_n), replace=True)
                ui2 = rng.choice(uclm_les, size=max(0, n_uclm - len(ui1)), replace=True)
                ui = np.concatenate([ui1, ui2]) if len(ui2) > 0 else ui1
                xs.append(uclm_x[ui[:n_uclm]]); ms.append(uclm_m[ui[:n_uclm]])
            xb = torch.from_numpy(np.concatenate(xs)).to(device).permute(0, 3, 1, 2)
            mb = torch.from_numpy(np.concatenate(ms)).to(device).permute(0, 3, 1, 2)
            xb_aug, mb_aug = augment_seg_batch_gpu(xb, mb)
            opt_s.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = seg_hybrid_loss(seg_full.forward_logits(xb_aug.permute(0, 2, 3, 1)), mb_aug.permute(0, 2, 3, 1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(seg_full.parameters(), 1.0)
            opt_s.step()
        sched_s.step()
    seg_onnx_path = os.path.join(out_dir, "busi_segmenter.onnx")
    dummy_img = torch.zeros(1, IMG_SIZE, IMG_SIZE, 3, dtype=torch.float32)
    seg_cpu = seg_full.cpu().eval()
    torch.onnx.export(
        seg_cpu,
        (dummy_img,),
        seg_onnx_path,
        input_names=["input"],
        output_names=["mask_prob"],
        dynamic_axes={"input": {0: "B"}, "mask_prob": {0: "B"}},
        opset_version=17,
        dynamo=False,
    )
    del seg_full, seg_cpu
    torch.cuda.empty_cache()

    # 2. Refit top non-zero-weight backbones with 624-OOF teacher distillation
    bb_weights = summary["weights"]
    active_bbs = [bb for bb in backbones if bb_weights.get(bb, 0.0) > 0.02]
    # Primary CNN Dual-View model must come first so Grad-CAM works seamlessly
    active_bbs = sorted(
        active_bbs,
        key=lambda b: (b.startswith("imgonly_"), b == "swin_v2_t", -bb_weights[b]),
    )

    stack = np.stack([np.load(os.path.join(ckpt_dir, f"cls_{bb}_oof.npz"))["oof_probs"] for bb in backbones], axis=0)
    w_vec = np.array([bb_weights[bb] for bb in backbones], dtype=np.float32)
    w_vec /= w_vec.sum()
    oof_teacher = np.tensordot(w_vec, stack, axes=(0, 0)).astype(np.float32)

    busi_m = seg_cache["oof_masks"]
    bra_m = seg_cache["bra_masks"]
    uclm_m = seg_cache["uclm_masks"]
    busi_roi, busi_morph = _precompute_roi_and_morph(data["busi_full"], busi_m)
    bra_roi, bra_morph = _precompute_roi_and_morph(data["bra_full"], bra_m)
    uclm_roi, uclm_morph = _precompute_roi_and_morph(data["uclm_full"], uclm_m)
    cls_w_dual = _compute_mixed_weights(busi_y, bra_y, uclm_y, malignant_boost=1.15, busi_share=0.50).to(device)
    cls_w_img = _compute_mixed_weights(busi_y, bra_y, uclm_y, malignant_boost=1.0, busi_share=0.60).to(device)

    refit_members, refit_weights = [], []
    for bb in active_bbs:
        is_imgonly = bb.startswith("imgonly_")
        base_bb = bb[len("imgonly_") :] if is_imgonly else bb
        oof_npz = np.load(os.path.join(ckpt_dir, f"cls_{bb}_oof.npz"))
        ep_med = int(np.median(oof_npz["best_epochs"])) if "best_epochs" in oof_npz else 16
        print(f"\n=== Refitting Full-Dev Classifier [{bb}] (epochs={ep_med}, w={bb_weights[bb]:.3f}) ===")
        m = (
            ImageOnlyClassifier(base_bb, pretrained=True).to(device)
            if is_imgonly
            else DualViewMaskClassifier(base_bb, pretrained=True).to(device)
        )
        head_params = [p for n, p in m.named_parameters() if not n.startswith("features.") and not n.startswith("tail.")]
        bb_params = [p for n, p in m.named_parameters() if n.startswith("features.") or n.startswith("tail.")]
        for p in bb_params:
            p.requires_grad_(False)
        ema = ModelEMA(m, decay=0.992)
        bb_lr = 6e-5 if base_bb in ("convnext_tiny", "swin_v2_t") else 1.2e-4
        opt = torch.optim.AdamW(
            [{"params": bb_params, "lr": bb_lr}, {"params": head_params, "lr": 6e-4}],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ep_med - 2), eta_min=2e-6)
        rng_c = np.random.default_rng(SEED + 777 + sum(ord(ch) for ch in bb))
        cls_w = cls_w_img if is_imgonly else cls_w_dual
        b_share = 0.60 if is_imgonly else 0.50
        e_share = 0.5 * (1.0 - b_share)

        for ep in range(ep_med):
            if ep == 2:
                for p in bb_params:
                    p.requires_grad_(True)
                ema = ModelEMA(m, decay=0.992)
            m.train()
            use_mixup = 2 <= ep < max(2, ep_med - 4)
            for _ in range(85):
                n_busi = max(1, int(round(batch_size * b_share)))
                n_bra = max(1, int(round(batch_size * e_share))) if len(bra_x) > 0 else 0
                n_uclm = batch_size - n_busi - n_bra if len(uclm_x) > 0 else 0
                bi = rng_c.integers(0, len(busi_x), size=n_busi)
                xs, ms, rs, mps, ys = [busi_x[bi]], [busi_m[bi]], [busi_roi[bi]], [busi_morph[bi]], [busi_y[bi]]
                t_busi = np.full((n_busi, len(CLASSES)), 0.05 / (len(CLASSES) - 1), dtype=np.float32)
                t_busi[np.arange(n_busi), busi_y[bi]] = 0.95
                t_busi = 0.65 * t_busi + 0.35 * oof_teacher[bi]
                targets = [t_busi]
                dom_w = [np.full(n_busi, 1.35 if is_imgonly else 1.25, dtype=np.float32)]

                if n_bra > 0:
                    ri = rng_c.integers(0, len(bra_x), size=n_bra)
                    xs.append(bra_x[ri]); ms.append(bra_m[ri]); rs.append(bra_roi[ri]); mps.append(bra_morph[ri]); ys.append(bra_y[ri])
                    tb = np.full((n_bra, len(CLASSES)), 0.05 / (len(CLASSES) - 1), dtype=np.float32)
                    tb[np.arange(n_bra), bra_y[ri]] = 0.95
                    targets.append(tb)
                    dom_w.append(np.ones(n_bra, dtype=np.float32))
                if n_uclm > 0:
                    ui = rng_c.integers(0, len(uclm_x), size=n_uclm)
                    xs.append(uclm_x[ui]); ms.append(uclm_m[ui]); rs.append(uclm_roi[ui]); mps.append(uclm_morph[ui]); ys.append(uclm_y[ui])
                    tu = np.full((n_uclm, len(CLASSES)), 0.05 / (len(CLASSES) - 1), dtype=np.float32)
                    tu[np.arange(n_uclm), uclm_y[ui]] = 0.95
                    targets.append(tu)
                    dom_w.append(np.ones(n_uclm, dtype=np.float32))

                xb = torch.from_numpy(np.concatenate(xs)).to(device).permute(0, 3, 1, 2)
                yb = torch.from_numpy(np.concatenate(ys)).long().to(device)
                tb_t = torch.from_numpy(np.concatenate(targets)).to(device)
                sw = cls_w[yb] * torch.from_numpy(np.concatenate(dom_w)).to(device)

                if is_imgonly:
                    flip = torch.rand(len(xb), device=device) < 0.5
                    if flip.any():
                        xb = torch.where(flip.view(-1, 1, 1, 1), torch.flip(xb, [3]), xb)
                    xb_nhwc = augment_image_tensor_gpu(xb, max_rot_deg=10.0).permute(0, 2, 3, 1)
                    if use_mixup and torch.rand((), device=device) < 0.25:
                        lam = float(np.random.beta(0.2, 0.2))
                        perm = torch.randperm(len(yb), device=device)
                        xb_nhwc = lam * xb_nhwc + (1 - lam) * xb_nhwc[perm]
                        tb_t = lam * tb_t + (1 - lam) * tb_t[perm]
                        sw = lam * sw + (1 - lam) * sw[perm]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = m.forward_logits(xb_nhwc)
                        loss = (-(tb_t * F.log_softmax(logits.float(), dim=1)).sum(dim=1) * sw).mean()
                else:
                    mb = torch.from_numpy(np.concatenate(ms)).to(device).permute(0, 3, 1, 2)
                    rb = torch.from_numpy(np.concatenate(rs)).to(device).permute(0, 3, 1, 2)
                    mpb = torch.from_numpy(np.concatenate(mps)).to(device)
                    xb_a, mb_a = augment_seg_batch_gpu(xb, mb)
                    flip_r = torch.rand(len(rb), device=device) < 0.5
                    if flip_r.any():
                        rb = torch.where(flip_r.view(-1, 1, 1, 1), torch.flip(rb, [3]), rb)
                    rb_a = augment_image_tensor_gpu(rb, max_rot_deg=6.0)
                    drop = torch.rand(len(mb_a), 1, 1, 1, device=device) < 0.12
                    mb_a = torch.where(drop, torch.zeros_like(mb_a), mb_a)

                    xb_nhwc, mb_nhwc, rb_nhwc = xb_a.permute(0, 2, 3, 1), mb_a.permute(0, 2, 3, 1), rb_a.permute(0, 2, 3, 1)
                    if use_mixup and torch.rand((), device=device) < 0.30:
                        lam = float(np.random.beta(0.2, 0.2))
                        perm = torch.randperm(len(yb), device=device)
                        xb_nhwc = lam * xb_nhwc + (1 - lam) * xb_nhwc[perm]
                        mb_nhwc = lam * mb_nhwc + (1 - lam) * mb_nhwc[perm]
                        rb_nhwc = lam * rb_nhwc + (1 - lam) * rb_nhwc[perm]
                        mpb = lam * mpb + (1 - lam) * mpb[perm]
                        tb_t = lam * tb_t + (1 - lam) * tb_t[perm]
                        sw = lam * sw + (1 - lam) * sw[perm]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = m.forward_logits(xb_nhwc, mb_nhwc, rb_nhwc, mpb)
                        loss = (-(tb_t * F.log_softmax(logits.float(), dim=1)).sum(dim=1) * sw).mean()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                ema.update(m)
            if ep >= 2:
                sched.step()

        refit_members.append(ema.ema.cpu().eval())
        refit_weights.append(float(bb_weights[bb]))
        del m, ema
        torch.cuda.empty_cache()

    w_sum = sum(refit_weights)
    refit_weights = [w / w_sum for w in refit_weights]
    cls_ens = DualClsEnsembleOnnx(refit_members, refit_weights).eval()
    cls_onnx_path = os.path.join(out_dir, "busi_classifier.onnx")
    dummy_mask = torch.zeros(1, IMG_SIZE, IMG_SIZE, 1, dtype=torch.float32)
    dummy_roi = torch.zeros(1, IMG_SIZE, IMG_SIZE, 3, dtype=torch.float32)
    dummy_morph = torch.zeros(1, MORPH_DIM, dtype=torch.float32)
    torch.onnx.export(
        cls_ens,
        (dummy_img, dummy_mask, dummy_roi, dummy_morph),
        cls_onnx_path,
        input_names=["image_input", "mask_input", "roi_input", "morph_input"],
        output_names=["probs", "conv_out", "gradcam_all"],
        dynamic_axes={
            "image_input": {0: "B"},
            "mask_input": {0: "B"},
            "roi_input": {0: "B"},
            "morph_input": {0: "B"},
            "probs": {0: "B"},
            "conv_out": {0: "B"},
            "gradcam_all": {0: "B"},
        },
        opset_version=17,
        dynamo=False,
    )
    p0 = refit_members[0]
    bn = p0.head_norm
    with torch.no_grad():
        scale = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
        shift = bn.bias.detach() - bn.running_mean.detach() * scale
        w1_orig, b1_orig = p0.fc1.weight.detach(), p0.fc1.bias.detach()
        w1_eff = (w1_orig * scale.unsqueeze(0)).t().cpu().numpy().astype(np.float32)
        b1_eff = (b1_orig + torch.matmul(w1_orig, shift)).cpu().numpy().astype(np.float32)
        w2_eff = p0.fc2.weight.detach().t().cpu().numpy().astype(np.float32)
    np.savez(os.path.join(out_dir, "gradcam_head.npz"), w1=w1_eff, b1=b1_eff, w2=w2_eff)

    save_calibration(summary["calibration"], os.path.join(out_dir, "calibration.json"))
    save_calibration(summary["calibration"], os.path.join("saved_models", "calibration.json"))
    seg_sha = record_model_checksum(seg_onnx_path)
    cls_sha = record_model_checksum(cls_onnx_path)
    print(
        f"\nCompact Distilled ONNX Exported:\n"
        f"  {seg_onnx_path}: {os.path.getsize(seg_onnx_path)/1e6:.2f} MB (sha256={seg_sha[:12]}...)\n"
        f"  {cls_onnx_path}: {os.path.getsize(cls_onnx_path)/1e6:.2f} MB (sha256={cls_sha[:12]}...)\n"
    )


def export_gpu_onnx(
    backbones,
    seg_folds=(4,),
    cls_folds_per_bb=(0,),
    ckpt_dir=CKPT_DIR,
    out_dir=ONNX_DIR,
):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, "oof_ensemble_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    bb_weights = summary["weights"]

    # Allow 1-to-1 disjoint fold assignment if len(cls_folds_per_bb) == len(backbones) > 1
    if len(cls_folds_per_bb) == len(backbones) and len(backbones) > 1:
        fold_map = {bb: [int(cls_folds_per_bb[idx])] for idx, bb in enumerate(backbones)}
    else:
        fold_map = {bb: [int(k) for k in cls_folds_per_bb] for bb in backbones}

    # 1. Export Segmenter Ensemble
    seg_models = []
    for k in seg_folds:
        m = EfficientNetV2SUNet(pretrained=False).cpu().eval()
        ckpt = torch.load(os.path.join(ckpt_dir, f"seg_fold{k}.pt"), map_location="cpu")
        m.load_state_dict(ckpt["state_dict"])
        seg_models.append(m)
    seg_ens = SegEnsembleOnnx(seg_models).eval()

    seg_onnx_path = os.path.join(out_dir, "busi_segmenter.onnx")
    dummy_img = torch.zeros(1, IMG_SIZE, IMG_SIZE, 3, dtype=torch.float32)
    torch.onnx.export(
        seg_ens,
        (dummy_img,),
        seg_onnx_path,
        input_names=["input"],
        output_names=["mask_prob"],
        dynamic_axes={"input": {0: "B"}, "mask_prob": {0: "B"}},
        opset_version=17,
        dynamo=False,
    )

    # 2. Build Classifier Ensemble (CNN Dual-View backbone first so Grad-CAM works cleanly)
    sorted_bbs = sorted(
        [bb for bb in backbones if bb_weights.get(bb, 0.0) > 0.01],
        key=lambda b: (b.startswith("imgonly_"), b == "swin_v2_t", -bb_weights[b]),
    )
    members, member_weights = [], []
    for bb in sorted_bbs:
        is_imgonly = bb.startswith("imgonly_")
        base_bb = bb[len("imgonly_") :] if is_imgonly else bb
        folds_for_bb = fold_map[bb]
        w_bb = float(bb_weights[bb]) / float(len(folds_for_bb))
        for k in folds_for_bb:
            m = (
                ImageOnlyClassifier(base_bb, pretrained=False).cpu().eval()
                if is_imgonly
                else DualViewMaskClassifier(base_bb, pretrained=False).cpu().eval()
            )
            ckpt = torch.load(os.path.join(ckpt_dir, f"cls_{bb}_fold{k}.pt"), map_location="cpu")
            m.load_state_dict(ckpt["state_dict"])
            members.append(m)
            member_weights.append(w_bb)
    total_w = sum(member_weights)
    member_weights = [w / total_w for w in member_weights]

    cls_ens = DualClsEnsembleOnnx(members, member_weights).eval()
    cls_onnx_path = os.path.join(out_dir, "busi_classifier.onnx")
    dummy_mask = torch.zeros(1, IMG_SIZE, IMG_SIZE, 1, dtype=torch.float32)
    dummy_roi = torch.zeros(1, IMG_SIZE, IMG_SIZE, 3, dtype=torch.float32)
    dummy_morph = torch.zeros(1, MORPH_DIM, dtype=torch.float32)

    torch.onnx.export(
        cls_ens,
        (dummy_img, dummy_mask, dummy_roi, dummy_morph),
        cls_onnx_path,
        input_names=["image_input", "mask_input", "roi_input", "morph_input"],
        output_names=["probs", "conv_out", "gradcam_all"],
        dynamic_axes={
            "image_input": {0: "B"},
            "mask_input": {0: "B"},
            "roi_input": {0: "B"},
            "morph_input": {0: "B"},
            "probs": {0: "B"},
            "conv_out": {0: "B"},
            "gradcam_all": {0: "B"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Save exact effective Grad-CAM head weights from primary member[0] (folding BatchNorm1d into fc1!)
    p0 = members[0]
    bn = p0.head_norm
    with torch.no_grad():
        inv_std = 1.0 / torch.sqrt(bn.running_var.detach() + bn.eps)
        scale = bn.weight.detach() * inv_std
        shift = bn.bias.detach() - bn.running_mean.detach() * scale
        w1_orig = p0.fc1.weight.detach()  # (256, in_dim)
        b1_orig = p0.fc1.bias.detach()    # (256,)
        w1_eff = (w1_orig * scale.unsqueeze(0)).t().cpu().numpy().astype(np.float32)  # (in_dim, 256)
        b1_eff = (b1_orig + torch.matmul(w1_orig, shift)).cpu().numpy().astype(np.float32)
        w2_eff = p0.fc2.weight.detach().t().cpu().numpy().astype(np.float32)  # (256, 3)
    np.savez(os.path.join(out_dir, "gradcam_head.npz"), w1=w1_eff, b1=b1_eff, w2=w2_eff)

    # Save OOF-tuned calibration & SHA-256 checksums
    save_calibration(summary["calibration"], os.path.join(out_dir, "calibration.json"))
    save_calibration(summary["calibration"], os.path.join("saved_models", "calibration.json"))
    seg_sha = record_model_checksum(seg_onnx_path)
    cls_sha = record_model_checksum(cls_onnx_path)

    print(
        f"\nExported ONNX:\n"
        f"  {seg_onnx_path}: {os.path.getsize(seg_onnx_path)/1e6:.2f} MB (sha256={seg_sha[:12]}...)\n"
        f"  {cls_onnx_path}: {os.path.getsize(cls_onnx_path)/1e6:.2f} MB (sha256={cls_sha[:12]}...)\n"
        f"  gradcam_head.npz + calibration.json + checksums.json updated."
    )


# ---------------------------------------------------------------------------
# 7. Final One-Shot Evaluation on Frozen splits/test.txt via OnnxBusiPredictor
# ---------------------------------------------------------------------------
def evaluate_frozen_test_onnx(onnx_dir=ONNX_DIR):
    from src.onnx_predictor import OnnxBusiPredictor

    sp = load_busi_split_paths()
    test_entries = sp["test"]
    predictor = OnnxBusiPredictor(
        classifier_path=os.path.join(onnx_dir, "busi_classifier.onnx"),
        segmenter_path=os.path.join(onnx_dir, "busi_segmenter.onnx"),
        calibration_path=os.path.join(onnx_dir, "calibration.json"),
        checksums_path=os.path.join(onnx_dir, "checksums.json"),
        gradcam_head_path=os.path.join(onnx_dir, "gradcam_head.npz"),
        warmup=True,
    )

    y_true, y_pred = [], []
    probs_all = []
    notes_all = []
    lesion_dice, lesion_iou, benign_d, mal_d = [], [], [], []
    normal_empty, normal_fp = [], []
    latencies = []

    for rel, path, lbl in test_entries:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        res = predictor.predict(rgb, return_gradcam=True)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        y_true.append(lbl)
        y_pred.append(CLASSES.index(res["label"]))
        probs_all.append([res["probabilities"][c] for c in CLASSES])
        notes_all.append(res["note"])

        gt_m = load_combined_mask(path, target_hw=rgb.shape[:2]) > 0.5
        pr_m = res["mask"]
        if lbl == CLASSES.index("normal"):
            normal_empty.append(float(not pr_m.any()))
            normal_fp.append(float(pr_m.mean() * 100.0))
        else:
            inter = float(np.logical_and(gt_m, pr_m).sum())
            tot = float(gt_m.sum() + pr_m.sum())
            d = 1.0 if tot == 0 else (2.0 * inter / tot)
            iou = 1.0 if tot == 0 else (inter / (tot - inter))
            lesion_dice.append(d)
            lesion_iou.append(iou)
            if lbl == CLASSES.index("benign"):
                benign_d.append(d)
            else:
                mal_d.append(d)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    probs_all = np.asarray(probs_all)

    rep = classification_report(
        y_true, y_pred, labels=[0, 1, 2], target_names=CLASSES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    malignant_idx, normal_idx, benign_idx = 2, 0, 1
    flagged = np.array([n is not None for n in notes_all])
    is_lesion = y_true != normal_idx

    pipe_metrics = {
        "test_images": len(y_true),
        "classifier_accuracy": float(rep["accuracy"]),
        "malignant_called_normal": int(cm[malignant_idx, normal_idx]),
        "malignant_called_normal_but_flagged": int(((y_true == malignant_idx) & (y_pred == normal_idx) & flagged).sum()),
        "lesions_called_normal": int((is_lesion & (y_pred == normal_idx)).sum()),
        "lesions_called_normal_but_flagged": int((is_lesion & (y_pred == normal_idx) & flagged).sum()),
        "lesions_missed_by_whole_system": int((is_lesion & (y_pred == normal_idx) & (~flagged)).sum()),
        "malignant_missed_by_whole_system": int(((y_true == malignant_idx) & (y_pred == normal_idx) & (~flagged)).sum()),
        "normal_images_flagged": int(((y_true == normal_idx) & flagged).sum()),
        "normal_images": int((y_true == normal_idx).sum()),
        "all_images_flagged_for_review": int(flagged.sum()),
        "classifier_wrong": int((y_true != y_pred).sum()),
        "classifier_wrong_without_review": int(((y_true != y_pred) & (~flagged)).sum()),
        "malignant_called_benign_without_review": int(((y_true == malignant_idx) & (y_pred == benign_idx) & (~flagged)).sum()),
        "mean_cpu_ms": round(float(np.mean(latencies)), 1),
    }

    seg_summary = {
        "backbone": "EfficientNetV2-S U-Net (5-fold ONNX)",
        "test": {
            "lesion_images": int(is_lesion.sum()),
            "lesion_dice": float(np.mean(lesion_dice)),
            "lesion_iou": float(np.mean(lesion_iou)),
            "lesion_dice_median": float(np.median(lesion_dice)),
            "lesion_missed_pct": float(np.mean([d < 0.1 for d in lesion_dice]) * 100.0),
            "normal_images": int((y_true == normal_idx).sum()),
            "normal_left_empty_pct": float(np.mean(normal_empty) * 100.0),
            "normal_mean_false_area_pct": float(np.mean(normal_fp)),
            "benign_dice": float(np.mean(benign_d)),
            "malignant_dice": float(np.mean(mal_d)),
        },
    }

    cls_summary = {
        "backbone": "Dual-View Mask-Guided GPU Ensemble (ONNX)",
        "test": {
            "accuracy": float(rep["accuracy"]),
            "macro_f1": float(rep["macro avg"]["f1-score"]),
            "per_class": {
                c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score", "support")}
                for c in CLASSES
            },
            "malignant_called_normal": int(cm[malignant_idx, normal_idx]),
            "confusion_matrix": cm.tolist(),
        },
    }

    os.makedirs(os.path.join("outputs", "pipeline"), exist_ok=True)
    os.makedirs(os.path.join("outputs", "segmentation"), exist_ok=True)
    os.makedirs(os.path.join("outputs", "classification"), exist_ok=True)
    with open(os.path.join("outputs", "pipeline", "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(pipe_metrics, f, indent=2)
    with open(os.path.join("outputs", "segmentation", "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(seg_summary, f, indent=2)
    with open(os.path.join("outputs", "classification", "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(cls_summary, f, indent=2)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Frozen Test Set (n=156) — GPU Dual-View Ensemble")
    fig.tight_layout()
    fig.savefig(os.path.join("outputs", "classification", "confusion_matrix.png"), dpi=120)
    plt.close(fig)

    print("\n=== FROZEN TEST SET RESULTS (n=156 via OnnxBusiPredictor) ===")
    print(f"Classification Accuracy: {rep['accuracy']:.4f} | Macro F1: {rep['macro avg']['f1-score']:.4f}")
    print("Per-class:", {c: round(rep[c]["f1-score"], 3) for c in CLASSES})
    print("Confusion Matrix:\n", cm)
    print(f"Segmentation Lesion Dice: {seg_summary['test']['lesion_dice']:.3f} (median {seg_summary['test']['lesion_dice_median']:.3f})")
    print(f"Normal Left Empty: {seg_summary['test']['normal_left_empty_pct']:.1f}% | Flagged: {pipe_metrics['normal_images_flagged']}/{pipe_metrics['normal_images']}")
    print(f"Malignant Missed (system): {pipe_metrics['malignant_missed_by_whole_system']} | Warm CPU Latency: {pipe_metrics['mean_cpu_ms']} ms")
    return pipe_metrics, cls_summary, seg_summary


def main():
    parser = argparse.ArgumentParser(description="Train high-accuracy GPU 5-fold pipeline.")
    parser.add_argument(
        "--stage",
        choices=("seg", "cls", "cls_imgonly", "optimize_oof", "refit_export", "ensemble_export", "eval_test", "all"),
        default="all",
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["convnext_tiny", "efficientnet_v2_s", "swin_v2_t", "densenet121"],
    )
    parser.add_argument(
        "--imgonly-backbones",
        nargs="+",
        default=["convnext_tiny", "densenet121"],
    )
    parser.add_argument("--seg-folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--cls-folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--seg-epochs", type=int, default=24)
    parser.add_argument("--cls-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    set_seed(SEED)
    print("PyTorch CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    if args.stage in ("seg", "cls", "cls_imgonly", "optimize_oof", "refit_export", "ensemble_export", "all"):
        data = prepare_dev_and_extra_data()

    if args.stage in ("seg", "all"):
        oof_m, bra_m, uclm_m, _ = train_stage1_5fold(
            data, epochs=args.seg_epochs, batch_size=args.batch_size
        )
        seg_cache = {"oof_masks": oof_m, "bra_masks": bra_m, "uclm_masks": uclm_m}
    elif args.stage in ("cls", "optimize_oof", "refit_export", "ensemble_export"):
        seg_cache = np.load(os.path.join(CKPT_DIR, "seg_oof_cache.npz"))

    if args.stage in ("cls", "all"):
        for bb in args.backbones:
            train_stage2_backbone(bb, data, seg_cache, epochs=args.cls_epochs, batch_size=args.batch_size)

    if args.stage in ("cls_imgonly", "all"):
        for bb in args.imgonly_backbones:
            train_stage2_imgonly(bb, data, epochs=args.cls_epochs, batch_size=args.batch_size)

    if args.stage in ("optimize_oof", "ensemble_export", "refit_export", "all"):
        optimize_oof_and_calibrate(args.backbones, data, seg_cache)

    if args.stage in ("refit_export", "all"):
        refit_full_dev_and_export(args.backbones, data, seg_cache, batch_size=args.batch_size)
    elif args.stage == "ensemble_export":
        export_gpu_onnx(args.backbones, seg_folds=args.seg_folds, cls_folds_per_bb=args.cls_folds)

    if args.stage in ("eval_test", "all"):
        evaluate_frozen_test_onnx()


if __name__ == "__main__":
    main()
