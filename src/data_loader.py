import csv
import glob
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from src.download_busbra import DEFAULT_OUT_DIR as DEFAULT_BUSBRA_DIR, find_busbra_root
from src.download_busuclm import DEFAULT_OUT_DIR as DEFAULT_BUSUCLM_DIR, find_busuclm_root
from src.image_utils import CLASSES, IMG_SIZE, preprocess

SEED = 42
DEFAULT_SPLITS_DIR = "splits"
SPLIT_NAMES = ("train", "val", "test")


def load_combined_mask(image_path, target_hw=(IMG_SIZE, IMG_SIZE)):
    """Load and OR-merge all *_mask*.png files associated with an image."""
    height, width = int(target_hw[0]), int(target_hw[1])
    base_name = os.path.splitext(image_path)[0]
    mask_files = sorted(glob.glob(f"{glob.escape(base_name)}_mask*.png"))

    combined_mask = np.zeros((height, width), dtype=np.float32)
    for m_path in mask_files:
        m = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise ValueError(f"Gagal membaca file mask: {m_path}")
        m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
        m = (m > 127).astype(np.float32)
        combined_mask = np.maximum(combined_mask, m)
    return combined_mask


def _collect_busi_entries(dataset_dir="dataset"):
    """Collect (posix_rel_path, abs_path, label_idx) sorted deterministically."""
    entries = []
    for label_idx, class_name in enumerate(CLASSES):
        class_dir = os.path.join(dataset_dir, class_name)
        if not os.path.exists(class_dir):
            raise FileNotFoundError(f"Folder tidak ditemukan: {class_dir}")

        all_files = sorted(
            glob.glob(os.path.join(glob.escape(class_dir), "*.png")),
            key=lambda p: os.path.basename(p),
        )
        img_files = [f for f in all_files if "_mask" not in os.path.basename(f)]

        for img_path in img_files:
            rel_path = f"{class_name}/{os.path.basename(img_path)}"
            entries.append((rel_path, img_path, label_idx))
    return entries


def _load_entries(entries):
    """Load images, combined binary masks, and labels for a list of entries."""
    if not entries:
        return (
            np.empty((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32),
            np.empty((0, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )

    images = []
    masks = []
    labels = []

    for _, img_path, label_idx in entries:
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Gagal membaca file gambar: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = preprocess(img)

        combined_mask = load_combined_mask(img_path, target_hw=(IMG_SIZE, IMG_SIZE))

        images.append(img)
        masks.append(np.expand_dims(combined_mask, axis=-1))
        labels.append(label_idx)

    return (
        np.array(images, dtype=np.float32),
        np.array(masks, dtype=np.float32),
        np.array(labels, dtype=np.int32),
    )


def compute_dhash(img_gray):
    """Compute a 64-bit difference hash, or None for near-constant images."""
    if img_gray is None or img_gray.size == 0 or float(np.std(img_gray)) < 1e-3:
        return None
    resized = cv2.resize(img_gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for bit in diff.ravel():
        bits = (bits << 1) | int(bool(bit))
    return bits


def group_near_duplicates(entries, max_hamming=6):
    """Cluster near-duplicate images via Union-Find on 64-bit dHash."""
    n = len(entries)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hashes = []
    for _, img_path, _ in entries:
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Gagal membaca file gambar: {img_path}")
        hashes.append(compute_dhash(gray))

    for i in range(n):
        hi = hashes[i]
        if hi is None:
            continue
        for j in range(i + 1, n):
            hj = hashes[j]
            if hj is not None and (hi ^ hj).bit_count() <= max_hamming:
                union(i, j)

    roots = {}
    group_ids = np.empty(n, dtype=np.int32)
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        group_ids[i] = roots[r]
    return group_ids


def _stratified_group_split(indices, labels, group_ids, test_size, seed):
    """Split indices keeping near-duplicate groups intact and class proportions balanced."""
    sub_groups = group_ids[indices]
    if len(set(sub_groups.tolist())) == len(indices):
        return train_test_split(
            indices, test_size=test_size, random_state=seed, stratify=labels[indices]
        )

    groups_by_id = {}
    for idx in indices:
        gid = int(group_ids[idx])
        groups_by_id.setdefault(gid, []).append(int(idx))

    groups_by_class = {}
    for gid, members in groups_by_id.items():
        vals, counts = np.unique(labels[members], return_counts=True)
        maj_label = int(vals[int(np.argmax(counts))])
        groups_by_class.setdefault(maj_label, []).append(members)

    rng = np.random.default_rng(seed)
    train_out, test_out = [], []
    for cls in sorted(groups_by_class):
        cls_groups = groups_by_class[cls]
        order = rng.permutation(len(cls_groups))
        cls_groups = [cls_groups[i] for i in order]

        cls_total = sum(len(g) for g in cls_groups)
        target_test = max(1, round(cls_total * test_size)) if len(cls_groups) > 1 else 0
        test_count = 0
        cls_train_count = 0
        for pos, members in enumerate(cls_groups):
            remaining_groups = len(cls_groups) - pos - 1
            if test_count < target_test and (cls_train_count > 0 or remaining_groups >= 1):
                test_out.extend(members)
                test_count += len(members)
            else:
                train_out.extend(members)
                cls_train_count += len(members)

    return np.array(train_out, dtype=np.int32), np.array(test_out, dtype=np.int32)


def _read_split_manifests(dataset_dir, splits_dir):
    """Read and validate train/val/test manifests from splits_dir."""
    split_entries = {}
    seen_by_split = {}

    for name in SPLIT_NAMES:
        manifest_path = os.path.join(splits_dir, f"{name}.txt")
        with open(manifest_path, "r", encoding="utf-8") as f:
            rel_paths = [line.strip() for line in f if line.strip()]

        seen_by_split[name] = set(rel_paths)
        entries = []
        for rel in rel_paths:
            parts = rel.split("/", 1)
            if len(parts) != 2 or parts[0] not in CLASSES:
                raise ValueError(f"Entri manifest tidak valid di {manifest_path}: {rel}")
            class_name = parts[0]
            abs_path = os.path.join(dataset_dir, *parts)
            if not os.path.exists(abs_path):
                raise FileNotFoundError(f"File dari manifest tidak ditemukan: {abs_path}")
            entries.append((rel, abs_path, CLASSES.index(class_name)))
        split_entries[name] = entries

    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1 :]:
            overlap = seen_by_split[a] & seen_by_split[b]
            if overlap:
                raise ValueError(
                    f"Split manifest overlap antara '{a}' dan '{b}': {sorted(overlap)[:5]}"
                )

    return split_entries


def load_busi_split_paths(dataset_dir="dataset", splits_dir=DEFAULT_SPLITS_DIR):
    """Return split entries {split: [(rel_path, abs_path, label_idx), ...]} from splits_dir."""
    return _read_split_manifests(dataset_dir, splits_dir)


def load_busi_splits(
    dataset_dir="dataset",
    splits_dir=DEFAULT_SPLITS_DIR,
    val_ratio=0.15,
    test_ratio=0.2,
    seed=SEED,
    deduplicate=True,
):
    """Load deterministic train/val/test splits, reading or persisting split manifests."""
    manifest_paths = (
        [os.path.join(splits_dir, f"{name}.txt") for name in SPLIT_NAMES]
        if splits_dir is not None
        else []
    )

    if splits_dir is not None and all(os.path.exists(p) for p in manifest_paths):
        split_entries = _read_split_manifests(dataset_dir, splits_dir)
    else:
        entries = _collect_busi_entries(dataset_dir)
        indices = np.arange(len(entries), dtype=np.int32)
        labels = np.array([e[2] for e in entries], dtype=np.int32)
        group_ids = (
            group_near_duplicates(entries) if deduplicate else np.arange(len(entries), dtype=np.int32)
        )

        rest_idx, test_idx = _stratified_group_split(indices, labels, group_ids, test_ratio, seed)
        train_idx, val_idx = _stratified_group_split(rest_idx, labels, group_ids, val_ratio, seed)

        split_entries = {
            "train": [entries[i] for i in train_idx],
            "val": [entries[i] for i in val_idx],
            "test": [entries[i] for i in test_idx],
        }

        if splits_dir is not None:
            os.makedirs(splits_dir, exist_ok=True)
            for name in SPLIT_NAMES:
                manifest_path = os.path.join(splits_dir, f"{name}.txt")
                with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
                    for rel_path, _, _ in split_entries[name]:
                        f.write(f"{rel_path}\n")

    return {name: _load_entries(split_entries[name]) for name in SPLIT_NAMES}


def load_busi_dataset(dataset_dir="dataset", test_size=0.2, random_state=SEED):
    """Load the BUSI dataset deterministically and return an 80:20 stratified split."""
    entries = _collect_busi_entries(dataset_dir)
    X, Y_mask, Y_class = _load_entries(entries)
    return train_test_split(
        X, Y_mask, Y_class, test_size=test_size, random_state=random_state, stratify=Y_class
    )


def compute_split_dhashes(
    dataset_dir="dataset", splits_dir=DEFAULT_SPLITS_DIR, split_names=("val", "test")
):
    """Compute 64-bit dHashes for BUSI validation/test manifests to guard against leakage."""
    manifest_paths = [os.path.join(splits_dir, f"{name}.txt") for name in SPLIT_NAMES]
    if not os.path.isdir(dataset_dir) or not all(os.path.exists(p) for p in manifest_paths):
        return set()

    split_entries = _read_split_manifests(dataset_dir, splits_dir)
    hashes = set()
    for name in split_names:
        for _, img_path, _ in split_entries.get(name, ()):
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                h = compute_dhash(gray)
                if h is not None:
                    hashes.add(h)
    return hashes


def _resolve_busbra_mask_path(masks_dir, img_id):
    candidates = []
    if img_id.startswith("bus_"):
        candidates.append(f"mask_{img_id[4:]}.png")
    candidates.append(f"mask_{img_id}.png")
    candidates.append(f"{img_id}.png")
    for fname in candidates:
        candidate = os.path.join(masks_dir, fname)
        if os.path.exists(candidate):
            return candidate
    return None


def load_busbra_extra(
    extra_dir=DEFAULT_BUSBRA_DIR,
    exclude_hashes=None,
    max_hamming=8,
    return_paths=False,
):
    """Load BUS-BRA images and masks for training only, filtering near-duplicates of exclude_hashes."""
    root = find_busbra_root(extra_dir)
    if root is None:
        empty = (
            np.empty((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32),
            np.empty((0, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )
        return (*empty, []) if return_paths else empty

    csv_path = os.path.join(root, "bus_data.csv")
    images_dir = os.path.join(root, "Images")
    masks_dir = os.path.join(root, "Masks")
    exclude_list = list(exclude_hashes) if exclude_hashes else []

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["ID"].strip())

    images, masks, labels, paths = [], [], [], []
    excluded_dups = 0
    skipped = 0

    for row in rows:
        img_id = row["ID"].strip()
        pathology = row["Pathology"].strip().lower()
        if pathology not in CLASSES or pathology == "normal":
            skipped += 1
            continue

        img_path = os.path.join(images_dir, f"{img_id}.png")
        mask_path = _resolve_busbra_mask_path(masks_dir, img_id)
        if not os.path.exists(img_path) or mask_path is None:
            skipped += 1
            continue

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            raise ValueError(f"Failed to read BUS-BRA sample: {img_path} / {mask_path}")

        if exclude_list:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h = compute_dhash(gray)
            if h is not None and any((h ^ ex).bit_count() <= max_hamming for ex in exclude_list):
                excluded_dups += 1
                continue

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        proc = preprocess(rgb)
        m = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        m_bin = (m > 127).astype(np.float32)

        images.append(proc)
        masks.append(np.expand_dims(m_bin, axis=-1))
        labels.append(CLASSES.index(pathology))
        paths.append(img_path)

    print(
        f"BUS-BRA loaded: {len(images)} images "
        f"(excluded_near_dups={excluded_dups}, skipped={skipped})"
    )
    arrs = (
        np.array(images, dtype=np.float32),
        np.array(masks, dtype=np.float32),
        np.array(labels, dtype=np.int32),
    )
    return (*arrs, paths) if return_paths else arrs


def _find_subdir_ci(root, target_lower):
    for name in os.listdir(root):
        full = os.path.join(root, name)
        if os.path.isdir(full) and name.lower() == target_lower:
            return full
    return None


def _read_busuclm_info_csv(root):
    info_path = os.path.join(root, "INFO.csv")
    if not os.path.isfile(info_path):
        return {}
    meta = {}
    with open(info_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            img_name = (row.get("Image") or "").strip()
            if img_name:
                meta[img_name] = {
                    "doppler": (row.get("Doppler") or "no").strip().lower().startswith("y"),
                    "combined": (row.get("Combined") or "no").strip().lower().startswith("y"),
                }
    return meta


def load_busuclm_extra(
    extra_dir=DEFAULT_BUSUCLM_DIR,
    exclude_hashes=None,
    max_hamming=8,
    skip_doppler_combined=True,
    return_paths=False,
):
    """Load BUS-UCLM images (normal/benign/malignant) and RGB-encoded lesion masks."""
    root = find_busuclm_root(extra_dir)
    if root is None:
        empty = (
            np.empty((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32),
            np.empty((0, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )
        return (*empty, []) if return_paths else empty

    images_dir = _find_subdir_ci(root, "images")
    masks_dir = _find_subdir_ci(root, "masks")
    info_meta = _read_busuclm_info_csv(root) if skip_doppler_combined else {}
    exclude_list = list(exclude_hashes) if exclude_hashes else []

    filenames = sorted(
        fn
        for fn in os.listdir(images_dir)
        if os.path.isfile(os.path.join(images_dir, fn)) and not fn.startswith(".")
    )

    images, masks, labels, paths = [], [], [], []
    excluded_dups = 0
    skipped = 0

    for fn in filenames:
        if info_meta:
            row_meta = info_meta.get(fn)
            if row_meta and (row_meta["doppler"] or row_meta["combined"]):
                skipped += 1
                continue

        img_path = os.path.join(images_dir, fn)
        mask_path = os.path.join(masks_dir, fn)
        if not os.path.isfile(mask_path):
            skipped += 1
            continue

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask_bgr = cv2.imread(mask_path, cv2.IMREAD_COLOR)
        if img is None or mask_bgr is None:
            raise ValueError(f"Failed to read BUS-UCLM sample: {img_path} / {mask_path}")

        if exclude_list:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h = compute_dhash(gray)
            if h is not None and any((h ^ ex).bit_count() <= max_hamming for ex in exclude_list):
                excluded_dups += 1
                continue

        g_ch, r_ch = mask_bgr[..., 1], mask_bgr[..., 2]
        has_red = bool(((r_ch > 127) & (r_ch > g_ch)).any())
        has_green = bool(((g_ch > 127) & (g_ch >= r_ch)).any())
        if has_red:
            cls_name = "malignant"
        elif has_green:
            cls_name = "benign"
        else:
            cls_name = "normal"

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        proc = preprocess(rgb)
        fg_bin = (mask_bgr.max(axis=-1) > 127).astype(np.uint8) * 255
        m_resized = cv2.resize(fg_bin, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        m_bin = (m_resized > 127).astype(np.float32)

        images.append(proc)
        masks.append(np.expand_dims(m_bin, axis=-1))
        labels.append(CLASSES.index(cls_name))
        paths.append(img_path)

    print(
        f"BUS-UCLM loaded: {len(images)} images "
        f"(excluded_near_dups={excluded_dups}, skipped={skipped})"
    )
    arrs = (
        np.array(images, dtype=np.float32),
        np.array(masks, dtype=np.float32),
        np.array(labels, dtype=np.int32),
    )
    return (*arrs, paths) if return_paths else arrs


if __name__ == "__main__":
    splits = load_busi_splits()
    X_train, _, _ = splits["train"]
    X_val, _, _ = splits["val"]
    X_test, _, _ = splits["test"]
    print(
        f"Sukses! Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)} gambar "
        f"(manifest tersimpan di {DEFAULT_SPLITS_DIR}/)"
    )
